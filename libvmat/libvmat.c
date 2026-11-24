/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 * Licensed under the BSD 2-Clause licence; see libvmat/LICENSE.
 *
 * libvmat: finds the VMAT window, maps it and runs jobs through it.
 * vmat_win.h says what the window looks like.
 * Linux maps the device's files under /sys. FreeBSD maps it through /dev/mem.
 */
/* Not _GNU_SOURCE: that makes newer glibc pick a strtoll older systems lack. */
#define _DEFAULT_SOURCE
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/ioctl.h>
#ifdef __FreeBSD__
#include <sys/pciio.h>
#include <dev/pci/pcireg.h>
#endif
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "libvmat.h"
#include "vmat_win.h"

/* Marks the functions programs may call. */
#define API	__attribute__((visibility("default")))
/* Memory from vmat_alloc() starts on a multiple of this. */
#define ALIGN	256u

/* One piece of the data area, used or free. */
struct blk {
	uint64_t	off, len;
	int		used;
};

/* An open window. */
struct vmat {
	uint8_t		*w;		/* the window */
	uint64_t	 size;		/* bytes of it we may use */
	uint64_t	 maplen;	/* bytes of it we mapped */
	volatile uint32_t *bell;	/* the doorbell page */
	volatile uint32_t *ring;	/* the word in that page we write */
	uint32_t	 ringval;	/* the value we write there */
	int		 wfd, bfd;	/* the open files behind the two mappings */
	struct vmat_win_head *head;
	struct vmat_win_slot *slot;
	uint32_t	 next;		/* the number of the next job */
	uint32_t	 gen;		/* the top half of every ticket we make */
	uint64_t	 inflight[VMAT_WIN_NSLOTS];	/* the ticket in each slot, or 0 */
	struct vmat_caps caps;
	pthread_mutex_t	 lock;		/* guards the slots and the pieces */
	struct blk	*blk;		/* the pieces of the data area, in order */
	size_t		 nblk, maxblk;
};

/* Write an error message for the caller. */
static void
seterr(char *err, size_t len, const char *fmt, const char *a)
{
	if (err != NULL && len > 0)
		snprintf(err, len, fmt, a);
}

#ifndef __FreeBSD__
/* Read a hex number from a file in dir. Returns -1 if it can't. */
static long long
readhex(const char *dir, const char *name)
{
	char p[512], b[32] = { 0 };
	int fd;
	ssize_t n;

	snprintf(p, sizeof(p), "%s/%s", dir, name);
	if ((fd = open(p, O_RDONLY | O_CLOEXEC)) < 0)
		return (-1);
	n = read(fd, b, sizeof(b) - 1);
	close(fd);
	return (n > 0 ? strtoll(b, NULL, 16) : -1);
}

/* The size of BAR number bei of the device in dir. Returns 0 if it has none. */
static uint64_t
bar_size(const char *dir, int bei)
{
	char p[512], line[160];
	unsigned long long lo = 0, hi = 0, fl;
	FILE *f;

	snprintf(p, sizeof(p), "%s/resource", dir);
	if ((f = fopen(p, "re")) == NULL)
		return (0);
	for (int i = 0; i <= bei; i++)
		if (fgets(line, sizeof(line), f) == NULL ||
		    sscanf(line, "%llx %llx %llx", &lo, &hi, &fl) != 3) {
			lo = hi = 0;
			break;
		}
	fclose(f);
	return (hi > lo ? hi - lo + 1 : 0);
}

/*
 * Find the window device and put its directory in dir.
 * VMAT_PCI in the environment names one. Otherwise take the first found.
 */
static int
find_device(char *dir, size_t len)
{
	const char *want = getenv("VMAT_PCI");
	DIR *d;
	struct dirent *e;
	int found = 0;

	if (want != NULL) {
		snprintf(dir, len, "/sys/bus/pci/devices/%s", want);
		return (bar_size(dir, 4) != 0 ? 0 : -1);
	}
	if ((d = opendir("/sys/bus/pci/devices")) == NULL)
		return (-1);
	while (!found && (e = readdir(d)) != NULL) {
		if (e->d_name[0] == '.')
			continue;
		snprintf(dir, len, "/sys/bus/pci/devices/%s", e->d_name);
		found = ((readhex(dir, "vendor") == VMAT_WIN_PCI_VENDOR &&
		    readhex(dir, "device") == VMAT_WIN_PCI_ID) ||
		    (readhex(dir, "vendor") == 0x1af4 &&
		    readhex(dir, "device") == 0x1040 + 52)) &&
		    bar_size(dir, 4) >= VMAT_WIN_DATA &&
		    (bar_size(dir, 5) >= 4096 || bar_size(dir, 0) >= 4096);
	}
	closedir(d);
	return (found ? 0 : -1);
}

/* Map BAR file name of the device in dir. Its open file goes in *fdp. */
static void *map_bar(const char *dir, const char *name, size_t len, int *fdp);

/*
 * Some hosts, such as Proxmox, give the window as QEMU's ivshmem device.
 * There BAR2 is the window and BAR0 has the doorbell at byte 12.
 * A VM may have other ivshmem devices, so take one only if it says VMATWIN1.
 */
static int
map_ivshmem(struct vmat *v, char *err, size_t errlen)
{
	char dir[300];
	DIR *d;
	struct dirent *e;

	if ((d = opendir("/sys/bus/pci/devices")) == NULL) {
		seterr(err, errlen, "%s", "no VMAT device with a window");
		return (-1);
	}
	while ((e = readdir(d)) != NULL) {
		uint64_t n;
		uint8_t *w;
		int fd;

		if (e->d_name[0] == '.')
			continue;
		snprintf(dir, sizeof(dir), "/sys/bus/pci/devices/%s", e->d_name);
		if (readhex(dir, "vendor") != 0x1af4 || readhex(dir, "device") != 0x1110 ||
		    (n = bar_size(dir, 2)) < VMAT_WIN_DATA || bar_size(dir, 0) == 0)
			continue;
		if ((w = map_bar(dir, "resource2_wc", n, &fd)) == NULL &&
		    (w = map_bar(dir, "resource2", n, &fd)) == NULL)
			continue;
		if (atomic_load_explicit((_Atomic uint64_t *)&((struct vmat_win_head *)w)->magic,
		    memory_order_acquire) != VMAT_WIN_MAGIC) {
			munmap(w, n);
			close(fd);
			continue;
		}
		closedir(d);
		v->w = w;
		v->size = n;
		v->wfd = fd;
		if (flock(v->wfd, LOCK_EX | LOCK_NB) != 0) {
			seterr(err, errlen, "%s", "another program has the VMAT window");
			return (-1);
		}
		if ((v->bell = map_bar(dir, "resource0", 4096, &v->bfd)) == NULL) {
			seterr(err, errlen, "%s: can't map the doorbell", dir);
			return (-1);
		}
		v->ring = v->bell + 3;
		v->ringval = 0;
		return (0);
	}
	closedir(d);
	seterr(err, errlen, "%s", "no VMAT device with a window (are you root?)");
	return (-1);
}

/* Map BAR file name of the device in dir. */
static void *
map_bar(const char *dir, const char *name, size_t len, int *fdp)
{
	char p[600];
	void *m;
	int fd;

	snprintf(p, sizeof(p), "%s/%s", dir, name);
	if ((fd = open(p, O_RDWR | O_CLOEXEC)) < 0)
		return (NULL);
	m = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (m == MAP_FAILED) {
		close(fd);
		return (NULL);
	}
	*fdp = fd;
	return (m);
}
#endif

/* Seconds on a clock that never goes back. */
static double
now(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (ts.tv_sec + ts.tv_nsec / 1e9);
}

/* Tell the CPU we are waiting in a loop. */
static inline void
relax(void)
{
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_pause();
#elif defined(__aarch64__)
	__asm__ volatile("yield");
#endif
}

/* Read a slot's state. */
static uint32_t
slot_state(const struct vmat_win_slot *sl)
{
	return (atomic_load_explicit((_Atomic uint32_t *)&sl->state,
	    memory_order_acquire));
}

#ifdef __FreeBSD__
/* Read a value from the device's PCI settings. */
static uint32_t
cfg_read(int pfd, struct pcisel sel, int reg, int width)
{
	struct pci_io io;

	memset(&io, 0, sizeof(io));
	io.pi_sel = sel;
	io.pi_reg = reg;
	io.pi_width = width;
	if (ioctl(pfd, PCIOCREAD, &io) != 0)
		return (0);
	return (io.pi_data);
}

/*
 * Some hosts list a BAR in the PCI Enhanced Allocation table instead.
 * Find BAR number bei there. Returns -1 if it is not listed.
 */
static int
ea_bar(int pfd, struct pcisel sel, int bei, uint64_t *base, uint64_t *len)
{
	int cap = 0, n, at;

	if ((cfg_read(pfd, sel, PCIR_STATUS, 2) & PCIM_STATUS_CAPPRESENT) == 0)
		return (-1);
	for (int p = cfg_read(pfd, sel, PCIR_CAP_PTR, 1) & 0xfc, i = 0;
	    p != 0 && i < 48; p = cfg_read(pfd, sel, p + 1, 1) & 0xfc, i++)
		if (cfg_read(pfd, sel, p, 1) == PCIY_EA) {
			cap = p;
			break;
		}
	if (cap == 0)
		return (-1);
	n = (cfg_read(pfd, sel, cap + 2, 1) & 0x3f);
	at = cap + 4;
	for (int e = 0; e < n; e++) {
		uint32_t d0 = cfg_read(pfd, sel, at, 4);
		int words = d0 & 7;
		uint32_t lo = cfg_read(pfd, sel, at + 4, 4);
		uint32_t mo = cfg_read(pfd, sel, at + 8, 4);
		uint64_t b = lo & ~(uint64_t)3, m = (mo & ~(uint64_t)3) | 3;
		int k = at + 12;

		if (lo & 2)
			b |= (uint64_t)cfg_read(pfd, sel, k, 4) << 32, k += 4;
		if (mo & 2)
			m |= (uint64_t)cfg_read(pfd, sel, k, 4) << 32;
		if ((int)((d0 >> 4) & 0xf) == bei && (d0 & 0x80000000U) != 0) {
			*base = b;
			*len = m + 1;
			return (0);
		}
		at += 4 + 4 * words;
	}
	return (-1);
}

/* Find where a BAR is and how long it is. Returns -1 if the device has none. */
static int
bar_at(int pfd, struct pcisel sel, int reg, uint64_t *base, uint64_t *len)
{
	struct pci_bar_io b;

	memset(&b, 0, sizeof(b));
	b.pbi_sel = sel;
	b.pbi_reg = reg;
	if (ioctl(pfd, PCIOCGETBAR, &b) != 0 || b.pbi_length == 0)
		return (ea_bar(pfd, sel, (reg - PCIR_BAR(0)) / 4, base, len));
	*base = b.pbi_base & ~(uint64_t)0xf;
	*len = b.pbi_length;
	return (0);
}

/*
 * Some hosts, such as Proxmox, give the window as QEMU's ivshmem device.
 * There BAR2 is the window and BAR0 has the doorbell at byte 12.
 * A VM may have other ivshmem devices, so take one only if it says VMATWIN1.
 */
static int
map_ivshmem(struct vmat *v, int pfd, char *err, size_t errlen)
{
	struct pci_match_conf pat;
	struct pci_conf conf[8];
	struct pci_conf_io pc;

	memset(&pat, 0, sizeof(pat));
	pat.pc_vendor = 0x1af4;
	pat.pc_device = 0x1110;
	pat.flags = PCI_GETCONF_MATCH_VENDOR | PCI_GETCONF_MATCH_DEVICE;
	memset(&pc, 0, sizeof(pc));
	pc.pat_buf_len = sizeof(pat);
	pc.num_patterns = 1;
	pc.patterns = &pat;
	pc.match_buf_len = sizeof(conf);
	pc.matches = conf;
	if (ioctl(pfd, PCIOCGETCONF, &pc) != 0)
		pc.num_matches = 0;
	if (v->bfd < 0 && (v->bfd = open("/dev/mem", O_RDWR | O_CLOEXEC)) < 0) {
		seterr(err, errlen, "%s", "can't open /dev/mem (are you root?)");
		return (-1);
	}
	for (uint32_t i = 0; i < pc.num_matches; i++) {
		uint64_t wbase, wlen, rbase, rlen;
		uint8_t *w, *r;

		if (bar_at(pfd, conf[i].pc_sel, PCIR_BAR(2), &wbase, &wlen) != 0 ||
		    wlen < VMAT_WIN_DATA ||
		    bar_at(pfd, conf[i].pc_sel, PCIR_BAR(0), &rbase, &rlen) != 0)
			continue;
		w = mmap(NULL, wlen, PROT_READ | PROT_WRITE, MAP_SHARED, v->bfd,
		    (off_t)wbase);
		if (w == MAP_FAILED)
			continue;
		if (atomic_load_explicit((_Atomic uint64_t *)&((struct vmat_win_head *)w)->magic,
		    memory_order_acquire) != VMAT_WIN_MAGIC) {
			munmap(w, wlen);
			continue;
		}
		/* BAR0 may not start on a page boundary, so map its whole page */
		r = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, v->bfd,
		    (off_t)(rbase & ~(uint64_t)4095));
		if (r == MAP_FAILED) {
			munmap(w, wlen);
			continue;
		}
		v->w = w;
		v->size = wlen;
		v->bell = (volatile uint32_t *)r;
		v->ring = (volatile uint32_t *)(r + (rbase & 4095) + 12);
		v->ringval = 0;
		return (0);
	}
	seterr(err, errlen, "%s", "no VMAT device with a window");
	return (-1);
}

/* Find the window and the doorbell and map both through /dev/mem. Needs root. */
static int
map_window(struct vmat *v, char *err, size_t errlen)
{
	struct pci_match_conf pat;
	struct pci_conf conf;
	struct pci_conf_io pc;
	uint64_t wbase, wlen, bbase, blen;
	int pfd;

	/* reading PCI settings needs /dev/pci open for writing too */
	if ((pfd = open("/dev/pci", O_RDWR | O_CLOEXEC)) < 0) {
		seterr(err, errlen, "%s", "can't open /dev/pci (are you root?)");
		return (-1);
	}
	/* try the window device first, then the older kind */
	for (int i = 0; i < 2; i++) {
		memset(&pat, 0, sizeof(pat));
		pat.pc_vendor = i == 0 ? VMAT_WIN_PCI_VENDOR : 0x1af4;
		pat.pc_device = i == 0 ? VMAT_WIN_PCI_ID : 0x1040 + 52;
		pat.flags = PCI_GETCONF_MATCH_VENDOR | PCI_GETCONF_MATCH_DEVICE;
		memset(&pc, 0, sizeof(pc));
		pc.pat_buf_len = sizeof(pat);
		pc.num_patterns = 1;
		pc.patterns = &pat;
		pc.match_buf_len = sizeof(conf);
		pc.matches = &conf;
		if (ioctl(pfd, PCIOCGETCONF, &pc) == 0 && pc.num_matches != 0)
			break;
		pc.num_matches = 0;
	}
	if (pc.num_matches == 0 ||
	    bar_at(pfd, conf.pc_sel, PCIR_BAR(4), &wbase, &wlen) != 0 ||
	    wlen < VMAT_WIN_DATA) {
		/* not found: try the ivshmem kind */
		int e = map_ivshmem(v, pfd, err, errlen);

		close(pfd);
		if (e == 0 && (v->wfd = open("/var/run/libvmat.lock",
		    O_RDWR | O_CREAT | O_CLOEXEC, 0600)) >= 0 &&
		    flock(v->wfd, LOCK_EX | LOCK_NB) == 0)
			return (0);
		if (e == 0)
			seterr(err, errlen, "%s", "another program has the VMAT window");
		return (-1);
	}
	/* the doorbell is BAR5. Some hosts put it in BAR0. */
	if (bar_at(pfd, conf.pc_sel, PCIR_BAR(5), &bbase, &blen) != 0 &&
	    bar_at(pfd, conf.pc_sel, PCIR_BAR(0), &bbase, &blen) != 0) {
		close(pfd);
		seterr(err, errlen, "%s", "the VMAT device has no doorbell");
		return (-1);
	}
	close(pfd);
	/* a lock file makes sure only one program has the window */
	if ((v->wfd = open("/var/run/libvmat.lock", O_RDWR | O_CREAT | O_CLOEXEC,
	    0600)) < 0 || flock(v->wfd, LOCK_EX | LOCK_NB) != 0) {
		seterr(err, errlen, "%s", "another program has the VMAT window");
		return (-1);
	}
	if ((v->bfd = open("/dev/mem", O_RDWR | O_CLOEXEC)) < 0) {
		seterr(err, errlen, "%s", "can't open /dev/mem (are you root?)");
		return (-1);
	}
	v->size = wlen;
	v->w = mmap(NULL, wlen, PROT_READ | PROT_WRITE, MAP_SHARED, v->bfd,
	    (off_t)wbase);
	v->bell = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, v->bfd,
	    (off_t)bbase);
	if (v->w == MAP_FAILED || v->bell == MAP_FAILED) {
		if (v->w == MAP_FAILED)
			v->w = NULL;
		if (v->bell == MAP_FAILED)
			v->bell = NULL;
		seterr(err, errlen, "%s", "can't map the window from /dev/mem");
		return (-1);
	}
	return (0);
}
#else
/*
 * Linux shows the window as two files, resource4 and resource4_wc.
 * Another program may have locked the one we did not map.
 * Lock that one too and keep it open.
 * Returns 1 if we got it and 0 if another program has it.
 */
static int
lock_twin(const char *dir, int mapped_wc)
{
	char p[400];
	int fd;

	snprintf(p, sizeof(p), "%s/%s", dir, mapped_wc ? "resource4" :
	    "resource4_wc");
	if ((fd = open(p, O_RDONLY | O_CLOEXEC)) < 0)
		return (1);
	if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
		close(fd);
		return (0);
	}
	return (1);
}

/* Find the window and the doorbell and map both from the device's files. */
static int
map_window(struct vmat *v, char *err, size_t errlen)
{
	char dir[300];
	int wc = 1;

	if (find_device(dir, sizeof(dir)) != 0)
		return (map_ivshmem(v, err, errlen));
	v->size = bar_size(dir, 4);
	/* the _wc file is faster to write to. Not every system has it. */
	if ((v->w = map_bar(dir, "resource4_wc", v->size, &v->wfd)) == NULL &&
	    (wc = 0, v->w = map_bar(dir, "resource4", v->size, &v->wfd)) == NULL) {
		seterr(err, errlen, "%s: can't map the window (are you root?)", dir);
		return (-1);
	}
	if (flock(v->wfd, LOCK_EX | LOCK_NB) != 0 || !lock_twin(dir, wc)) {
		seterr(err, errlen, "%s", "another program has the VMAT window");
		return (-1);
	}
	/* the doorbell is BAR5. Some hosts put it in BAR0. */
	if ((v->bell = map_bar(dir, bar_size(dir, 5) != 0 ? "resource5" :
	    "resource0", 4096, &v->bfd)) == NULL) {
		seterr(err, errlen, "%s: can't map the doorbell", dir);
		return (-1);
	}
	return (0);
}
#endif


API struct vmat *
vmat_open(char *err, size_t errlen)
{
	char dir[300];
	struct vmat *v;
	uint64_t size;

	if ((v = calloc(1, sizeof(*v))) == NULL) {
		seterr(err, errlen, "%s", "out of memory");
		return (NULL);
	}
	v->wfd = v->bfd = -1;
	(void)dir;
	(void)size;
	if (map_window(v, err, errlen) != 0)
		goto fail;
	if (v->ring == NULL) {
		/* on the window device any write to the doorbell page rings it */
		v->ring = v->bell;
		v->ringval = 1;
	}
	v->head = (struct vmat_win_head *)v->w;
	v->slot = (struct vmat_win_slot *)(v->w + VMAT_WIN_SLOT0);
	if (atomic_load_explicit((_Atomic uint64_t *)&v->head->magic,
	    memory_order_acquire) != VMAT_WIN_MAGIC ||
	    v->head->version != VMAT_WIN_VERSION ||
	    v->head->nslots != VMAT_WIN_NSLOTS) {
		seterr(err, errlen, "%s", "the host isn't serving this window");
		goto fail;
	}
	v->caps = v->head->caps;
	/* the host may let us use less of the window than we mapped */
	uint64_t served = v->head->size;

	v->maplen = v->size;
	if (served >= 2 * VMAT_WIN_DATA && served < v->size)
		v->size = served;
	/*
	 * The program before us may have left jobs running. Wait for them.
	 * It may also have ended between handing a job over and ringing the
	 * doorbell, so ring it once: the host then runs what it was handed.
	 */
	int rung = 0;

	for (double t0 = now();;) {
		uint32_t busy = 0, last = 0;

		for (uint32_t i = 0; i < VMAT_WIN_NSLOTS; i++)
			if (slot_state(&v->slot[i]) == VMAT_WIN_READY) {
				busy++;
				last = i;
			}
		if (busy == 0)
			break;
		if (rung == 0) {
			rung = 1;
			*v->ring = v->ringval;
		}
		if (now() - t0 > 10) {
			/* One slot left, with the job that was next. */
			/* Its program ended before the host had it. */
			uint32_t av = atomic_load_explicit(
			    (_Atomic uint32_t *)&v->head->avail,
			    memory_order_relaxed);

			if (busy == 1 && last == av % VMAT_WIN_NSLOTS &&
			    (uint32_t)v->slot[last].hdr.job_id == av)
				break;
			seterr(err, errlen, "%s", "jobs from before never ended");
			goto fail;
		}
		usleep(1000);
	}
	for (uint32_t i = 0; i < VMAT_WIN_NSLOTS; i++)
		v->slot[i].state = VMAT_WIN_FREE;
	v->next = atomic_load_explicit((_Atomic uint32_t *)&v->head->avail,
	    memory_order_relaxed);
	v->gen = (uint32_t)getpid() ^ (uint32_t)(now() * 1e6);
	pthread_mutex_init(&v->lock, NULL);
	v->maxblk = 64;
	if ((v->blk = malloc(v->maxblk * sizeof(*v->blk))) == NULL) {
		seterr(err, errlen, "%s", "out of memory");
		goto fail;
	}
	v->blk[0] = (struct blk){ VMAT_WIN_DATA, v->size - VMAT_WIN_DATA, 0 };
	v->nblk = 1;
	return (v);
fail:
	vmat_close(v);
	return (NULL);
}

API void
vmat_close(struct vmat *v)
{
	if (v == NULL)
		return;
	if (v->bell != NULL)
		munmap((void *)(uintptr_t)v->bell, 4096);
	if (v->w != NULL)
		munmap(v->w, v->maplen != 0 ? v->maplen : v->size);
	if (v->bfd >= 0)
		close(v->bfd);
	if (v->wfd >= 0)
		close(v->wfd);	/* this also lets go of the lock */
	free(v->blk);
	free(v);
}

API const struct vmat_caps *
vmat_caps(const struct vmat *v)
{
	return (&v->caps);
}

API uint32_t
vmat_features(const struct vmat *v)
{
	return (v->head != NULL ? v->head->pops : 0);
}

API void *
vmat_data(const struct vmat *v, size_t *len)
{
	*len = (size_t)(v->size - VMAT_WIN_DATA);
	return (v->w + VMAT_WIN_DATA);
}

API size_t
vmat_size(const struct vmat *v)
{
	return ((size_t)v->size);
}

API size_t
vmat_free_bytes(struct vmat *v)
{
	size_t n = 0;

	pthread_mutex_lock(&v->lock);
	for (size_t i = 0; i < v->nblk; i++)
		if (!v->blk[i].used)
			n += v->blk[i].len;
	pthread_mutex_unlock(&v->lock);
	return (n);
}

/* Take the first free piece that is big enough. Split off what is left over. */
API void *
vmat_alloc(struct vmat *v, size_t bytes)
{
	uint64_t need = ((uint64_t)bytes + ALIGN - 1) / ALIGN * ALIGN;
	void *p = NULL;

	if (bytes == 0)
		return (NULL);
	pthread_mutex_lock(&v->lock);
	for (size_t i = 0; i < v->nblk; i++) {
		struct blk *b = &v->blk[i];

		if (b->used || b->len < need)
			continue;
		if (b->len > need) {
			if (v->nblk == v->maxblk) {
				struct blk *nb = realloc(v->blk,
				    2 * v->maxblk * sizeof(*nb));

				if (nb == NULL)
					break;
				v->blk = nb;
				v->maxblk *= 2;
				b = &v->blk[i];
			}
			memmove(&v->blk[i + 2], &v->blk[i + 1],
			    (v->nblk - i - 1) * sizeof(*b));
			v->blk[i + 1] = (struct blk){ b->off + need, b->len - need, 0 };
			v->nblk++;
			b->len = need;
		}
		b->used = 1;
		p = v->w + b->off;
		break;
	}
	pthread_mutex_unlock(&v->lock);
	return (p);
}

/* Mark the piece free and join it with free pieces next to it. */
API void
vmat_free(struct vmat *v, void *p)
{
	uint64_t off;

	if (p == NULL)
		return;
	off = (uint64_t)((uint8_t *)p - v->w);
	pthread_mutex_lock(&v->lock);
	for (size_t i = 0; i < v->nblk; i++) {
		if (v->blk[i].off != off || !v->blk[i].used)
			continue;
		v->blk[i].used = 0;
		if (i + 1 < v->nblk && !v->blk[i + 1].used) {
			v->blk[i].len += v->blk[i + 1].len;
			memmove(&v->blk[i + 1], &v->blk[i + 2],
			    (v->nblk - i - 2) * sizeof(v->blk[0]));
			v->nblk--;
		}
		if (i > 0 && !v->blk[i - 1].used) {
			v->blk[i - 1].len += v->blk[i].len;
			memmove(&v->blk[i], &v->blk[i + 1],
			    (v->nblk - i - 1) * sizeof(v->blk[0]));
			v->nblk--;
		}
		break;
	}
	pthread_mutex_unlock(&v->lock);
}

/* How far a matrix is from the window's start. Returns 0 if it is not inside the data area. */
static uint64_t
win_off(const struct vmat *v, const struct vmat_operand *o)
{
	uintptr_t p = (uintptr_t)o->user_ptr, w = (uintptr_t)v->w;

	if (o->flags != 0 || o->bytes == 0 || p < w + VMAT_WIN_DATA ||
	    p - w > v->size || o->bytes > v->size - (p - w))
		return (0);
	return ((uint64_t)(p - w));
}

API int
vmat_submit(struct vmat *v, const struct vmat_submit *s, uint64_t *ticket)
{
	struct vmat_submit h = *s;
	uint64_t oa = win_off(v, &s->a), ob = win_off(v, &s->b),
	    oc = win_off(v, &s->c);

	if (oa == 0 || ob == 0 || oc == 0 || s->flags != 0)
		return (-EINVAL);
	h.a.user_ptr = oa;
	h.b.user_ptr = ob;
	h.c.user_ptr = oc;
	pthread_mutex_lock(&v->lock);

	uint32_t n = v->next, i = n % VMAT_WIN_NSLOTS;
	struct vmat_win_slot *sl = &v->slot[i];

	if (v->inflight[i] != 0) {
		pthread_mutex_unlock(&v->lock);
		return (-EAGAIN);
	}
	h.job_id = (uint64_t)v->gen << 32 | n;
	if (h.job_id == 0)
		h.job_id = 1ull << 32;
	memcpy(&sl->hdr, &h, sizeof(h));
	memset(&sl->done, 0, sizeof(sl->done));
	atomic_store_explicit((_Atomic uint32_t *)&sl->state, VMAT_WIN_READY,
	    memory_order_release);
	v->inflight[i] = h.job_id;
	v->next = n + 1;
	atomic_store_explicit((_Atomic uint32_t *)&v->head->avail, n + 1,
	    memory_order_release);
	pthread_mutex_unlock(&v->lock);
	/* make sure the job is in the window before we ring the doorbell */
	atomic_thread_fence(memory_order_seq_cst);
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_sfence();
#endif
	*v->ring = v->ringval;
	*ticket = h.job_id;
	return (0);
}

API int
vmat_wait(struct vmat *v, uint64_t ticket, int timeout_ms, int32_t *status)
{
	uint32_t i = (uint32_t)ticket % VMAT_WIN_NSLOTS;
	struct vmat_win_slot *sl = &v->slot[i];
	double t0 = 0;

	if (ticket == 0 || v->inflight[i] != ticket)
		return (-EINVAL);
	for (unsigned spin = 0; slot_state(sl) != VMAT_WIN_DONE; spin++) {
		/* most jobs end fast, so loop for a while before sleeping */
		if (spin < 20000) {
			relax();
			continue;
		}
		if (t0 == 0)
			t0 = now();
		double dt = now() - t0;

		if (timeout_ms > 0 && dt * 1000 >= timeout_ms)
			return (-ETIMEDOUT);
		if (dt < 0.002)
			sched_yield();
		else {
			struct timespec ts = { 0, 20000 };

			nanosleep(&ts, NULL);
		}
	}
	*status = sl->done.job_id == ticket ? sl->done.status : -EIO;
	pthread_mutex_lock(&v->lock);
	sl->state = VMAT_WIN_FREE;
	v->inflight[i] = 0;
	pthread_mutex_unlock(&v->lock);
	return (0);
}
