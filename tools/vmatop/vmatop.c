/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 *
 * vmatop: operations on the GPU through VMAT, on your own arrays
 * from NumPy .npy files, with the answer written as one.
 *
 *   vmatop [options] A.npy B.npy        C = A x B (same as matmul)
 *   vmatop [options] OP X.npy [...]     an operation, below
 *
 *   matmul A B         C = A x B, in tiles when it is bigger than one job
 *   linear X W [b]     X W + b, with --act relu|gelu|silu|sigmoid|tanh
 *   softmax X          each row
 *   layernorm X [g b]  each row, then times g and plus b (eps 1e-5)
 *   rmsnorm X [g]      each row divided by its root mean square, times g
 *   relu gelu silu sigmoid tanh exp log sqrt abs neg X
 *                      element by element
 *   add sub mul div max min pow X Y
 *                      element by element; Y (or X) may be one row, one
 *                      column or one number, repeated to fit the other
 *   rowsum rowmean rowmax rowmin X
 *                      one number per row
 *   transpose X
 *   expr "EXPR" X [Y Z W]
 *                      your own, in postfix: x0..x3 are the inputs, i0
 *                      and i1 the row and column, and the operators are
 *                      add sub mul div max min pow lt le eq neg abs exp
 *                      log tanh erf sqrt rsqrt sin cos floor recip select
 *                      ("a b c select" is c ? a : b); "x0 x1 add 2 mul"
 *                      is 2 (x + y)
 *
 * Making and looking at arrays, with no GPU needed (a shape is RxC, or N
 * for a 1-D array):
 *
 *   rand SHAPE         uniform numbers in [0, 1); --seed N repeats them
 *   randn SHAPE        normal numbers, mean 0 and spread 1; --seed N
 *   zeros ones SHAPE   all 0 or all 1
 *   full SHAPE V       every element V
 *   eye N              the N x N identity (or eye RxC)
 *   range SHAPE        0, 1, 2, ... along each row in turn
 *   show X             the shape, type, smallest, largest and mean, and
 *                      the top-left corner
 *   compare X Y        the largest difference between two arrays
 *
 *   -o file   where the answer goes (C.npy for matmul, else out.npy)
 *   --check   work it out on the CPU too, in fp64, and report the error
 *   --fp16    send the inputs as fp16 (also when they all are fp16); the
 *             makers above write fp16
 *   -d dev    the driver's device (/dev/vmat0); without -d, the window
 *             (libvmat.so.1, or VMAT_LIB) when there is one, else the driver
 *
 * Arrays are 1-D or 2-D, of any of NumPy's float, integer or bool types,
 * in C or Fortran order. Every operation but matmul runs as one VMAT
 * program (sys/dev/vmat/vmat_prog.h): the GPU does all its steps in one job, so
 * its inputs and output have to fit in the 128 MB a job can carry.
 * Answers are float32.
 *
 * In Python:   numpy.save("x.npy", x); ...; y = numpy.load("out.npy")
 */
#include <sys/ioctl.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "vmat_abi.h"
#include "vmat_prog.h"
#include "vprog_build.h"
#include "libvmat.h"

/* one job's operands stay well inside the driver's 128 MB blob */
#define TILE	2048

struct mat {
	uint64_t rows, cols;
	double *v;		/* row-major */
	int fp16;		/* the file held fp16 */
	int vec;		/* the file held a 1-D array */
	char type[8];		/* NumPy's type, as f4 or i8 */
};

/*
 * The device: the window through libvmat when the guest has one (Linux
 * guests under some VMMs have no driver), else the driver. libvmat is
 * loaded when it is there, so one vmatop works on both.
 */
static struct {
	int fd;
	struct vmat *win;
	struct vmat *(*open)(char *, size_t);
	const struct vmat_caps *(*caps)(const struct vmat *);
	void *(*alloc)(struct vmat *, size_t);
	int (*submit)(struct vmat *, const struct vmat_submit *, uint64_t *);
	int (*wait)(struct vmat *, uint64_t, int, int32_t *);
	size_t (*free_bytes)(struct vmat *);	/* may be missing */
	char why[200];		/* why there is no window, when libvmat says */
	int said_short;		/* said the window is too small */
} dev = { .fd = -1 };

/* the window if libvmat can open one; 0 or -1 */
static int
win_open(void)
{
	const char *name = getenv("VMAT_LIB");
	void *h;

#ifdef VMAT_QUIET
	if ((h = dlopen(name != NULL ?
#else
	/* VMAT_NO_WINDOW: the queue only, for tests */
	if (getenv("VMAT_NO_WINDOW") != NULL || (h = dlopen(name != NULL ?
#endif
	    name : "libvmat.so.1", RTLD_NOW | RTLD_LOCAL)) == NULL)
		return (-1);
	*(void **)&dev.open = dlsym(h, "vmat_open");
	*(void **)&dev.caps = dlsym(h, "vmat_caps");
	*(void **)&dev.alloc = dlsym(h, "vmat_alloc");
	*(void **)&dev.submit = dlsym(h, "vmat_submit");
	*(void **)&dev.wait = dlsym(h, "vmat_wait");
	*(void **)&dev.free_bytes = dlsym(h, "vmat_free_bytes");
	if (dev.open == NULL || dev.caps == NULL || dev.alloc == NULL ||
	    dev.submit == NULL || dev.wait == NULL ||
	    (dev.win = dev.open(dev.why, sizeof(dev.why))) == NULL)
		return (-1);
	return (0);
}

/* memory a job's operand may be in: the window's, or the program's own */
static void *
dev_alloc(size_t bytes)
{
	void *p;

	if (dev.win == NULL)
		return (calloc(1, bytes));
	if ((p = dev.alloc(dev.win, bytes)) != NULL)
		memset(p, 0, bytes);
	else if (dev.free_bytes != NULL && !dev.said_short++)
		fprintf(stderr, "vmatop: the VMAT window has %zu MB free and this "
		    "needs %zu MB more; give the VM a bigger window\n",
		    dev.free_bytes(dev.win) >> 20, (bytes + (1 << 20) - 1) >> 20);
	return (p);
}

/* run one job and wait for it: 0, or -errno (the device's or the job's) */
static int
dev_job(struct vmat_submit *s, int timeout_ms)
{
	struct vmat_wait w = { 0 };
	uint64_t ticket;
	int32_t st;
	int rc;

	if (dev.win != NULL) {
		if ((rc = dev.submit(dev.win, s, &ticket)) != 0)
			return (rc);
		if ((rc = dev.wait(dev.win, ticket, timeout_ms, &st)) != 0)
			return (rc);
		return (st);
	}
	if (ioctl(dev.fd, VMAT_IOC_SUBMIT, s) != 0)
		return (-errno);
	w.job_id = s->job_id;
	w.timeout_ms = timeout_ms;
	if (ioctl(dev.fd, VMAT_IOC_WAIT, &w) != 0)
		return (-errno);
	return (w.status);
}

static const char *
dev_name(void)
{
	return (dev.win != NULL ? "through the window" : "through the driver");
}

static double
now(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (ts.tv_sec + ts.tv_nsec / 1e9);
}

static float
h2f(uint16_t h)
{
	uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f;
	uint32_t m = h & 0x3ff, x;
	float f;

	if (e == 0x1f)
		x = s | 0x7f800000 | (m << 13);
	else if (e != 0)
		x = s | ((e + 112) << 23) | (m << 13);
	else if (m == 0)
		x = s;
	else {
		f = ldexpf((float)m, -24);
		return (s ? -f : f);
	}
	memcpy(&f, &x, 4);
	return (f);
}

/* Round to nearest even. */
static uint16_t
f2h(float f)
{
	uint32_t x, s, m, h, rem;
	int e;

	memcpy(&x, &f, 4);
	s = (x >> 16) & 0x8000;
	e = (int)((x >> 23) & 0xff) - 127 + 15;
	m = x & 0x7fffff;
	if (((x >> 23) & 0xff) == 0xff)
		return ((uint16_t)(s | 0x7c00 | (m ? 0x200 : 0)));
	if (e >= 0x1f)
		return ((uint16_t)(s | 0x7c00));
	if (e <= 0) {
		int shift = 14 - e;

		if (e < -10)
			return ((uint16_t)s);
		m |= 0x800000;
		h = m >> shift;
		rem = m & ((1u << shift) - 1);
		if (rem > 1u << (shift - 1) ||
		    (rem == 1u << (shift - 1) && (h & 1)))
			h++;
		return ((uint16_t)(s | h));
	}
	h = ((uint32_t)e << 10) | (m >> 13);
	rem = m & 0x1fff;
	if (rem > 0x1000 || (rem == 0x1000 && (h & 1)))
		h++;
	return ((uint16_t)(s | h));
}

static void
die(const char *fmt, const char *arg)
{
	fprintf(stderr, "vmatop: ");
	fprintf(stderr, fmt, arg);
	fprintf(stderr, "\n");
	exit(1);
}

/* One element of type t (NumPy's kind and size) at p, as a double. */
static double
element(char kind, int size, const unsigned char *p)
{
	switch (kind * 16 + size) {
	case 'f' * 16 + 2: { uint16_t h; memcpy(&h, p, 2); return (h2f(h)); }
	case 'f' * 16 + 4: { float f; memcpy(&f, p, 4); return (f); }
	case 'f' * 16 + 8: { double d; memcpy(&d, p, 8); return (d); }
	case 'i' * 16 + 1: return ((int8_t)p[0]);
	case 'i' * 16 + 2: { int16_t x; memcpy(&x, p, 2); return (x); }
	case 'i' * 16 + 4: { int32_t x; memcpy(&x, p, 4); return (x); }
	case 'i' * 16 + 8: { int64_t x; memcpy(&x, p, 8); return ((double)x); }
	case 'u' * 16 + 1: return (p[0]);
	case 'u' * 16 + 2: { uint16_t x; memcpy(&x, p, 2); return (x); }
	case 'u' * 16 + 4: { uint32_t x; memcpy(&x, p, 4); return (x); }
	case 'u' * 16 + 8: { uint64_t x; memcpy(&x, p, 8); return ((double)x); }
	case 'b' * 16 + 1: return (p[0] != 0);
	}
	return (NAN);
}

/*
 * Read a .npy file: a magic string, a version, a header length and a
 * Python dict with descr, fortran_order and shape, then the data.
 * vector is 'r' to read a 1-D array as a row, 'c' as a column.
 */
static void
load(const char *path, char vector, struct mat *m)
{
	FILE *f = fopen(path, "rb");
	unsigned char pre[10];
	char *hdr = NULL, kind, *s;
	uint32_t hlen;
	int size, fortran, n = 0;
	uint64_t dim[2] = { 0, 0 }, count;

	if (f == NULL)
		die("%s: can't open it", path);
	if (fread(pre, 1, 10, f) != 10 || memcmp(pre, "\x93NUMPY", 6) != 0)
		die("%s: not a .npy file", path);
	if (pre[6] == 1)
		hlen = pre[8] | pre[9] << 8;
	else {
		unsigned char more[2];

		/* versions 2 and 3: a 4-byte length */
		if (fread(more, 1, 2, f) != 2)
			die("%s: cut short", path);
		hlen = pre[8] | pre[9] << 8 | more[0] << 16 | (uint32_t)more[1] << 24;
	}
	if (hlen > 1 << 20 || (hdr = calloc(1, hlen + 1)) == NULL ||
	    fread(hdr, 1, hlen, f) != hlen)
		die("%s: bad header", path);
	/* descr: '<f4' and the like; | for one byte, > is big-endian */
	if ((s = strstr(hdr, "'descr'")) == NULL ||
	    (s = strchr(s + 7, '\'')) == NULL || s[1] == '>' ||
	    sscanf(s + 2, "%c%d", &kind, &size) != 2)
		die("%s: only little-endian numbers, please", path);
	fortran = (s = strstr(hdr, "'fortran_order'")) != NULL &&
	    strstr(s, "True") != NULL && strstr(s, "True") < strchr(s, ',');
	if ((s = strstr(hdr, "'shape'")) == NULL || (s = strchr(s, '(')) == NULL)
		die("%s: no shape", path);
	for (s++; n < 3 && *s != ')'; ) {
		char *end;
		unsigned long long d = strtoull(s, &end, 10);

		if (end == s)
			break;
		if (n < 2)
			dim[n] = d;
		n++;
		s = end + strspn(end, ", ");
	}
	m->vec = n == 1;
	if (n == 1) {
		m->rows = vector == 'r' ? 1 : dim[0];
		m->cols = vector == 'r' ? dim[0] : 1;
	} else if (n == 2) {
		m->rows = dim[0];
		m->cols = dim[1];
	} else
		die("%s: a matrix has 1 or 2 axes", path);
	if (m->rows == 0 || m->cols == 0)
		die("%s: is empty", path);
	if (element(kind, size, (const unsigned char *)"\0\0\0\0\0\0\0\0") !=
	    element(kind, size, (const unsigned char *)"\0\0\0\0\0\0\0\0"))
		die("%s: a type vmatop doesn't read (floats, ints, bools)", path);
	count = m->rows * m->cols;
	unsigned char *raw = malloc(count * size);

	m->v = malloc(count * sizeof(double));
	if (raw == NULL || m->v == NULL)
		die("%s: out of memory", path);
	if (fread(raw, size, count, f) != count)
		die("%s: has less data than its shape", path);
	for (uint64_t i = 0; i < count; i++) {
		/* Fortran order lists each column in turn */
		uint64_t r = fortran ? i % m->rows : i / m->cols;
		uint64_t c = fortran ? i / m->rows : i % m->cols;

		m->v[r * m->cols + c] = element(kind, size, raw + i * size);
	}
	m->fp16 = kind == 'f' && size == 2;
	snprintf(m->type, sizeof(m->type), "%c%d", kind, size);
	free(raw);
	free(hdr);
	fclose(f);
}

/* Write a float32 (or fp16) .npy, version 1, header padded to 64 bytes. */
static void
write_npy(const char *path, const float *c, uint64_t rows, uint64_t cols,
    int vec, int half)
{
	char hdr[128];
	FILE *f = fopen(path, "wb");
	const char *t = half ? "<f2" : "<f4";
	int n = vec ? snprintf(hdr, sizeof(hdr),
	    "{'descr': '%s', 'fortran_order': False, 'shape': (%ju,), }",
	    t, (uintmax_t)(rows * cols)) : snprintf(hdr, sizeof(hdr),
	    "{'descr': '%s', 'fortran_order': False, 'shape': (%ju, %ju), }",
	    t, (uintmax_t)rows, (uintmax_t)cols);
	int pad = (64 - (10 + n + 1) % 64) % 64;
	uint16_t hl = (uint16_t)(n + pad + 1);

	if (f == NULL)
		die("%s: can't write it", path);
	fwrite("\x93NUMPY\x01\x00", 1, 8, f);
	fputc(hl & 0xff, f);
	fputc(hl >> 8, f);
	fwrite(hdr, 1, n, f);
	for (int i = 0; i < pad; i++)
		fputc(' ', f);
	fputc('\n', f);
	for (uint64_t i = 0; half && i < rows * cols; i++) {
		uint16_t h = f2h(c[i]);

		fwrite(&h, 2, 1, f);
	}
	if ((!half && fwrite(c, sizeof(float), rows * cols, f) != rows * cols) ||
	    ferror(f) || fclose(f) != 0)
		die("%s: couldn't write all of it", path);
}

static void
save(const char *path, const float *c, uint64_t rows, uint64_t cols, int vec)
{
	write_npy(path, c, rows, cols, vec, 0);
}

/* A shape: RxC, or N for a 1-D array; 0 if it isn't one. */
static int
shape(const char *s, uint64_t *rows, uint64_t *cols, int *vec)
{
	char *end;
	unsigned long long r = strtoull(s, &end, 10), c = 1;

	if (end == s || s[0] == '-')
		return (0);
	*vec = *end == '\0';
	if (*end == 'x' || *end == 'X' || *end == ',') {
		const char *t = end + 1;

		c = strtoull(t, &end, 10);
		if (end == t || *t == '-' || *end != '\0')
			return (0);
	} else if (*end != '\0')
		return (0);
	if (r == 0 || c == 0 || r > 1u << 20 || c > 1u << 20 ||
	    r * c > 1ull << 28)
		return (0);
	*rows = *vec ? 1 : r;
	*cols = *vec ? r : c;
	return (1);
}

/* splitmix64: small, fast and the same everywhere */
static uint64_t seed;

static uint64_t
next64(void)
{
	uint64_t z = (seed += 0x9e3779b97f4a7c15ull);

	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
	return (z ^ (z >> 31));
}

/* in [0, 1), from the top 53 bits */
static double
uniform(void)
{
	return ((next64() >> 11) * 0x1.0p-53);
}

/* Make an array (rand randn zeros ones full eye range) and write it. */
static int
make(const char *op, const char *size, const char *val, int half,
    const char *out)
{
	uint64_t R, C;
	int vec;
	double v = 0;
	float *a;

	if (!shape(size, &R, &C, &vec))
		die("%s: a shape is RxC (like 512x300) or N", size);
	if (strcmp(op, "eye") == 0 && vec) {
		R = C;
		vec = 0;
	}
	if (val != NULL) {
		char *end;

		v = strtod(val, &end);
		if (end == val || *end != '\0')
			die("%s: not a number", val);
	}
	if ((a = malloc(R * C * sizeof(float))) == NULL)
		die("%s: out of memory", size);
	for (uint64_t i = 0; i < R * C; i++) {
		double x;

		if (strcmp(op, "rand") == 0)
			x = uniform();
		else if (strcmp(op, "randn") == 0) {
			/* Box-Muller; 1 - u keeps log away from 0 */
			double u = 1 - uniform(), w = uniform();

			x = sqrt(-2 * log(u)) * cos(2 * M_PI * w);
		} else if (strcmp(op, "ones") == 0)
			x = 1;
		else if (strcmp(op, "full") == 0)
			x = v;
		else if (strcmp(op, "eye") == 0)
			x = i / C == i % C;
		else if (strcmp(op, "range") == 0)
			x = (double)i;
		else
			x = 0;
		a[i] = (float)x;
	}
	write_npy(out, a, R, C, vec, half);
	if (vec)
		printf("%s: (%ju,) %s, %s\n", out, (uintmax_t)C,
		    half ? "fp16" : "fp32", op);
	else
		printf("%s: %ju x %ju %s, %s\n", out, (uintmax_t)R,
		    (uintmax_t)C, half ? "fp16" : "fp32", op);
	free(a);
	return (0);
}

static void
print_shape(const struct mat *m)
{
	if (m->vec)
		printf("(%ju,)", (uintmax_t)(m->rows * m->cols));
	else
		printf("%ju x %ju", (uintmax_t)m->rows, (uintmax_t)m->cols);
}

/* The shape, type, range and mean, and the top-left corner. */
static int
show(const char *path)
{
	struct mat m;
	uint64_t n, R, C;
	double lo = INFINITY, hi = -INFINITY, sum = 0;
	int nan = 0;

	load(path, 'r', &m);
	n = m.rows * m.cols;
	for (uint64_t i = 0; i < n; i++) {
		if (isnan(m.v[i])) {
			nan++;
			continue;
		}
		lo = fmin(lo, m.v[i]);
		hi = fmax(hi, m.v[i]);
		sum += m.v[i];
	}
	printf("%s: ", path);
	print_shape(&m);
	printf(" %s, smallest %.6g, largest %.6g, mean %.6g", m.type, lo, hi,
	    n > (uint64_t)nan ? sum / (n - nan) : NAN);
	if (nan)
		printf(", %d NaN", nan);
	printf("\n");
	R = m.rows < 6 ? m.rows : 6;
	C = m.cols < 8 ? m.cols : 8;
	for (uint64_t r = 0; r < R; r++) {
		for (uint64_t c = 0; c < C; c++)
			printf(" %10.4g", m.v[r * m.cols + c]);
		printf("%s\n", C < m.cols ? " ..." : "");
	}
	if (R < m.rows)
		printf(" ...\n");
	return (0);
}

/* The largest difference between two arrays of the same shape. */
static int
compare(const char *p1, const char *p2)
{
	struct mat x, y;
	double worst = 0, rel = 0, big = 0;
	uint64_t at = 0, n, differ = 0;

	load(p1, 'r', &x);
	load(p2, 'r', &y);
	if (x.rows != y.rows || x.cols != y.cols) {
		printf("%s is ", p1);
		print_shape(&x);
		printf(" but %s is ", p2);
		print_shape(&y);
		printf("\n");
		return (1);
	}
	n = x.rows * x.cols;
	for (uint64_t i = 0; i < n; i++) {
		double d = fabs(x.v[i] - y.v[i]);

		if (isnan(x.v[i]) != isnan(y.v[i]))
			d = INFINITY;
		else if (isnan(x.v[i]))
			d = 0;
		if (d != 0)
			differ++;
		if (d > worst) {
			worst = d;
			at = i;
		}
		big = fmax(big, fabs(x.v[i]));
	}
	rel = big > 0 ? worst / big : worst;
	if (differ == 0)
		printf("the same: all %ju elements are equal\n", (uintmax_t)n);
	else
		printf("%ju of %ju elements differ; the largest difference is "
		    "%.3g at [%ju, %ju] (%.3g of the largest element)\n",
		    (uintmax_t)differ, (uintmax_t)n, worst,
		    (uintmax_t)(at / x.cols), (uintmax_t)(at % x.cols), rel);
	return (0);
}

static void
operand(struct vmat_operand *o, int dtype, uint32_t rows, uint32_t cols,
    const void *p)
{
	o->dtype = dtype;
	o->rows = rows;
	o->cols = o->stride = cols;
	o->user_ptr = (uintptr_t)p;
	o->bytes = (uint64_t)rows * cols * (dtype == VMAT_DT_FP16 ? 2 : 4);
}


/* C = A x B in tiles of the device's largest job; 0 or 1 (failed). */
static int
matmul(struct mat *a, struct mat *b, int fp16, int check, const char *out,
    const struct vmat_caps *caps)
{
	uint64_t M = a->rows, K = a->cols, N = b->cols;
	uint32_t tm = caps->max_m < TILE ? caps->max_m : TILE;
	uint32_t tn = caps->max_n < TILE ? caps->max_n : TILE;
	uint32_t tk = caps->max_k < TILE ? caps->max_k : TILE;
	size_t es = fp16 ? 2 : 4;
	float *c = calloc(M * N, sizeof(float));
	void *ta = dev_alloc((size_t)tm * tk * es), *tb = dev_alloc((size_t)tk * tn * es);
	float *tc = dev_alloc((size_t)tm * tn * sizeof(float));
	int jobs = 0;
	double t0, t;

	if (a->cols != b->rows) {
		fprintf(stderr, "vmatop: A is %jux%ju and B %jux%ju: A's columns "
		    "must equal B's rows\n", (uintmax_t)a->rows,
		    (uintmax_t)a->cols, (uintmax_t)b->rows, (uintmax_t)b->cols);
		return (1);
	}
	if (c == NULL || ta == NULL || tb == NULL || tc == NULL) {
		/* dev_alloc() has said why when the window is short */
		if (c == NULL || dev.win == NULL)
			fprintf(stderr, "vmatop: out of memory\n");
		return (1);
	}
	t0 = now();
	for (uint64_t i0 = 0; i0 < M; i0 += tm)
		for (uint64_t j0 = 0; j0 < N; j0 += tn)
			for (uint64_t k0 = 0; k0 < K; k0 += tk) {
				uint32_t m = (uint32_t)(M - i0 < tm ? M - i0 : tm);
				uint32_t n = (uint32_t)(N - j0 < tn ? N - j0 : tn);
				uint32_t k = (uint32_t)(K - k0 < tk ? K - k0 : tk);
				struct vmat_submit s = { .opcode = VMAT_OP_MATMUL };
				int rc;

				/* this tile of A and B, packed, in the job's type */
				for (uint32_t r = 0; r < m; r++)
					for (uint32_t x = 0; x < k; x++) {
						double v = a->v[(i0 + r) * K + k0 + x];

						if (fp16)
							((uint16_t *)ta)[r * k + x] = f2h((float)v);
						else
							((float *)ta)[r * k + x] = (float)v;
					}
				for (uint32_t r = 0; r < k; r++)
					for (uint32_t x = 0; x < n; x++) {
						double v = b->v[(k0 + r) * N + j0 + x];

						if (fp16)
							((uint16_t *)tb)[r * n + x] = f2h((float)v);
						else
							((float *)tb)[r * n + x] = (float)v;
					}
				operand(&s.a, fp16 ? VMAT_DT_FP16 : VMAT_DT_FP32, m, k, ta);
				operand(&s.b, fp16 ? VMAT_DT_FP16 : VMAT_DT_FP32, k, n, tb);
				operand(&s.c, VMAT_DT_FP32, m, n, tc);
				if ((rc = dev_job(&s, 0)) != 0) {
					fprintf(stderr, "vmatop: job failed (%s)\n",
					    strerror(-rc));
					return (1);
				}
				jobs++;
				/* K tiles add up here */
				for (uint32_t r = 0; r < m; r++)
					for (uint32_t x = 0; x < n; x++)
						c[(i0 + r) * N + j0 + x] += tc[r * n + x];
			}
	t = now() - t0;
	save(out, c, M, N, 0);
	printf("C = A(%jux%ju) x B(%jux%ju) in %s: %d job%s %s, %.1f ms, "
	    "%.1f GF/s; wrote %s\n", (uintmax_t)M, (uintmax_t)K, (uintmax_t)K,
	    (uintmax_t)N, fp16 ? "fp16" : "fp32", jobs, jobs == 1 ? "" : "s",
	    dev_name(), t * 1e3, 2.0 * M * N * K / t / 1e9, out);

	if (check) {
		double worst = 0;

		/* the inputs as the GPU saw them (rounded already for fp16) */
		for (uint64_t i = 0; i < M; i++)
			for (uint64_t j = 0; j < N; j++) {
				double sum = 0, mag = 0;

				for (uint64_t x = 0; x < K; x++) {
					double p = a->v[i * K + x] * b->v[x * N + j];

					sum += p;
					mag += fabs(p);
				}
				double e = fabs(c[i * N + j] - sum) / (mag > 0 ? mag : 1);

				if (!(e <= worst))
					worst = e;
			}
		printf("check: worst error %.2e of the sum of |products| "
		    "(contract: 1e-5) %s\n", worst, worst <= 1e-5 ? "ok" : "OVER");
		return (worst <= 1e-5 ? 0 : 1);
	}
	return (0);
}

/* The operations that work element by element, as postfix with U for
 * the input, and the same on the CPU. */
static const struct {
	const char *name, *expr;
} unary[] = {
	{ "relu", "U 0 max" },
	{ "gelu", "U 0.7071067811865476 mul erf 1 add U mul 0.5 mul" },
	{ "silu", "U U neg exp 1 add div" },
	{ "sigmoid", "1 U neg exp 1 add div" },
	{ "tanh", "U tanh" },
	{ "exp", "U exp" },
	{ "log", "U log" },
	{ "sqrt", "U sqrt" },
	{ "abs", "U abs" },
	{ "neg", "U neg" },
};
static const char *binary[] = { "add", "sub", "mul", "div", "max", "min",
    "pow" };

static double
unary_ref(const char *name, double u)
{
	if (strcmp(name, "relu") == 0)
		return (u > 0 ? u : 0);
	if (strcmp(name, "gelu") == 0)
		return (0.5 * u * (1 + erf(u / sqrt(2))));
	if (strcmp(name, "silu") == 0)
		return (u / (1 + exp(-u)));
	if (strcmp(name, "sigmoid") == 0)
		return (1 / (1 + exp(-u)));
	if (strcmp(name, "tanh") == 0)
		return (tanh(u));
	if (strcmp(name, "exp") == 0)
		return (exp(u));
	if (strcmp(name, "log") == 0)
		return (log(u));
	if (strcmp(name, "sqrt") == 0)
		return (sqrt(u));
	if (strcmp(name, "abs") == 0)
		return (fabs(u));
	return (-u);
}

static double
binary_ref(const char *name, double x, double y)
{
	switch (name[0] * 256 + name[1]) {
	case 'a' * 256 + 'd': return (x + y);
	case 's' * 256 + 'u': return (x - y);
	case 'm' * 256 + 'u': return (x * y);
	case 'd' * 256 + 'i': return (x / y);
	case 'm' * 256 + 'a': return (x > y ? x : y);
	case 'm' * 256 + 'i': return (x < y ? x : y);
	}
	return (pow(x, y));
}

/* The unary expression with U standing for u (itself postfix). */
static void
fill_in(char *out, size_t len, const char *tmpl, const char *u)
{
	size_t n = 0;

	for (const char *p = tmpl; *p != '\0' && n + 1 < len; p++)
		if (*p == 'U')
			n += snprintf(out + n, len - n, "%s", u);
		else
			out[n++] = *p;
	out[n < len ? n : len - 1] = '\0';
}

static int
find_unary(const char *name)
{
	for (size_t i = 0; i < sizeof(unary) / sizeof(unary[0]); i++)
		if (strcmp(unary[i].name, name) == 0)
			return ((int)i);
	return (-1);
}

/* A postfix expression worked out on the CPU, for expr --check. */
static double
eval(const char *expr, const double *x, double i0, double i1, int *bad)
{
	double st[32];
	int sp = 0;
	char copy[1024], *save, *w;

	snprintf(copy, sizeof(copy), "%s", expr);
	for (w = strtok_r(copy, " ", &save); w != NULL;
	    w = strtok_r(NULL, " ", &save)) {
		double a, b, c;

		if (sp > 28)
			break;
		if (w[0] == 'x' && w[1] >= '0' && w[1] <= '3' && !w[2]) {
			st[sp++] = x[w[1] - '0'];
			continue;
		}
		if (w[0] == 'i' && w[1] >= '0' && w[1] <= '3' && !w[2]) {
			st[sp++] = w[1] == '0' ? i0 : w[1] == '1' ? i1 : 0;
			continue;
		}
		char *end;
		double k = strtod(w, &end);

		if (end != w && *end == '\0') {
			st[sp++] = k;
			continue;
		}
		static const char *one[] = { "neg", "abs", "exp", "log", "tanh",
		    "erf", "sqrt", "rsqrt", "sin", "cos", "floor", "recip" };
		static const char *two[] = { "add", "sub", "mul", "div", "max",
		    "min", "pow", "lt", "le", "eq" };
		int done = 0;

		for (size_t i = 0; i < sizeof(one) / sizeof(one[0]) && !done; i++)
			if (strcmp(w, one[i]) == 0 && sp >= 1) {
				a = st[sp - 1];
				switch (i) {
				case 0: a = -a; break;
				case 1: a = fabs(a); break;
				case 2: a = exp(a); break;
				case 3: a = log(a); break;
				case 4: a = tanh(a); break;
				case 5: a = erf(a); break;
				case 6: a = sqrt(a); break;
				case 7: a = 1 / sqrt(a); break;
				case 8: a = sin(a); break;
				case 9: a = cos(a); break;
				case 10: a = floor(a); break;
				case 11: a = 1 / a; break;
				}
				st[sp - 1] = a;
				done = 1;
			}
		for (size_t i = 0; i < sizeof(two) / sizeof(two[0]) && !done; i++)
			if (strcmp(w, two[i]) == 0 && sp >= 2) {
				a = st[sp - 2];
				b = st[sp - 1];
				sp--;
				switch (i) {
				case 0: a = a + b; break;
				case 1: a = a - b; break;
				case 2: a = a * b; break;
				case 3: a = a / b; break;
				case 4: a = a > b ? a : b; break;
				case 5: a = a < b ? a : b; break;
				case 6: a = pow(a, b); break;
				case 7: a = a < b; break;
				case 8: a = a <= b; break;
				case 9: a = a == b; break;
				}
				st[sp - 1] = a;
				done = 1;
			}
		if (!done && strcmp(w, "select") == 0 && sp >= 3) {
			a = st[sp - 3];
			b = st[sp - 2];
			c = st[sp - 1];
			sp -= 2;
			st[sp - 1] = c != 0 ? a : b;
			done = 1;
		}
		if (!done) {
			*bad = 1;
			return (NAN);
		}
	}
	if (sp != 1)
		*bad = 1;
	return (sp > 0 ? st[sp - 1] : NAN);
}

static uint32_t sh[2], sd[2];

static uint32_t *
S(uint32_t a, uint32_t b)
{
	sh[0] = a, sh[1] = b;
	return (sh);
}

static uint32_t *
T(uint32_t a, uint32_t b)
{
	sd[0] = a, sd[1] = b;
	return (sd);
}

/* x seen as R x C: itself, or a row, column or number repeated. */
static int
fit(struct vpb *b, int t, const struct mat *m, uint64_t R, uint64_t C)
{
	if (m->rows == R && m->cols == C)
		return (t);
	return (vpb_view(b, t, 2, S((uint32_t)R, (uint32_t)C),
	    T(m->rows == 1 ? 0 : (uint32_t)m->cols, m->cols == 1 ? 0 : 1), 0));
}

/* Element (r, c) of m as repeated to fit. */
static double
at(const struct mat *m, uint64_t r, uint64_t c)
{
	return (m->v[(m->rows == 1 ? 0 : r) * m->cols + (m->cols == 1 ? 0 : c)]);
}

/* Run one operation as a program; 0 or 1 (failed). */
static int
operation(const char *op, const char *expr, struct mat *in, int nin,
    const char *act, int fp16, int check, const char *out)
{
	static struct vpb b;
	static char prog[VMAT_PROG_MAX_BYTES];
	char e[512], u[512];
	int t[4], y, rc;
	uint64_t R = in[0].rows, C = in[0].cols, n;
	double tol = 1e-5;
	int vec = in[0].vec, kind;
	enum { K_UNARY, K_BINARY, K_EXPR, K_SOFTMAX, K_LAYERNORM, K_RMSNORM,
	    K_REDUCE, K_TRANSPOSE, K_LINEAR } k;

	if ((kind = find_unary(op)) >= 0)
		k = K_UNARY;
	else if (strcmp(op, "expr") == 0)
		k = K_EXPR;
	else if (strcmp(op, "softmax") == 0)
		k = K_SOFTMAX;
	else if (strcmp(op, "layernorm") == 0)
		k = K_LAYERNORM;
	else if (strcmp(op, "rmsnorm") == 0)
		k = K_RMSNORM;
	else if (strncmp(op, "row", 3) == 0)
		k = K_REDUCE;
	else if (strcmp(op, "transpose") == 0)
		k = K_TRANSPOSE;
	else if (strcmp(op, "linear") == 0)
		k = K_LINEAR;
	else
		k = K_BINARY;

	/* the answer's shape: inputs that repeat take the others' */
	if (k == K_BINARY || k == K_EXPR)
		for (int i = 1; i < nin; i++) {
			R = in[i].rows > R ? in[i].rows : R;
			C = in[i].cols > C ? in[i].cols : C;
			vec &= in[i].vec;
		}
	for (int i = 0; i < nin && (k == K_BINARY || k == K_EXPR); i++)
		if ((in[i].rows != R && in[i].rows != 1) ||
		    (in[i].cols != C && in[i].cols != 1)) {
			fprintf(stderr, "vmatop: the shapes");
			for (int j = 0; j < nin; j++)
				fprintf(stderr, "%s %jux%ju", j > 0 ? "," : "",
				    (uintmax_t)in[j].rows, (uintmax_t)in[j].cols);
			fprintf(stderr, " don't fit: each must be the same, or a "
			    "row, a column or one number\n");
			return (1);
		}
	if (k == K_LINEAR) {
		if (in[1].rows != C) {
			fprintf(stderr, "vmatop: X is %jux%ju and W %jux%ju: X's "
			    "columns must equal W's rows\n", (uintmax_t)R,
			    (uintmax_t)C, (uintmax_t)in[1].rows,
			    (uintmax_t)in[1].cols);
			return (1);
		}
		C = in[1].cols;
		vec = 0;
	}
	/* the vectors that go with a row: g, b and a bias, as long as it is */
	for (int i = 1; i < nin && (k == K_LAYERNORM || k == K_RMSNORM ||
	    k == K_LINEAR); i++) {
		if (k == K_LINEAR && i == 1)
			continue;
		if (in[i].rows * in[i].cols != C) {
			fprintf(stderr, "vmatop: %s's vectors must have %ju "
			    "numbers, one per column\n", op, (uintmax_t)C);
			return (1);
		}
		in[i].rows = 1;
		in[i].cols = C;
	}
	if (R > UINT32_MAX || C > UINT32_MAX) {
		fprintf(stderr, "vmatop: too big\n");
		return (1);
	}

	vpb_init(&b);
	for (int i = 0; i < nin; i++)
		t[i] = vpb_alloc(&b, fp16 ? VMAT_P_F16 : VMAT_P_F32, VMAT_PL_IN, 2,
		    (uint32_t)in[i].rows, (uint32_t)in[i].cols, 0, 0);
	uint64_t OR = k == K_TRANSPOSE ? C : R;
	uint64_t OC = k == K_TRANSPOSE ? R : k == K_REDUCE ? 1 : C;

	y = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_OUT, 2, (uint32_t)OR, (uint32_t)OC,
	    0, 0);
	switch (k) {
	case K_UNARY:
		fill_in(e, sizeof(e), unary[kind].expr, "x0");
		vpb_map(&b, y, e, 1, t[0], 0, 0, 0);
		break;
	case K_BINARY:
		snprintf(e, sizeof(e), "x0 x1 %s", op);
		vpb_map(&b, y, e, 2, fit(&b, t[0], &in[0], R, C),
		    fit(&b, t[1], &in[1], R, C), 0, 0);
		break;
	case K_EXPR: {
		int f[4] = { 0, 0, 0, 0 };

		for (int i = 0; i < nin; i++)
			f[i] = fit(&b, t[i], &in[i], R, C);
		vpb_map(&b, y, expr, nin, f[0], f[1], f[2], f[3]);
		break;
	}
	case K_SOFTMAX: {
		int m = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, 1, 0, 0);
		int x = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, C, 0, 0);
		int s = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, 1, 0, 0);

		/* less the row's largest first, so exp can't overflow */
		vpb_reduce(&b, m, t[0], VMAT_R_MAX);
		vpb_map(&b, x, "x0 x1 sub exp", 2, t[0],
		    vpb_view(&b, m, 2, S(R, C), T(1, 0), 0), 0, 0);
		vpb_reduce(&b, s, x, VMAT_R_SUM);
		vpb_map(&b, y, "x0 x1 div", 2, x,
		    vpb_view(&b, s, 2, S(R, C), T(1, 0), 0), 0, 0);
		tol = 1e-5;
		break;
	}
	case K_LAYERNORM:
	case K_RMSNORM: {
		int s = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, 1, 0, 0);
		int mu = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, 1, 0, 0);
		int d2 = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, C, 0, 0);
		int v = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, 1, 0, 0);
		int rs = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, 1, 0, 0);
		int mub = vpb_view(&b, mu, 2, S(R, C), T(1, 0), 0);
		int rsb = vpb_view(&b, rs, 2, S(R, C), T(1, 0), 0);
		int g = nin > 1 ? vpb_view(&b, t[1], 2, S(R, C), T(0, 1), 0) : 0;
		int be = nin > 2 ? vpb_view(&b, t[2], 2, S(R, C), T(0, 1), 0) : 0;

		if (k == K_LAYERNORM) {
			vpb_reduce(&b, s, t[0], VMAT_R_SUM);
			snprintf(e, sizeof(e), "x0 %ju div", (uintmax_t)C);
			vpb_map(&b, mu, e, 1, s, 0, 0, 0);
			vpb_map(&b, d2, "x0 x1 sub x0 x1 sub mul", 2, t[0], mub, 0, 0);
		} else
			vpb_map(&b, d2, "x0 x0 mul", 1, t[0], 0, 0, 0);
		vpb_reduce(&b, v, d2, VMAT_R_SUM);
		snprintf(e, sizeof(e), "x0 %ju div 0.00001 add rsqrt", (uintmax_t)C);
		vpb_map(&b, rs, e, 1, v, 0, 0, 0);
		snprintf(e, sizeof(e), "x0 x1 mul%s", nin > 1 ? " x2 mul" : "");
		if (k == K_LAYERNORM && nin > 2) {
			/* five sources won't go in one MAP: normalise, then g, b */
			vpb_map(&b, y, "x0 x1 sub x2 mul", 3, t[0], mub, rsb, 0);
			vpb_map(&b, y, "x0 x1 mul x2 add", 3, y, g, be, 0);
		} else if (k == K_LAYERNORM)
			vpb_map(&b, y, nin > 1 ? "x0 x1 sub x2 mul x3 mul" :
			    "x0 x1 sub x2 mul", nin > 1 ? 4 : 3, t[0], mub, rsb, g);
		else
			vpb_map(&b, y, e, nin > 1 ? 3 : 2, t[0], rsb, g, 0);
		tol = 1e-4;
		break;
	}
	case K_REDUCE: {
		int s = strcmp(op, "rowmax") == 0 ? VMAT_R_MAX :
		    strcmp(op, "rowmin") == 0 ? VMAT_R_MIN : VMAT_R_SUM;

		if (strcmp(op, "rowmean") == 0) {
			vpb_reduce(&b, y, t[0], s);
			snprintf(e, sizeof(e), "x0 %ju div", (uintmax_t)C);
			vpb_map(&b, y, e, 1, y, 0, 0, 0);
		} else
			vpb_reduce(&b, y, t[0], s);
		break;
	}
	case K_TRANSPOSE:
		vpb_map(&b, y, "x0", 1, vpb_view(&b, t[0], 2, S(C, R),
		    T(1, (uint32_t)C), 0), 0, 0, 0);
		tol = 0;
		break;
	case K_LINEAR: {
		int h = y;

		if (nin > 2 || act != NULL)
			h = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_TMP, 2, R, C, 0, 0);
		vpb_matmul(&b, h, t[0], t[1]);
		snprintf(u, sizeof(u), nin > 2 ? "x0 x1 add" : "x0");
		if (act != NULL)
			fill_in(e, sizeof(e), unary[find_unary(act)].expr, u);
		else
			snprintf(e, sizeof(e), "%s", u);
		if (h != y)
			vpb_map(&b, y, e, nin > 2 ? 2 : 1, h, nin > 2 ?
			    vpb_view(&b, t[2], 2, S(R, C), T(0, 1), 0) : 0, 0, 0);
		break;
	}
	}
	if (b.err[0] != '\0') {
		fprintf(stderr, "vmatop: %s\n", b.err);
		return (1);
	}

	/* the input buffer, laid out as the program says */
	size_t inlen = (vpb_in_bytes(&b) + 3) / 4 * 4;
	size_t outlen = (vpb_out_bytes(&b) + 3) / 4 * 4;
	long plen = vpb_emit(&b, prog, sizeof(prog));

	if (plen < 0) {
		fprintf(stderr, "vmatop: %s\n", b.err);
		return (1);
	}
	if (plen + inlen + outlen > 120u << 20) {
		fprintf(stderr, "vmatop: %s needs %zu MB in one job; a job can "
		    "carry 128 MB\n", op, (plen + inlen + outlen) >> 20);
		return (1);
	}
	char *ib = dev_alloc(inlen < 4 ? 4 : inlen);
	float *ob = dev_alloc(outlen < 4 ? 4 : outlen);
	char *pb = dev_alloc((plen + 3) / 4 * 4);

	if (ib == NULL || ob == NULL || pb == NULL) {
		if (dev.win == NULL)
			fprintf(stderr, "vmatop: out of memory\n");
		return (1);
	}
	for (int i = 0; i < nin; i++) {
		char *p = ib + b.t[t[i]].offset;

		n = in[i].rows * in[i].cols;
		for (uint64_t j = 0; j < n; j++) {
			if (fp16) {
				uint16_t h = f2h((float)in[i].v[j]);

				memcpy(p + j * 2, &h, 2);
			} else {
				float f = (float)in[i].v[j];

				memcpy(p + j * 4, &f, 4);
			}
		}
	}

	struct vmat_submit s = { .opcode = VMAT_OP_PROGRAM };
	double t0 = now();

	memcpy(pb, prog, plen);
	operand(&s.a, VMAT_DT_FP32, 1, (uint32_t)((plen + 3) / 4), pb);
	s.a.bytes = (plen + 3) / 4 * 4;
	operand(&s.b, VMAT_DT_FP32, 1, (uint32_t)(inlen / 4), ib);
	operand(&s.c, VMAT_DT_FP32, 1, (uint32_t)(outlen / 4), ob);
	rc = dev_job(&s, 60000);
	double secs = now() - t0;

	if (rc == -EOPNOTSUPP) {
		fprintf(stderr, "vmatop: this host doesn't run programs; "
		    "only matmul works here\n");
		return (1);
	}
	if (rc != 0) {
		fprintf(stderr, "vmatop: the job failed (%s)%s\n", strerror(-rc),
		    rc == -EINVAL ? ": the host refused the program, perhaps "
		    "as too much work for one job" : "");
		return (1);
	}
	float *res = (float *)((char *)ob + b.t[y].offset);

	save(out, res, OR, OC, vec && k != K_TRANSPOSE && k != K_REDUCE);
	printf("%s of %jux%ju: 1 job %s, %.1f ms; wrote %s (%jux%ju)\n", op,
	    (uintmax_t)in[0].rows, (uintmax_t)in[0].cols, dev_name(), secs * 1e3,
	    out, (uintmax_t)OR, (uintmax_t)OC);
	if (!check)
		return (0);

	/* the same on the CPU, in fp64 */
	double worst = 0;
	int bad = 0;

	for (uint64_t r = 0; r < OR; r++) {
		double rowv[4] = { 0, 0, 0, 0 };

		if (k == K_SOFTMAX || k == K_LAYERNORM || k == K_RMSNORM ||
		    k == K_REDUCE) {
			double m = -INFINITY, lo = INFINITY, sum = 0, sq = 0;

			for (uint64_t c = 0; c < C; c++) {
				double x = in[0].v[r * C + c];

				m = x > m ? x : m;
				lo = x < lo ? x : lo;
				sum += x;
			}
			for (uint64_t c = 0; c < C; c++) {
				double x = in[0].v[r * C + c];

				sq += k == K_SOFTMAX ? exp(x - m) : k == K_RMSNORM ?
				    x * x : (x - sum / C) * (x - sum / C);
			}
			rowv[0] = m, rowv[1] = sum, rowv[2] = sq, rowv[3] = lo;
		}
		for (uint64_t c = 0; c < OC; c++) {
			double want, mag = 1, got = res[r * OC + c];
			double x = r < R && c < C && k != K_TRANSPOSE &&
			    in[0].rows == R && in[0].cols == C ?
			    in[0].v[r * C + c] : 0;

			switch (k) {
			case K_UNARY:
				want = unary_ref(op, x);
				break;
			case K_BINARY:
				want = binary_ref(op, at(&in[0], r, c), at(&in[1], r, c));
				break;
			case K_EXPR: {
				double xs[4] = { 0, 0, 0, 0 };

				for (int i = 0; i < nin; i++)
					xs[i] = at(&in[i], r, c);
				want = eval(expr, xs, (double)r, (double)c, &bad);
				break;
			}
			case K_SOFTMAX:
				want = exp(x - rowv[0]) / rowv[2];
				break;
			case K_LAYERNORM:
				want = (x - rowv[1] / C) / sqrt(rowv[2] / C + 1e-5);
				if (nin > 1)
					want *= in[1].v[c];
				if (nin > 2)
					want += in[2].v[c];
				break;
			case K_RMSNORM:
				want = x / sqrt(rowv[2] / C + 1e-5);
				if (nin > 1)
					want *= in[1].v[c];
				break;
			case K_REDUCE:
				want = strcmp(op, "rowmax") == 0 ? rowv[0] :
				    strcmp(op, "rowmin") == 0 ? rowv[3] :
				    strcmp(op, "rowmean") == 0 ? rowv[1] / C : rowv[1];
				if (strcmp(op, "rowsum") == 0 || strcmp(op, "rowmean") == 0) {
					mag = 0;
					for (uint64_t j = 0; j < C; j++)
						mag += fabs(in[0].v[r * C + j]);
					if (strcmp(op, "rowmean") == 0)
						mag /= C;
				}
				break;
			case K_TRANSPOSE:
				want = in[0].v[c * C + r];
				break;
			case K_LINEAR: {
				uint64_t KK = in[0].cols;

				want = 0;
				mag = 0;
				for (uint64_t j = 0; j < KK; j++) {
					double p = in[0].v[r * KK + j] * in[1].v[j * C + c];

					want += p;
					mag += fabs(p);
				}
				if (nin > 2) {
					want += in[2].v[c];
					mag += fabs(in[2].v[c]);
				}
				if (act != NULL)
					want = unary_ref(act, want);
				tol = act != NULL ? 1e-4 : 1e-5;
				break;
			}
			}
			/* both NaN, or the same infinity, agree */
			if ((isnan(want) && isnan(got)) || want == got)
				continue;
			if (fabs(want) > mag)
				mag = fabs(want);
			if (mag < 1)
				mag = 1;
			double err = fabs(got - want) / mag;

			if (!(err <= worst))
				worst = err;
		}
	}
	if (bad) {
		printf("check: vmatop couldn't follow that expression on the CPU\n");
		return (1);
	}
	printf("check: worst error %.2e (limit %.0e) %s\n", worst, tol,
	    worst <= tol ? "ok" : "OVER");
	return (worst <= tol ? 0 : 1);
}

static void
usage(void)
{
	fprintf(stderr,
	    "usage: vmatop [options] A.npy B.npy          C = A x B\n"
	    "       vmatop [options] OP X.npy [Y.npy ...]\n\n"
	    "  matmul A B          C = A x B (in tiles if big)\n"
	    "  linear X W [b]      X W + b; --act relu|gelu|silu|sigmoid|tanh\n"
	    "  softmax X           each row\n"
	    "  layernorm X [g b]   each row (eps 1e-5)\n"
	    "  rmsnorm X [g]       each row\n"
	    "  relu gelu silu sigmoid tanh exp log sqrt abs neg X\n"
	    "  add sub mul div max min pow X Y   (Y may be a row, column or number)\n"
	    "  rowsum rowmean rowmax rowmin X\n"
	    "  transpose X\n"
	    "  expr \"x0 x1 add 2 mul\" X [Y Z W]   your own, in postfix\n\n"
	    "  rand randn zeros ones range SHAPE   make an array (SHAPE is RxC or N)\n"
	    "  full SHAPE V        every element V\n"
	    "  eye N               the identity\n"
	    "  show X              its shape, type, range and top-left corner\n"
	    "  compare X Y         the largest difference between them\n\n"
	    "  -o file   output (C.npy for matmul, else out.npy)\n"
	    "  --check   also work it out on the CPU and report the error\n"
	    "  --fp16    send the inputs as fp16; makers write fp16\n"
	    "  --seed N  the same random numbers each time\n"
	    "  -d dev    the driver's device (/dev/vmat0); without -d, the window\n"
	    "            through libvmat.so.1 when there is one\n");
	exit(2);
}

static int
ends_npy(const char *s)
{
	size_t n = strlen(s);

	return (n > 4 && strcmp(s + n - 4, ".npy") == 0);
}

int
main(int argc, char **argv)
{
	const char *devpath = "/dev/vmat0", *out = NULL, *arg[8], *act = NULL;
	const char *op, *expr = NULL;
	int fp16 = 0, check = 0, na = 0, first, nin, all16 = 1, seeded = 0;
	int devset = 0;
	struct mat in[4];
	struct vmat_caps caps;

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--fp16") == 0)
			fp16 = 1;
		else if (strcmp(argv[i], "--check") == 0)
			check = 1;
		else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
			out = argv[++i];
		else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
			devpath = argv[++i];
			devset = 1;
		}
		else if (strcmp(argv[i], "--act") == 0 && i + 1 < argc)
			act = argv[++i];
		else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
			seed = strtoull(argv[++i], NULL, 10);
			seeded = 1;
		}
		else if ((argv[i][0] != '-' || argv[i][1] == '\0' ||
		    (argv[i][1] >= '0' && argv[i][1] <= '9')) && na < 8)
			arg[na++] = argv[i];
		else
			usage();
	}
	if (na < 2)
		usage();
	/* two .npy files alone: the matmul it always was */
	if (na == 2 && ends_npy(arg[0]) && ends_npy(arg[1])) {
		op = "matmul";
		first = 0;
	} else {
		op = arg[0];
		first = 1;
	}
	if (strcmp(op, "expr") == 0) {
		if (na < 3)
			usage();
		expr = arg[1];
		first = 2;
	}
	nin = na - first;

	/* the ones that need no GPU */
	if (strcmp(op, "rand") == 0 || strcmp(op, "randn") == 0 ||
	    strcmp(op, "zeros") == 0 || strcmp(op, "ones") == 0 ||
	    strcmp(op, "eye") == 0 || strcmp(op, "range") == 0 ||
	    strcmp(op, "full") == 0) {
		if (nin != (strcmp(op, "full") == 0 ? 2 : 1)) {
			fprintf(stderr, "vmatop: %s takes a shape%s\n\n", op,
			    strcmp(op, "full") == 0 ? " and a number" : "");
			usage();
		}
		if (!seeded)
			seed = (uint64_t)time(NULL) ^ (uint64_t)getpid() << 32;
		return (make(op, arg[1], nin == 2 ? arg[2] : NULL, fp16,
		    out != NULL ? out : "out.npy"));
	}
	if (strcmp(op, "show") == 0 && nin == 1)
		return (show(arg[1]));
	if (strcmp(op, "compare") == 0 && nin == 2)
		return (compare(arg[1], arg[2]));
	if (strcmp(op, "show") == 0 || strcmp(op, "compare") == 0) {
		fprintf(stderr, "vmatop: show takes one array, compare two\n\n");
		usage();
	}

	/* how many arrays each one takes */
	int lo = 1, hi = 1, ok = 1;

	if (strcmp(op, "matmul") == 0)
		lo = hi = 2;
	else if (strcmp(op, "linear") == 0)
		lo = 2, hi = 3;
	else if (strcmp(op, "layernorm") == 0)
		lo = 1, hi = 3;
	else if (strcmp(op, "rmsnorm") == 0)
		lo = 1, hi = 2;
	else if (strcmp(op, "expr") == 0)
		lo = 1, hi = 4;
	else if (find_unary(op) >= 0 || strcmp(op, "softmax") == 0 ||
	    strcmp(op, "transpose") == 0 || strcmp(op, "rowsum") == 0 ||
	    strcmp(op, "rowmean") == 0 || strcmp(op, "rowmax") == 0 ||
	    strcmp(op, "rowmin") == 0)
		lo = hi = 1;
	else {
		ok = 0;
		for (size_t i = 0; i < sizeof(binary) / sizeof(binary[0]); i++)
			if (strcmp(op, binary[i]) == 0)
				ok = 1, lo = hi = 2;
	}
	if (!ok) {
		fprintf(stderr, "vmatop: no operation called %s\n\n", op);
		usage();
	}
	if (nin < lo || nin > hi) {
		fprintf(stderr, "vmatop: %s takes %d%s%s array%s\n\n", op, lo,
		    hi > lo ? " to " : "", hi > lo ? (hi == 3 ? "3" : hi == 2 ?
		    "2" : "4") : "", hi > 1 ? "s" : "");
		usage();
	}
	if (act != NULL && (strcmp(op, "linear") != 0 || find_unary(act) < 0 ||
	    strcmp(act, "exp") == 0 || strcmp(act, "log") == 0 ||
	    strcmp(act, "sqrt") == 0 || strcmp(act, "abs") == 0 ||
	    strcmp(act, "neg") == 0)) {
		fprintf(stderr, "vmatop: --act is for linear: relu, gelu, silu, "
		    "sigmoid or tanh\n");
		return (2);
	}
	if (out == NULL)
		out = strcmp(op, "matmul") == 0 ? "C.npy" : "out.npy";
	for (int i = 0; i < nin; i++) {
		/* matmul's B and linear's W read a 1-D array as a column */
		load(arg[first + i], i == 1 && (strcmp(op, "matmul") == 0 ||
		    strcmp(op, "linear") == 0) ? 'c' : 'r', &in[i]);
		all16 &= in[i].fp16;
	}
	fp16 |= all16;
	/* the window unless -d names a driver device */
	if (devset || win_open() != 0) {
		if ((dev.fd = open(devpath, O_RDWR)) < 0) {
			if (dev.why[0] != '\0')
				fprintf(stderr, "vmatop: the VMAT window: %s; and "
				    "%s: %s\n", dev.why, devpath, strerror(errno));
			else
				fprintf(stderr, "vmatop: %s: %s, and no VMAT "
				    "window (libvmat.so.1) either\n", devpath,
				    strerror(errno));
			return (1);
		}
		if (ioctl(dev.fd, VMAT_IOC_CAPS, &caps) != 0) {
			perror("vmatop: asking the device what it does");
			return (1);
		}
	} else
		caps = *dev.caps(dev.win);
	if (fp16 && !(caps.dtype_mask & 1u << VMAT_DT_FP16)) {
		fprintf(stderr, "vmatop: this device has no fp16; using fp32\n");
		fp16 = 0;
	}
	/* the CPU check sees the inputs as the GPU does */
	if (fp16)
		for (int i = 0; i < nin; i++)
			for (uint64_t j = 0; j < in[i].rows * in[i].cols; j++)
				in[i].v[j] = h2f(f2h((float)in[i].v[j]));
	if (strcmp(op, "matmul") == 0)
		return (matmul(&in[0], &in[1], fp16, check, out, &caps));
	return (operation(op, expr, in, nin, act, fp16, check, out));
}
