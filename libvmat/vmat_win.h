/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 * Licensed under the BSD 2-Clause licence; see libvmat/LICENSE.
 *
 * vmat_win.h: the VMAT window.
 * The window is memory the guest and the host both see.
 * The guest finds it as a PCI device: BAR4 is the window, BAR5 is the doorbell.
 * A program writes a job into the window and writes to the doorbell.
 * The host runs the job and marks it done. No guest kernel driver is needed.
 *
 * Where things are, counted from the start of the window:
 *   0               struct vmat_win_head. The host fills it in.
 *                   The guest only writes avail.
 *   VMAT_WIN_SLOT0  VMAT_WIN_NSLOTS slots, one struct vmat_win_slot each.
 *   VMAT_WIN_DATA   the rest: the matrices, wherever the guest puts them.
 *
 * To run a job the guest:
 *   1. fills slot number avail % VMAT_WIN_NSLOTS. Each user_ptr is how far
 *      the matrix is from the start of the window.
 *   2. sets the slot's state to VMAT_WIN_READY.
 *   3. adds 1 to avail and writes to the doorbell.
 * When the job ends the host fills in done and sets state to VMAT_WIN_DONE.
 * The guest may use the slot again only after that.
 */
#ifndef _VMAT_WIN_H_
#define _VMAT_WIN_H_

#include <stdint.h>

#include "../sys/dev/vmat/vmat_abi.h"

/* The PCI IDs of the window device. Older hosts use 0x1af4 and 0x1040 + 52. */
#define VMAT_WIN_PCI_VENDOR	0x1b36
#define VMAT_WIN_PCI_ID		0x10f4
#define VMAT_WIN_MAGIC		0x314e495754414d56ull	/* "VMATWIN1" */
#define VMAT_WIN_VERSION	1u
#define VMAT_WIN_NSLOTS		1024u
#define VMAT_WIN_SLOT0		4096u
#define VMAT_WIN_DATA		(1u << 20)

/* The state of a slot. */
#define VMAT_WIN_FREE		0u
#define VMAT_WIN_READY		1u	/* set by the guest: run this job */
#define VMAT_WIN_DONE		2u	/* set by the host: done has the result */

/* Bits in vmat_win_head.pops. Each says the host takes one more kind of program step. */
#define VMAT_WIN_P_ATTN		(1u << 0)
#define VMAT_WIN_P_CONST	(1u << 1)
#define VMAT_WIN_P_GDN		(1u << 2)
#define VMAT_WIN_P_SAMPLE	(1u << 3)

struct vmat_win_head {
	uint64_t	magic;		/* VMAT_WIN_MAGIC once the host is ready */
	uint32_t	version;	/* VMAT_WIN_VERSION */
	uint32_t	nslots;		/* VMAT_WIN_NSLOTS */
	uint64_t	size;		/* bytes of the window the guest may use */
	struct vmat_caps caps;		/* what the host can do */
	uint32_t	pops;		/* VMAT_WIN_P_* bits */
	uint32_t	avail;		/* written by the guest: jobs handed over so far */
	uint8_t		pad1[60];
};

struct vmat_win_slot {
	struct vmat_submit hdr;		/* the job. Each user_ptr counts from the window's start. */
	struct vmat_wait done;		/* written by the host: job_id and status */
	uint32_t	state;		/* VMAT_WIN_* */
	uint8_t		pad[256 - 136 - 16 - 4];
};

_Static_assert(sizeof(struct vmat_win_head) == 128, "window head");
_Static_assert(sizeof(struct vmat_submit) == 136, "submit header");
_Static_assert(sizeof(struct vmat_win_slot) == 256, "window slot");
_Static_assert(VMAT_WIN_SLOT0 + VMAT_WIN_NSLOTS * 256u <= VMAT_WIN_DATA,
    "slots overlap the data");

#endif /* _VMAT_WIN_H_ */
