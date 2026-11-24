/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 *
 * vprog_build.h: build a VMAT program (vmat_prog.h) in memory.
 *
 *	struct vpb b;
 *	vpb_init(&b);
 *	int x = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_IN, 2, 4, 8, 0, 0);
 *	int y = vpb_alloc(&b, VMAT_P_F32, VMAT_PL_OUT, 2, 4, 8, 0, 0);
 *	vpb_map(&b, y, "x0 0 max", 1, x, 0, 0, 0);	   (a ReLU)
 *	n = vpb_emit(&b, buf, sizeof(buf));
 *
 * vpb_alloc places a tensor at the end of its buffer, so the input and
 * output buffers are laid out as the tensors are made; vpb_in_bytes and
 * vpb_out_bytes say how big they came to. vpb_view makes another view of
 * the same bytes (a transpose, slice or broadcast).
 *
 * Expressions are written in postfix: x0..x3 are the sources, i0..i3 the
 * element's index on each axis, numbers are constants, and the operators
 * are add sub mul div max min pow lt le eq neg abs exp log tanh erf sqrt
 * rsqrt sin cos floor recip select ("a b c select" is c ? a : b).
 *
 * Calls return a tensor index or 0 on success, -1 on error; the first
 * error is kept in b->err and every later call fails too.
 */
#ifndef _VPROG_BUILD_H_
#define _VPROG_BUILD_H_

#include <stddef.h>
#include <stdint.h>

#include "vmat_prog.h"

struct vpb {
	struct vmat_prog_hdr h;
	struct vmat_ptensor t[VMAT_PROG_MAX_TENSORS];
	struct vmat_pinsn in[VMAT_PROG_MAX_INSNS];
	struct vmat_pexpr ex[VMAT_PROG_MAX_EXPRS];
	float k[VMAT_PROG_MAX_CONSTS];
	uint64_t used[3];	/* bytes laid out in each place so far */
	char err[160];
};

void vpb_init(struct vpb *);
int vpb_alloc(struct vpb *, int dtype, int place, int rank, uint32_t d0,
    uint32_t d1, uint32_t d2, uint32_t d3);
int vpb_view(struct vpb *, int t, int rank, const uint32_t *shape,
    const uint32_t *stride, uint64_t first);
int vpb_matmul(struct vpb *, int dst, int a, int b);
int vpb_map(struct vpb *, int dst, const char *expr, int nsrc, int s0,
    int s1, int s2, int s3);
int vpb_reduce(struct vpb *, int dst, int src, int kind);
int vpb_gather(struct vpb *, int dst, int table, int index);
int vpb_attn(struct vpb *, int dst, int q, int k, int v, int mask, float scale);
uint64_t vpb_in_bytes(const struct vpb *);
uint64_t vpb_out_bytes(const struct vpb *);
size_t vpb_size(const struct vpb *);
long vpb_emit(struct vpb *, void *buf, size_t len);
size_t vpb_esize(int dtype);

/* fp16 to and from float, rounding to nearest even */
float vpb_h2f(uint16_t);
uint16_t vpb_f2h(float);

#endif
