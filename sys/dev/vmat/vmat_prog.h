/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 *
 * vmat_prog.h: the format of a VMAT program, the payload of a
 * VMAT_OP_PROGRAM job. The guest's library and the host share it.
 *
 * A program is, in this order and with no gaps:
 *
 *   struct vmat_prog_hdr
 *   struct vmat_ptensor  [ntensors]
 *   struct vmat_pinsn    [ninsns]
 *   struct vmat_pexpr    [nexprs]
 *   float                [nconsts]
 *
 * It is operand A of the job. B is the input buffer and C the output.
 * Everything is little-endian. The host checks every field.
 */
#ifndef _VMAT_PROG_H_
#define _VMAT_PROG_H_

/* The largest program (A of a program job) a host must accept. */
#define VMAT_PROG_MAX_BYTES	65536

#include "vmat_abi.h"

#define VMAT_PROG_MAGIC		0x47504d56u	/* "VMPG" */
#define VMAT_PROG_VERSION	1u

#define VMAT_PROG_MAX_TENSORS	64
#define VMAT_PROG_MAX_INSNS	64
#define VMAT_PROG_MAX_EXPRS	32
#define VMAT_PROG_MAX_CONSTS	64
#define VMAT_PROG_MAX_RANK	4
#define VMAT_PROG_MAX_SRC	4
#define VMAT_PROG_EXPR_LEN	31	/* codes in one expression */
#define VMAT_PROG_STACK		8	/* the expression stack's depth */

/* Element types. Arithmetic is always fp32; fp16 is for storage only. */
enum vmat_pdtype {
	VMAT_P_F32 = 0,
	VMAT_P_F16 = 1,
	VMAT_P_I32 = 2,		/* indices, and MAP inputs read as floats */
	/* Quantized weights in ggml's block layouts, for src0 of a MATMUL. */
	/* Each row is whole blocks. src1 and dst are fp32. */
	VMAT_P_Q8_0 = 3,	/* 32 to a block of 34 bytes: fp16 d, int8 q[32] */
	VMAT_P_Q4_0 = 4,	/* 32 to a block of 18 bytes: fp16 d, 4-bit q[32] */
	VMAT_P_Q4_K = 5,	/* 256 to a block of 144 bytes */
	VMAT_P_Q6_K = 6,	/* 256 to a block of 210 bytes */
	VMAT_P_Q4_1 = 7,	/* 32 to 20 bytes: fp16 d, fp16 m, 4-bit q[32] */
	VMAT_P_Q5_0 = 8,	/* 32 to 22 bytes: fp16 d, high bits, 4-bit q[32] */
	VMAT_P_Q5_1 = 9,	/* 32 to 24 bytes: fp16 d, fp16 m, high bits, q */
	VMAT_P_Q5_K = 10,	/* 256 to a block of 176 bytes */
	VMAT_P_IQ4_NL = 11,	/* 32 to 18 bytes: fp16 d, 4-bit table indices */
	VMAT_P_LAST = VMAT_P_IQ4_NL
};

/* Elements in a block of a quantized type, and its bytes; 0 if not one. */
#define VMAT_P_QBLOCK(t)	((t) == VMAT_P_Q4_K || (t) == VMAT_P_Q6_K || \
				 (t) == VMAT_P_Q5_K ? 256u : \
				 (t) >= VMAT_P_Q8_0 && (t) <= VMAT_P_LAST ? 32u : 0u)
#define VMAT_P_QBYTES(t)	((t) == VMAT_P_Q8_0 ? 34u : (t) == VMAT_P_Q4_0 ? 18u : \
				 (t) == VMAT_P_Q4_K ? 144u : (t) == VMAT_P_Q6_K ? 210u : \
				 (t) == VMAT_P_Q4_1 ? 20u : (t) == VMAT_P_Q5_0 ? 22u : \
				 (t) == VMAT_P_Q5_1 ? 24u : (t) == VMAT_P_Q5_K ? 176u : \
				 (t) == VMAT_P_IQ4_NL ? 18u : 0u)

/* vmat_caps.dtype_mask bit for a host whose programs take pdtype t */
#define VMAT_CAP_PDTYPE(t)	(1u << (8 + (t)))

/* vmat_ptensor.flags. CONST: bytes that don't change while cid lives. */
#define VMAT_PT_CONST	0x01

/* Where a tensor's bytes live. */
enum vmat_place {
	VMAT_PL_IN = 0,		/* the job's input buffer (B); read only */
	VMAT_PL_OUT = 1,	/* the job's output buffer (C) */
	VMAT_PL_TMP = 2,	/* scratch the host keeps for the job */
};

enum vmat_pop {
	VMAT_I_MATMUL = 1,	/* dst[..,M,N] = src0[..,M,K] x src1[..,K,N] */
	VMAT_I_MAP = 2,		/* dst = expr(src0..src3), element by element */
	VMAT_I_REDUCE = 3,	/* dst[..,1] = reduce of src0 along its last axis */
	VMAT_I_GATHER = 4,	/* dst[i,:] = src0[src1[i],:] */
	/* The next two only where the host offers them (vmat_win.h). */
	VMAT_I_ATTN = 5,	/* softmax(src0 x src1^T * k + src3) x src2 */
	VMAT_I_GDN = 6,		/* a gated delta net step, as ggml's */
};

/* VMAT_I_GDN's widest state */
#define VMAT_PROG_GDN_MAX_S	256

/* VMAT_I_ATTN's most keys (N) and widest key or value (D, Dv). */
#define VMAT_PROG_ATTN_MAX_N	4096
#define VMAT_PROG_ATTN_MAX_D	256

/* REDUCE's arg */
enum vmat_reduce {
	VMAT_R_SUM = 0,
	VMAT_R_MAX = 1,
	VMAT_R_MIN = 2,
	/* The next two only where the host offers them. dst is VMAT_P_I32. */
	VMAT_R_ARGMAX = 3,	/* where the largest is */
	VMAT_R_TOPK = 4,	/* where the K largest are, the largest first */
};

/* VMAT_R_TOPK's most */
#define VMAT_PROG_TOPK_MAX	1024

/* Expression codes: a stack machine, run once per element of MAP's dst. */
/* An expression must leave exactly one value. */
enum vmat_ecode {
	VMAT_E_SRC0 = 0x00,	/* 0x00..0x03: push srcN's element */
	VMAT_E_COORD0 = 0x08,	/* 0x08..0x0b: push the element's index on axis N */
	VMAT_E_CONST0 = 0x40,	/* 0x40..0x7f: push constant N */
	/* two in, one out: a op b, where b is the top */
	VMAT_E_ADD = 0x80, VMAT_E_SUB, VMAT_E_MUL, VMAT_E_DIV,
	VMAT_E_MAX, VMAT_E_MIN, VMAT_E_POW,
	VMAT_E_LT, VMAT_E_LE, VMAT_E_EQ,	/* 1.0 when true, else 0.0 */
	/* one in, one out */
	VMAT_E_NEG = 0xa0, VMAT_E_ABS, VMAT_E_EXP, VMAT_E_LOG, VMAT_E_TANH,
	VMAT_E_ERF, VMAT_E_SQRT, VMAT_E_RSQRT, VMAT_E_SIN, VMAT_E_COS,
	VMAT_E_FLOOR, VMAT_E_RECIP,
	/* three in, one out: c != 0 ? a : b, with c on top */
	VMAT_E_SELECT = 0xc0,
};

struct vmat_prog_hdr {
	uint32_t magic;		/* VMAT_PROG_MAGIC */
	uint32_t version;	/* VMAT_PROG_VERSION */
	uint16_t ntensors;
	uint16_t ninsns;
	uint16_t nexprs;
	uint16_t nconsts;
	uint64_t scratch_bytes;	/* how much VMAT_PL_TMP the program uses */
	uint64_t reserved;	/* zero */
};

/* A view of a buffer. A stride of 0 repeats an element. */
/* Reads may overlap, writes may not. */
struct vmat_ptensor {
	uint8_t dtype;		/* enum vmat_pdtype */
	uint8_t place;		/* enum vmat_place */
	uint8_t rank;		/* 1..VMAT_PROG_MAX_RANK */
	uint8_t flags;		/* VMAT_PT_*; zero unless the host offers them */
	uint32_t cid;		/* VMAT_PT_CONST: the buffer's number; else 0 */
	uint64_t offset;	/* bytes into its place */
	uint32_t shape[VMAT_PROG_MAX_RANK];
	uint32_t stride[VMAT_PROG_MAX_RANK];	/* in elements */
};

struct vmat_pinsn {
	uint8_t op;		/* enum vmat_pop */
	uint8_t nsrc;		/* sources used, 0..VMAT_PROG_MAX_SRC */
	uint8_t arg;		/* MAP: expression index; REDUCE: vmat_reduce */
	uint8_t pad0;
	uint16_t dst;		/* tensor indices */
	uint16_t src[VMAT_PROG_MAX_SRC];
	uint16_t pad1;
};

struct vmat_pexpr {
	uint8_t len;		/* codes used, 1..VMAT_PROG_EXPR_LEN */
	uint8_t code[VMAT_PROG_EXPR_LEN];
};

/* The same layout for 32- and 64-bit guests. */
_Static_assert(sizeof(struct vmat_prog_hdr) == 32, "vmat_prog_hdr");
_Static_assert(sizeof(struct vmat_ptensor) == 48, "vmat_ptensor");
_Static_assert(sizeof(struct vmat_pinsn) == 16, "vmat_pinsn");
_Static_assert(sizeof(struct vmat_pexpr) == 32, "vmat_pexpr");

#endif /* _VMAT_PROG_H_ */
