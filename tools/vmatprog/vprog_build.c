/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 *
 * vprog_build.c: build a VMAT program in memory; see vprog_build.h.
 */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vprog_build.h"

/* where each tensor starts in its buffer */
#define ALIGN	64

static int
fail(struct vpb *b, const char *fmt, ...)
{
	va_list ap;

	if (b->err[0] == '\0') {
		va_start(ap, fmt);
		vsnprintf(b->err, sizeof(b->err), fmt, ap);
		va_end(ap);
	}
	return (-1);
}

size_t
vpb_esize(int dtype)
{
	return (dtype == VMAT_P_F16 ? 2 : 4);
}

void
vpb_init(struct vpb *b)
{
	memset(b, 0, sizeof(*b));
	b->h.magic = VMAT_PROG_MAGIC;
	b->h.version = VMAT_PROG_VERSION;
}

static int
add_tensor(struct vpb *b, const struct vmat_ptensor *t)
{
	if (b->err[0] != '\0')
		return (-1);
	if (b->h.ntensors == VMAT_PROG_MAX_TENSORS)
		return (fail(b, "more than %d tensors", VMAT_PROG_MAX_TENSORS));
	b->t[b->h.ntensors] = *t;
	return (b->h.ntensors++);
}

int
vpb_alloc(struct vpb *b, int dtype, int place, int rank, uint32_t d0,
    uint32_t d1, uint32_t d2, uint32_t d3)
{
	struct vmat_ptensor t = { .dtype = dtype, .place = place, .rank = rank };
	uint32_t d[4] = { d0, d1, d2, d3 };
	uint64_t n = 1;

	if (rank < 1 || rank > VMAT_PROG_MAX_RANK || place < 0 || place > 2)
		return (fail(b, "bad rank or place"));
	for (int i = VMAT_PROG_MAX_RANK - 1; i >= 0; i--) {
		t.shape[i] = i < rank ? d[i] : 1;
		/* row-major: the last axis is contiguous */
		t.stride[i] = i < rank ? (uint32_t)n : 0;
		if (i < rank)
			n *= d[i];
	}
	b->used[place] = (b->used[place] + ALIGN - 1) / ALIGN * ALIGN;
	t.offset = b->used[place];
	b->used[place] += n * vpb_esize(dtype);
	if (place == VMAT_PL_TMP)
		b->h.scratch_bytes = b->used[place];
	return (add_tensor(b, &t));
}

int
vpb_view(struct vpb *b, int base, int rank, const uint32_t *shape,
    const uint32_t *stride, uint64_t first)
{
	struct vmat_ptensor t;

	if (base < 0 || base >= b->h.ntensors)
		return (fail(b, "view of tensor %d, which doesn't exist", base));
	if (rank < 1 || rank > VMAT_PROG_MAX_RANK)
		return (fail(b, "bad rank %d", rank));
	t = b->t[base];
	t.rank = rank;
	for (int i = 0; i < VMAT_PROG_MAX_RANK; i++) {
		t.shape[i] = i < rank ? shape[i] : 1;
		t.stride[i] = i < rank ? stride[i] : 0;
	}
	t.offset += first * vpb_esize(t.dtype);
	return (add_tensor(b, &t));
}

static int
add_insn(struct vpb *b, int op, int arg, int dst, int nsrc, const int *src)
{
	struct vmat_pinsn in = { .op = op, .arg = arg, .nsrc = nsrc,
	    .dst = dst };

	if (b->err[0] != '\0')
		return (-1);
	if (b->h.ninsns == VMAT_PROG_MAX_INSNS)
		return (fail(b, "more than %d instructions", VMAT_PROG_MAX_INSNS));
	for (int i = 0; i < nsrc; i++)
		in.src[i] = src[i];
	b->in[b->h.ninsns++] = in;
	return (0);
}

int
vpb_matmul(struct vpb *b, int dst, int a, int bb)
{
	int s[2] = { a, bb };

	return (add_insn(b, VMAT_I_MATMUL, 0, dst, 2, s));
}

int
vpb_reduce(struct vpb *b, int dst, int src, int kind)
{
	return (add_insn(b, VMAT_I_REDUCE, kind, dst, 1, &src));
}

int
vpb_gather(struct vpb *b, int dst, int table, int index)
{
	int s[2] = { table, index };

	return (add_insn(b, VMAT_I_GATHER, 0, dst, 2, s));
}

static int konst(struct vpb *, float);

/* dst = softmax(q x k^T * scale + mask) x v (VMAT_I_ATTN); mask < 0: none */
int
vpb_attn(struct vpb *b, int dst, int q, int k, int v, int mask, float scale)
{
	int s[4] = { q, k, v, mask }, c = konst(b, scale);

	if (c < 0)
		return (-1);
	return (add_insn(b, VMAT_I_ATTN, c, dst, mask >= 0 ? 4 : 3, s));
}

static const struct {
	const char *name;
	uint8_t code;
	int pops;
} ops[] = {
	{ "add", VMAT_E_ADD, 2 }, { "sub", VMAT_E_SUB, 2 },
	{ "mul", VMAT_E_MUL, 2 }, { "div", VMAT_E_DIV, 2 },
	{ "max", VMAT_E_MAX, 2 }, { "min", VMAT_E_MIN, 2 },
	{ "pow", VMAT_E_POW, 2 }, { "lt", VMAT_E_LT, 2 },
	{ "le", VMAT_E_LE, 2 }, { "eq", VMAT_E_EQ, 2 },
	{ "neg", VMAT_E_NEG, 1 }, { "abs", VMAT_E_ABS, 1 },
	{ "exp", VMAT_E_EXP, 1 }, { "log", VMAT_E_LOG, 1 },
	{ "tanh", VMAT_E_TANH, 1 }, { "erf", VMAT_E_ERF, 1 },
	{ "sqrt", VMAT_E_SQRT, 1 }, { "rsqrt", VMAT_E_RSQRT, 1 },
	{ "sin", VMAT_E_SIN, 1 }, { "cos", VMAT_E_COS, 1 },
	{ "floor", VMAT_E_FLOOR, 1 }, { "recip", VMAT_E_RECIP, 1 },
	{ "select", VMAT_E_SELECT, 3 },
};

/* A constant's index, adding it if it's new. */
static int
konst(struct vpb *b, float v)
{
	for (int i = 0; i < b->h.nconsts; i++)
		if (memcmp(&b->k[i], &v, sizeof(v)) == 0)
			return (i);
	if (b->h.nconsts == VMAT_PROG_MAX_CONSTS)
		return (fail(b, "more than %d constants", VMAT_PROG_MAX_CONSTS));
	b->k[b->h.nconsts] = v;
	return (b->h.nconsts++);
}

/* Compile a postfix expression; its index, or -1. */
static int
expr(struct vpb *b, const char *src, int nsrc, int rank)
{
	struct vmat_pexpr e = { 0 };
	char buf[512], *tok, *save;
	int depth = 0;

	if (b->h.nexprs == VMAT_PROG_MAX_EXPRS)
		return (fail(b, "more than %d expressions", VMAT_PROG_MAX_EXPRS));
	snprintf(buf, sizeof(buf), "%s", src);
	for (tok = strtok_r(buf, " \t\n", &save); tok != NULL;
	    tok = strtok_r(NULL, " \t\n", &save)) {
		char *end;
		uint8_t code;
		int pops = 0, pushes = 1;

		if (e.len == VMAT_PROG_EXPR_LEN)
			return (fail(b, "\"%s\": more than %d codes", src,
			    VMAT_PROG_EXPR_LEN));
		if ((tok[0] == 'x' || tok[0] == 'i') && tok[1] >= '0' &&
		    tok[1] <= '3' && tok[2] == '\0') {
			int n = tok[1] - '0';

			if (tok[0] == 'x' && n >= nsrc)
				return (fail(b, "\"%s\": %s, with %d sources", src,
				    tok, nsrc));
			if (tok[0] == 'i' && n >= rank)
				return (fail(b, "\"%s\": %s, of rank %d", src, tok,
				    rank));
			code = (tok[0] == 'x' ? VMAT_E_SRC0 : VMAT_E_COORD0) + n;
		} else if (strtof(tok, &end), *end == '\0') {
			int k = konst(b, strtof(tok, NULL));

			if (k < 0)
				return (-1);
			code = VMAT_E_CONST0 + k;
		} else {
			size_t i;

			for (i = 0; i < sizeof(ops) / sizeof(ops[0]); i++)
				if (strcmp(tok, ops[i].name) == 0)
					break;
			if (i == sizeof(ops) / sizeof(ops[0]))
				return (fail(b, "\"%s\": no such operator %s", src,
				    tok));
			code = ops[i].code;
			pops = ops[i].pops;
		}
		if (depth < pops)
			return (fail(b, "\"%s\": %s needs %d values", src, tok,
			    pops));
		depth += pushes - pops;
		if (depth > VMAT_PROG_STACK)
			return (fail(b, "\"%s\": deeper than %d", src,
			    VMAT_PROG_STACK));
		e.code[e.len++] = code;
	}
	if (depth != 1)
		return (fail(b, "\"%s\": leaves %d values, not 1", src, depth));
	b->ex[b->h.nexprs] = e;
	return (b->h.nexprs++);
}

int
vpb_map(struct vpb *b, int dst, const char *src, int nsrc, int s0, int s1,
    int s2, int s3)
{
	int s[4] = { s0, s1, s2, s3 }, e;

	if (b->err[0] != '\0')
		return (-1);
	if (dst < 0 || dst >= b->h.ntensors || nsrc < 0 || nsrc > 4)
		return (fail(b, "map: bad dst or source count"));
	if ((e = expr(b, src, nsrc, b->t[dst].rank)) < 0)
		return (-1);
	return (add_insn(b, VMAT_I_MAP, e, dst, nsrc, s));
}

uint64_t
vpb_in_bytes(const struct vpb *b)
{
	return (b->used[VMAT_PL_IN]);
}

uint64_t
vpb_out_bytes(const struct vpb *b)
{
	return (b->used[VMAT_PL_OUT]);
}

size_t
vpb_size(const struct vpb *b)
{
	return (sizeof(b->h) + b->h.ntensors * sizeof(b->t[0]) +
	    b->h.ninsns * sizeof(b->in[0]) + b->h.nexprs * sizeof(b->ex[0]) +
	    b->h.nconsts * sizeof(b->k[0]));
}

long
vpb_emit(struct vpb *b, void *buf, size_t len)
{
	char *p = buf;
	size_t n = vpb_size(b);

	if (b->err[0] != '\0')
		return (-1);
	if (n > len)
		return (fail(b, "program is %zu bytes, buffer %zu", n, len));
	memcpy(p, &b->h, sizeof(b->h));
	p += sizeof(b->h);
	memcpy(p, b->t, b->h.ntensors * sizeof(b->t[0]));
	p += b->h.ntensors * sizeof(b->t[0]);
	memcpy(p, b->in, b->h.ninsns * sizeof(b->in[0]));
	p += b->h.ninsns * sizeof(b->in[0]);
	memcpy(p, b->ex, b->h.nexprs * sizeof(b->ex[0]));
	p += b->h.nexprs * sizeof(b->ex[0]);
	memcpy(p, b->k, b->h.nconsts * sizeof(b->k[0]));
	return ((long)n);
}

float
vpb_h2f(uint16_t h)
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

uint16_t
vpb_f2h(float f)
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
