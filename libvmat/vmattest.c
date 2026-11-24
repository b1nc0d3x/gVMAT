/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 * Licensed under the BSD 2-Clause licence; see libvmat/LICENSE.
 *
 * vmattest [M K N [count]]: checks that libvmat and the host work.
 * It runs matrix multiplies of several sizes on the GPU, in fp32 and fp16,
 * and compares each answer with one worked out on the CPU.
 * Then it times one size, one job at a time and eight at a time.
 * It prints "all ok" at the end when every check passed.
 */
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "libvmat.h"

/* Seconds on a clock that never goes back. */
static double
now(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (ts.tv_sec + ts.tv_nsec / 1e9);
}

/* A random number from -1 to 1. */
static double
rnd(void)
{
	return ((rand() % 2001 - 1000) / 1000.0);
}

/* Describe a matrix of rows by cols numbers of type dt at p. */
static struct vmat_operand
operand(uint32_t dt, uint32_t rows, uint32_t cols, void *p)
{
	size_t es = dt == VMAT_DT_FP16 ? 2 : 4;

	return ((struct vmat_operand){ .dtype = dt, .rows = rows, .cols = cols, .stride = cols, .flags = 0,
	    .user_ptr = (uint64_t)(uintptr_t)p, .bytes = (uint64_t)rows * cols * es });
}

/*
 * Run one job: an m by k matrix times a k by n matrix, in type dt.
 * Returns the biggest difference from the CPU's answer.
 */
static double
check(struct vmat *v, uint32_t dt, uint32_t m, uint32_t k, uint32_t n)
{
	size_t es = dt == VMAT_DT_FP16 ? 2 : 4;
	void *a = vmat_alloc(v, (size_t)m * k * es), *b = vmat_alloc(v, (size_t)k * n * es);
	float *c = vmat_alloc(v, (size_t)m * n * 4);
	double *ra = malloc((size_t)m * k * sizeof(double));
	double *rb = malloc((size_t)k * n * sizeof(double));
	double worst = 0;

	if (a == NULL || b == NULL || c == NULL || ra == NULL || rb == NULL) {
		fprintf(stderr, "vmattest: out of window memory\n");
		exit(1);
	}
	for (size_t i = 0; i < (size_t)m * k; i++) {
		/* keep the value as it was stored, so the CPU uses the same numbers */
		if (dt == VMAT_DT_FP16)
			ra[i] = ((_Float16 *)a)[i] = (_Float16)rnd();
		else
			ra[i] = ((float *)a)[i] = (float)rnd();
	}
	for (size_t i = 0; i < (size_t)k * n; i++) {
		if (dt == VMAT_DT_FP16)
			rb[i] = ((_Float16 *)b)[i] = (_Float16)rnd();
		else
			rb[i] = ((float *)b)[i] = (float)rnd();
	}
	struct vmat_submit s = { VMAT_OP_MATMUL, 0, operand(dt, m, k, a),
	    operand(dt, k, n, b), operand(VMAT_DT_FP32, m, n, c), 0 };
	uint64_t t;
	int32_t st;
	int rc;

	if ((rc = vmat_submit(v, &s, &t)) != 0 ||
	    (rc = vmat_wait(v, t, 10000, &st)) != 0) {
		fprintf(stderr, "vmattest: job: %s\n", strerror(-rc));
		exit(1);
	}
	if (st != 0) {
		fprintf(stderr, "vmattest: job status %d\n", st);
		exit(1);
	}
	for (uint32_t i = 0; i < m; i++)
		for (uint32_t j = 0; j < n; j++) {
			double r = 0;

			for (uint32_t x = 0; x < k; x++)
				r += ra[(size_t)i * k + x] * rb[(size_t)x * n + j];
			if (fabs(r - c[(size_t)i * n + j]) > worst)
				worst = fabs(r - c[(size_t)i * n + j]);
		}
	vmat_free(v, a);
	vmat_free(v, b);
	vmat_free(v, c);
	free(ra);
	free(rb);
	return (worst);
}

int
main(int argc, char **argv)
{
	char err[256];
	struct vmat *v = vmat_open(err, sizeof(err));
	static const uint32_t shapes[][3] = {
		{ 1, 1, 1 }, { 7, 13, 5 }, { 64, 64, 64 }, { 896, 896, 1 },
		{ 300, 517, 33 }, { 1024, 4096, 8 }, { 4096, 128, 4 },
	};
	int bad = 0;

	if (v == NULL) {
		fprintf(stderr, "vmattest: %s\n", err);
		return (1);
	}
	const struct vmat_caps *cp = vmat_caps(v);

	printf("window %zu MB, %zu MB free; host max %ux%ux%u\n",
	    vmat_size(v) >> 20, vmat_free_bytes(v) >> 20, cp->max_m, cp->max_k,
	    cp->max_n);
	for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
		for (uint32_t dt = 0; dt < 2; dt++) {
			uint32_t m = shapes[i][0], k = shapes[i][1], n = shapes[i][2];
			double e = check(v, dt, m, k, n), lim = 1e-5 * k + 1e-5;

			printf("%s %ux%u x %ux%u: worst error %.3g %s\n",
			    dt ? "fp16" : "fp32", m, k, k, n, e,
			    e <= lim ? "ok" : "BAD");
			bad += e > lim;
		}
	/* a job that points outside the window must be refused */
	struct vmat_submit s = { VMAT_OP_MATMUL, 0,
	    operand(0, 2, 2, (void *)8), operand(0, 2, 2, (void *)8),
	    operand(0, 2, 2, (void *)8), 0 };
	uint64_t t;

	printf("outside the window: %s\n", vmat_submit(v, &s, &t) == -EINVAL ?
	    "refused, ok" : "ACCEPTED");
	/* every check gave its memory back, so all of it must be free again */
	if (vmat_free_bytes(v) != vmat_size(v) - (1u << 20)) {
		printf("free list leaked: %zu free\n", vmat_free_bytes(v));
		bad++;
	}

	/* time one size: 896 by 896 times 896 by 1 unless the command line says */
	uint32_t m = argc > 3 ? (uint32_t)atoi(argv[1]) : 896,
	    k = argc > 3 ? (uint32_t)atoi(argv[2]) : 896,
	    n = argc > 3 ? (uint32_t)atoi(argv[3]) : 1;
	int count = argc > 4 ? atoi(argv[4]) : 200;
	_Float16 *a = vmat_alloc(v, (size_t)m * k * 2), *b = vmat_alloc(v, (size_t)k * n * 2);
	float *c[8];

	for (int i = 0; i < 8; i++)
		c[i] = vmat_alloc(v, (size_t)m * n * 4);
	memset(a, 0, (size_t)m * k * 2);
	memset(b, 0, (size_t)k * n * 2);
	for (int depth = 1; depth <= 8; depth *= 8) {
		uint64_t tk[8];
		int32_t st;
		double t0 = now();

		/* keep depth jobs running at once */
		for (int i = 0; i < count; i++) {
			if (i >= depth && vmat_wait(v, tk[i % depth], 10000, &st) != 0)
				return (1);
			s = (struct vmat_submit){ .opcode = VMAT_OP_MATMUL, .flags = 0,
			    .a = operand(1, m, k, a), .b = operand(1, k, n, b),
			    .c = operand(0, m, n, c[i % depth]), .job_id = 0 };
			if (vmat_submit(v, &s, &tk[i % depth]) != 0)
				return (1);
		}
		for (int i = count - depth; i < count; i++)
			if (vmat_wait(v, tk[i % depth], 10000, &st) != 0)
				return (1);
		double dt = (now() - t0) / count;

		printf("%ux%u x %ux%u fp16, A in the window, depth %d: %.3f ms a job\n",
		    m, k, k, n, depth, dt * 1e3);
	}
	vmat_close(v);
	printf("%s\n", bad ? "FAILED" : "all ok");
	return (bad != 0);
}
