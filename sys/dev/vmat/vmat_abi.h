/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 *
 * vmat_abi.h: the numbers and structs a program uses to give VMAT a job.
 * The guest and the host both build with this file, so they agree.
 * A job is one matrix multiply, C = A * B. Inputs are fp16 or fp32.
 * The answer is always fp32.
 */
#ifndef _VMAT_ABI_H_
#define _VMAT_ABI_H_

/* Each system keeps the number types and ioctl macros in its own headers. */
#if defined(_KERNEL)
#include <sys/types.h>
#include <sys/ioccom.h>
#elif defined(__KERNEL__)
#include <linux/types.h>
#include <linux/ioctl.h>
#elif defined(_WIN32)
/* Windows has no ioctls. It uses only the structs. */
#include <sys/types.h>
#include <stdint.h>
#undef _IOR
#undef _IOW
#undef _IOWR
#define _IOR(g, n, t)	0
#define _IOW(g, n, t)	0
#define _IOWR(g, n, t)	0
#else
#include <sys/types.h>
#include <sys/ioctl.h>
#include <stdint.h>
#endif

#define VMAT_ABI_VERSION 1u

/* The number type of an input. Sums are always kept in fp32. */
enum vmat_dtype {
	VMAT_DT_FP32 = 0,
	VMAT_DT_FP16 = 1,
	VMAT_DT_INT8 = 2,   /* not used yet */
};

/* What a job does. */
enum vmat_opcode {
	VMAT_OP_MATMUL = 1, /* C = A * B. A is M by K, B is K by N, C is M by N. Rows first. */
	/*
	 * A program: A is the program, B is its input bytes, C is its output bytes.
	 * Each is given as fp32 with 1 row and bytes / 4 columns.
	 * Only for hosts that say they take programs.
	 */
	VMAT_OP_PROGRAM = 2,
};

/* What the host can do. */
struct vmat_caps {
	uint32_t abi_version;   /* must be VMAT_ABI_VERSION */
	uint32_t grid_rows;     /* for information only */
	uint32_t grid_cols;
	uint32_t dtype_mask;    /* bit (1u << type) is set for each input type it takes */
	uint32_t accum_width;   /* bits in a sum: 32 */
	uint32_t max_m, max_n, max_k;
	uint32_t queue_count;
};

/* What the device tells a guest driver: the caps, then flags from the host. */
struct vmat_config {
	struct vmat_caps caps;
	uint32_t host_flags;
};

#define VMAT_HOST_POWEROFF	(1u << 0)	/* the host asks the guest to shut down */

/* One matrix of a job. */
#define VMAT_OPF_HANDLE  (1u << 0)  /* user_ptr is a handle from VMAT_IOC_ALLOC, not an address */

struct vmat_operand {
	uint32_t dtype;     /* enum vmat_dtype */
	uint32_t rows;
	uint32_t cols;
	uint32_t stride;    /* numbers from one row's start to the next, at least cols */
	uint32_t flags;     /* VMAT_OPF_* */
	uint32_t _pad;      /* keeps the layout the same on every machine */
	uint64_t user_ptr;  /* where the numbers are */
	uint64_t bytes;     /* how many bytes they take */
};

/* Start one job. This does not wait for it to end. */
struct vmat_submit {
	uint32_t opcode;    /* enum vmat_opcode */
	uint32_t flags;
	struct vmat_operand a;  /* input */
	struct vmat_operand b;  /* input */
	struct vmat_operand c;  /* output */
	uint64_t job_id;    /* filled in for you: the job's number */
};

/* Wait for a job to end. */
struct vmat_wait {
	uint64_t job_id;     /* the job to wait for */
	int32_t  status;     /* filled in for you: 0 is good, below 0 is an error */
	int32_t  timeout_ms; /* 0 waits for as long as it takes */
};

/* For VMAT_IOC_ALLOC, which only a guest kernel driver has. */
struct vmat_alloc {
	uint64_t user_ptr;  /* the numbers to copy in */
	uint64_t bytes;     /* how many bytes */
	uint64_t handle;    /* filled in for you: not 0 when it worked */
};

/* The structs have the same size on 32-bit and 64-bit machines. */
_Static_assert(sizeof(struct vmat_caps) == 36, "vmat_caps");
_Static_assert(sizeof(struct vmat_config) == 40, "vmat_config");
_Static_assert(sizeof(struct vmat_operand) == 40, "vmat_operand");
_Static_assert(sizeof(struct vmat_submit) == 136, "vmat_submit");
_Static_assert(sizeof(struct vmat_wait) == 16, "vmat_wait");
_Static_assert(sizeof(struct vmat_alloc) == 24, "vmat_alloc");

#define VMAT_IOC_CAPS    _IOR('V', 1, struct vmat_caps)
#define VMAT_IOC_SUBMIT  _IOWR('V', 2, struct vmat_submit)
#define VMAT_IOC_WAIT    _IOWR('V', 3, struct vmat_wait)
#define VMAT_IOC_ALLOC   _IOWR('V', 4, struct vmat_alloc)
#define VMAT_IOC_FREE    _IOW('V', 5, uint64_t)

#endif /* _VMAT_ABI_H_ */
