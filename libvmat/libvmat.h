/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 Kyle Crenshaw <vmat.dev@gmail.com>
 * Licensed under the BSD 2-Clause licence; see libvmat/LICENSE.
 *
 * libvmat: lets a program in a VM run matrix math on the host's GPU.
 * No guest kernel driver is needed.
 * The program gets memory from vmat_alloc(), puts its matrices there,
 * starts a job with vmat_submit() and waits for it with vmat_wait().
 */
#ifndef _LIBVMAT_H_
#define _LIBVMAT_H_

#include <stddef.h>
#include <stdint.h>

#include "../sys/dev/vmat/vmat_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

struct vmat;

/*
 * Find the VMAT device and open it.
 * Returns NULL if it can't, with the reason in err.
 * Only one program in the VM can have it open at a time.
 */
struct vmat	*vmat_open(char *err, size_t errlen);
/* Close it. */
void		 vmat_close(struct vmat *);

/* What the host can do. */
const struct vmat_caps *vmat_caps(const struct vmat *);
/* Extra program steps the host runs: VMAT_WIN_P_* bits from vmat_win.h. */
uint32_t	 vmat_features(const struct vmat *);

/*
 * Get memory for a matrix. Returns NULL when there is no room.
 * The memory starts on a 256-byte boundary and does not move.
 */
void		*vmat_alloc(struct vmat *, size_t bytes);
/* Give memory from vmat_alloc() back. */
void		 vmat_free(struct vmat *, void *);
/* The start and length of the area vmat_alloc() takes memory from. */
void		*vmat_data(const struct vmat *, size_t *len);
/* The size of the window in bytes. */
size_t		 vmat_size(const struct vmat *);
/* How many bytes vmat_alloc() still has to give. */
size_t		 vmat_free_bytes(struct vmat *);

/*
 * Start a job.
 * Every user_ptr in s must point into memory from vmat_alloc().
 * All flags must be 0.
 * Returns 0 and puts a ticket for vmat_wait() in *ticket.
 * Returns -EINVAL for a bad job.
 * Returns -EAGAIN when too many jobs are waiting to be collected.
 */
int		 vmat_submit(struct vmat *, const struct vmat_submit *s,
		    uint64_t *ticket);
/*
 * Wait for a job to end.
 * Returns 0 and puts the job's result in *status. 0 there means it worked.
 * Returns -ETIMEDOUT after timeout_ms. A timeout_ms of 0 waits forever.
 * Returns -EINVAL for a ticket that is not a running job.
 */
int		 vmat_wait(struct vmat *, uint64_t ticket, int timeout_ms,
		    int32_t *status);

#ifdef __cplusplus
}
#endif

#endif /* _LIBVMAT_H_ */
