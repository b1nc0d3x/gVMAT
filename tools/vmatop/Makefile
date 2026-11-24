# SPDX-License-Identifier: BSD-2-Clause
# vmatop -- operations on VMAT from .npy files (guest side).
CC?=		cc
CFLAGS+=	-std=gnu11 -O2 -Wall -Wextra -I../../sys/dev/vmat -I../vmatprog \
		-I../../libvmat
# libvmat is loaded at run time; on glibc older than 2.34, add -ldl
LDLIBS+=	-lm

all: vmatop

# the program builder is vmatprog's
vmatop: vmatop.c ../vmatprog/vprog_build.c ../vmatprog/vprog_build.h \
	../../sys/dev/vmat/vmat_abi.h ../../sys/dev/vmat/vmat_prog.h
	$(CC) $(CFLAGS) -o $@ vmatop.c ../vmatprog/vprog_build.c $(LDLIBS)

clean:
	rm -f vmatop

.PHONY: all clean
