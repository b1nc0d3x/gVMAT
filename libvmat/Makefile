# SPDX-License-Identifier: BSD-2-Clause
# Builds libvmat and vmattest. Run make inside the VM.
#   make             build everything
#   make install     put it under /usr/local (needs root)
#   make uninstall   take it out again (needs root)
#   make clean       remove what make built
CFLAGS ?= -O2 -g
# WERROR=-Werror makes every warning an error (VMAT's own builds)
CFLAGS += -std=gnu11 -Wall -Wextra $(WERROR) -fPIC -fvisibility=hidden

all: libvmat.so libvmat.a vmattest

libvmat.o: libvmat.c libvmat.h vmat_win.h ../sys/dev/vmat/vmat_abi.h
	$(CC) $(CFLAGS) -c -o $@ libvmat.c

# the library programs load when they run
libvmat.so: libvmat.o
	$(CC) $(CFLAGS) -shared -Wl,-soname,libvmat.so.1 -o $@ libvmat.o -lpthread
	strip --strip-unneeded $@

# the library to build into a program
libvmat.a: libvmat.o
	rm -f $@
	ar rcs $@ libvmat.o

vmattest: vmattest.c libvmat.h libvmat.a
	$(CC) $(CFLAGS) -o $@ vmattest.c libvmat.a -lm -lpthread

# PREFIX is where it goes. DESTDIR is for people making packages.
PREFIX ?= /usr/local
install: libvmat.so vmattest
	install -d $(DESTDIR)$(PREFIX)/lib $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/bin
	install -m 755 libvmat.so $(DESTDIR)$(PREFIX)/lib/libvmat.so.1
	ln -sf libvmat.so.1 $(DESTDIR)$(PREFIX)/lib/libvmat.so
	install -m 644 ../sys/dev/vmat/vmat_abi.h $(DESTDIR)$(PREFIX)/include
	install -m 644 vmat_win.h $(DESTDIR)$(PREFIX)/include
	sed -i.bak 's|"../sys/dev/vmat/vmat_abi.h"|"vmat_abi.h"|' $(DESTDIR)$(PREFIX)/include/vmat_win.h
	rm -f $(DESTDIR)$(PREFIX)/include/vmat_win.h.bak
	sed 's|"../sys/dev/vmat/vmat_abi.h"|"vmat_abi.h"|' libvmat.h > $(DESTDIR)$(PREFIX)/include/libvmat.h
	install -m 755 vmattest $(DESTDIR)$(PREFIX)/bin/vmattest
	-ldconfig

uninstall:
	rm -f $(DESTDIR)$(PREFIX)/lib/libvmat.so.1 $(DESTDIR)$(PREFIX)/lib/libvmat.so
	rm -f $(DESTDIR)$(PREFIX)/include/libvmat.h $(DESTDIR)$(PREFIX)/include/vmat_abi.h
	rm -f $(DESTDIR)$(PREFIX)/include/vmat_win.h $(DESTDIR)$(PREFIX)/bin/vmattest
	-ldconfig

clean:
	rm -f libvmat.o libvmat.so libvmat.a vmattest
