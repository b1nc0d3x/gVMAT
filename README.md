# gVMAT

The guest side of VMAT. The g is for guest.

VMAT lets VMs share the GPU of the computer they run on. This is the
source of VMAT's guest library and its tools, so you can read it, build
it yourself and check what runs in your VMs. It is the guest side only.

You need a VM on a VMAT host for it to do anything. VMAT itself is at
https://vmat.dev

VMAT started while Kyle Crenshaw was building a virtual GPU driver for
FreeBSD. Today it shares one GPU across many VMs on Proxmox, with bhyve
support on the way.

## What is here

Under the BSD 2-Clause licence:

- `libvmat`, the library a program uses to run work on the host's GPU
- `vmattest`, a small program that checks the library works
- `vmatop`, which runs an operation on your own arrays (NumPy `.npy` files)
- the headers that describe a job and a program

## Build, test, install

Inside the VM, with a C compiler and make:

    cd libvmat
    make
    sudo ./vmattest
    sudo make install

`vmattest` ends with `all ok` when everything passed. Then, if you want
`vmatop`:

    cd ../tools/vmatop
    make
    ./vmatop

`make install` puts the library in /usr/local/lib. VMAT's guest package,
if you have it, keeps its own copy elsewhere. To see which copy programs
use:

    ldconfig -p | grep libvmat.so.1

The first line is the one used. If /usr/local/lib isn't listed at all
(Fedora, RHEL), add it:

    echo /usr/local/lib | sudo tee /etc/ld.so.conf.d/usr-local.conf
    sudo ldconfig

If the package's copy comes first, start your program with
`LD_LIBRARY_PATH=/usr/local/lib` to use the one you built.

`sudo make uninstall` takes it out again. `libvmat/README` has the
details: what to install first and how to use the library in your own
program.

## Files

    libvmat/libvmat.h            the functions a program calls
    libvmat/libvmat.c            the library
    libvmat/vmat_win.h           how the guest and the host talk
    libvmat/vmattest.c           the test program
    libvmat/Makefile             builds and installs it
    sys/dev/vmat/vmat_abi.h      the structs that describe a job
    sys/dev/vmat/vmat_prog.h     the format of a program of several steps
    tools/vmatop/                vmatop and its manual page
    tools/vmatprog/vprog_build.* builds programs for vmatop

## Licence

The BSD 2-Clause licence, in `LICENSE`: you may use, change and share
this code, in source or built form, for anything, keeping the copyright
notice.

Please send all feedback to vmat.dev@gmail.com.
