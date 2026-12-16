# gVMAT

The guest side of VMAT. The g is for guest.

VMAT lets many VMs share the one GPU in the computer they run on, for
compute: CUDA, PyTorch, llama.cpp. There is no passthrough and no vGPU
licence, and the VMs need no NVIDIA driver. This repository is the source
of VMAT's guest library and tools, so you can read it, build it yourself
and check what runs in your VMs.

You need a VM on a VMAT host for it to do anything. VMAT itself is at
https://vmat.dev

## What VMAT does

Measured on our own machines and a beta tester's:

| Test | Result |
| --- | --- |
| llama.cpp, 32B model, one VM vs the host | 40.73 vs 41.52 tok/s (98%) |
| llama.cpp, 8 VMs at once, total | 157 tok/s, against 166 tok/s for 1 VM |
| CUDA programs in a VM | about 95% of native speed |

- **Unchanged programs.** CUDA, cuBLAS, cuDNN, PyTorch and llama.cpp's
  CUDA backend run in Linux VMs as they are. Several VMs can train at once.
- **More than 4 VMs.** Free runs 4 VMs on the GPU at once. Pro runs 8,
  and up to 32 with a larger key.
- **A scheduler.** VMAT decides how VMs share the GPU, the way VLANs share
  a switch, so one VM can't take the card from the rest.
- **A memory cap per VM.** Each VM gets its own share of GPU memory, and a
  program can't allocate past it.
- **VMs kept apart.** A program in one VM can't read, write or be handed
  another VM's GPU memory.
- **Workstation and data-center cards.** Tested on RTX 6000 Ada,
  H100-class cards, and an RTX PRO 6000 Blackwell (96 GB) under Proxmox VE
  9 by a beta tester at KTH.
- **Nothing to patch.** On Proxmox VE, VMAT uses the QEMU that Proxmox
  ships. No custom QEMU build, no undocumented driver interfaces.

Graphics and gaming are not what VMAT is for today; it is built for
compute.

## Price

VMAT Free is $0 for 4 VMs, for good. VMAT Pro is a one-time payment per
host ($99 while early access lasts) with a year of updates; after that,
updates are optional and you keep the last version you had. There is no
subscription. Details at https://vmat.dev

## What is in this repository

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

This project was built by Kyle Crenshaw, a FreeBSD contributor in North
Carolina. It was born out of the idea of giving the FreeBSD OS a virtual
graphics processing unit (GPU). Please send all feedback, and demo requests, to
vmat.dev@gmail.com.
