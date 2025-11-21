#!/usr/bin/env python3

import os
petsc_hash_pkgs=os.path.join(os.getenv('HOME'),'petsc-hash-pkgs')

if __name__ == '__main__':
  import sys
  import os
  sys.path.insert(0, os.path.abspath('config'))
  import configure
  configure_options = [
    '--package-prefix-hash='+petsc_hash_pkgs,
    #'--with-mpi-dir=/home/users/balay/soft/instinct/gcc-10.2.0/mpich-4.1',
    #'--with-blaslapack-dir=/home/users/balay/soft/instinct/gcc-10.2.0/fblaslapack',
    '--with-make-np=24',
    '--with-make-test-np=8',
    # Due to KK-5.0's limit, hipcc must also be on PATH
    '--with-hipc=/opt/rocm-6.2.4/bin/hipcc',
    '--with-hip-dir=/opt/rocm-6.2.4',
    'COPTFLAGS=-g -O',
    'FOPTFLAGS=-g -O',
    'CXXOPTFLAGS=-g -O',
    'HIPOPTFLAGS=-g -O',
    '--with-cuda=0',
    '--with-hip=1',
    '--with-mpiexec=mpiexec --mca pml ucx',
    '--download-openmpi',
    '--download-ucx',
    '--download-ucx-configure-arguments=CFLAGS=-O2', # to avoid some 'varialbe may be used uninitialized' errors
    '--with-precision=double',
    '--with-clanguage=c',
    '--download-kokkos',
    '--download-kokkos-kernels',
    # '--download-hypre', # does not support complex on the GPU yet
    # '--download-mfem',  # requires hypre
    '--download-magma',
    '--download-metis',
    '--with-strict-petscerrorcode',
    '--with-scalar-type=complex',
    #'--with-coverage',
  ]

  configure.petsc_configure(configure_options)
