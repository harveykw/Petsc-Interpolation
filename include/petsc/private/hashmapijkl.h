#pragma once

#include <petsc/private/hashmap.h>
#include <petsc/private/hashijklkey.h>

#define PetscHashIJKLValEmpty ((PetscHashIJKLVal){-1, -1})

PETSC_HASH_MAP(HMapIJKL, PetscHashIJKLKey, PetscInt, PetscHashIJKLKeyHash, PetscHashIJKLKeyEqual, -1)

PETSC_HASH_MAP(HMapIJKLUnique, PetscHashIJKLKey, PetscHashIJKLVal, PetscHashIJKLKeyHash, PetscHashIJKLKeyEqual, PetscHashIJKLValEmpty)