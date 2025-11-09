!
!
!   This program demonstrates use of PETSc dense matrices.
!
#include <petsc/finclude/petscmat.h>
module ex36fmodule
  use petscmat
  implicit none

  PetscInt, parameter :: n = 4, m = 5
! -----------------------------------------------------------------
!
!  Demo1 -  This subroutine demonstrates the use of PETSc-allocated dense
!  matrix storage.  Here MatDenseGetArray() is used for direct access to the
!  array that stores the dense matrix.
contains
  subroutine Demo1()
    Mat A
    PetscErrorCode ierr
    PetscScalar, pointer :: aa(:, :)

!  Create matrix
    PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, m, n, PETSC_NULL_SCALAR_ARRAY, A, ierr))

!  Access array storage
    PetscCall(MatDenseGetArray(A, aa, ierr))

!  Set matrix values directly
    call FillUpMatrix(m, n, aa)

    PetscCall(MatDenseRestoreArray(A, aa, ierr))

!  Finalize matrix assembly
    PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY, ierr))
    PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY, ierr))

!  View matrix
    PetscCall(MatView(A, PETSC_VIEWER_STDOUT_SELF, ierr))

!  Clean up
    PetscCall(MatDestroy(A, ierr))
  end

! -----------------------------------------------------------------
!
!  Demo2 -  This subroutine demonstrates the use of user-allocated dense
!  matrix storage.
!
  subroutine Demo2()
    PetscErrorCode ierr
    Mat :: A
    PetscScalar, target :: aa(m, n)

!  Create matrix
    PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, m, n, aa, A, ierr))

!  Set matrix values directly
    call FillUpMatrix(m, n, aa)

!  Finalize matrix assembly
    PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY, ierr))
    PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY, ierr))

!  View matrix
    PetscCall(MatView(A, PETSC_VIEWER_STDOUT_SELF, ierr))

    print *, aa
!  Clean up
    PetscCall(MatDestroy(A, ierr))
  end

! -----------------------------------------------------------------

  pure subroutine FillUpMatrix(m, n, X)
    PetscInt, intent(in) :: m, n
    PetscScalar, intent(out) :: X(m, n)
    PetscInt :: i, j

    do j = 1, n
      do i = 1, m
        X(i, j) = 1.0/real(i + j - 1)
      end do
    end do
  end subroutine FillUpMatrix

end module ex36fmodule

program main
  use ex36fmodule
  implicit none

  PetscErrorCode ierr

  PetscCallA(PetscInitialize(ierr))

!  Demo of PETSc-allocated dense matrix storage
  call Demo1()

!  Demo of user-allocated dense matrix storage
  call Demo2()

  PetscCallA(PetscFinalize(ierr))
end program

!/*TEST
!
!   test:
!      nsize: 1
!      output_file: output/ex36f.out
!
!TEST*/
