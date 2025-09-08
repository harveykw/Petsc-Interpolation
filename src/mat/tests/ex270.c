#include <petscsys.h>
#include <petscmat.h>
#include <petscoptions.h>

static const char help[] = "Test MatGetValue/Row for hypre matrix on device\n";

int main(int argc, char **argv)
{
  PetscInt  n = 10;   // elements
  PetscReal L = 10.0; // domain length

  PetscCall(PetscInitialize(&argc, &argv, NULL, help));

  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-L", &L, NULL));

  const PetscInt  N = n + 1; // nodes
  const PetscReal h = L / (PetscReal)n;

  Mat M;
  PetscCall(MatCreate(PETSC_COMM_WORLD, &M));
  PetscCall(MatSetSizes(M, PETSC_DECIDE, PETSC_DECIDE, N, N));
  PetscCall(MatSetType(M, MATAIJ));
  PetscCall(MatSetFromOptions(M));
  // Tridiagonal pattern: up to 3 nnz/row (ends have 2). Use same for on/off diag for simplicity.
  PetscCall(MatSetUp(M));
  PetscCall(MatMPIAIJSetPreallocation(M, 3, NULL, 3, NULL));
  PetscCall(MatSeqAIJSetPreallocation(M, 3, NULL));

  // Ownership range for rows (nodes)
  PetscInt rstart, rend;
  PetscCall(MatGetOwnershipRange(M, &rstart, &rend));

  // Element matrix (scaled)
  const PetscScalar s     = (PetscScalar)(h / 6.0);
  const PetscScalar ae[4] = {2 * s, 1 * s, 1 * s, 2 * s};

  // Assemble by looping over elements that start at locally-owned row i
  PetscInt idx[2];
  for (PetscInt i = PetscMax(rstart, 0); i < PetscMin(rend, n); ++i) {
    idx[0] = i;
    idx[1] = i + 1;
    PetscCall(MatSetValues(M, 2, idx, 2, idx, ae, ADD_VALUES));
  }

  PetscCall(MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY));

  // --- Verification of MatGetRow ------------------------------------------
  {
    const PetscReal tol       = 100 * PETSC_MACHINE_EPSILON; // tight but safe
    PetscBool       global_ok = PETSC_TRUE, ok = PETSC_TRUE;

    for (PetscInt i = rstart; i < rend; ++i) {
      const PetscInt    *cols  = NULL;
      const PetscScalar *vals  = NULL;
      PetscInt           ncols = 0, expected_ncols = 0;
      PetscInt           ecols[3];
      PetscScalar        evals[3];
      PetscReal          max_err = 0.0;

      PetscCall(MatGetRow(M, i, &ncols, &cols, &vals));

      if (i > 0) {
        ecols[expected_ncols] = i - 1;
        evals[expected_ncols] = s;
        ++expected_ncols;
      }
      ecols[expected_ncols] = i;
      evals[expected_ncols] = (i == 0 || i == N - 1) ? (2 * s) : (4 * s); // diag: h/3 at ends, 2h/3 interior
      ++expected_ncols;
      if (i + 1 < N) {
        ecols[expected_ncols] = i + 1;
        evals[expected_ncols] = s;
        ++expected_ncols;
      }

      // Compare counts
      if (ncols != expected_ncols) ok = PETSC_FALSE;

      // Compare values (match by column)
      for (PetscInt k = 0; k < ncols; ++k) {
        PetscInt c = cols[k], pos = -1;
        for (PetscInt t = 0; t < expected_ncols; ++t)
          if (ecols[t] == c) {
            pos = t;
            break;
          }
        if (pos < 0) {
          ok = PETSC_FALSE;
          continue;
        }
        PetscReal err = (PetscReal)PetscAbsScalar(vals[k] - evals[pos]);
        if (err > max_err) max_err = err;
      }

      PetscCall(MatRestoreRow(M, i, &ncols, &cols, &vals));

      if (max_err > tol) ok = PETSC_FALSE;

      // If you want per-row diagnostics, uncomment:
      if (!ok) { PetscCall(PetscPrintf(PETSC_COMM_SELF, "Row %" PetscInt_FMT " mismatch: ncols=%" PetscInt_FMT " (exp %" PetscInt_FMT "), max_err=%g\n", i, ncols, expected_ncols, (double)max_err)); }
    }

    // Global AND across ranks

    PetscCallMPI(MPIU_Allreduce(&ok, &global_ok, 1, MPIU_BOOL, MPI_LAND, PETSC_COMM_WORLD));
    if (global_ok) {
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Mass matrix check: OK (N=%" PetscInt_FMT ", h=%g)\n", N, (double)h));
    } else {
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Mass matrix check: FAILED\n"));
    }
  }
  // --------------------------------------------------------------------------

  PetscCall(MatDestroy(&M));
  PetscCall(PetscFinalize());
  return 0;
}
