static char help[] = "Slepc solve on the Pauli-Villars and non Hermitian Domain Wall fermion operator on a 5D lattice.\n\n";

#include <petscdmplex.h>
#include <petscsnes.h>
#include <petscgrid.h>
#ifdef PETSC_HAVE_SLEPC
  #include <slepc.h>
#endif

/* Common operations:

 - View the input \psi as ASCII in lexicographic order: -psi_view
*/
typedef struct {
  PetscBool      usePV; /* Use Pauli-Villars preconditioning */
  char           gridFile[PETSC_MAX_PATH_LEN];
  GRID_LOAD_TYPE gauge_type;// We don't use this
  PetscBool      checkDW;// flag to just run both grid dw and petsc dw and compare the difference
  PetscBool      fixGauge;// flag to run gauge fixing
  PetscInt       Ls; // This needs to be set manually for now becuase I can't get the options to work right from the plex inside the c binding
  Mat            pv; // user context stores the matrix for the pauli villars operator, which has the links in d5 of the identity.
  PetscLogEvent  pvdag;
} AppCtx;

PetscErrorCode ProcessOptions(MPI_Comm comm, AppCtx *options)
{
  PetscFunctionBegin;
  options->usePV              = PETSC_FALSE;
  options->checkDW            = PETSC_TRUE;
  options->fixGauge           = PETSC_FALSE;
  options->Ls                 = 8;

  PetscOptionsBegin(comm, "", "Meshing Problem Options", "DMPLEX");
  PetscCall(PetscOptionsBool("-use_pv", "Use Pauli-Villars preconditioning", "ex3.c", options->usePV, &options->usePV, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-grid_file", options->gridFile, sizeof(options->gridFile), NULL));
  PetscCall(PetscOptionsInt("-Ls", "Number of 5D slices", "ex3.c", options->Ls, &options->Ls, NULL));
  PetscOptionsEnd();

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode CreateMesh(MPI_Comm comm, AppCtx *user, DM *dm)
{
  PetscFunctionBegin;
  PetscCall(DMCreate(comm, dm));
  PetscCall(DMSetType(*dm, DMPLEX));
  PetscCall(DMSetFromOptions(*dm));
  PetscCall(DMSetApplicationContext(*dm, user));
  PetscCall(DMViewFromOptions(*dm, NULL, "-dm_view"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetupDiscretization(DM dm, AppCtx *ctx)
{
  PetscSection s;
  PetscInt     vStart, vEnd, v;

  PetscFunctionBegin;
  PetscCall(PetscSectionCreate(PETSC_COMM_SELF, &s));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(PetscSectionSetChart(s, vStart, vEnd));
  for (v = vStart; v < vEnd; ++v) {
    PetscCall(PetscSectionSetDof(s, v, 12));
    /* TODO Divide the values into fields/components */
  }
  PetscCall(PetscSectionSetUp(s));
  PetscCall(DMSetLocalSection(dm, s));
  PetscCall(PetscSectionDestroy(&s));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetupAuxDiscretization(DM dm, AppCtx *user)
{
  DM           dmAux, coordDM;
  PetscSection s;
  Vec          gauge;
  PetscInt     eStart, eEnd, e;

  PetscFunctionBegin;
  /* MUST call DMGetCoordinateDM() in order to get p4est setup if present */
  PetscCall(DMGetCoordinateDM(dm, &coordDM));
  PetscCall(DMClone(dm, &dmAux));
  PetscCall(DMSetCoordinateDM(dmAux, coordDM));
  PetscCall(PetscSectionCreate(PETSC_COMM_SELF, &s));
  PetscCall(DMPlexGetDepthStratum(dm, 1, &eStart, &eEnd));
  PetscCall(PetscSectionSetChart(s, eStart, eEnd));
  for (e = eStart; e < eEnd; ++e) {
    /* TODO Should we store the whole SU(3) matrix, or the symmetric part? */
    PetscCall(PetscSectionSetDof(s, e, 9));
  }
  PetscCall(PetscSectionSetUp(s));
  PetscCall(DMSetLocalSection(dmAux, s));
  PetscCall(PetscSectionDestroy(&s));
  PetscCall(DMCreateLocalVector(dmAux, &gauge));
  PetscCall(DMDestroy(&dmAux));
  PetscCall(DMSetAuxiliaryVec(dm, NULL, 0, 0, gauge));
  PetscCall(VecDestroy(&gauge));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
 * Code for verifying mesh construction with traversals and vertices.
 */
static PetscErrorCode PrintVertex(DM dm, PetscInt v)
{
  MPI_Comm       comm;
  PetscContainer c;
  PetscInt      *extent;
  PetscInt       dim, cStart, cEnd, sum;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  PetscCall(PetscObjectQuery((PetscObject)dm, "_extent", (PetscObject *)&c));
  PetscCall(PetscContainerGetPointer(c, (void **)&extent));
  sum = 1;
  PetscCall(PetscPrintf(comm, "Vertex %" PetscInt_FMT ":", v));
  for (PetscInt d = 0; d < dim; ++d) {
    PetscCall(PetscPrintf(comm, " %" PetscInt_FMT, (v / sum) % extent[d]));
    if (d < dim) sum *= extent[d];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PrintTraversal(DM dm)
{
  MPI_Comm comm;
  PetscInt vStart, vEnd,vcr;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  for (PetscInt v = vStart; v < vEnd; ++v) {
    const PetscInt *supp;
    PetscInt        Ns;

    PetscCall(DMPlexGetSupportSize(dm, v, &Ns));
    PetscCall(DMPlexGetSupport(dm, v, &supp));
    PetscCall(PrintVertex(dm, v));
    PetscCall(PetscPrintf(comm, "\n"));
    for (PetscInt s = 0; s < Ns; ++s) {
      const PetscInt *cone;

      PetscCall(DMPlexGetCone(dm, supp[s], &cone));
      PetscCall(PetscPrintf(comm, "  Edge %" PetscInt_FMT ": ", supp[s]));
      PetscCall(PrintVertex(dm, cone[0]));
      PetscCall(PetscPrintf(comm, " -- "));
      PetscCall(PrintVertex(dm, cone[1]));
      PetscCall(PetscPrintf(comm, "\n"));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

#include <petsc/private/dmpleximpl.h>

/*
-- From Peter Boyle at https://github.com/paboyle/PETSc-Grid/blob/main/petsc_fermion.h --
*/

// Apply (1 \pm \gamma_\mu)/2
static PetscErrorCode SpinProject(PetscInt mu, PetscBool minus, PetscInt ldx, PetscScalar f[])
{
  const PetscReal   sign   = (minus) ? -1. : 1.;
  const PetscScalar fin[4] = {f[0 * ldx], f[1 * ldx], f[2 * ldx], f[3 * ldx]};

  PetscFunctionBeginHot;
  switch (mu) {
  case 0:
    f[0 * ldx] += sign * PETSC_i * fin[3];
    f[1 * ldx] += sign * PETSC_i * fin[2];
    f[2 * ldx] += sign * -PETSC_i * fin[1];
    f[3 * ldx] += sign * -PETSC_i * fin[0];
    break;
  case 1:
    f[0 * ldx] += -sign * fin[3];
    f[1 * ldx] += sign * fin[2];
    f[2 * ldx] += sign * fin[1];
    f[3 * ldx] += -sign * fin[0];
    break;
  case 2:
    f[0 * ldx] += sign * PETSC_i * fin[2];
    f[1 * ldx] += sign * -PETSC_i * fin[3];
    f[2 * ldx] += sign * -PETSC_i * fin[0];
    f[3 * ldx] += sign * PETSC_i * fin[1];
    break;
  case 3:
    f[0 * ldx] += sign * fin[2];
    f[1 * ldx] += sign * fin[3];
    f[2 * ldx] += sign * fin[0];
    f[3 * ldx] += sign * fin[1];
    break;
  case 4:
    f[0 * ldx] += sign * fin[0];
    f[1 * ldx] += sign * fin[1];
    f[2 * ldx] -= sign * fin[2];
    f[3 * ldx] -= sign * fin[3];
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Direction for gamma %" PetscInt_FMT " not in [0, 5)", mu);
  }
  f[0 * ldx] *= 0.5;
  f[1 * ldx] *= 0.5;
  f[2 * ldx] *= 0.5;
  f[3 * ldx] *= 0.5;
  PetscFunctionReturn(0);
}

static PetscErrorCode DdwfDhop(PetscInt d, PetscBool forward, PetscBool dag, const PetscScalar U[], const PetscScalar psi[], PetscScalar f[])
{
  PetscScalar tmp[12];

  PetscFunctionBeginHot;
  // Apply U
  for (PetscInt beta = 0; beta < 4; ++beta) {
    if (forward) DMPlex_Mult3D_Internal(U, 1, &psi[beta * 3], &tmp[beta * 3]);
    else DMPlex_MultTranspose3D_Internal(U, 1, &psi[beta * 3], &tmp[beta * 3]);
  }
  int       gamma[] = {4, 0, 1, 2, 3};
  PetscBool gforward;
  if (dag) {
    if (forward) gforward = PETSC_FALSE;
    else gforward = PETSC_TRUE;
  } else {
    gforward = forward;
  }
  // Apply (1 \pm \gamma_\mu)/2 to each color for gamma = xyzt
  //  PetscBool gforward = forward;
  for (PetscInt c = 0; c < 3; ++c) PetscCall(SpinProject(gamma[d], gforward, 3, &tmp[c]));
  // Note that we are subtracting this contribution
  for (PetscInt i = 0; i < 12; ++i) f[i] -= tmp[i];
  PetscFunctionReturn(0);
}

/*
 * Applies domain wall operator defined over a 5D plex that has constructed links in L_s
 * without faking replicas. Mass terms are stored in links in d5
 */
static PetscErrorCode DdwfInternal_5DPlex(Mat M, Vec u, Vec f, PetscBool dag)
{
  DM                 dm, dmAux;
  Vec                gauge;
  PetscSection       s, sGauge;
  const PetscScalar *ua;
  PetscScalar       *fa, *link, M5 = 1.8;
  PetscInt           dim, vStart, vEnd;
  AppCtx            *ctx;

  PetscFunctionBeginUser;
  PetscCall(MatGetDM(M, &dm));
  PetscCall(DMGetApplicationContext(dm, &ctx));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetLocalSection(dm, &s));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(VecGetArrayRead(u, &ua));
  PetscCall(VecGetArray(f, &fa));
  PetscCall(DMGetAuxiliaryVec(dm, NULL, 0, 0, &gauge));
  PetscCall(VecGetDM(gauge, &dmAux));
  PetscCall(DMGetLocalSection(dmAux, &sGauge));
  PetscCall(VecGetArray(gauge, &link));
  for (PetscInt v = vStart; v < vEnd; ++v) {
    const PetscInt *supp;
    PetscInt        xdof, xoff;

    DMPlexGetSupport(dm, v, &supp);
    PetscSectionGetDof(s, v, &xdof);
    PetscSectionGetOffset(s, v, &xoff);
    // Diagonal
    for (PetscInt i = 0; i < xdof; ++i) fa[xoff + i] = (5 - M5) * ua[xoff + i];
    for (PetscInt d = 0; d < dim; ++d) {
      const PetscInt *cone;
      PetscInt        yoff, goff;
      // Left action -(1 + \gamma_\mu)/2 \otimes U^\dagger_\mu(y) \delta_{x - \mu,y} \psi(y)
      DMPlexGetCone(dm, supp[2 * d + 0], &cone);
      PetscSectionGetOffset(s, cone[0], &yoff);
      PetscSectionGetOffset(sGauge, supp[2 * d + 0], &goff);
      DdwfDhop(d, PETSC_FALSE, dag, &link[goff], &ua[yoff], &fa[xoff]);
      // Right edge -(1 - \gamma_\mu)/2 \otimes U_\mu(x) \delta_{x + \mu,y} \psi(y)
      DMPlexGetCone(dm, supp[2 * d + 1], &cone);
      PetscSectionGetOffset(s, cone[1], &yoff);
      PetscSectionGetOffset(sGauge, supp[2 * d + 1], &goff);
      DdwfDhop(d, PETSC_TRUE, dag, &link[goff], &ua[yoff], &fa[xoff]);
    }
  }
  PetscCall(VecRestoreArray(f, &fa));
  PetscCall(VecRestoreArray(gauge, &link));
  PetscCall(VecRestoreArrayRead(u, &ua));
  PetscCall(VecViewFromOptions(f, NULL, "-residual_view"));
  PetscFunctionReturn(0);
}

static PetscErrorCode Ddwf_5DPlex(Mat M, Vec u, Vec f){
    return DdwfInternal_5DPlex(M, u, f, PETSC_FALSE);
}

static PetscErrorCode DdwfDag_5DPlex(Mat M, Vec u, Vec f){
    return DdwfInternal_5DPlex(M, u, f, PETSC_TRUE);
}

static PetscErrorCode PrecOp(Mat M, Vec u, Vec f)
{
  Vec     tmp;
  DM      dm;
  AppCtx *user;

  PetscFunctionBegin;

  PetscCall(MatShellGetContext(M, &user));
  PetscCall(MatGetDM(M, &dm));
  PetscCall(DMCreateGlobalVector(dm, &tmp));
  PetscCall(VecZeroEntries(tmp)); // There is no guarantee thise vec is zerod when pulled from the dm
  PetscCall(PetscLogEventBegin(user->pvdag, 0,0,0,0));
  DdwfInternal_5DPlex(M, u, tmp, PETSC_FALSE);
  DdwfInternal_5DPlex(user->pv, tmp, f, PETSC_TRUE);
  PetscCall(PetscLogEventEnd(user->pvdag, 0,0,0,0));
  PetscCall(VecDestroy(&tmp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PrecOpDag(Mat M, Vec u, Vec f)
{
  Vec     tmp;
  DM      dm;
  PetscLogStage stage;
  AppCtx *user;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(M, &user));
  PetscCall(MatGetDM(M, &dm));
  PetscCall(DMCreateGlobalVector(dm, &tmp));
  PetscCall(VecZeroEntries(tmp)); // There is no guarantee thise vec is zerod when pulled from the dm
  DdwfInternal_5DPlex(M, u, tmp, PETSC_TRUE);
  DdwfInternal_5DPlex(user->pv, tmp, f, PETSC_FALSE);
  PetscCall(VecDestroy(&tmp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetUpDW_5DPlex(DM dm, Mat *DWOperator, PetscBool isPV, PetscInt Ls, PetscBool setGauge, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;

  PetscFunctionBegin;
  if (setGauge) PetscCall(PetscSetGauge_Grid5D(dm, GRID_LATTICE_FILE, isPV, Ls, user->fixGauge, NULL, user->gridFile));
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(VecGetLocalSize(u, &locSize));
  PetscCall(MatCreateShell(PETSC_COMM_WORLD, locSize, locSize, PETSC_DECIDE, PETSC_DECIDE, user, DWOperator));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT, (void (*)(void))Ddwf_5DPlex));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT_TRANSPOSE, (void (*)(void))DdwfDag_5DPlex));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetUpPV_5DPlex(DM dm, Mat *DWOperator, PetscBool isPV, PetscInt Ls, PetscBool setGauge, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;

  PetscFunctionBegin;
  if (setGauge) PetscCall(PetscSetGauge_Grid5D(dm, GRID_LATTICE_FILE, isPV, Ls, user->fixGauge, NULL, user->gridFile));
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(VecGetLocalSize(u, &locSize));
  PetscCall(MatCreateShell(PETSC_COMM_WORLD, locSize, locSize, PETSC_DECIDE, PETSC_DECIDE, user, DWOperator));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT, (void (*)(void))PrecOp));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT_TRANSPOSE, (void (*)(void))PrecOpDag));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM          dm, pvdm;
  EPS         eps;
  Mat         M;
  PetscInt    locSize, dim;
  AppCtx      user;
  MPI_Comm    comm;

  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscInitializeGrid(argc, argv));
  PetscCall(SlepcInitialize(&argc, &argv, NULL, help));
  comm = PETSC_COMM_WORLD;
  PetscCall(ProcessOptions(comm, &user));
  PetscCall(CreateMesh(comm, &user, &dm));
  PetscCall(DMSetApplicationContext(dm, &user));
  PetscCall(SetupDiscretization(dm, &user));
  PetscCall(SetupAuxDiscretization(dm, &user));

  PetscCall(DMGetDimension(dm, &dim));

  if (user.usePV){
    PetscCall(DMClone(dm, &pvdm));
    PetscCall(DMCopyDisc(dm, pvdm));
    PetscCall(SetupAuxDiscretization(pvdm, &user));
    // This matrix does not get the PV flag since it will contain the mass terms
    PetscCall(CreateMesh(comm, &user, &pvdm));
    PetscCall(DMSetApplicationContext(pvdm, &user));
    PetscCall(SetupDiscretization(pvdm, &user));
    PetscCall(SetupAuxDiscretization(pvdm, &user));
    // The main difference between SetUpPV and SetUpDW is the operations that we provide
    // to the matshell to perform matmult and matmult transpose. Flag "isPV" is set to false here
    // since this operator will use the DM
    PetscCall(SetUpPV_5DPlex(dm, &M, PETSC_FALSE, user.Ls, PETSC_TRUE, &user));
    PetscCall(MatSetDM(M, dm));
    // The dm/matshell combination that has the identity mass term needs a DM
    // in d5 set with the identity on the edges, so give this the dw operator and
    // Tell it that it is PV
    PetscCall(SetUpDW_5DPlex(pvdm, &user.pv, PETSC_TRUE, user.Ls, PETSC_TRUE, &user));
    PetscCall(MatSetDM(user.pv, pvdm));
  } else{
      PetscCall(SetUpDW_5DPlex(dm, &M, PETSC_FALSE, user.Ls, PETSC_TRUE, &user));
      PetscCall(MatSetDM(M, dm));
      if (user.checkDW) {
        PetscRandom r;
        Vec u, f;

        PetscCall(DMCreateGlobalVector(dm, &u));
        PetscCall(DMCreateGlobalVector(dm, &f));

        PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &r));
        PetscCall(PetscRandomSetType(r, PETSCRAND48));
        PetscCall(VecSetRandom(u, r));
        PetscCall(PetscRandomDestroy(&r));

        PetscCall(PetscCheckDwfWithGrid(dm, M, u, f));

        PetscCall(VecDestroy(&u));
        PetscCall(VecDestroy(&f));
      }
  }
  // Register event for loggin inside the preconditioned operator for independent MatMult countings separate from SLEPc's orthogonalization
  PetscClassId id;
  PetscCall(PetscClassIdRegister("Ddwf", &id));
  PetscCall(PetscLogEventRegister("PvDagDdwf", id, &user.pvdag));
  PetscCall(EPSCreate(comm, &eps));
  PetscCall(EPSSetOperators(eps, M, NULL));
  PetscCall(EPSSetFromOptions(eps));
  PetscCall(EPSSolve(eps));

  PetscInt nconv;

  PetscCall(EPSGetConverged(eps, &nconv));

  for (PetscInt evidx = 0; evidx < nconv; ++evidx){
      PetscScalar real, imaginary;
      PetscCall(EPSGetEigenvalue(eps, evidx, &imaginary, &real));
      PetscPrintf(comm, "Eigenvalue %"PetscInt_FMT": %g + %g i\n", evidx, PetscRealPart(imaginary), PetscImaginaryPart(imaginary));
  }
  if (user.usePV){
    PetscCall(MatDestroy(&user.pv));
    PetscCall(DMDestroy(&pvdm));
  }
  PetscCall(MatDestroy(&M));
  PetscCall(DMDestroy(&dm));
  PetscCall(SlepcFinalize());
  PetscCall(PetscFinalize());

  return 0;
}

/*TEST

build:
    requires: complex slepc
  test:
    suffix: pv_eps_krylovschur
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_view -dm_plex_box_faces 8,8,8,8,8\
    -Ls 8 --grid 8.8.8.8 -grid_file ${GRID_LATTICE_FILE}\
    -run_domain_wall 1 -use_pv\
    -eps_monitor -eps_view -eps_nev 100 -eps_smallest_real

TEST*/
