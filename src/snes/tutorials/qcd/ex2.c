static char help[] = "Fermions on a hypercubic lattice.\n\n";

#include <petscdmplex.h>
#include <petscsnes.h>
#include <petscgrid.h>
#ifdef PETSC_HAVE_SLEPC
  #include <slepc.h>
#endif
#include <omp.h>

#define MAX_D5 100
/* Common operations:

 - View the input \psi as ASCII in lexicographic order: -psi_view
*/
// Wilson quark mass
const PetscReal M = -0.92;
//const PetscReal M = 0.1;

static inline void TwoSpinAccumulate(PetscInt, PetscBool, PetscInt, const PetscScalar *, PetscScalar *);
static inline void TwoSpinProject(PetscInt, PetscBool, PetscInt, const PetscScalar *, PetscScalar *);
typedef struct {
  PetscBool      usePV; /* Use Pauli-Villars preconditioning */
  PetscBool      useEPS;
  PetscBool      normalEq;
  PetscBool      coarsen;
  PetscInt       domainWall;
  char           gridFile[PETSC_MAX_PATH_LEN];
  GRID_LOAD_TYPE gauge_type;
  PetscBool      load_sol;
  PetscBool      write_sol;
  PetscBool      solveFineAndCoarse;
  EPS            eps;
  PetscBool      write_eig;
  PetscInt       numEigenVectors;
  PetscBool      testCoarsening;
  PetscBool      coarsenDW;
  PetscReal      shift;
  PetscBool      load_ic;
  PetscBool      write_ic;
  PetscReal      mass;
  PetscBool      DWsqr;
  PetscBool      checkDW;
  PetscBool      runslepc;
  PetscBool      runkrylov;
  PetscBool      fixGauge;
  PetscInt       Ls; // This needs to be set manually for now becuase I can't get the options to work right from the plex inside the c binding
  Mat            pv;
  PetscScalar    *transform;
  PetscBool      coarsen_wilson;
  DM             lsdm[16];
  SNES           snes;
  PetscLogEvent pvdag;
} AppCtx;

PetscErrorCode ProcessOptions(MPI_Comm comm, AppCtx *options)
{
  PetscFunctionBegin;
  options->usePV              = PETSC_FALSE;
  options->useEPS             = PETSC_FALSE;
  options->normalEq           = PETSC_FALSE;
  options->domainWall         = 0;
  options->coarsen            = PETSC_FALSE;
  options->load_sol           = PETSC_FALSE;
  options->write_sol          = PETSC_FALSE;
  options->solveFineAndCoarse = PETSC_FALSE;
  options->write_eig          = PETSC_FALSE;
  options->numEigenVectors    = 4096;
  options->testCoarsening     = PETSC_FALSE;
  options->shift              = 0.01;
  options->write_ic           = PETSC_TRUE;
  options->load_ic            = PETSC_FALSE;
  options->mass               = -0.92;
  options->DWsqr              = PETSC_FALSE;
  options->checkDW            = PETSC_TRUE;
  options->runslepc           = PETSC_FALSE;
  options->runkrylov          = PETSC_TRUE;
  options->fixGauge           = PETSC_FALSE;
  options->coarsenDW          = PETSC_FALSE;
  options->coarsen_wilson     = PETSC_FALSE;
  options->Ls                 = 16;

  PetscOptionsBegin(comm, "", "Meshing Problem Options", "DMPLEX");
  PetscCall(PetscOptionsBool("-coarsen", "flag to set up coarse grid", "ex7.c", options->coarsen, &options->coarsen, NULL));
  PetscCall(PetscOptionsBool("-use_pv", "Use Pauli-Villars preconditioning", "ex7.c", options->usePV, &options->usePV, NULL));
  PetscCall(PetscOptionsBool("-use_eps_eigenvalues", "Solve for eigenvalues and use with the Chebyshev solver", "ex7.c", options->useEPS, &options->useEPS, NULL));
  PetscCall(PetscOptionsBool("-use_normal_equation", "Solve for eigenvalues and use with the Chebyshev solver", "ex7.c", options->normalEq, &options->normalEq, NULL));
  PetscCall(PetscOptionsBool("-check_dwf_with_grid", "Check PETSc operator agreement with GRID", "ex7.c", options->checkDW, &options->checkDW, NULL));
  PetscCall(PetscOptionsBool("-run_slepc_solve", "Run the eigenvalue solver (Takes a long time)", "ex7.c", options->runslepc, &options->runslepc, NULL));
  PetscCall(PetscOptionsBool("-run_krylov_solve", "Run the krylov solver", "ex7.c", options->runkrylov, &options->runkrylov, NULL));
  PetscCall(PetscOptionsBool("-run_gauge_fixer", "Fix to the Landau gauge", "ex7.c", options->fixGauge, &options->fixGauge, NULL));
  PetscCall(PetscOptionsBool("-coarsen_domain_wall", "Coarsen Dw operator", "ex7.c", options->coarsenDW, &options->coarsenDW, NULL));
  PetscCall(PetscOptionsBool("-coarsen_wilson", "Coarsen Dw operator", "ex7.c", options->coarsen_wilson, &options->coarsen_wilson, NULL));
  PetscCall(PetscOptionsBool("-use_fine_and_coarse", "Solve each level individually to get the projected error of the coarse basis", "ex7.c", options->solveFineAndCoarse, &options->solveFineAndCoarse, NULL));
  PetscCall(PetscOptionsBool("-save_eigenbasis", "Save each eigenvector from the EPS", "ex7.c", options->write_eig, &options->write_eig, NULL));
  PetscCall(PetscOptionsBool("-test_coarsening", "Save each eigenvector from the EPS", "ex7.c", options->testCoarsening, &options->testCoarsening, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-grid_file", options->gridFile, sizeof(options->gridFile), NULL));
  PetscCall(PetscOptionsInt("-run_domain_wall", "Run the dw operator", "ex7.c", options->domainWall, &options->domainWall, NULL));
  PetscCall(PetscOptionsInt("-Ls", "Number of 5D slices", "ex7.c", options->Ls, &options->Ls, NULL));
  PetscCall(PetscOptionsBool("-load_sol", "Flag to load a solution from a previous solve.", "ex7.c", options->load_sol, &options->load_sol, NULL));
  PetscCall(PetscOptionsBool("-run_squared_domain_wall", "Use squared operator", "ex7.c", options->DWsqr, &options->DWsqr, NULL));
  PetscCall(PetscOptionsBool("-write_sol", "Flag to write the solution from current solve to disc.", "ex7.c", options->write_sol, &options->write_sol, NULL));
  PetscCall(PetscOptionsBool("-write_ic", "Flag to write the solution from current solve to disc.", "ex7.c", options->write_ic, &options->write_ic, NULL));
  PetscCall(PetscOptionsBool("-load_ic", "Flag to write the solution from current solve to disc.", "ex7.c", options->load_ic, &options->load_ic, NULL));
  PetscCall(PetscOptionsReal("-temperature", "Temperature shift for initial guage field configuration", "ex7.c", options->shift, &options->shift, NULL));
  PetscCall(PetscOptionsReal("-mass", "fermion mass parameter", "ex7.c", options->mass, &options->mass, NULL));
  //PetscCall(PetscOptionsEnum("-grid_load_type", "How to initialize data from grid", NULL, GRID_LOAD_TYPE, (PetscEnum)options->gauge_type, (PetscEnum *)&options->gauge_type, NULL));
  PetscOptionsEnd();
  PetscInt size = 8*8*8*8;
  PetscMalloc1(size*9, &options->transform);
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

// Apply \gamma_\mu
static PetscErrorCode ComputeGamma(PetscInt d, PetscInt ldx, PetscScalar f[])
{
  const PetscScalar fin[4] = {f[0 * ldx], f[1 * ldx], f[2 * ldx], f[3 * ldx]};

  PetscFunctionBeginHot;
  switch (d) {
  case 0:
    f[0 * ldx] = PETSC_i * fin[3];
    f[1 * ldx] = PETSC_i * fin[2];
    f[2 * ldx] = -PETSC_i * fin[1];
    f[3 * ldx] = -PETSC_i * fin[0];
    break;
  case 1:
    f[0 * ldx] = -fin[3];
    f[1 * ldx] = fin[2];
    f[2 * ldx] = fin[1];
    f[3 * ldx] = -fin[0];
    break;
  case 2:
    f[0 * ldx] = PETSC_i * fin[2];
    f[1 * ldx] = -PETSC_i * fin[3];
    f[2 * ldx] = -PETSC_i * fin[0];
    f[3 * ldx] = PETSC_i * fin[1];
    break;
  case 3:
    f[0 * ldx] = fin[2];
    f[1 * ldx] = fin[3];
    f[2 * ldx] = fin[0];
    f[3 * ldx] = fin[1];
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Direction for gamma %" PetscInt_FMT " not in [0, 4)", d);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Apply (1 \pm \gamma_\mu)/2
static inline PetscErrorCode ComputeGammaFactor(PetscInt d, PetscBool forward, PetscInt ldx, PetscScalar f[])
{
  const PetscReal   sign   = forward ? -1. : 1.;
  const PetscScalar fin[4] = {f[0 * ldx], f[1 * ldx], f[2 * ldx], f[3 * ldx]};

  PetscFunctionBeginHot;
  switch (d) {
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
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Direction for gamma %" PetscInt_FMT " not in [0, 4)", d);
  }
  f[0 * ldx] *= 0.5;
  f[1 * ldx] *= 0.5;
  f[2 * ldx] *= 0.5;
  f[3 * ldx] *= 0.5;
  PetscFunctionReturn(PETSC_SUCCESS);
}

#include <petsc/private/dmpleximpl.h>

// ComputeAction() sums the action of 1/2 (1 \pm \gamma_\mu) U \psi into f
static PetscErrorCode ComputeAction(PetscInt d, PetscBool forward, PetscBool dag, const PetscScalar U[], const PetscScalar psi[], PetscScalar f[])
{
  PetscScalar tmp[12], utmp[12];
  PetscBool   gforward;

  PetscFunctionBeginHot;
  if (dag) {
    if (forward) gforward = PETSC_FALSE;
    else gforward = PETSC_TRUE;
  } else {
    gforward = forward;
  }

  for (PetscInt c = 0; c < 3; ++c) TwoSpinProject(d, gforward, 3, &psi[c], &tmp[c]);
  for (PetscInt beta = 0; beta < 4; ++beta) {
    if (forward) DMPlex_Mult3D_Internal(U, 1, &tmp[beta * 3], &utmp[beta * 3]);
    else DMPlex_MultTranspose3D_Internal(U, 1, &tmp[beta * 3], &utmp[beta * 3]);
  }
  for (PetscInt c = 0; c < 3; ++c) TwoSpinAccumulate(d, gforward, 3, &utmp[c], &f[c]);
  PetscFunctionReturn(0);
}

/*
  The assembly loop runs over vertices. Each vertex has 2d edges in its support. The edges are ordered first by the dimension along which they run, and second from smaller to larger index, expect for edges which loop periodically. The vertices on edges are also ordered from smaller to larger index except for periodic edges.
*/
static PetscErrorCode ComputeResidual(Mat F, Vec u, Vec f, PetscBool dag)
{
  DM                 dm, dmAux;
  Vec                gauge;
  PetscSection       s, sGauge;
  const PetscScalar *ua;
  PetscScalar       *fa, *link;
  PetscInt           dim, vStart, vEnd;
  AppCtx            *user;

  PetscFunctionBeginUser;
  PetscCall(MatGetDM(F, &dm));
  PetscCall(DMGetApplicationContext(dm, &user));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetLocalSection(dm, &s));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(VecGetArrayRead(u, &ua));
  PetscCall(VecGetArray(f, &fa));

  PetscCall(DMGetAuxiliaryVec(dm, NULL, 0, 0, &gauge));
  PetscCall(VecViewFromOptions(gauge, NULL, "-residual_gauge_view"));
  PetscCall(VecGetDM(gauge, &dmAux));
  PetscCall(DMGetLocalSection(dmAux, &sGauge));
  PetscCall(VecGetArray(gauge, &link));
  // Loop over y
  for (PetscInt v = vStart; v < vEnd; ++v) {
    const PetscInt *supp;
    PetscInt        xdof, xoff;

    PetscCall(DMPlexGetSupport(dm, v, &supp));
    PetscCall(PetscSectionGetDof(s, v, &xdof));
    PetscCall(PetscSectionGetOffset(s, v, &xoff));
    // Diagonal
    for (PetscInt i = 0; i < xdof; ++i) fa[xoff + i] = (user->mass + 4) * ua[xoff + i];
    // Loop over mu
    for (PetscInt d = 0; d < dim; ++d) {
      const PetscInt *cone;
      PetscInt        yoff, goff;

      // Left action -(1 + \gamma_\mu)/2 \otimes U^\dagger_\mu(y) \delta_{x - \mu,y} \psi(y)
      PetscCall(DMPlexGetCone(dm, supp[2 * d + 0], &cone));
      PetscCall(PetscSectionGetOffset(s, cone[0], &yoff));
      PetscCall(PetscSectionGetOffset(sGauge, supp[2 * d + 0], &goff));
      PetscCall(ComputeAction(d, PETSC_FALSE, dag, &link[goff], &ua[yoff], &fa[xoff]));
      // Right edge -(1 - \gamma_\mu)/2 \otimes U_\mu(x) \delta_{x + \mu,y} \psi(y)
      PetscCall(DMPlexGetCone(dm, supp[2 * d + 1], &cone));
      PetscCall(PetscSectionGetOffset(s, cone[1], &yoff));
      PetscCall(PetscSectionGetOffset(sGauge, supp[2 * d + 1], &goff));
      PetscCall(ComputeAction(d, PETSC_TRUE, dag, &link[goff], &ua[yoff], &fa[xoff]));
    }
  }
  PetscCall(VecRestoreArray(f, &fa));
  PetscCall(VecRestoreArray(gauge, &link));
  PetscCall(VecRestoreArrayRead(u, &ua));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ComputeResidual_Forward(Mat F, Vec u, Vec f)
{
  PetscFunctionBeginUser;
  PetscCall(ComputeResidual(F, u, f, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ComputeResidual_Dagger(Mat F, Vec u, Vec f)
{
  PetscFunctionBeginUser;
  PetscCall(ComputeResidual(F, u, f, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ComputeResidual_SNES(DM dm, Vec u, Vec f, PetscBool dag)
{
  DM                 dmAux;
  Vec                gauge;
  PetscSection       s, sGauge;
  const PetscScalar *ua;
  PetscScalar       *fa, *link;
  PetscInt           dim, vStart, vEnd;
  AppCtx            *user;

  PetscFunctionBeginUser;
  PetscCall(DMGetApplicationContext(dm, &user));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetLocalSection(dm, &s));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(VecGetArrayRead(u, &ua));
  PetscCall(VecGetArray(f, &fa));

  PetscCall(DMGetAuxiliaryVec(dm, NULL, 0, 0, &gauge));
  PetscCall(VecViewFromOptions(gauge, NULL, "-residual_gauge_view"));
  PetscCall(VecGetDM(gauge, &dmAux));
  PetscCall(DMGetLocalSection(dmAux, &sGauge));
  PetscCall(VecGetArray(gauge, &link));
  // Loop over y
  for (PetscInt v = vStart; v < vEnd; ++v) {
    const PetscInt *supp;
    PetscInt        xdof, xoff;

    PetscCall(DMPlexGetSupport(dm, v, &supp));
    PetscCall(PetscSectionGetDof(s, v, &xdof));
    PetscCall(PetscSectionGetOffset(s, v, &xoff));
    // Diagonal
    for (PetscInt i = 0; i < xdof; ++i) fa[xoff + i] = (user->mass + 4) * ua[xoff + i];
    // Loop over mu
    for (PetscInt d = 0; d < dim; ++d) {
      const PetscInt *cone;
      PetscInt        yoff, goff;

      // Left action -(1 + \gamma_\mu)/2 \otimes U^\dagger_\mu(y) \delta_{x - \mu,y} \psi(y)
      PetscCall(DMPlexGetCone(dm, supp[2 * d + 0], &cone));
      PetscCall(PetscSectionGetOffset(s, cone[0], &yoff));
      PetscCall(PetscSectionGetOffset(sGauge, supp[2 * d + 0], &goff));
      PetscCall(ComputeAction(d, PETSC_FALSE, dag, &link[goff], &ua[yoff], &fa[xoff]));
      // Right edge -(1 - \gamma_\mu)/2 \otimes U_\mu(x) \delta_{x + \mu,y} \psi(y)
      PetscCall(DMPlexGetCone(dm, supp[2 * d + 1], &cone));
      PetscCall(PetscSectionGetOffset(s, cone[1], &yoff));
      PetscCall(PetscSectionGetOffset(sGauge, supp[2 * d + 1], &goff));
      PetscCall(ComputeAction(d, PETSC_TRUE, dag, &link[goff], &ua[yoff], &fa[xoff]));
    }
  }
  PetscCall(VecRestoreArray(f, &fa));
  PetscCall(VecRestoreArray(gauge, &link));
  PetscCall(VecRestoreArrayRead(u, &ua));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ComputeResidual_SNESFunction(DM dm, Vec u, Vec f){
    PetscFunctionBeginUser;
    PetscCall(ComputeResidual_SNES(dm, u, f, PETSC_FALSE));
    PetscCall(ComputeResidual_SNES(dm, u, f, PETSC_TRUE));
    PetscFunctionReturn(PETSC_SUCCESS);
}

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

static PetscErrorCode DdwfInternal(Mat M, Vec u, Vec f, PetscBool dag)
{
  DM                 dm, dmAux;
  Vec                gauge;
  PetscSection       s, sGauge;
  const PetscScalar *ua;
  PetscScalar       *fa, *link, M5 = 1.8;
  PetscInt           dim, vStart, vEnd;
  AppCtx            *ctx;
  PetscScalar        idm[9] = {-0.001, 0., 0., 0., -0.001, 0., 0., 0., -0.001};// hard code for now
  PetscScalar        id[9]  = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
  PetscBool          isCoarse;

  PetscFunctionBeginUser;
  PetscCall(MatGetDM(M, &dm));
  PetscCall(DMGetApplicationContext(dm, &ctx));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetLocalSection(dm, &s));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(VecGetArrayRead(u, &ua));
  PetscCall(VecGetArray(f, &fa));
  if (vEnd - vStart == 4096) isCoarse = PETSC_FALSE;
  else isCoarse = PETSC_TRUE;
  PetscCall(DMGetAuxiliaryVec(dm, NULL, 0, 0, &gauge));
  PetscCall(VecGetDM(gauge, &dmAux));
  PetscCall(DMGetLocalSection(dmAux, &sGauge));
  PetscCall(VecGetArray(gauge, &link));
  DM lsdm;
  PetscInt pvs = isCoarse ? 4*4*4*4 : 8*8*8*8;
  PetscInt Ls = ctx->Ls;
  for (PetscInt ls = 0; ls < ctx->Ls; ++ls){
    lsdm = ctx->lsdm[ls];
    PetscInt poff = isCoarse ? 4*4*4*4*12 : 8*8*8*8*12;// x * y * z * t * dofs
    PetscInt lsoff = ls * poff;// offset of current ls plane
    for (PetscInt v = vStart; v < vEnd; ++v) {
      const PetscInt *supp;
      PetscInt        xdof, xoff;
      PetscInt        vme = v - vStart;

      DMPlexGetSupport(dm, v, &supp);
      PetscSectionGetDof(s, v, &xdof);
      PetscSectionGetOffset(s, v, &xoff);
      // Diagonal
      for (PetscInt i = 0; i < xdof; ++i) fa[lsoff + xoff + i] = (5 - M5) * ua[lsoff + xoff + i];

      int i;
      if (ls == Ls - 1) { // There is only the backward direction, non periodic
        DdwfDhop(0, PETSC_TRUE, dag, idm, &ua[xoff], &fa[lsoff+xoff]);
        DdwfDhop(0, PETSC_FALSE, dag, id, &ua[lsoff-poff+xoff], &fa[lsoff+xoff]);
      }
      else if (ls == 0) { // There is only the forward direction, non periodic
          // check forward link for mass term
          DdwfDhop(0, PETSC_TRUE, dag, id, &ua[poff+xoff], &fa[lsoff+xoff]);
          DdwfDhop(0, PETSC_FALSE, dag, idm, &ua[(Ls-1)*poff+xoff], &fa[lsoff+xoff]);
      } else {
          // check backward link for mass term
          i = 5 * ( (ls-1)*pvs + vme );
          int s5 = i / 5;
          int ss = s5 % Ls;
          if (ss == Ls - 1) DdwfDhop(0, PETSC_FALSE, dag, id, &ua[lsoff-poff+xoff], &fa[lsoff+xoff]);
          else DdwfDhop(0, PETSC_FALSE, dag, id, &ua[lsoff-poff+xoff], &fa[lsoff+xoff]);
          // check forward link for mass term
          i = 5 * ( ls*pvs + vme );// the link is stored on this vertex as a forward link in d = 5
          s5 = i / 5;
          ss = s5 % Ls;
          if (ss == Ls - 1) DdwfDhop(0, PETSC_TRUE, dag, id, &ua[lsoff+poff+xoff], &fa[lsoff+xoff]);
          else DdwfDhop(0, PETSC_TRUE, dag, id, &ua[lsoff+poff+xoff], &fa[lsoff+xoff]);
      }
      for (PetscInt d = 0; d < dim; ++d) {
        const PetscInt *cone;
        PetscInt        yoff, goff;

        // Left action -(1 + \gamma_\mu)/2 \otimes U^\dagger_\mu(y) \delta_{x - \mu,y} \psi(y)
        DMPlexGetCone(dm, supp[2 * d + 0], &cone);
        PetscSectionGetOffset(s, cone[0], &yoff);
        PetscSectionGetOffset(sGauge, supp[2 * d + 0], &goff);
        DdwfDhop(d+1, PETSC_FALSE, dag, &link[goff], &ua[lsoff+yoff], &fa[lsoff+xoff]);
        // Right edge -(1 - \gamma_\mu)/2 \otimes U_\mu(x) \delta_{x + \mu,y} \psi(y)
        DMPlexGetCone(dm, supp[2 * d + 1], &cone);
        PetscSectionGetOffset(s, cone[1], &yoff);
        PetscSectionGetOffset(sGauge, supp[2 * d + 1], &goff);
        DdwfDhop(d+1, PETSC_TRUE, dag, &link[goff], &ua[lsoff+yoff], &fa[lsoff+xoff]);
      }
    }
  }
  PetscCall(VecRestoreArray(f, &fa));
  PetscCall(VecRestoreArray(gauge, &link));
  PetscCall(VecRestoreArrayRead(u, &ua));
  PetscCall(VecViewFromOptions(f, NULL, "-residual_view"));
  PetscFunctionReturn(0);
}
static PetscErrorCode Ddwf(Mat M, Vec u, Vec f)
{
  return DdwfInternal(M, u, f, PETSC_FALSE);
}
static PetscErrorCode DdwfDag(Mat M, Vec u, Vec f)
{
  return DdwfInternal(M, u, f, PETSC_TRUE);
}
static PetscErrorCode DdwfDagDdwf(Mat M, Vec u, Vec f)
{
  Vec tmp;
  DM  dm;

  PetscFunctionBegin;
  PetscCall(MatGetDM(M, &dm));
  PetscCall(DMCreateGlobalVector(dm, &tmp));
  PetscCall(VecZeroEntries(tmp)); // There is no guarantee thise vec is zerod when pulled from the dm
  DdwfInternal(M, u, tmp, PETSC_FALSE);
  DdwfInternal(M, tmp, f, PETSC_TRUE);
  PetscCall(VecDestroy(&tmp));
  PetscFunctionReturn(PETSC_SUCCESS);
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

static PetscErrorCode ComputeFFT(Mat FT, PetscInt Nc, Vec x, Vec p)
{
  Vec     *xComp, *pComp, xTmp, pTmp;
  PetscInt n, N;

  PetscFunctionBeginUser;
  PetscCall(PetscMalloc2(Nc, &xComp, Nc, &pComp));
  PetscCall(VecGetLocalSize(x, &n));
  PetscCall(VecGetSize(x, &N));
  for (PetscInt i = 0; i < Nc; ++i) {
    const char *vtype;

    // HACK: Make these from another DM up front
    PetscCall(VecCreate(PetscObjectComm((PetscObject)x), &xComp[i]));
    PetscCall(VecGetType(x, &vtype));
    PetscCall(VecSetType(xComp[i], vtype));
    PetscCall(VecSetSizes(xComp[i], n / Nc, N / Nc));
    PetscCall(VecDuplicate(xComp[i], &pComp[i]));
  }
  PetscCall(MatCreateVecsFFTW(FT, &xTmp, &pTmp, NULL));
  PetscCall(VecStrideGatherAll(x, xComp, INSERT_VALUES));
  for (PetscInt i = 0; i < Nc; ++i) {
    PetscCall(VecScatterPetscToFFTW(FT, xComp[i], xTmp));
    PetscCall(MatMult(FT, xTmp, pTmp));
    PetscCall(VecScatterFFTWToPetsc(FT, pTmp, pComp[i]));
  }
  PetscCall(VecStrideScatterAll(pComp, p, INSERT_VALUES));
  for (PetscInt i = 0; i < Nc; ++i) {
    PetscCall(VecDestroy(&xComp[i]));
    PetscCall(VecDestroy(&pComp[i]));
  }
  PetscCall(VecDestroy(&xTmp));
  PetscCall(VecDestroy(&pTmp));
  PetscCall(PetscFree2(xComp, pComp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Sets each link to be the identity for the free field test
static PetscErrorCode SetGauge_Identity(DM dm)
{
  DM           auxDM;
  Vec          auxVec;
  PetscSection s;
  PetscScalar  id[9] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
  PetscInt     eStart, eEnd;

  PetscFunctionBegin;
  PetscCall(DMGetAuxiliaryVec(dm, NULL, 0, 0, &auxVec));
  PetscCall(VecGetDM(auxVec, &auxDM));
  PetscCall(DMGetLocalSection(auxDM, &s));
  PetscCall(DMPlexGetDepthStratum(dm, 1, &eStart, &eEnd));
  for (PetscInt i = eStart; i < eEnd; ++i) { PetscCall(VecSetValuesSection(auxVec, s, i, id, INSERT_VALUES)); }
  PetscCall(VecViewFromOptions(auxVec, NULL, "-gauge_view"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline void TwoSpinProject(PetscInt mu, PetscBool minus, PetscInt ldx, const PetscScalar f[], PetscScalar o[])
{
  const PetscReal   sign   = (minus) ? -1. : 1.;
  const PetscScalar fin[4] = {f[0 * ldx], f[1 * ldx], f[2 * ldx], f[3 * ldx]};

  //  PetscFunctionBeginHot;
  switch (mu) {
  case 0:
    o[0 * ldx] = fin[0] + sign * PETSC_i * fin[3];
    o[1 * ldx] = fin[1] + sign * PETSC_i * fin[2];
    break;
  case 1:
    o[0 * ldx] = fin[0] - sign * fin[3];
    o[1 * ldx] = fin[1] + sign * fin[2];
    break;
  case 2:
    o[0 * ldx] = fin[0] + sign * PETSC_i * fin[2];
    o[1 * ldx] = fin[1] - sign * PETSC_i * fin[3];
    break;
  case 3:
    o[0 * ldx] = fin[0] + sign * fin[2];
    o[1 * ldx] = fin[1] + sign * fin[3];
    break;
  case 4:
    if (sign == 1) {
      o[0 * ldx] = fin[0];
      o[1 * ldx] = fin[1];
    } else {
      o[0 * ldx] = fin[2];
      o[1 * ldx] = fin[3];
    }
    break;
  default:
    //    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Direction for gamma %" PetscInt_FMT " not in [0, 5)", mu);
    break;
  }
  o[0 * ldx] *= 0.5;
  o[1 * ldx] *= 0.5;
  //  PetscFunctionReturn(0);
}

// Apply (1 \pm \gamma_\mu)/2
static inline void TwoSpinAccumulate(PetscInt mu, PetscBool minus, PetscInt ldx, const PetscScalar f[], PetscScalar p[])
{
  const PetscReal   sign   = (minus) ? -1. : 1.;
  const PetscScalar fin[4] = {f[0 * ldx], f[1 * ldx], f[2 * ldx], f[3 * ldx]};

  switch (mu) {
  case 0:
    p[0 * ldx] -= fin[0];
    p[1 * ldx] -= fin[1];
    p[2 * ldx] += sign * PETSC_i * fin[1];
    p[3 * ldx] += sign * PETSC_i * fin[0];
    break;
  case 1:
    p[0 * ldx] -= fin[0];
    p[1 * ldx] -= fin[1];
    p[2 * ldx] -= sign * fin[1];
    p[3 * ldx] += sign * fin[0];
    break;
  case 2:
    p[0 * ldx] -= fin[0];
    p[1 * ldx] -= fin[1];
    p[2 * ldx] += sign * PETSC_i * fin[0];
    p[3 * ldx] -= sign * PETSC_i * fin[1];
    break;
  case 3:
    p[0 * ldx] -= fin[0];
    p[1 * ldx] -= fin[1];
    p[2 * ldx] -= sign * fin[0];
    p[3 * ldx] -= sign * fin[1];
    break;
  case 4:
    if (sign == 1) {
      p[0 * ldx] += 2 * fin[0]; // Not sure of this 2x
      p[1 * ldx] += 2 * fin[1];
    } else {
      p[2 * ldx] += 2 * fin[0];
      p[3 * ldx] += 2 * fin[1];
    }
    break;
  default:
    //SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Direction for gamma %" PetscInt_FMT " not in [0, 5)", mu);
    break;
  }
}

/*
  Test the action of the Wilson operator in the free field case U = I,

    \eta(x) = D_W(x - y) \psi(y)

  The Wilson operator is a convolution for the free field, so we can check that by the convolution theorem

    \hat\eta(x) = \mathcal{F}(D_W(x - y) \psi(y))
                = \hat D_W(p) \mathcal{F}\psi(p)

  The Fourier series for the Wilson operator is

    M + \sum_\mu 2 \sin^2(p_\mu / 2) + i \gamma_\mu \sin(p_\mu)
*/
#if 0
static PetscErrorCode TestFreeField(DM dm)
{
  PetscSection       s;
  Mat                FT;
  Vec                psi, psiHat;
  Vec                eta, etaHat;
  Vec                DHat; // The product \hat D_w \hat psi
  PetscRandom        r;
  const PetscScalar *psih;
  PetscScalar       *dh;
  PetscReal         *coef, nrm;
  const PetscInt    *extent, Nc = 12;
  PetscInt           dim, V     = 1, vStart, vEnd;
  PetscContainer     c;
  PetscBool          constRhs = PETSC_FALSE;
  PetscMPIInt        size;

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)dm), &size));
  if (size > 1) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-const_rhs", &constRhs, NULL));

  PetscCall(SetGauge_Identity(dm));
  PetscCall(DMGetLocalSection(dm, &s));
  PetscCall(DMGetGlobalVector(dm, &psi));
  PetscCall(PetscObjectSetName((PetscObject)psi, "psi"));
  PetscCall(DMGetGlobalVector(dm, &psiHat));
  PetscCall(PetscObjectSetName((PetscObject)psiHat, "psihat"));
  PetscCall(DMGetGlobalVector(dm, &eta));
  PetscCall(PetscObjectSetName((PetscObject)eta, "eta"));
  PetscCall(DMGetGlobalVector(dm, &etaHat));
  PetscCall(PetscObjectSetName((PetscObject)etaHat, "etahat"));
  PetscCall(DMGetGlobalVector(dm, &DHat));
  PetscCall(PetscObjectSetName((PetscObject)DHat, "Dhat"));
  PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &r));
  PetscCall(PetscRandomSetType(r, PETSCRAND48));
  if (constRhs) PetscCall(VecSet(psi, 1.));
  else PetscCall(VecSetRandom(psi, r));
  PetscCall(PetscRandomDestroy(&r));

  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(PetscObjectQuery((PetscObject)dm, "_extent", (PetscObject *)&c));
  PetscCall(PetscContainerGetPointer(c, (void **)&extent));
  PetscCall(MatCreateFFT(PetscObjectComm((PetscObject)dm), dim, extent, MATFFTW, &FT));

  PetscCall(PetscMalloc1(dim, &coef));
  for (PetscInt d = 0; d < dim; ++d) {
    coef[d] = 2. * PETSC_PI / extent[d];
    V *= extent[d];
  }
  PetscCall(ComputeResidual(dm, psi, eta));
  PetscCall(VecViewFromOptions(psi, NULL, "-psi_view"));
  PetscCall(VecViewFromOptions(eta, NULL, "-eta_view"));
  PetscCall(ComputeFFT(FT, Nc, psi, psiHat));
  PetscCall(VecScale(psiHat, 1. / V));
  PetscCall(ComputeFFT(FT, Nc, eta, etaHat));
  PetscCall(VecScale(etaHat, 1. / V));
  PetscCall(VecGetArrayRead(psiHat, &psih));
  PetscCall(VecGetArray(DHat, &dh));
  for (PetscInt v = vStart; v < vEnd; ++v) {
    PetscScalar tmp[12], tmp1 = 0.;
    PetscInt    dof, off;

    PetscCall(PetscSectionGetDof(s, v, &dof));
    PetscCall(PetscSectionGetOffset(s, v, &off));
    for (PetscInt d = 0, prod = 1; d < dim; prod *= extent[d], ++d) {
      const PetscInt idx = (v / prod) % extent[d];

      tmp1 += 2. * PetscSqr(PetscSinReal(0.5 * coef[d] * idx));
      for (PetscInt i = 0; i < dof; ++i) tmp[i] = PETSC_i * PetscSinReal(coef[d] * idx) * psih[off + i];
      for (PetscInt c = 0; c < 3; ++c) PetscCall(ComputeGamma(d, 3, &tmp[c]));
      for (PetscInt i = 0; i < dof; ++i) dh[off + i] += tmp[i];
    }
    for (PetscInt i = 0; i < dof; ++i) dh[off + i] += (M + tmp1) * psih[off + i];
  }
  PetscCall(VecRestoreArrayRead(psiHat, &psih));
  PetscCall(VecRestoreArray(DHat, &dh));

  {
    Vec     *etaComp, *DComp;
    PetscInt n, N;

    PetscCall(PetscMalloc2(Nc, &etaComp, Nc, &DComp));
    PetscCall(VecGetLocalSize(etaHat, &n));
    PetscCall(VecGetSize(etaHat, &N));
    for (PetscInt i = 0; i < Nc; ++i) {
      const char *vtype;

      // HACK: Make these from another DM up front
      PetscCall(VecCreate(PetscObjectComm((PetscObject)etaHat), &etaComp[i]));
      PetscCall(VecGetType(etaHat, &vtype));
      PetscCall(VecSetType(etaComp[i], vtype));
      PetscCall(VecSetSizes(etaComp[i], n / Nc, N / Nc));
      PetscCall(VecDuplicate(etaComp[i], &DComp[i]));
    }
    PetscCall(VecStrideGatherAll(etaHat, etaComp, INSERT_VALUES));
    PetscCall(VecStrideGatherAll(DHat, DComp, INSERT_VALUES));
    for (PetscInt i = 0; i < Nc; ++i) {
      if (!i) {
        PetscCall(VecViewFromOptions(etaComp[i], NULL, "-etahat_view"));
        PetscCall(VecViewFromOptions(DComp[i], NULL, "-dhat_view"));
      }
      PetscCall(VecAXPY(etaComp[i], -1., DComp[i]));
      PetscCall(VecNorm(etaComp[i], NORM_INFINITY, &nrm));
      PetscCall(PetscPrintf(PETSC_COMM_SELF, "  Slice %" PetscInt_FMT ": %g\n", i, (double)nrm));
    }
    PetscCall(VecStrideScatterAll(etaComp, etaHat, INSERT_VALUES));
    for (PetscInt i = 0; i < Nc; ++i) {
      PetscCall(VecDestroy(&etaComp[i]));
      PetscCall(VecDestroy(&DComp[i]));
    }
    PetscCall(PetscFree2(etaComp, DComp));
    PetscCall(VecNorm(etaHat, NORM_INFINITY, &nrm));
    PetscCheck(nrm < PETSC_SMALL, PetscObjectComm((PetscObject)dm), PETSC_ERR_PLIB, "Free field test failed: %g", (double)nrm);
  }

  PetscCall(PetscFree(coef));
  PetscCall(MatDestroy(&FT));
  PetscCall(DMRestoreGlobalVector(dm, &psi));
  PetscCall(DMRestoreGlobalVector(dm, &psiHat));
  PetscCall(DMRestoreGlobalVector(dm, &eta));
  PetscCall(DMRestoreGlobalVector(dm, &etaHat));
  PetscCall(DMRestoreGlobalVector(dm, &DHat));
  PetscFunctionReturn(PETSC_SUCCESS);
}
#endif

// Restriction operator for the gauge fields. Perform link
// concatenation on the fine space to produce a DM representing
// the coarse space.
static PetscErrorCode RestrictGaugeField(DM fdm, DM cdm)
{
  DM                 fdmAux, cdmAux;
  Vec                fgauge, cgauge;
  PetscSection       fs, fsGauge, cs, csGauge;
  const PetscScalar *ua;
  PetscScalar       *flinks, *clinks;
  PetscInt           dim, vStart, vEnd, shift = 2, cvStart, cvEnd;
  PetscInt           faces[4], nf = 4, nt, nz, ny, nx;
  PetscBool          flg;
  AppCtx            *ctx;

  PetscFunctionBeginUser;
  PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-dm_plex_box_faces", faces, &nf, &flg));
  nx = faces[0];
  ny = faces[1];
  nz = faces[2];
  nt = faces[3]; //TODO: Get from DM for generalization and >2 levels
  PetscCall(DMGetApplicationContext(fdm, &ctx));
  PetscCall(DMGetDimension(fdm, &dim));
  //PetscCall(DMGetLocalSection(fdm, &s));
  PetscCall(DMPlexGetDepthStratum(fdm, 0, &vStart, &vEnd));
  PetscCall(DMPlexGetDepthStratum(cdm, 0, &cvStart, &cvEnd));

  PetscCall(DMGetAuxiliaryVec(fdm, NULL, 0, 0, &fgauge));
  PetscCall(VecGetDM(fgauge, &fdmAux));
  PetscCall(DMGetAuxiliaryVec(cdm, NULL, 0, 0, &cgauge));
  PetscCall(VecGetDM(cgauge, &cdmAux));
  PetscCall(DMGetLocalSection(fdmAux, &fsGauge));
  PetscCall(DMGetLocalSection(cdmAux, &csGauge));
  // get the links
  PetscCall(VecGetArray(fgauge, &flinks));
  PetscCall(VecGetArray(cgauge, &clinks));
  // Start at vStart, loop over the vertices and get the right edges
  // of the neighboring vertices, concatinate. Doing right edges in
  // all dimensions avoids double counting vertices. Offset into
  // depth computed from dimensions t, z, y, x
  //
  // TODO: Fix for parallel
  // TODO: Rewrite to leverage ordering of the supports to make it simpler
  PetscInt cv = cvStart;
  for (PetscInt t = 0; t < nt; t += 2) {
    for (PetscInt z = 0; z < nz; z += 2) {
      for (PetscInt y = 0; y < ny; y += 2) {
        for (PetscInt x = 0; x < nx; x += 2, cv++) {
          const PetscInt *supp, *cSupp;
          PetscInt        xdof, xoff;
          PetscInt        toff, zoff, yoff, v;

          toff = t * nx * ny * nz;
          zoff = z * nx * ny;
          yoff = y * nx;
          v    = vStart + toff + zoff + yoff + x; //gross
          PetscCall(DMPlexGetSupport(fdm, v, &supp));
          PetscCall(DMPlexGetSupport(cdm, cv, &cSupp));
          // Loop over each dimension for right edges
          for (PetscInt d = 0; d < dim; ++d) {
            const PetscInt *cone, *cone2, *suppsupp, *cSupp;
            PetscInt        yoff, rgoff, rrgoff, gdoff, coff;

            // Right edges
            PetscCall(PetscSectionGetOffset(fsGauge, supp[2 * d + 1], &rgoff));
            // get the support of the support for the second edge in d dimension
            // this may need to come from cone
            PetscCall(DMPlexGetCone(fdm, supp[2 * d + 1], &cone2));
            PetscCall(DMPlexGetSupport(fdm, cone2[1], &suppsupp));

            PetscCall(DMPlexGetSupport(cdm, cv, &cSupp));
            PetscCall(PetscSectionGetOffset(csGauge, cSupp[2 * d + 1], &coff));

            PetscCall(PetscSectionGetOffset(fsGauge, suppsupp[2 * d + 1], &rrgoff));
            PetscCall(PetscSectionGetDof(fsGauge, suppsupp[2 * d + 1], &gdoff));
            DMPlex_MatMult3D_Internal(&flinks[rgoff], 3, 3, &flinks[rrgoff], &clinks[coff]);
          }
        }
      }
    }
  }
  PetscCall(VecRestoreArray(fgauge, &flinks));
  PetscCall(VecRestoreArray(cgauge, &clinks));
  PetscCall(VecViewFromOptions(cgauge, NULL, "-coarse_gauge_view"));
  PetscFunctionReturn(0);
}

/*
 * Gets the offset of the points on the forward hypercube of the starting vertex v
 *
 */
static PetscErrorCode DMPlexGetHypercubicTraversal(DM plex, PetscSection s, PetscInt v, PetscInt points[]){
    const PetscInt *cone;
    const PetscInt *supp;

    PetscFunctionBeginUser;
    PetscCall(DMPlexGetSupport(plex, v, &supp));
    points[0] = v;
    PetscCall(DMPlexGetCone(plex, supp[2 * 0 + 1], &cone));// d = 0 had right most entry.
    // Get the square, then iterate in 3d to get the cube, repeat in d4 for hypercube
    points[1] = cone[1];
    PetscCall(DMPlexGetSupport(plex, cone[1], &supp));
    PetscCall(DMPlexGetCone(plex, supp[2 * 1 + 1], &cone));// right, then up
    points[2] = cone[1];
    PetscCall(DMPlexGetSupport(plex, v, &supp));
    PetscCall(DMPlexGetCone(plex, supp[2 * 1 + 1], &cone));// up
    points[3] = cone[1];
    // Iterate getting forward in dim = 3 and dim = 4 per point to construct the hypercube
    for (PetscInt i = 0; i < 4; ++i){
      PetscCall(DMPlexGetSupport(plex, points[i], &supp));
      PetscCall(DMPlexGetCone(plex, supp[2 * 2 + 1], &cone));// right, up, left
      points[i+4] = cone[1];
    }
    for (PetscInt i = 0; i < 8; ++i){
      PetscCall(DMPlexGetSupport(plex, points[i], &supp));
      PetscCall(DMPlexGetCone(plex, supp[2 * 3 + 1], &cone));// right, up, left
      points[i+8] = cone[1];
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

// Matrix free multiplication routine to give to MatShell representing
// Injection or Full weight restriction. The fine solution is passed in
// as u to output v as the coarse solution. M must have the fine (non-
// auxiliar) DM
static PetscErrorCode RestrictSolution_GaugeTransform(Mat M, Vec u, Vec c)
{
  DM                 fdm, cdm;
  const PetscScalar *ua;
  PetscScalar       *ca;
  PetscInt           faces[5], nf = 4, nt, nz, ny, nx, ns;
  PetscInt           cvStart, cvEnd, vStart, vEnd, v, cv;
  PetscInt           dim;
  PetscBool          flg;
  PetscSection       s, cs;
  AppCtx            *user;

  PetscFunctionBegin;
  PetscCall(MatGetDM(M, &fdm));
  PetscCall(DMGetDimension(fdm, &dim));
  PetscCall(DMGetApplicationContext(fdm, &user));
  nf = dim;
  PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-dm_plex_box_faces", faces, &nf, &flg));
  nx = faces[0];
  ny = faces[1];
  nz = faces[2]; //TODO: Get from DM extent for generalization and >2 levels
  nt = faces[3];
  //PetscCall(VecGetDM(c, &cdm));
  PetscCall(DMGetCoarseDM(fdm, &cdm));
  // make sure its empty
  PetscCall(VecZeroEntries(c));
  PetscCall(DMGetLocalSection(fdm, &s));
  PetscCall(DMGetLocalSection(cdm, &cs));
  PetscCall(DMPlexGetDepthStratum(fdm, 0, &vStart, &vEnd));
  PetscCall(DMPlexGetDepthStratum(cdm, 0, &cvStart, &cvEnd));

  PetscCall(VecGetArrayRead(u, &ua));
  PetscCall(VecGetArray(c, &ca));
  PetscInt size = 8*8*8*8;
  // loop over vertices on the fine grid and get their associated
  // fermion field values
  PetscInt Ls = user->domainWall ? user->Ls : 1;
  PetscPrintf(PETSC_COMM_WORLD, "Coarsening ls %" PetscInt_FMT" \n", Ls);
  for (PetscInt s5 = 0; s5 < Ls; ++s5){
    cv = cvStart;
    for (PetscInt t = 0; t < nt; t += 2) {
      for (PetscInt z = 0; z < nz; z += 2) {
        for (PetscInt y = 0; y < ny; y += 2) {
          for (PetscInt x = 0; x < nx; x += 2, cv++) {
            const PetscInt *cone;
            const PetscInt *supp;
            PetscInt        uoff, goff, xdof, toff, zoff, yoff, xoff, coff;
            PetscInt        s5offset = nx * ny * nz * nt * 12;
            PetscInt        s5coffset = nx/2 * ny/2 * nz/2 * nt/2 *12;// *12 for dofs I think?

            toff = t * nx * ny * nz;
            zoff = z * nx * ny;
            yoff = y * nx;
            v    = vStart + toff + zoff + yoff + x;
            PetscInt points[16];// The points in the block
            PetscCall(DMPlexGetHypercubicTraversal(fdm, s, v, points));
            PetscCall(PetscSectionGetOffset(s, v, &uoff));
            PetscCall(PetscSectionGetDof(s, v, &xdof));
            PetscCall(PetscSectionGetOffset(cs, cv, &coff));
            for (PetscInt point = 0; point < 16; ++point){
                PetscInt uofff;
                if (point == 0) {

                  for (PetscInt dof = 0; dof < xdof; ++dof) ca[s5*s5coffset + coff + dof] = 1.0/16. *  ua[s5*s5offset + uoff + dof];
                  continue;
                }
                PetscScalar prodsm[12], prodsn[12];
                // Right vertex
                PetscCall(PetscSectionGetOffset(s, points[point], &uofff));
                DMPlex_MultTranspose3D_Internal(&user->transform[uofff/12 * 9], 1, &ua[s5*s5offset+uofff+0], &prodsm[0]);
                DMPlex_MultTranspose3D_Internal(&user->transform[uofff/12 * 9], 1, &ua[s5*s5offset+uofff+3], &prodsm[3]);
                DMPlex_MultTranspose3D_Internal(&user->transform[uofff/12 * 9], 1, &ua[s5*s5offset+uofff+6], &prodsm[6]);
                DMPlex_MultTranspose3D_Internal(&user->transform[uofff/12 * 9], 1, &ua[s5*s5offset+uofff+9], &prodsm[9]);
                // g\dag (n)g(m)psi(m)
                DMPlex_Mult3D_Internal(&user->transform[uoff/12  * 9], 1, &prodsm[0], &prodsn[0]);
                DMPlex_Mult3D_Internal(&user->transform[uoff/12  * 9], 1, &prodsm[3], &prodsn[3]);
                DMPlex_Mult3D_Internal(&user->transform[uoff/12  * 9], 1, &prodsm[6], &prodsn[6]);
                DMPlex_Mult3D_Internal(&user->transform[uoff/12  * 9], 1, &prodsm[9], &prodsn[9]);
                for (PetscInt dof = 0; dof < xdof; ++dof) {
                    ca[s5coffset * s5 + coff + dof] += 1.0/16. * (prodsn[dof]);
                }
            }
          }
        }
      }
    }
  }
  PetscCall(VecRestoreArray(c, &ca));
  PetscCall(VecRestoreArrayRead(u, &ua));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Matrix free multiplication routine to give to MatShell representing
// Injection or Full weight restriction. The fine solution is passed in
// as u to output v as the coarse solution. M must have the fine (non-
// auxiliar) DM
static PetscErrorCode Interpolation_GaugeTransform(Mat M, Vec c, Vec u)
{
    DM                 fdm, cdm;
    const PetscScalar *ca;
    PetscScalar       *ua;
    PetscInt           faces[4], nf = 4, nt, nz, ny, nx, ns;
    PetscInt           cvStart, cvEnd, vStart, vEnd, v, cv;
    PetscInt           dim;
    PetscBool          flg;
    PetscSection       s, cs;
    AppCtx            *user;
    PetscReal          coefficients[16] = {1.0, 0.5, 0.25, 0.5,  0.5, 0.25, 0.125, 0.25,  0.5, 0.25, 0.125, 0.25, 0.25, 0.125, 0.0625, 0.125};

    PetscFunctionBegin;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-dm_plex_box_faces", faces, &nf, &flg));
    nx = faces[0];
    ny = faces[1];
    nz = faces[2];
    nt = faces[3]; //TODO: Get from DM for generalization and >2 levels
    PetscCall(MatGetDM(M, &fdm));
    //PetscCall(VecGetDM(c, &cdm));
    PetscCall(DMGetCoarseDM(fdm, &cdm));
    // make sure its empty
    PetscCall(VecZeroEntries(u));
    PetscCall(DMGetDimension(fdm, &dim));
    PetscCall(DMGetLocalSection(fdm, &s));
    PetscCall(DMGetApplicationContext(fdm, &user));
    PetscCall(DMGetLocalSection(cdm, &cs));
    PetscCall(DMPlexGetDepthStratum(fdm, 0, &vStart, &vEnd));
    PetscCall(DMPlexGetDepthStratum(cdm, 0, &cvStart, &cvEnd));
    PetscCall(VecGetArray(u, &ua));
    PetscCall(VecGetArrayRead(c, &ca));
    PetscInt size = 8*8*8*8;
    // loop over vertices on the fine grid and get their associated
    // fermion field values
    PetscInt Ls = user->domainWall ? user->Ls : 1;
    for (PetscInt s5 = 0; s5 < Ls; ++s5){
      cv = cvStart;
      for (PetscInt t = 0; t < nt; t += 2) {
        for (PetscInt z = 0; z < nz; z += 2) {
          for (PetscInt y = 0; y < ny; y += 2) {
            for (PetscInt x = 0; x < nx; x += 2, ++cv) {
              const PetscInt *cone;
              const PetscInt *supp;
              PetscInt        uoff, goff, xdof, toff, zoff, yoff, xoff, coff;

              PetscInt        s5offset = nx * ny * nz * nt * 12;
              PetscInt        s5coffset = nx/2 * ny/2 * nz/2 * nt/2 * 12;// *12 for the dofs that aren't accounted for in s5 offset.

              toff = t * nx * ny * nz;
              zoff = z * nx * ny;
              yoff = y * nx;
              v    = vStart + toff + zoff + yoff + x;

              PetscInt points[16];// The points in the block
              PetscCall(DMPlexGetHypercubicTraversal(fdm, s, v, points));
              PetscCall(PetscSectionGetOffset(s, v, &uoff));
              PetscCall(PetscSectionGetOffset(cs, cv, &coff));
              PetscCall(PetscSectionGetDof(s, v, &xdof));
              for (PetscInt point = 0; point < 16; ++point){
                PetscInt uofff;
                if (point == 0) {
                  for (PetscInt dof = 0; dof < xdof; ++dof) ua[s5*s5offset + uoff + dof] = .5 * coefficients[point]*ca[s5*s5coffset + coff + dof];//unitary
                  continue;
                }
                PetscScalar prodsm[12], prodsn[12];

                // Get the offset of the fine point
                PetscCall(PetscSectionGetOffset(s, points[point], &uofff));
                PetscCall(PetscSectionGetOffset(cs, cv, &coff));
                // g\dag (n) psi(n)
                DMPlex_MultTranspose3D_Internal(&user->transform[uoff/12  * 9], 1, &ca[s5*s5coffset + coff + 0], &prodsn[0]);
                DMPlex_MultTranspose3D_Internal(&user->transform[uoff/12  * 9], 1, &ca[s5*s5coffset + coff + 3], &prodsn[3]);
                DMPlex_MultTranspose3D_Internal(&user->transform[uoff/12  * 9], 1, &ca[s5*s5coffset + coff + 6], &prodsn[6]);
                DMPlex_MultTranspose3D_Internal(&user->transform[uoff/12  * 9], 1, &ca[s5*s5coffset + coff + 9], &prodsn[9]);
                // g(m)
                DMPlex_Mult3D_Internal(&user->transform[uofff/12  * 9], 1, &prodsn[0], &prodsm[0]);
                DMPlex_Mult3D_Internal(&user->transform[uofff/12  * 9], 1, &prodsn[3], &prodsm[3]);
                DMPlex_Mult3D_Internal(&user->transform[uofff/12  * 9], 1, &prodsn[6], &prodsm[6]);
                DMPlex_Mult3D_Internal(&user->transform[uofff/12  * 9], 1, &prodsn[9], &prodsm[9]);
                for (PetscInt dof = 0; dof < xdof; ++dof) ua[s5*s5offset + uofff + dof] += .5 * coefficients[point] * prodsm[dof];//offset of the fine vertex on the hypercube
              }
            }
          }
        }
      }
    }
    PetscCall(VecRestoreArrayRead(c, &ca));
    PetscCall(VecRestoreArray(u, &ua));
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetupRestriction(DM dm, Mat *RestrictionOperator, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;

  PetscFunctionBegin;
  PetscCall(DMCreateLocalVector(dm, &u));
  // Configure the matshell to represent the operator, this probably doesn't change much
  PetscCall(VecGetLocalSize(u, &locSize)); //reduction of size is 1/2^dim
  PetscCall(MatCreateShell(PETSC_COMM_WORLD, locSize*user->Ls / 16, locSize*user->Ls, PETSC_DECIDE, PETSC_DECIDE, user, RestrictionOperator));
  PetscCall(MatShellSetOperation(*RestrictionOperator, MATOP_MULT, (void (*)(void))RestrictSolution_GaugeTransform));
  PetscCall(MatShellSetOperation(*RestrictionOperator, MATOP_MULT_TRANSPOSE, (void (*)(void))Interpolation_GaugeTransform));
  PetscCall(MatSetDM(*RestrictionOperator, dm));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetUpDW(DM dm, Mat *DWOperator, PetscBool isPV, PetscInt Ls, PetscBool setGauge, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;

  PetscFunctionBegin;
  if (setGauge) PetscCall(PetscSetGauge_Grid(dm, GRID_LATTICE_FILE, isPV, Ls, user->fixGauge, user->transform, user->gridFile));
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(VecGetLocalSize(u, &locSize));
  PetscCall(MatCreateShell(PETSC_COMM_WORLD, locSize*user->Ls, locSize*user->Ls, PETSC_DECIDE, PETSC_DECIDE, user, DWOperator));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT, (void (*)(void))Ddwf));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT_TRANSPOSE, (void (*)(void))DdwfDag));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetUpDW_5DPlex(DM dm, Mat *DWOperator, PetscBool isPV, PetscInt Ls, PetscBool setGauge, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;

  PetscFunctionBegin;
  if (setGauge) PetscCall(PetscSetGauge_Grid5D(dm, GRID_LATTICE_FILE, isPV, Ls, user->fixGauge, user->transform, user->gridFile));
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
  if (setGauge) PetscCall(PetscSetGauge_Grid5D(dm, GRID_LATTICE_FILE, isPV, Ls, user->fixGauge, user->transform, user->gridFile));
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(VecGetLocalSize(u, &locSize));
  PetscCall(MatCreateShell(PETSC_COMM_WORLD, locSize, locSize, PETSC_DECIDE, PETSC_DECIDE, user, DWOperator));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT, (void (*)(void))PrecOp));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT_TRANSPOSE, (void (*)(void))PrecOpDag));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetUpSqrDW(DM dm, Mat *DWOperator, PetscInt Ls, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;

  PetscFunctionBegin;
  PetscCall(PetscSetGauge_Grid5D(dm, GRID_LATTICE_FILE, PETSC_FALSE, Ls, user->fixGauge, user->transform, user->gridFile));
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(VecGetLocalSize(u, &locSize));
  PetscCall(MatCreateShell(PETSC_COMM_WORLD, locSize, locSize, PETSC_DECIDE, PETSC_DECIDE, user, DWOperator));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT, (void (*)(void))DdwfDagDdwf));
  PetscCall(MatShellSetOperation(*DWOperator, MATOP_MULT_TRANSPOSE, (void (*)(void))DdwfDagDdwf));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetupWilson(DM dm, PetscBool setGauge, Mat *WilsonOperator, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;
  PetscBool isPV = PETSC_FALSE;
  PetscInt Ls;
  PetscFunctionBegin;
  PetscCall(PetscSetGauge_Grid(dm, GRID_LATTICE_FILE, isPV, Ls, user->fixGauge, user->transform, user->gridFile));
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(VecGetLocalSize(u, &locSize));
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(MatCreateShell(PETSC_COMM_WORLD, locSize, locSize, PETSC_DECIDE, PETSC_DECIDE, user, WilsonOperator));
  PetscCall(MatShellSetOperation(*WilsonOperator, MATOP_MULT, (void (*)(void))ComputeResidual_Forward));
  PetscCall(MatShellSetOperation(*WilsonOperator, MATOP_MULT_TRANSPOSE, (void (*)(void))ComputeResidual_Dagger));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// hacky, get and configure from the fine DM upfront
// but calling sequence gets long
static PetscErrorCode SetupCoarseSpace(MPI_Comm comm, DM *cdm, AppCtx *user)
{
  PetscFunctionBegin;
  PetscCall(DMCreate(comm, cdm));
  PetscCall(DMSetType(*cdm, DMPLEX));
  PetscCall(DMSetOptionsPrefix(*cdm, "coarse_"));
  PetscCall(DMSetFromOptions(*cdm));
  PetscCall(DMSetApplicationContext(*cdm, user));
  PetscCall(DMViewFromOptions(*cdm, NULL, "-dm_view"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SolveFineAndCoarse(MPI_Comm comm, DM dm, Mat M, Mat MC, Mat R, AppCtx *user)
{
  PetscScalar min, max;
  KSP         ksp; // Linear solver
  PC          pc;
  Mat         NE; // matrix for the normal equations
  Vec         u, f, uhat;
  PetscRandom r;

  PetscFunctionBegin;
  PetscCall(DMGetLocalVector(dm, &u));
  PetscCall(DMGetLocalVector(dm, &f));

  PetscCall(VecCreate(comm, &u));
  PetscCall(VecSetType(u, VECMPI));
  PetscCall(VecSetSizes(u, 8*8*8*8*8*12, PETSC_DECIDE));
  PetscCall(VecDuplicate(u, &f));

  PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &r));
  PetscCall(PetscRandomSetType(r, PETSCRAND48));
  PetscCall(VecSetRandom(u, r));
  PetscCall(PetscRandomDestroy(&r));
  PetscCall(VecZeroEntries(f));


  PetscCall(VecViewFromOptions(u, NULL, "-ic_view"));

  // solve the fine system alone all the way, down to machine precision if possible (most likely a few thousand iterates if you're patient enough)
  // then use that to compute the error
  {
    KSP kspFine;

    PetscCall(KSPCreate(comm, &kspFine));
    PetscCall(KSPSetOperators(kspFine, M, M));
    PetscCall(KSPSetOptionsPrefix(kspFine, "ksp_fine_"));
    PetscCall(KSPSetFromOptions(kspFine));
    PetscCall(KSPSetApplicationContext(kspFine, user));
    PetscCall(KSPSolve(kspFine, u, f));
    if (user->write_sol) {
      PetscViewer viewer;

      PetscCall(PetscViewerBinaryOpen(comm, "solution.dat", FILE_MODE_WRITE, &viewer));
      PetscCall(VecView(f, viewer));
      PetscCall(PetscViewerDestroy(&viewer));
    }
    PetscCall(KSPDestroy(&kspFine));
  }

  // solve the coarse system alone all the way down now,
  // project back to the fine space, compare the error.
  Vec fCProj;
  PetscCall(VecCreate(comm, &fCProj));
  PetscCall(VecSetType(fCProj, VECMPI));
  PetscCall(VecSetSizes(fCProj, 8*8*8*8*8*12, PETSC_DECIDE));
//  PetscCall(DMGetLocalVector(dm, &fCProj));
  {
    KSP kspCoarse;
    DM  cdm;
    Vec phiCoarse, fCoarse;

    PetscCall(DMGetCoarseDM(dm, &cdm));
    PetscCall(VecCreate(comm, &phiCoarse));
    PetscCall(VecSetType(phiCoarse, VECMPI));
    PetscCall(VecSetSizes(phiCoarse, 4*4*4*4*8*12, PETSC_DECIDE));
    PetscCall(VecDuplicate(phiCoarse, &fCoarse));

    //PetscCall(DMGetLocalVector(cdm, &phiCoarse)); //Get vectors conforming to coarse space dofs
    //PetscCall(DMGetLocalVector(cdm, &fCoarse));
    PetscCall(KSPCreate(comm, &kspCoarse));
    PetscCall(KSPSetOperators(kspCoarse, MC, MC));
    PetscCall(KSPSetOptionsPrefix(kspCoarse, "ksp_coarse_"));
    PetscCall(KSPSetFromOptions(kspCoarse));
    PetscCall(KSPSetApplicationContext(kspCoarse, user));
    PetscCall(MatMult(R, u, phiCoarse));
    //PetscCall(VecCopy(phiCoarse, fCoarse));
    PetscCall(VecViewFromOptions(phiCoarse, NULL, "-coarse_basis_vec_view"));
    //PetscCall(KSPSetInitialGuessNonzero(kspCoarse, PETSC_TRUE));
    PetscCall(KSPSolve(kspCoarse, phiCoarse, fCoarse)); // solve all the way down
    // project back to the fine space w/ R^T
    PetscCall(MatMultTranspose(R, fCoarse, fCProj)); // run fine solver
    PetscCall(VecViewFromOptions(phiCoarse, NULL, "-prolonged_basis_vec_view"));
  }
  #if 1
  {
    KSP kspProlonged;

    PetscCall(KSPCreate(comm, &kspProlonged));
    PetscCall(KSPSetOperators(kspProlonged, M, M));
    PetscCall(KSPSetOptionsPrefix(kspProlonged, "ksp_prolonged_"));
    PetscCall(KSPSetFromOptions(kspProlonged));
    PetscCall(KSPSetApplicationContext(kspProlonged, user));
    PetscCall(KSPSetInitialGuessNonzero(kspProlonged, PETSC_TRUE));
    PetscCall(KSPSolve(kspProlonged, u, fCProj));
    PetscCall(KSPDestroy(&kspProlonged));
  }
#endif
  // Subtract this from the "exact" solution in the coarse space and plot the errors
  // that still remain.
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestCoarsening(MPI_Comm comm, DM dm, Mat M, Mat MC, Mat R, AppCtx *user)
{
  PetscScalar min, max;
  KSP         ksp; // Linear solver
  PC          pc;
  Mat         NE; // matrix for the normal equations
  Vec         u, f, uhat, error;
  PetscRandom r;
  DM          cdm;

  PetscFunctionBegin;
  PetscCall(VecCreate(comm, &u));
  PetscCall(VecSetType(u, VECMPI));
  PetscCall(VecSetSizes(u, 8*8*8*8*8*12, PETSC_DECIDE));
  PetscCall(VecDuplicate(u, &f));
  PetscCall(VecDuplicate(u, &error));

  // Configure the input vectors, this is not a real fermion field

  PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &r));
  PetscCall(PetscRandomSetType(r, PETSCRAND48));
  //PetscCall(VecSetRandom(u, r));
  PetscCall(VecSet(u, 1.));
  PetscCall(PetscRandomDestroy(&r));
  PetscReal normF, normC, normProjC;
  PetscCall(VecNorm(u, NORM_2, &normF));

  PetscCall(DMGetCoarseDM(dm, &cdm));

  Vec fine, coarse;
  PetscCall(DMGetAuxiliaryVec(dm, NULL, 0, 0, &fine));
  PetscCall(DMGetAuxiliaryVec(cdm, NULL, 0, 0, &coarse));
  PetscObjectSetName((PetscObject)fine, "FineField");
  PetscCall(VecViewFromOptions(fine, NULL, "-fine_field_view"));
  PetscObjectSetName((PetscObject)coarse, "CoarseField");
  PetscCall(VecViewFromOptions(coarse, NULL, "-coarse_field_view"));

  PetscCall(VecCreate(comm, &uhat));
  PetscCall(VecSetType(uhat, VECMPI));
  PetscCall(VecSetSizes(uhat, 4*4*4*4*8*12, PETSC_DECIDE));

  PetscCall(VecZeroEntries(f));
  PetscCall(MatMult(R, u, uhat));
  PetscObjectSetName((PetscObject)uhat, "RestrictedVec");
  PetscCall(VecViewFromOptions(uhat, NULL, "-restricted_vec_view"));
  PetscCall(VecNorm(uhat, NORM_2, &normC));

  PetscCall(MatMultTranspose(R, uhat, f));

  VecViewFromOptions(f, NULL, "-interpolated_vec_view");
  PetscObjectSetName((PetscObject)f, "InterpolatedVec");
  PetscCall(VecNorm(f, NORM_2, &normProjC));

  PetscCall(VecWAXPY(error, -1., u, f));
  PetscCall(VecViewFromOptions(error, NULL, "-coarsening_error_vec_view"));
  PetscReal normError;
  VecNorm(error, NORM_2, &normError);
  PetscPrintf(comm, "Fine Norm: %f Coarse Norm: %f Projected Coarse Norm: %f Error: %f\n", PetscRealPart(normF), PetscRealPart(normC), PetscRealPart(normProjC), PetscRealPart(normError));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FormFunction(DM dm, Vec X, Vec R, void *ctx){
    Vec f;
    Vec rhs;
    SNES snes;
    AppCtx *user;

    PetscFunctionBegin;
    PetscCall(DMGetApplicationContext(dm, &user));
    PetscCall(ComputeResidual_SNESFunction(dm, X, R));
    PetscCall(SNESGetRhs(user->snes, &rhs));
    PetscCall(VecAXPY(R, -1.0, rhs));
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FormJacobian(DM dm, Vec X, Mat J, Mat Ja, void *ctx){
    Vec u;
    PetscInt size;
    PetscFunctionBegin;
    PetscCall(DMCreateLocalVector(dm, &u));
    PetscCall(VecGetLocalSize(u, &size));
    PetscCall(MatSetType(J, MATSHELL));
    PetscCall(MatSetSizes(J, size, size, PETSC_DETERMINE, PETSC_DETERMINE));
    PetscCall(MatShellSetOperation(J, MATOP_MULT, (void (*)(void))ComputeResidual_Forward));
    PetscCall(MatShellSetOperation(J, MATOP_MULT_TRANSPOSE, (void (*)(void))ComputeResidual_Dagger));
    PetscCall(MatSetType(Ja, MATSHELL));
    PetscCall(MatSetSizes(Ja, size, size, PETSC_DETERMINE, PETSC_DETERMINE));
    PetscCall(MatShellSetOperation(Ja, MATOP_MULT, (void (*)(void))ComputeResidual_Forward));
    PetscCall(MatShellSetOperation(Ja, MATOP_MULT_TRANSPOSE, (void (*)(void))ComputeResidual_Dagger));
    PetscFunctionReturn(PETSC_SUCCESS);
}

// BCGS test case
int main(int argc, char **argv)
{
  DM          dm, cdm;
  Vec         u, f;
  Mat         M, R;
  PetscRandom r;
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

  PetscCall(VecCreate(comm, &u));
  PetscCall(VecSetType(u, VECMPI));
  PetscCall(VecSetSizes(u, 8*8*8*8*8*12, PETSC_DECIDE));
  PetscCall(VecDuplicate(u, &f));

  PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &r));
  PetscCall(PetscRandomSetType(r, PETSCRAND48));
  PetscCall(VecSetRandom(u, r));
  PetscCall(PetscRandomDestroy(&r));
  PetscCall(VecZeroEntries(f));
  PetscCall(DMGetDimension(dm, &dim));
  if (user.DWsqr) {
    PetscCall(PetscPrintf(comm, "Running squared domain wall operator.\n"));
    PetscCall(SetUpSqrDW(dm, &M, user.Ls, &user));
    PetscCall(MatSetDM(M, dm));
  } else if (user.domainWall && dim == 4) {
    PetscCall(PetscPrintf(comm, "Running standard domain wall operator.\n"));
    PetscCall(SetUpDW(dm, &M, PETSC_FALSE, user.Ls, PETSC_TRUE, &user));
    for (PetscInt s5 = 0; s5 < user.Ls; ++s5) {
      if (s5 == 0) user.lsdm[s5] = dm;
      else{
        PetscCall(DMClone(dm, &user.lsdm[s5]));
        PetscCall(DMCopyDisc(dm, user.lsdm[s5]));
      }
    }
    PetscCall(MatSetDM(M, dm));
    if (user.checkDW) PetscCall(PetscCheckDwfWithGrid(dm, M, u, f));
    if (user.coarsenDW) {
      DM cdm;
      Mat MC, R;
      PetscCall(SetupCoarseSpace(comm, &cdm, &user));
      PetscCall(SetupDiscretization(cdm, &user));
      PetscCall(SetupAuxDiscretization(cdm, &user));
      PetscCall(RestrictGaugeField(dm, cdm));
      PetscCall(SetUpDW(cdm, &MC, PETSC_FALSE, 4, PETSC_FALSE, &user));
      PetscCall(DMSetCoarseDM(dm, cdm));
      PetscCall(MatSetDM(MC, cdm));
      PetscCall(SetupRestriction(dm, &R, &user));
      PetscCall(TestCoarsening(comm, dm, M, MC, R, &user));// test that the restriction matrix reproduces the constant, as well as interpolation
      if (user.solveFineAndCoarse) PetscCall(SolveFineAndCoarse(comm, dm, M, MC, R, &user));
      // Clean up coarse grid and matrices
      PetscCall(MatDestroy(&MC));
      PetscCall(MatDestroy(&R));
      PetscCall(DMDestroy(&cdm));
    }
  }
  else if (user.domainWall && dim == 5) {
      DM pvdm;
      EPS eps;

      if (user.usePV){
        PetscCall(DMClone(dm, &pvdm));
        PetscCall(DMCopyDisc(dm, pvdm));
        PetscCall(SetupAuxDiscretization(pvdm, &user));
        // This matrix does not get the PV flag since it will contain the mass terms
        PetscCall(CreateMesh(comm, &user, &pvdm));
        PetscCall(DMSetApplicationContext(pvdm, &user));
        PetscCall(SetupDiscretization(pvdm, &user));
        PetscCall(SetupAuxDiscretization(pvdm, &user));
        PetscCall(SetUpPV_5DPlex(dm, &M, PETSC_FALSE, user.Ls, PETSC_TRUE, &user));
        PetscCall(MatSetDM(M, dm));
        // The dm/matshell combination that has the identity mass term needs a DM
        // in d5 set with the identity on the edges, so give this the dw operator and
        // Tell it that it is PV
        PetscCall(SetUpDW_5DPlex(pvdm, &user.pv, PETSC_TRUE, user.Ls, PETSC_TRUE, &user));
        PetscCall(MatSetDM(user.pv, pvdm));
      } else {
          PetscCall(SetUpDW_5DPlex(dm, &M, PETSC_FALSE, user.Ls, PETSC_TRUE, &user));
          PetscCall(MatSetDM(M, dm));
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
      //OMP_NUM_THREADS=1 ./ex2 -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_view -dm_plex_box_faces 8,8,8,8,8 -Ls 8 --grid 8.8.8.8 -grid_file ${GRID_LATTICE_FILE} -run_domain_wall 1 -eps_monitor -eps_view -eps_nev 100 -eps_smallest_real > pv_eigenvalues.out
      for (PetscInt evidx = 0; evidx < nconv; ++evidx){
          PetscScalar real, imaginary;
          PetscCall(EPSGetEigenvalue(eps, evidx, &imaginary, &real));
          PetscPrintf(comm, "Eigenvalue %"PetscInt_FMT": %g + %g i\n", evidx, PetscRealPart(imaginary), PetscImaginaryPart(imaginary));
      }
      if (user.usePV){
        PetscCall(MatDestroy(&user.pv));
        PetscCall(DMDestroy(&pvdm));
      }
  }
  else {

    PetscCall(DMCreateGlobalVector(dm, &u));
    PetscCall(DMCreateGlobalVector(dm, &f));

    PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &r));
    PetscCall(PetscRandomSetType(r, PETSCRAND48));
    PetscCall(VecSetRandom(u, r));
    PetscCall(PetscRandomDestroy(&r));
    //PetscCall(VecZeroEntries(f));
    PetscCall(SetupWilson(dm, PETSC_TRUE, &M, &user));
    PetscCall(MatSetDM(M, dm));
    PetscCall(PetscCheckWilsonWithGrid(dm, M, u, f));
    if (user.coarsen_wilson){
      DM cdm;
      Mat MC, R;
      SNES snes;

      PetscCall(SetupCoarseSpace(comm, &cdm, &user));
      PetscCall(SetupDiscretization(cdm, &user));
      PetscCall(SetupAuxDiscretization(cdm, &user));
      PetscCall(RestrictGaugeField(dm, cdm));
      PetscCall(SetUpDW(cdm, &MC, PETSC_FALSE, 4, PETSC_FALSE, &user));
      PetscCall(DMSetCoarseDM(dm, cdm));

      PetscCall(SNESCreate(PETSC_COMM_WORLD, &snes));
      PetscCall(SNESSetFromOptions(snes));
      PetscCall(SNESSetDM(snes, dm));
      //PetscCall(SNESSetFunction(snes, f, FormFunction, NULL));
      PetscCall(DMSNESSetFunctionLocal(dm, FormFunction, (void *) &user));
      PetscCall(DMSNESSetJacobianLocal(dm, FormJacobian, (void *) &user));
      user.snes = snes;
      PetscCall(SNESSolve(snes, u, f));
    }
    PetscCall(VecDestroy(&u));
    PetscCall(VecDestroy(&f));
  }
  PetscCall(MatDestroy(&M));
  PetscCall(DMDestroy(&dm));
  PetscCall(SlepcFinalize());
  PetscCall(PetscFinalize());

  return 0;
}
// multigrid examples  OMP_NUM_THREADS=1 ./ex2 -dm_plex_dim 4 -dm_plex_shape hypercubic -dm_view -dm_plex_box_faces 8,8,8,8 --grid 8.8.8.8 -grid_file ${GRID_LATTICE_FILE} -coarsen_wilson -snes_max_it 10 -ksp_rtol 1e-8 -pc_type mg -pc_mg_galerkin -pc_mg_adapt_interp_coarse_space eigenvector -pc_mg_adapt_interp_n 1 -pc_mg_mesp_ksp_type richardson -pc_mg_mesp_ksp_richardson_self_scale -pc_mg_mesp_ksp_max_it 100 -pc_mg_mesp_pc_type none -coarse_dm_plex_shape hypercubic -coarse_dm_plex_box_faces 4,4,4,4 -coarse_dm_plex_dim 4 -snes_monitor -ksp_monitor -mg_levels_pc_type none
/*TEST
  build:
    requires: complex
  test:
    requires: fftw
    suffix: pv_bcgs_comparison_16x32
    args: -dm_plex_box_faces 16,16,16,16,32 --grid 16.16.16.32 -Ls 16\
          -dm_plex_dim 5 -dm_plex_shape hypercubic\
          -grid_file ${GRID_LATTICE_FILE} -grid_load_type 3\
          -ksp_fine_ksp_atol 1.0e-80 -ksp_fine_ksp_converged_reason -ksp_fine_ksp_max_it 50000\
          -ksp_fine_ksp_monitor -ksp_fine_ksp_rtol 1e-16 -ksp_fine_ksp_type bcgs -log_view\
          -use_pv
  test:
    requires: fftw
    suffix: domain_wall_check_16x32
    args: -dm_plex_box_faces 16,16,16,16,32 --grid 16.16.16.32 -Ls 16\
          -dm_plex_dim 5 -dm_plex_shape hypercubic\
          -grid_file ${GRID_LATTICE_FILE} -grid_load_type 3\
          -ksp_fine_ksp_atol 1.0e-80 -ksp_fine_ksp_converged_reason -ksp_fine_ksp_max_it 50000\
          -ksp_fine_ksp_monitor -ksp_fine_ksp_rtol 1e-16 -ksp_fine_ksp_type bcgs -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: herm_ddwf_eigenvalue_solve_8x8
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic\
          -dm_plex_box_faces 8,8,8,8,8 -Ls 8 -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE} --grid 8.8.8.8\
          -log_view -run_squared_domain_wall 1 -eig_eps_nev 100\
          -eig_eps_hermitian -eig_eps_tol 1e-16 -eig_eps_monitor\
          -log_view -eig_eps_smallest_real\
          -run_slepc_solve 1 -run_krylov_solve 0
  test:
    requires: fftw
    suffix: pv_eigenvalue_solve_8x8
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic\
          -dm_plex_box_faces 8,8,8,8,8 -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE} --grid 8.8.8.8 -Ls 8\
          -log_view -use_pv -eig_eps_nev 100\
          -eig_eps_tol 1e-16 -eig_eps_monitor\
          -log_view -eig_eps_smallest_real\
          -eig_eps_type krylovschur -eig_eps_non_hermitian\
          -run_slepc_solve 1 -run_krylov_solve 0
  testset:
    requires: fftw
    suffix: pv_
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 8,8,8,8,8 -grid_load_type 3 -grid_file ${GRID_LATTICE_FILE}\
          --grid 8.8.8.8 -use_pv -log_view
    test:
      suffix: cg
      args: -ksp_fine_ksp_type cg -ksp_fine_ksp_max_it 50000 -ksp_fine_ksp_rtol 1e-14
    test:
      suffix: cgne
      args: -ksp_fine_ksp_type cgne -ksp_fine_ksp_max_it 50000 -ksp_fine_ksp_rtol 1e-14
    test:
      suffix: bicg
      args: -ksp_fine_ksp_type bicg -ksp_fine_ksp_max_it 50000 -ksp_fine_ksp_rtol 1e-14
    test:
      suffix: tfqmr
      args: -ksp_fine_ksp_type tfqmr -ksp_fine_ksp_max_it 50000 -ksp_fine_ksp_rtol 1e-14
    test:
      suffix: lsqr
      args: -ksp_fine_ksp_type lsqr -pc_type none -ksp_fine_ksp_max_it 50000 -ksp_fine_ksp_rtol 1e-14
    test:
      suffix: cgr
      args: -ksp_fine_ksp_type cgr -ksp_fine_ksp_max_it 50000 -ksp_fine_ksp_rtol 1e-14
    test:
      suffix: cgs
      args: -ksp_fine_ksp_type cgs -ksp_fine_ksp_max_it 50000 -ksp_fine_ksp_rtol 1e-14
    test:
      suffix: tcqmr
      args: -ksp_fine_ksp_type tcqmr -ksp_fine_ksp_max_it 50000 -ksp_fine_ksp_rtol 1e-14
  test:
    requires: fftw
    suffix: wilson_find_mass
    args: -dm_plex_dim 4 -dm_plex_shape hypercubic -dm_view\
          -dm_plex_box_faces 8,8,8,8\
          -coarsen -coarse_dm_plex_dim 4 -coarse_dm_plex_shape hypercubic\
          -coarse_dm_plex_box_faces 4,4,4,4\
          -grid_file ckpoint_lat.4000 -grid_load_type 2\
          -eig_eps_type krylovschur -eig_eps_monitor -eig_eps_view -eig_eps_nev 100 -eig_eps_non_hermitian -eig_eps_max_it 10000\
          -ksp_fine_ksp_type bcgs -ksp_fine_ksp_rtol 1e-12 -ksp_fine_pc_type none -ksp_fine_ksp_max_it 10000\
          -ksp_coarse_ksp_type bcgs -ksp_coarse_ksp_pc_type none -ksp_coarse_ksp_rtol 1e-12 -ksp_coarse_ksp_max_it 10000\
          -ksp_fine_ksp_monitor -ksp_coarse_ksp_monitor  -ksp_gmres_breakdown_tolerance 1000 -ksp_monitor -ksp_gmres_restart 1000\
          -use_fine_and_coarse\
          -ksp_smoother_ksp_initial_guess_nonzero -ksp_smoother_ksp_type bcgs -ksp_smoother_ksp_rtol 1e-12\
          -ksp_smoother_pc_type none -ksp_smoother_ksp_max_its 1000 -ksp_smoother_ksp_monitor\
          -write_sol -save_eigenbasis -load_ic\
          -temperature {{0.01 0.001 0.0001 0.00001}} -mass {{0.001 0.01 0.1 0.11 0.12 0.13 0.2 0.3 0.4 0.5 0.6 0.7}}\
          --grid 8.8.8.8
  test:
    requires: fftw
    suffix: wilson_restriction
    args: -dm_plex_dim 4 -dm_plex_shape hypercubic -dm_plex_box_faces 8,8,8,8 -dm_view -sol_view -coarsen -coarse_dm_plex_dim 4 -coarse_dm_plex_shape hypercubic -coarse_dm_plex_box_faces 4,4,4,4 -coarse_dm_view -grid_file ckpoint_lat.4000 -grid_load_type 2 --grid 8.8.8.8 -ksp_rtol 1e-16 -ksp_max_it 1000 -ksp_converged_reason -pc_type mg -mg_levels_ksp_max_it 10 -mg_levels_esteig_ksp_type cgne -mg_levels_esteig_ksp_max_it 10 -mg_levels_pc_type none -ksp_view_pre -mg_coarse_pc_type none -eig_eps_type krylovschur -eig_eps_monitor -eig_eps_view -eig_eps_nev 4096 -eig_eps_non_hermitian -load_sol -ksp_monitor -ksp_gmres_restart 100
  test:
    requires: fftw
    suffix: dirac_free_field
    args: -dm_plex_dim 4 -dm_plex_shape hypercubic -dm_plex_box_faces 4,4,4,4 -dm_view -sol_view \
          -eigmax_eps_largest_magnitude -eigmin_eps_smallest_magnitude\
          -ksp_type chebyshev\
          -grid_file ckpoint_lat.4000\
          -grid_load_type 3\
          --grid 4.4.4.4
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_cg
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type cg -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    nsize: 1
    suffix: domain_wall_5d_plex_pc_none_cgne
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type cgne -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_bicg
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type bicg -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_bicgstab
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type bcgs -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_gmres
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type gmres -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_tfqmr
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type tfqmr -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_qmrcgs
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type qmrcgs -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_cgs
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type cgs -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_gcr
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type gcr -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_cgls
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type cgls -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  test:
    requires: fftw
    suffix: domain_wall_5d_plex_pc_none_lcd
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_type lcd -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTICE_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
  testset:
    args: -dm_plex_dim 5 -dm_plex_shape hypercubic -dm_plex_box_faces 16,16,16,16,32 -dm_view -sol_view \
          -ksp_monitor -ksp_view -ksp_rtol 1e-12 -ksp_atol 1e-50 -ksp_max_it 1000\
          -pc_type none\
          -grid_load_type 3\
          -grid_file ${GRID_LATTIC_FILE}\
          --grid 16.16.16.32\
          -log_view\
          -run_domain_wall 1
    test:
      suffix: domain_wall_5d_plex_pc_none_tcqmr
      args: -ksp_type tcqmr
    test:
      suffix: domain_wall_5d_plex_pc_none_lsqr
      args: -ksp_type lsqr
    test:
      suffix: domain_wall_5d_plex_pc_none_cr
      args: -ksp_type cr

  # Problem on rank 3 on MacOSX
  test:
    requires: fftw
    suffix: dirac_free_field_par
    nsize: 16
    args: -dm_plex_dim 4 -dm_plex_shape hypercubic -dm_plex_box_faces 4,4,4,4 -dm_view -sol_view \
          -dm_plex_check_symmetry -dm_plex_check_skeleton -dm_plex_check_faces -dm_plex_check_pointsf

TEST*/
