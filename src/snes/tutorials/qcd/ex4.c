static char help[] = "Bootstrap Multigrid on the Wilson operator.\n\n";

#include <petscdmplex.h>
#include <petscsnes.h>
#include <petscgrid.h>
#ifdef PETSC_HAVE_SLEPC
  #include <slepc.h>
#endif


//
// ./ex4 -dm_plex_dim 4 -dm_plex_shape hypercubic -dm_view -dm_plex_box_faces 8,8,8,8          -coarsen_wilson -snes_max_it 10 -ksp_rtol 1e-8          -pc_type mg -pc_mg_galerkin -pc_mg_adapt_interp_coarse_space eigenvector -pc_mg_adapt_interp_n 2          -pc_mg_mesp_ksp_type richardson -pc_mg_mesp_ksp_richardson_self_scale -pc_mg_mesp_ksp_max_it 100          -pc_mg_mesp_pc_type none -mg_levels_pc_type none          -coarse_dm_plex_shape hypercubic -coarse_dm_plex_box_faces 4,4,4,4 -coarse_dm_plex_dim 4          -snes_monitor -ksp_monitor          --grid 8.8.8.8 -grid_file ${GRID_LATTICE_FILE}          -pc_mg_galerkin none -pc_mg_levels 2 -snes_max_linear_solve_fail 1000 -pc_mg_adapt_interp_eps_monitor -pc_mg_mesp_ksp_monitor -log_view -pc_mg_mesp_monitor -pc_mg_adapt_interp_eps_nev 24 -ksp_view -pc_mg_mesp_ksp_view -snes_view -pc_mg_adapt_interp_eps_type krylovschur -pc_mg_adapt_interp_eps_smallest_real -pc_mg_log > wilson_bamg_test5.out
//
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
  char           gridFile[PETSC_MAX_PATH_LEN];
  GRID_LOAD_TYPE gauge_type;
  EPS            eps;
  PetscReal      mass;
  PetscBool      fixGauge;
  PetscScalar    *transform;
  SNES           snes;
  DM             dm;
  Mat            A;//The operator
  PetscBool      checkEigenvector;
} AppCtx;

PetscErrorCode ProcessOptions(MPI_Comm comm, AppCtx *options)
{
  PetscFunctionBegin;
  options->mass             = -0.92;
  options->fixGauge         = PETSC_FALSE;
  options->checkEigenvector = PETSC_FALSE;
  PetscOptionsBegin(comm, "", "Meshing Problem Options", "DMPLEX");
  PetscCall(PetscOptionsGetString(NULL, NULL, "-grid_file", options->gridFile, sizeof(options->gridFile), NULL));
  PetscCall(PetscOptionsReal("-mass", "fermion mass parameter", "ex7.c", options->mass, &options->mass, NULL));
  PetscCall(PetscOptionsBool("-run_gauge_fixer", "Run steepest descent gauge fixing from grid", "ex7.c", options->fixGauge, &options->fixGauge, NULL));
  PetscCall(PetscOptionsBool("-check_eigenvectors", "Check restriction and interpolation reconstructing fine grid eigenvectors", "ex7.c", options->checkEigenvector, &options->checkEigenvector, NULL));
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
static PetscErrorCode MatMult_AB_Wilson(Mat A, Mat B, Mat C, void* ctx){
    PetscFunctionBeginUser;
    //PetscCall(ComputePtAP(A, P, f, PETSC_FALSE));
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_AtB_Wilson(Mat A, Mat B, Mat C, void* ctx){
    PetscFunctionBeginUser;
    //PetscCall(ComputePtAP(A, P, f, PETSC_FALSE));
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_AB_Symbolic_Wilson(Mat A, Mat P, Mat C, void** ctx)
{
  PetscFunctionBeginUser;
  PetscCall(MatCreate(PETSC_COMM_WORLD, &C));
  PetscCall(MatSetType(C, MATAIJ));
  PetscCall(MatSetFromOptions(C));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_AtB_Symbolic_Wilson(Mat A, Mat P, Mat C, void** ctx)
{
  PetscFunctionBeginUser;
  PetscCall(MatCreate(PETSC_COMM_WORLD, &C));
  PetscCall(MatSetType(C, MATAIJ));
  PetscCall(MatSetFromOptions(C));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// check matmatmult against an identity matrix to ensure nonzero patterns are correct.
//
#if 0
static PetscErrorCode AssembleMatrix_Wilson(Mat W, Mat I, Mat Operator){
    DM                 dm, dmAux;
    Vec                gauge, u, f;
    PetscSection       s, sGauge;
    const PetscScalar *ua;
    PetscScalar       *fa, *link;
    PetscInt           dim, vStart, vEnd;
    AppCtx            *user;
    PetscBool          dag = PETSC_FALSE;
    PetscFunctionBeginUser;
    PetscCall(MatGetDM(W, &dm));
    PetscCall(DMGetApplicationContext(dm, &user));
    PetscCall(DMGetDimension(dm, &dim));
    PetscCall(DMGetLocalSection(dm, &s));
    PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
    for (PetscInt col = 0; col < (vEnd - vStart); ++col){
      PetscCall(MatGetColumnVector(I, &u, col));
      PetscCall(DMGetAuxiliaryVec(dm, NULL, 0, 0, &gauge));
      PetscCall(VecViewFromOptions(gauge, NULL, "-residual_gauge_view"));
      PetscCall(VecGetDM(gauge, &dmAux));
      PetscCall(DMGetLocalSection(dmAux, &sGauge));
      PetscCall(VecGetArray(gauge, &link));

      PetscCall(VecGetArray(u, &ua));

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
    }
    PetscCall(VecRestoreArray(f, &fa));
    PetscCall(VecRestoreArray(gauge, &link));
    PetscCall(VecRestoreArrayRead(u, &ua));
    PetscFunctionReturn(PETSC_SUCCESS);
}
#endif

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
    //PetscCall(ComputeResidual_SNES(dm, u, f, PETSC_TRUE));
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

static PetscErrorCode SetPattern_Average(Mat M)
{
  DM                 fdm, cdm;
  const PetscScalar *ua;
  PetscScalar       *ca;
  PetscInt           faces[4], nf = 4, nt, nz, ny, nx, ns;
  PetscInt           cvStart, cvEnd, vStart, vEnd, v, cv=0;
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
  PetscCall(DMGetLocalSection(fdm, &s));
  PetscCall(DMGetLocalSection(cdm, &cs));
  PetscCall(DMPlexGetDepthStratum(fdm, 0, &vStart, &vEnd));
  PetscCall(DMPlexGetDepthStratum(cdm, 0, &cvStart, &cvEnd));

  // loop over vertices on the fine grid and get their associated
  // fermion field values
  for (PetscInt t = 0; t < nt; t += 2) {
    for (PetscInt z = 0; z < nz; z += 2) {
      for (PetscInt y = 0; y < ny; y += 2) {
        for (PetscInt x = 0; x < nx; x += 2, cv++) {
          const PetscInt *cone;
          const PetscInt *supp;
          PetscInt        uoff, goff, xdof, toff, zoff, yoff, xoff, coff;
          toff = t * nx * ny * nz;
          zoff = z * nx * ny;
          yoff = y * nx;
          v    = vStart + toff + zoff + yoff + x;

          PetscCall(DMPlexGetSupport(fdm, v, &supp));
          for (PetscInt dof = 0; dof < 12; ++dof) PetscCall(MatSetValue(M, (cv*12)+dof, (v-vStart)*12+dof, 1.0 / 2.0, ADD_VALUES));//(v-vStart) * 12 gives us the appropriate point for the vertex
          for (PetscInt d = 0; d < dim; ++d) {
            PetscInt offset;

            PetscCall(DMPlexGetCone(fdm, supp[2 * d + 1], &cone));
            PetscCall(PetscSectionGetOffset(s, cone[1], &offset));
            for (PetscInt dof = 0; dof < 12; ++dof) PetscCall(MatSetValue(M, (cv*12)+dof, offset+dof, 1.0 / 8.0, ADD_VALUES));// cv*12+dof gives the column of the entry in the entry of the fermion field at coarse vertex cv.
          }
        }
      }
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetPattern_Average_Interp(Mat M)
{
  DM                 fdm, cdm;
  const PetscScalar *ua;
  PetscScalar       *ca;
  PetscInt           faces[4], nf = 4, nt, nz, ny, nx, ns;
  PetscInt           cvStart, cvEnd, vStart, vEnd, v, cv=0;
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
  PetscCall(DMGetLocalSection(fdm, &s));
  PetscCall(DMGetLocalSection(cdm, &cs));
  PetscCall(DMPlexGetDepthStratum(fdm, 0, &vStart, &vEnd));
  PetscCall(DMPlexGetDepthStratum(cdm, 0, &cvStart, &cvEnd));

  // loop over vertices on the fine grid and get their associated
  // fermion field values
  for (PetscInt t = 0; t < nt; t += 2) {
    for (PetscInt z = 0; z < nz; z += 2) {
      for (PetscInt y = 0; y < ny; y += 2) {
        for (PetscInt x = 0; x < nx; x += 2, cv++) {
          const PetscInt *cone;
          const PetscInt *supp;
          PetscInt        uoff, goff, xdof, toff, zoff, yoff, xoff, coff;
          toff = t * nx * ny * nz;
          zoff = z * nx * ny;
          yoff = y * nx;
          v    = vStart + toff + zoff + yoff + x;

          PetscCall(DMPlexGetSupport(fdm, v, &supp));
          for (PetscInt dof = 0; dof < 12; ++dof) PetscCall(MatSetValue(M, (v-vStart)*12+dof, (cv*12)+dof, 1.0, ADD_VALUES));//(v-vStart) * 12 gives us the appropriate point for the vertex
          for (PetscInt d = 0; d < dim; ++d) {
            PetscInt offset;

            PetscCall(DMPlexGetCone(fdm, supp[2 * d + 1], &cone));
            PetscCall(PetscSectionGetOffset(s, cone[1], &offset));
            for (PetscInt dof = 0; dof < 12; ++dof) PetscCall(MatSetValue(M, offset+dof, (cv*12)+dof, 1.0 / 4.0, ADD_VALUES));// cv*12+dof gives the column of the entry in the entry of the fermion field at coarse vertex cv.
          }
        }
      }
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetUpWilson(DM dm, PetscBool setGauge, Mat *WilsonOperator, AppCtx *user)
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
  //PetscCall(MatShellSetOperation(*WilsonOperator, MATOP_MATMAT_MULT_NUMERIC, (void (*)(void))AssembleMatrix_Wilson));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetupRestriction(DM dm, Mat *RestrictionOperator, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;

  PetscFunctionBegin;
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(VecGetLocalSize(u, &locSize)); //reduction of size is 1/2^dim
  PetscCall(MatCreate(PETSC_COMM_WORLD, RestrictionOperator));
  PetscCall(MatSetSizes(*RestrictionOperator, locSize/16, locSize, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetType(*RestrictionOperator, MATAIJ));
  PetscCall(MatSetUp(*RestrictionOperator));
  PetscCall(MatSetDM(*RestrictionOperator, dm));

  PetscCall(SetPattern_Average(*RestrictionOperator));
  PetscCall(MatAssemblyBegin(*RestrictionOperator, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(*RestrictionOperator, MAT_FINAL_ASSEMBLY));
  PetscCall(VecDestroy(&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetupInterpolation(DM dm, Mat *InterpolationOperator, AppCtx *user)
{
  Vec      u;
  PetscInt locSize;

  PetscFunctionBegin;
  PetscCall(DMCreateLocalVector(dm, &u));
  PetscCall(VecGetLocalSize(u, &locSize)); //reduction of size is 1/2^dim
  PetscCall(MatCreate(PETSC_COMM_WORLD, InterpolationOperator));
  PetscCall(MatSetSizes(*InterpolationOperator, locSize, locSize/16, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetType(*InterpolationOperator, MATAIJ));
  PetscCall(MatSetUp(*InterpolationOperator));
  PetscCall(MatSetDM(*InterpolationOperator, dm));

  PetscCall(SetPattern_Average_Interp(*InterpolationOperator));
  PetscCall(MatAssemblyBegin(*InterpolationOperator, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(*InterpolationOperator, MAT_FINAL_ASSEMBLY));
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

static PetscErrorCode FormFunction(DM dm, Vec X, Vec R, void *ctx){
    Vec f;
    Vec rhs;
    SNES snes;
    AppCtx *user;

    PetscFunctionBegin;
    PetscCall(ComputeResidual_SNESFunction(dm, X, R));
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FormFunction2(SNES snes, Vec X, Vec R, void *ctx){
    Vec f;
    Vec rhs;
    DM   dm;
    AppCtx *user;

    PetscFunctionBegin;
    PetscCall(SNESGetDM(snes, &dm));
    PetscCall(ComputeResidual_SNESFunction(dm, X, R));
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
    // PetscCall(MatShellSetOperation(J, MATOP_PTAP_NUMERIC, (void (*)(void))PtAP));
    // PetscCall(MatShellSetOperation(J, MATOP_PRODUCTSYMBOLIC, (void (*)(void))PtAP));
    //PetscCall(MatShellSetOperation(J, MATOP_MATMAT_MULT_SYMBOLIC, (void (*)(void))MatMatMult_Wilson));
    PetscCall(MatShellSetMatProductOperation(J, MATPRODUCT_AB, MatMult_AB_Symbolic_Wilson, MatMult_AB_Wilson, NULL, MATSEQAIJ, MATSEQAIJ));
    PetscCall(MatShellSetMatProductOperation(J, MATPRODUCT_AtB, MatMult_AtB_Symbolic_Wilson, MatMult_AtB_Wilson, NULL, MATSEQAIJ, MATSEQAIJ));
    PetscCall(PetscObjectSetName((PetscObject) J, "Wilson Matrix"));
#if 1
    PetscCall(MatSetType(Ja, MATSHELL));
    PetscCall(MatSetSizes(Ja, size, size, PETSC_DETERMINE, PETSC_DETERMINE));
    PetscCall(MatShellSetOperation(Ja, MATOP_MULT, (void (*)(void))ComputeResidual_Forward));
    PetscCall(MatShellSetOperation(Ja, MATOP_MULT_TRANSPOSE, (void (*)(void))ComputeResidual_Dagger));
    //PetscCall(MatShellSetOperation(Ja, MATOP_PTAP_NUMERIC, (void (*)(void))PtAP));
#endif
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Monitor(SNES snes, PetscInt its, PetscReal fnorm, void *ctx){
    DM  dm, cdm;
    EPS eps;
    KSP ksp;
    PC pc;
    Mat Restriction, Interp, Amat, Pmat, PPT;
    PetscInt nconv;
    AppCtx *user = (AppCtx*)ctx;

    PetscFunctionBeginUser;
    PetscCall(SNESGetApplicationContext(snes, (void*)&user));
    PetscCall(SNESGetKSP(snes, &ksp));
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PCMGGetRestriction(pc, 1, &Restriction));
    PetscCall(PCMGGetInterpolation(pc, 1, &Interp));
    PetscCall(MatViewFromOptions(Restriction, NULL, "-restrict_view"));
    PetscCall(MatViewFromOptions(Interp, NULL, "-interp_view"));
    dm = user->dm;
    PetscCall(DMGetCoarseDM(dm, &cdm));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "EigenVector check for iterate %"PetscInt_FMT"\n", its));
    PetscCall(MatMatTransposeMult(Restriction, Restriction, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &PPT));
    PetscPrintf(PETSC_COMM_WORLD, "1\n");
    PetscCall(MatViewFromOptions(PPT, NULL, "-ptp_view"));
    PetscPrintf(PETSC_COMM_WORLD, "1\n");
    if (user->checkEigenvector) {
      PetscCall(EPSGetConverged(user->eps, &nconv));
      for (PetscInt evidx = 0; evidx < nconv; ++evidx){
          Vec ev, ev2, evtilde;
          PetscReal ev_n2;
          Mat Ptf, Pti, Id;
          PetscReal diagonal=1.0;
          PetscInt size;

          PetscCall(DMCreateGlobalVector(dm, &ev));
          PetscCall(DMCreateGlobalVector(dm, &ev2));
          PetscCall(DMCreateGlobalVector(cdm, &evtilde));
          PetscCall(EPSGetEigenvector(user->eps, evidx, ev, NULL));
          PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(VecGetSize(ev, &size));
          PetscPrintf(PETSC_COMM_WORLD, "1\n");
          /*
              This ends up being diagonal, just invert on the diagonal
           */
          #if 0
            PetscCall(MatGetFactor(PtP, MATSOLVERPETSC, MAT_FACTOR_CHOLESKY, &Ptf));
            PetscCall(MatCholeskyFactorSymbolic(Ptf, PtP, NULL,NULL));
            PetscCall(MatCholeskyFactorNumeric(Ptf, PtP, NULL));
            PetscCall(MatMatSolve(Ptf, Id, Pti));
          #endif
          Vec evt2, diag;
          PetscScalar *diagonal_entries;

          PetscCall(VecDuplicate(evtilde, &diag));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(MatGetDiagonal(PPT, diag));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(VecGetArray(diag, &diagonal_entries));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          for (PetscInt i = 0; i < 4*4*4*4*12; ++i) diagonal_entries[i] = 1.0/diagonal_entries[i];
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(VecRestoreArray(diag, &diagonal_entries));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(MatDiagonalSet(PPT, diag, INSERT_VALUES));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(VecDuplicate(evtilde, &evt2));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(MatMult(Restriction, ev, evtilde));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(MatMult(PPT, evtilde, evt2));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(MatMultTranspose(Restriction, evt2, ev2));//Transpose of restriction is the prolongator
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(VecAXPY(ev2, -1.0, ev));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(VecNorm(ev2, NORM_2, &ev_n2));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(PetscPrintf(PETSC_COMM_WORLD, "||~e_v - e_v||=%g\n", ev_n2));
PetscPrintf(PETSC_COMM_WORLD, "1\n");
          PetscCall(VecDestroy(&diag));
          PetscCall(VecDestroy(&evt2));
          PetscCall(VecDestroy(&ev));
          PetscCall(VecDestroy(&ev2));
          PetscCall(VecDestroy(&evtilde));
      }
    }
    PetscCall(MatDestroy(&PPT));
    if (0) {
        PetscCall(KSPGetOperators(ksp, &Amat, &Pmat));
        PetscCall(KSPSetOperators(ksp, Amat, Pmat));
        PetscCall(PCSetUp(pc));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

// BCGS test case
int main(int argc, char **argv)
{
  DM          dm, cdm;
  Vec         u, f, x;
  Mat         M, MC, Restrict, Interp;
  SNES        snes;
  PetscRandom r;
  PetscInt    nconv;
  EPS         eps;
  AppCtx      user;
  PetscScalar diagonal = 1.0;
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
  PetscCall(DMCreateGlobalVector(dm, &u));
  PetscCall(DMCreateGlobalVector(dm, &f));

  PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &r));
  PetscCall(PetscRandomSetType(r, PETSCRAND48));
  PetscCall(VecSetRandom(u, r));
  PetscCall(PetscRandomDestroy(&r));

  PetscCall(SetUpWilson(dm, PETSC_TRUE, &M, &user));
  //PetscCall(PetscCheckWilsonWithGrid(dm, M, u, f));
#if 1
  KSP kspFine;
  Vec ukspf, fkspf;

  PetscCall(MatSetDM(M, dm));
  PetscCall(DMCreateGlobalVector(dm, &ukspf));
  PetscCall(DMCreateGlobalVector(dm, &fkspf));
  PetscCall(VecCopy(u, ukspf));
  PetscCall(KSPCreate(comm, &kspFine));
  PetscCall(KSPSetOperators(kspFine, M, M));
  PetscCall(KSPSetOptionsPrefix(kspFine, "ksp_pre_solve_"));
  PetscCall(KSPSetFromOptions(kspFine));
  PetscCall(KSPSetApplicationContext(kspFine, &user));
  PetscCall(KSPSolve(kspFine, ukspf, fkspf));
  PetscReal fksp_norm;
  PetscCall(VecNorm(fkspf, NORM_2, &fksp_norm));
  PetscCall(PetscPrintf(comm, "Unpreconditioned solution norm: %g\n", fksp_norm));
#endif
  PetscCall(SetupCoarseSpace(comm, &cdm, &user));
  PetscCall(SetupDiscretization(cdm, &user));
  PetscCall(SetupAuxDiscretization(cdm, &user));
  PetscCall(RestrictGaugeField(dm, cdm));
  PetscCall(SetUpWilson(cdm, PETSC_FALSE, &MC, &user));
  PetscCall(DMSetCoarseDM(dm, cdm));

  PetscCall(RestrictGaugeField(dm, cdm));// Restrict the grid to get the initial guess.

  PetscCall(SNESCreate(PETSC_COMM_WORLD, &snes));
  PetscCall(SNESSetFromOptions(snes));
  PetscCall(SNESSetDM(snes, dm));
  PetscCall(SNESSetApplicationContext(snes,(void *)&user));
  PetscCall(DMSNESSetFunctionLocal(dm, FormFunction, (void *) &user));
  PetscCall(DMSNESSetJacobianLocal(dm, FormJacobian, (void *) &user));

  KSP ksp;
  PC  pc;
  Mat Id;

  PetscCall(MatCreateDense(PETSC_COMM_WORLD, 4*4*4*4*12, 4*4*4*4*12, PETSC_DECIDE, PETSC_DECIDE, NULL, &Id));
  //PetscCall(MatCreateDense(PETSC_COMM_WORLD, 8*8*8*8*12, 4*4*4*4*12, PETSC_DECIDE, PETSC_DECIDE, NULL, &Interp));
  PetscCall(MatZeroEntries(Id));
  PetscCall(MatShift(Id, diagonal));

  PetscCall(SNESGetKSP(snes, &ksp));
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(SetupRestriction(dm, &Restrict, &user));
  //PetscCall(SetupInterpolation(dm, &Interp, &user));
  PetscCall(MatViewFromOptions(Id, NULL, "-pre_solve_identity_view"));
  PetscCall(MatViewFromOptions(Restrict, NULL, "-pre_solve_restrict_view"));
  PetscCall(MatTransposeMatMult(Restrict, Id, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &Interp));
  PetscCall(MatViewFromOptions(Interp, NULL, "-pre_solve_interp_view"));
  PetscCall(MatDestroy(&Id));
  PetscCall(PCMGSetRestriction(pc, 1, Restrict));
  PetscCall(PCMGSetInterpolation(pc, 1, Interp));

  PetscCall(MatSetDM(M, dm));
  PetscCall(EPSCreate(comm, &eps));
  PetscCall(EPSSetOperators(eps, M, NULL));
  PetscCall(EPSSetFromOptions(eps));
  if (user.checkEigenvector) PetscCall(EPSSolve(eps));

  user.snes = snes;
  user.dm   = dm;
  (&user)->eps  = eps;
  user.A    = M;

  PetscCall(SNESMonitorSet(snes, Monitor, &user, NULL));
  PetscCall(SNESSolve(snes, u, f));
  PetscReal snes_norm, upcmpc;
  PetscCall(VecNorm(f, NORM_2, &snes_norm));
  PetscCall(VecAXPY(f, -1, fkspf));
  PetscCall(VecNorm(f, NORM_2, &upcmpc));
  PetscCall(PetscPrintf(comm, "Multigrid solution norm: %g, Unpreconditioned solution norm: %g, ||pc-unpc||_2: %g\n", snes_norm, fksp_norm, upcmpc));


  PetscCall(VecDestroy(&u));
  PetscCall(VecDestroy(&f));
  PetscCall(MatDestroy(&M));
  PetscCall(DMDestroy(&dm));

  PetscCall(SlepcFinalize());
  PetscCall(PetscFinalize());

  return 0;
}

/*TEST
  build:
    requires: complex bamg fftw slepc
  test:
    suffix: wilson_bamg
    args: -dm_plex_dim 4 -dm_plex_shape hypercubic -dm_view -dm_plex_box_faces 8,8,8,8\
    -coarse_dm_plex_shape hypercubic -coarse_dm_plex_box_faces 4,4,4,4 -coarse_dm_plex_dim 4\
    --grid 8.8.8.8 -grid_file ${GRID_LATTICE_FILE}\
    -snes_max_it 10 -ksp_rtol 1e-8 -pc_type mg -pc_mg_galerkin -pc_mg_adapt_interp_coarse_space eigenvector\
    -pc_mg_adapt_interp_n 8 -pc_mg_mesp_ksp_type richardson -pc_mg_mesp_ksp_richardson_self_scale\
    -pc_mg_mesp_ksp_max_it 100 -pc_mg_mesp_pc_type none -mg_levels_pc_type none\
    -pc_mg_galerkin none -pc_mg_levels 2 -snes_max_linear_solve_fail 1000\
    -pc_mg_adapt_interp_eps_monitor -pc_mg_mesp_ksp_monitor\
    -pc_mg_adapt_interp_eps_nev 24 -pc_mg_mesp_monitor\
    -pc_mg_adapt_interp_eps_type krylovschur -pc_mg_adapt_interp_eps_smallest_real -pc_mg_log\
    -log_view -ksp_view -pc_mg_mesp_ksp_view -snes_view\
    -eps_nev 12 -eps_smallest_real -eps_monitor -snes_monitor -ksp_monitor\
    -ksp_monitor_true_residual -ksp_converged_reason -snes_converged_reason\
    -ksp_rtol 1e-10 -ksp_pre_solve_ksp_view -ksp_pre_solve_ksp_monitor_true_residual\
    -ksp_pre_solve_ksp_type gmres -ksp_pre_solve_pc_type_none
TEST*/
