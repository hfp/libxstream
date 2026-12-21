/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Scalar code in C89 form: the host compiles this file as well (reference). */

#include <opencl/libxstream_common.h>
#include <opencl/libxstream_bezier.h>
#include <opencl/libxstream_tree.h>

/* most Newton iterations per candidate */
#if !defined(RAYCASTING_NITER)
# define RAYCASTING_NITER 8
#endif
/* how far (parameter) a solution may lie outside of [0, 1] */
#if !defined(RAYCASTING_SLACK)
# define RAYCASTING_SLACK 1E-4f
#endif
/* most steps along a path (Branin) per candidate */
#if !defined(RAYCASTING_NPATH)
# define RAYCASTING_NPATH 64
#endif
/* work-group of the main kernel (x by y) and of the queue (both): the host pads the image to twice these */
#if !defined(RAYCASTING_WGX)
# define RAYCASTING_WGX 8
#endif
#if !defined(RAYCASTING_WGY)
# define RAYCASTING_WGY 8
#endif
#define RAYCASTING_WG (RAYCASTING_WGX * RAYCASTING_WGY)
/* state of the ray (planes, direction, offsets, l and its norm) in local memory, a slot per work-item (device) */
#if !defined(RAYCASTING_SLM)
# if defined(LIBXSTREAM_CPU)
#   define RAYCASTING_SLM 0
# else
#   define RAYCASTING_SLM 1
# endif
#endif
/* most levels of subdivision of a candidate (certified solver) */
#if !defined(RAYCASTING_SPLITS)
# define RAYCASTING_SPLITS 16
#endif
/* most more halvings of a piece in one direction than in the other (certified solver) */
#if !defined(RAYCASTING_ASPECT)
# define RAYCASTING_ASPECT 2
#endif
/* most Newton iterations within a certified piece, and of a safeguarded 1D Newton */
#if !defined(RAYCASTING_NLEAF)
# define RAYCASTING_NLEAF 8
#endif
#if !defined(RAYCASTING_NSAFE)
# define RAYCASTING_NSAFE 40
#endif
/* continuation (pass 2): where a root of the coarse neighbours' patch continues, candidates are skipped (1) or not (0) */
#if !defined(RAYCASTING_COHERENT)
# define RAYCASTING_COHERENT 1
#endif
/* width of the bracket that ends the steps to the crossing of a trim piece */
#if !defined(RAYCASTING_ROOTTOL)
# define RAYCASTING_ROOTTOL 1E-6f
#endif
/* steps to the crossing of a trim piece (Illinois); trimming (1) or none in the scene (0) */
#if !defined(RAYCASTING_NTRIM)
# define RAYCASTING_NTRIM 20
#endif
#if !defined(RAYCASTING_TRIMMED)
# define RAYCASTING_TRIMMED 1
#endif
/* trim piece: degree, least and largest u, v at both ends, then (U, V, W) per control point (RAYCASTING_CURVE) */
#if !defined(RAYCASTING_CURVE)
# define RAYCASTING_CURVE 5
#endif
/* trimming per candidate: its pieces (first, count of items), its surface's pieces (first, count), and maps */
#if !defined(RAYCASTING_TRIM)
# define RAYCASTING_TRIM 4
#endif
#if !defined(RAYCASTING_TMAP)
# define RAYCASTING_TMAP 16
#endif
/* intersections per pixel in order (certified solver): at most this many (frame[14] at run time), one is the nearest */
#if !defined(RAYCASTING_ROOTS)
# if defined(RAYCASTING_MAXROOTS) /* host (raycasting.h): as many as any frame asks */
#   define RAYCASTING_ROOTS RAYCASTING_MAXROOTS
# else
#   define RAYCASTING_ROOTS 1
# endif
#endif
/* intersections closer than this (relative to t) are one: met twice where pieces, candidates, or patches meet */
#if !defined(RAYCASTING_MERGE)
# define RAYCASTING_MERGE 1E-4f
#endif
/* beyond any t: no root found yet */
#define RAYCASTING_FAR 3.0E38f
/* solver 2: Newton's root bounds the certified solver slightly beyond it (relative), which finds it again */
#if !defined(RAYCASTING_MARGIN)
# define RAYCASTING_MARGIN 1.0E-3f
#endif
#if (16 < RAYCASTING_SPLITS)
# error "RAYCASTING_SPLITS too large for the codes of pieces"
#endif
#define RAYCASTING_EPS 1.1920929E-7f
/* unit roundoff of float */
#define RAYCASTING_UROUND 5.9604645E-8f
/* RAYCASTING_RIGOROUS: decisions of the certificate only beyond bounds of their rounding errors (not by default) */
#if defined(RAYCASTING_RIGOROUS)
/* bound of the rounding error of an entry of component C of the current piece: projection, then de Casteljau */
# define RAYCASTING_E(ST, C) ((ST)->scale * (ST)->mag[C])
#else
# define RAYCASTING_E(ST, C) 0.0f
#endif
/* a kernel built for one solver (RAYCASTING_SOLVER) carries the other's code not */
#if defined(RAYCASTING_SOLVER)
# define RAYCASTING_SOLVE(SOLVER) RAYCASTING_SOLVER
#else
# define RAYCASTING_SOLVE(SOLVER) (SOLVER)
#endif

/**
 * A version built for one pair of degrees (RAYCASTING_PU and RAYCASTING_PV, with BEZIER_MAXDEG
 * their maximum) has them constant; otherwise BEZIER_MAXDEG bounds them. Loops run to these
 * bounds (MU, MV) guarded by the degrees, and private arrays have them as strides: unrolled,
 * every index is a constant, which keeps the arrays in registers.
 */
#if defined(RAYCASTING_PU) && defined(RAYCASTING_PV)
# define RAYCASTING_MU RAYCASTING_PU
# define RAYCASTING_MV RAYCASTING_PV
# define RAYCASTING_DEGU(PU) ((void)(PU), RAYCASTING_PU)
# define RAYCASTING_DEGV(PV) ((void)(PV), RAYCASTING_PV)
#else
# define RAYCASTING_MU BEZIER_MAXDEG
# define RAYCASTING_MV BEZIER_MAXDEG
# define RAYCASTING_DEGU(PU) (PU)
# define RAYCASTING_DEGV(PV) (PV)
#endif
#define RAYCASTING_M (RAYCASTING_MU > RAYCASTING_MV ? RAYCASTING_MU : RAYCASTING_MV)
/* loops bounded by the degrees: unrolled up to degree 3 (beyond, forced unrolling stalls the build) */
#if (RAYCASTING_MU <= 3) && (RAYCASTING_MV <= 3)
# define RAYCASTING_UNROLL(N) UNROLL_FORCE(N)
#else
# define RAYCASTING_UNROLL(N) UNROLL_AUTO
#endif
/* first float of control point (i, j) in ray space (f1, f2, f3, W), and floats of a net */
#define RAYCASTING_G(I, J) (4 * ((J) * (RAYCASTING_MU + 1) + (I)))
#define RAYCASTING_NET (4 * (RAYCASTING_MU + 1) * (RAYCASTING_MV + 1))
/* coefficient (i, j) of det J (2 pu by 2 pv), and its size */
#define RAYCASTING_D(I, J) ((J) * 2 * RAYCASTING_MU + (I))
#define RAYCASTING_NDET (4 * RAYCASTING_MU * RAYCASTING_MV)
/* whether coefficient (a, b) of det J lies on the line of a collapsed edge (raycasting_collapsed) */
#define RAYCASTING_ONEDGE(MASK, A, B, PU, PV) ( \
  (0 != ((MASK) & 1) && 0 == (A)) || (0 != ((MASK) & 2) && 2 * (PU) - 1 == (A)) || \
  (0 != ((MASK) & 4) && 0 == (B)) || (0 != ((MASK) & 8) && 2 * (PV) - 1 == (B)))

/* coefficient i of polynomial r: along u (r: v-index and component), along v (r: u-index and component) */
#define RAYCASTING_GU(I, R) (RAYCASTING_G(I, (R) >> 2) + ((R) & 3))
#define RAYCASTING_GV(I, R) (RAYCASTING_G((R) >> 2, I) + ((R) & 3))

/* Highest set bit of a non-zero mask below 1 << n (n at most 32). */
#define RAYCASTING_TOPBIT(MASK, N, RESULT) { \
  int topbit_l_; \
  RESULT = 0; \
  UNROLL_AUTO for (topbit_l_ = 0; topbit_l_ < (N); ++topbit_l_) { \
    if (0 != (((MASK) >> topbit_l_) & 1)) RESULT = topbit_l_; \
  } \
}


/* state of the ray in a solver (raycasting_solve_t): offsets of n1, n2, dir, d, l, and lnorm, and its size */
#define RAYCASTING_RN1 0
#define RAYCASTING_RN2 3
#define RAYCASTING_RDIR 6
#define RAYCASTING_RD 9
#define RAYCASTING_RL 12
#define RAYCASTING_RLNORM 18
#define RAYCASTING_NRAY 19
#define RAYCASTING_N1(ST, C) RAYCASTING_R(ST, RAYCASTING_RN1 + (C))
#define RAYCASTING_N2(ST, C) RAYCASTING_R(ST, RAYCASTING_RN2 + (C))
#define RAYCASTING_DIR(ST, C) RAYCASTING_R(ST, RAYCASTING_RDIR + (C))
#define RAYCASTING_OFS(ST, C) RAYCASTING_R(ST, RAYCASTING_RD + (C))
#define RAYCASTING_L(ST, C) RAYCASTING_R(ST, RAYCASTING_RL + (C))
#define RAYCASTING_LNORM(ST) RAYCASTING_R(ST, RAYCASTING_RLNORM)
#if (0 != RAYCASTING_SLM)
# define RAYCASTING_R(ST, I) ((ST)->ray[(I) * RAYCASTING_WG])
/* a solver's state in a kernel: its ray in the work-item's slot of local array R (LID: local linear id) */
# define RAYCASTING_SLOT(ST, R, LID) (ST).ray = (R) + (LID)
#else
# define RAYCASTING_R(ST, I) ((ST)->ray[I])
# define RAYCASTING_SLOT(ST, R, LID) (void)(LID)
#endif
/* counters of the certificate where the host asks for them (RAYCASTING_TALLY), nothing on a device */
#if defined(RAYCASTING_TALLY)
# define RAYCASTING_COUNT(ST, I) ++(ST)->tally[I]
# define RAYCASTING_SUM(ST) RAYCASTING_TALLY(ST)
#else
# define RAYCASTING_COUNT(ST, I) (void)0
# define RAYCASTING_SUM(ST) (void)0
#endif
/**
 * Ray of the certified solver in ray space: planes (n1, d[0]) and (n2, d[1]), and the direction
 * with d[2] = -dir.eye, i.e., f3 = dir.X + d[2] W is t |dir|^2 W. The Pluecker coordinates l of
 * the ray are the wedge of both planes (homogeneous), so det J = l.(P_u ^ P_v). Keeps the nearest root t (with
 * (u, v) in the candidate, and found if the current candidate gave it), the domain of the current
 * piece within the candidate, and counts the work.
 */
typedef struct raycasting_solve_t {
#if (0 != RAYCASTING_SLM)
  local float* ray; /* n1, n2, dir, d, l, and lnorm (RAYCASTING_R): this work-item's slot, strided */
#else
  float ray[RAYCASTING_NRAY]; /* n1, n2, dir, d, l, and lnorm (RAYCASTING_R) */
#endif
  float dd, tmin, t, u, v, dom[4];
  int pu, pv, found, nodes, nevals, unresolved;
#if defined(RAYCASTING_RIGOROUS)
  float mag[4], scale; /* per component: magnitude of the projection; scale * mag is the error of an entry */
#endif
  global const float* net; /* the candidate's control points (homogeneous): t of a root */
  global const float* curves; /* trimming (raycasting_keep) of candidate cand, none if trim is NULL */
  global const int *tcurve, *titems, *trim;
  global const float* tmap;
  int cand;
#if defined(RAYCASTING_TALLY)
  int tally[RAYCASTING_NTALLY]; /* RAYCASTING_TALLY_*, raycasting.h */
#endif
#if (1 < RAYCASTING_ROOTS)
  float rt[RAYCASTING_ROOTS], ru[RAYCASTING_ROOTS], rv[RAYCASTING_ROOTS]; /* roots in order */
  int rc[RAYCASTING_ROOTS], nroots, nkept; /* candidate of a root, roots wanted (one: t only), and kept */
#endif
} raycasting_solve_t;


inline float raycasting_dot(const float* a, const float* b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}


inline void raycasting_cross(const float* a, const float* b, float* r)
{
  r[0] = a[1] * b[2] - a[2] * b[1];
  r[1] = a[2] * b[0] - a[0] * b[2];
  r[2] = a[0] * b[1] - a[1] * b[0];
}


/* a b - c d by Kahan's difference of products (fma): rounded once, zero for parallel vectors whatever contracts. */
inline float raycasting_dop(float a, float b, float c, float d)
{
  const float w = c * d;
  return fma(a, b, -w) + fma(-c, d, w);
}


inline void raycasting_normalize(float* a)
{
  const float n2 = raycasting_dot(a, a);
  const float s = (0.0f < n2 ? 1.0f / (float)sqrt(n2) : 0.0f);
  a[0] *= s;
  a[1] *= s;
  a[2] *= s;
}


/**
 * Ray of pixel (x, y): the eye, and a direction (not normalized) as the frame spans the image asked for
 * (frame[16] by frame[17]); pixels of a padded image beyond it extend the view.
 */
inline void raycasting_ray(global const float* restrict frame, int x, int y, float* eye, float* dir)
{
  const float sx = 2.0f * ((float)x + 0.5f) / frame[16] - 1.0f;
  const float sy = 1.0f - 2.0f * ((float)y + 0.5f) / frame[17];
  int c;
  UNROLL_FORCE(3) for (c = 0; c < 3; ++c) {
    eye[c] = frame[c];
    dir[c] = frame[9 + c] + sx * frame[3 + c] + sy * frame[6 + c];
  }
}


/* Two planes whose intersection is the ray: normals n1 and n2, offsets d[0] and d[1]. */
inline void raycasting_planes(const float* eye, const float* dir, float* n1, float* n2, float* d)
{
  if (fabs(dir[0]) > fabs(dir[1]) && fabs(dir[0]) > fabs(dir[2])) { /* avoid the largest component */
    n1[0] = dir[1];
    n1[1] = -dir[0];
    n1[2] = 0.0f;
  }
  else {
    n1[0] = 0.0f;
    n1[1] = dir[2];
    n1[2] = -dir[1];
  }
  raycasting_normalize(n1);
  raycasting_cross(n1, dir, n2);
  raycasting_normalize(n2);
  d[0] = -raycasting_dot(n1, eye);
  d[1] = -raycasting_dot(n2, eye);
}


/**
 * Point s (homogeneous), plane distances g (both times W), and their Jacobian jac (row by row)
 * of a patch at (u, v). Control points are homogeneous (X, W): the distance n.X/W + d of a
 * rational patch vanishes where the polynomial n.X + d W does.
 */
inline void raycasting_eval(global const float* restrict cp, int pu, int pv, const float* n1, const float* n2,
  const float* d, float u, float v, float* s, float* g, float* jac)
{
  float su[4], sv[4];
  bezier_patch(cp, pu, pv, 4, u, v, s, su, sv);
  g[0] = raycasting_dot(n1, s) + d[0] * s[3];
  g[1] = raycasting_dot(n2, s) + d[1] * s[3];
  jac[0] = raycasting_dot(n1, su) + d[0] * su[3];
  jac[1] = raycasting_dot(n1, sv) + d[0] * sv[3];
  jac[2] = raycasting_dot(n2, su) + d[1] * su[3];
  jac[3] = raycasting_dot(n2, sv) + d[1] * sv[3];
}


/* Parameter t of a point s (homogeneous) along the ray if (u, v) lies within the patch and t > tmin, else -1. */
inline float raycasting_param(const float* s, const float* eye, const float* dir, float tmin, float u, float v)
{
  float result = -1.0f;
  if (-RAYCASTING_SLACK <= u && u <= 1.0f + RAYCASTING_SLACK && -RAYCASTING_SLACK <= v && v <= 1.0f + RAYCASTING_SLACK) {
    float q[3], t;
    int c;
    UNROLL_FORCE(3) for (c = 0; c < 3; ++c) q[c] = s[c] / s[3] - eye[c];
    t = raycasting_dot(q, dir) / raycasting_dot(dir, dir);
    if (tmin < t) result = t;
  }
  return result;
}


/**
 * Whether the residual g of Newton is within tol relative to the weight w. Summed in float as on
 * the device: a host build's fabs is double, and would widen the sum and the product.
 */
inline int raycasting_within(const float* g, float tol, float w)
{
  const float r = (float)fabs(g[0]) + (float)fabs(g[1]);
  return (r <= tol * w ? 1 : 0);
}


/**
 * Newton from (u, v) where both plane distances vanish. Returns t of the point (u, v) along
 * the ray, or a negative value if Newton did not converge within the patch or the point lies
 * before tmin. Counts the evaluations.
 */
inline float raycasting_newton(global const float* restrict cp, int pu, int pv, const float* eye, const float* dir,
  const float* n1, const float* n2, const float* d, float tol, float tmin, float* u, float* v, int* nevals)
{
  float s[4], g[2], jac[4], result = -1.0f;
  int it, done = 0; /* 1: converged, -1: singular */
  for (it = 0; it < RAYCASTING_NITER; ++it) { /* fixed trip count: an early exit was miscompiled */
    if (0 != done) continue;
    ++*nevals;
    raycasting_eval(cp, pu, pv, n1, n2, d, *u, *v, s, g, jac);
    if (0 != raycasting_within(g, tol, s[3])) done = 1;
    else {
      const float det = jac[0] * jac[3] - jac[1] * jac[2];
      if (0.0f != det) {
        *u -= (g[0] * jac[3] - g[1] * jac[1]) / det;
        *v -= (jac[0] * g[1] - jac[2] * g[0]) / det;
        *u = (*u < -1.0f ? -1.0f : (*u > 2.0f ? 2.0f : *u)); /* keep diverging steps bounded */
        *v = (*v < -1.0f ? -1.0f : (*v > 2.0f ? 2.0f : *v));
      }
      else done = -1;
    }
  }
  if (1 == done) result = raycasting_param(s, eye, dir, tmin, *u, *v);
  return result;
}


/* Corrects (u, v) toward the curve where g is parallel to e (unit): removes the part of g orthogonal to e. */
inline void raycasting_steer(global const float* restrict cp, int pu, int pv, const float* n1, const float* n2,
  const float* d, const float* e, float* u, float* v, float* s, float* g, float* jac, int* nevals)
{
  const float k = g[0] * e[0] + g[1] * e[1], r0 = g[0] - k * e[0], r1 = g[1] - k * e[1];
  const float det = jac[0] * jac[3] - jac[1] * jac[2];
  if (0.0f != det) {
    *u -= (r0 * jac[3] - r1 * jac[1]) / det;
    *v -= (jac[0] * r1 - jac[2] * r0) / det;
    ++*nevals;
    raycasting_eval(cp, pu, pv, n1, n2, d, *u, *v, s, g, jac);
  }
}


/**
 * Branin's method from (u, v): follows the curve where the plane distances g stay parallel to
 * e, i.e., the section of the patch with one plane of the pencil around the ray (e = (0, 0):
 * the plane through the start, as Branin has it). Steps of length h go along adj(J) g, oriented
 * as Newton's step at the start and reversing by itself where det J changes sign; each step is
 * corrected toward the curve. Once g reverses its direction, a root is passed, and Newton
 * finishes. Returns t as Newton does.
 */
inline float raycasting_branin(global const float* restrict cp, int pu, int pv, float h, const float* e,
  const float* eye, const float* dir, const float* n1, const float* n2, const float* d, float tol, float tmin,
  float* u, float* v, int* nevals)
{
  float s[4], g[2], jac[4], ee[2], sigma, result = -1.0f;
  int it, done = 0; /* 1: root passed or reached, -1: left the patch or stopped */
  ++*nevals;
  raycasting_eval(cp, pu, pv, n1, n2, d, *u, *v, s, g, jac);
  if (0.0f != e[0] || 0.0f != e[1]) { /* the plane of e, oriented toward g */
    const float k = (0.0f <= g[0] * e[0] + g[1] * e[1] ? 1.0f : -1.0f);
    ee[0] = k * e[0];
    ee[1] = k * e[1];
    for (it = 0; it < 3; ++it) raycasting_steer(cp, pu, pv, n1, n2, d, ee, u, v, s, g, jac, nevals);
  }
  else {
    const float len = (float)sqrt(g[0] * g[0] + g[1] * g[1]);
    ee[0] = (0.0f < len ? g[0] / len : 1.0f);
    ee[1] = (0.0f < len ? g[1] / len : 0.0f);
  }
  sigma = (0.0f < jac[0] * jac[3] - jac[1] * jac[2] ? -1.0f : 1.0f); /* Newton: -adj(J) g / det J */
  if (0 != raycasting_within(g, tol, s[3])) done = 1;
  for (it = 0; it < RAYCASTING_NPATH; ++it) {
    float a0, a1, len;
    if (0 != done) continue;
    a0 = jac[3] * g[0] - jac[1] * g[1]; /* adj(J) g */
    a1 = jac[0] * g[1] - jac[2] * g[0];
    len = (float)sqrt(a0 * a0 + a1 * a1);
    if (0.0f < len) { /* predictor, then corrector */
      *u += sigma * h * a0 / len;
      *v += sigma * h * a1 / len;
      ++*nevals;
      raycasting_eval(cp, pu, pv, n1, n2, d, *u, *v, s, g, jac);
      raycasting_steer(cp, pu, pv, n1, n2, d, ee, u, v, s, g, jac, nevals);
      if (0.0f >= g[0] * ee[0] + g[1] * ee[1] || 0 != raycasting_within(g, tol, s[3])) done = 1;
      else if (-1.0f > *u || 2.0f < *u || -1.0f > *v || 2.0f < *v) done = -1;
    }
    else done = -1; /* singular point other than a root */
  }
  if (1 == done) result = raycasting_newton(cp, pu, pv, eye, dir, n1, n2, d, tol, tmin, u, v, nevals);
  return result;
}


/* In place: the piece dom = [u0, u1] x [v0, v1] of a net in ray space. */
inline void raycasting_piece(float* g, int pu, int pv, const float* dom)
{
  BEZIER_CUT(g, RAYCASTING_GU, pu, RAYCASTING_MU, 4 * (pv + 1), 4 * (RAYCASTING_MV + 1), dom[0], dom[1])
  BEZIER_CUT(g, RAYCASTING_GV, pv, RAYCASTING_MV, 4 * (pu + 1), 4 * (RAYCASTING_MU + 1), dom[2], dom[3])
}


/* 1 if component c of the control points is beyond e (positive), -1 if below -e, 0 otherwise. */
inline int raycasting_onesign(const float* g, int c, int pu, int pv, float e)
{
  int i, j, pos = 1, neg = 1;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (i <= pu && j <= pv) {
        const float x = g[RAYCASTING_G(i, j) + c];
        if (!(e < x)) pos = 0;
        if (!(-e > x)) neg = 0;
      }
    }
  }
  return (0 != pos ? 1 : (0 != neg ? -1 : 0));
}


/**
 * Whether t over a piece (positive weights: within its control points') may fall into (tlo, thi),
 * where thi negative means no upper bound: f3 = t |dir|^2 W, compared without a division.
 */
inline int raycasting_tspan(const float* g, int pu, int pv, float dd, float tlo, float thi, float e2, float e3)
{
  const float a = tlo * dd, b = thi * dd;
  int i, j, above = 0, below = (0.0f > thi ? 1 : 0); /* thi negative: no upper bound */
#if !defined(RAYCASTING_RIGOROUS)
  (void)e2;
  (void)e3;
#endif
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (i <= pu && j <= pv) {
        const float f = g[RAYCASTING_G(i, j) + 2], w = g[RAYCASTING_G(i, j) + 3];
#if defined(RAYCASTING_RIGOROUS) /* within the errors: may reach */
        if (f > a * w - (e2 + fabs(a) * e3 + 4.0f * RAYCASTING_UROUND * (fabs(f) + fabs(a * w)))) above = 1;
        if (f < b * w + (e2 + fabs(b) * e3 + 4.0f * RAYCASTING_UROUND * (fabs(f) + fabs(b * w)))) below = 1;
#else
        if (f > a * w) above = 1;
        if (f < b * w) below = 1;
#endif
      }
    }
  }
  return (0 != above && 0 != below ? 1 : 0);
}


/**
 * One difference v = (v0, v1) of the graph certificate (raycasting_graph): c holds the clockwise (c[0], c[1]) and
 * counterclockwise boundary (c[2], c[3]) of the cone of the differences so far, none while c[4] is nonzero. Returns
 * 0 if the cone with v spans pi or more (no open half-plane). Cross products are differences of products (fma).
 */
inline int raycasting_cone(float v0, float v1, float* c)
{
  const float av = raycasting_dop(c[0], v1, c[1], v0), vb = raycasting_dop(v0, c[3], v1, c[2]); /* signs only */
  int result = 1;
  if (0.0f == v0 && 0.0f == v1) result = 0; /* a zero difference: not strictly monotone */
  else if (0.0f != c[4]) {
    c[0] = c[2] = v0;
    c[1] = c[3] = v1;
    c[4] = 0.0f;
  }
  else if (0.0f <= av && 0.0f <= vb && (0.0f < raycasting_dop(c[0], c[3], c[1], c[2]) || 0.0f < v0 * c[0] + v1 * c[1])) {}
  else if (0.0f > av && 0.0f < vb) { /* clockwise of a, and b within pi */
    c[0] = v0;
    c[1] = v1;
  }
  else if (0.0f < av && 0.0f > vb) { /* counterclockwise of b, and a within pi */
    c[2] = v0;
    c[3] = v1;
  }
  else result = 0;
  return result;
}


/* Bisector w (unit) of the boundaries of a cone (raycasting_cone); 0 if there is none. */
inline int raycasting_bisector(const float* c, float* w)
{
  const float la = (float)sqrt(c[0] * c[0] + c[1] * c[1]), lb = (float)sqrt(c[2] * c[2] + c[3] * c[3]);
  const float x = c[0] * lb + c[2] * la, y = c[1] * lb + c[3] * la, len2 = x * x + y * y;
  int result = 0;
  if (0.0f < len2) {
    const float s = 1.0f / (float)sqrt(len2);
    w[0] = x * s;
    w[1] = y * s;
    result = 1;
  }
  return result;
}


/* Whether h = w.v exceeds its error for a difference v whose components err by e0 and e1. */
inline int raycasting_rising(const float* w, float v0, float v1, float e0, float e1)
{
  return (w[0] * v0 + w[1] * v1 > fabs(w[0]) * e0 + fabs(w[1]) * e1
    + 3.0f * RAYCASTING_UROUND * (fabs(w[0] * v0) + fabs(w[1] * v1)) ? 1 : 0);
}


/**
 * Graph certificate along direction dirn (0: u, 1: v): if the differences of (f1, f2) between
 * neighbors along dirn lie in an open half-plane, w (unit, the bisector of their cone) makes
 * h = w.(f1, f2) strictly increasing along dirn, i.e., the section of the piece with the plane
 * of the pencil that w selects is a graph over the other direction. With RAYCASTING_RIGOROUS, the
 * differences err by e0 and e1, and 2 means that h rises only within these errors (undecided).
 */
inline int raycasting_graph(const float* g, int pu, int pv, int dirn, float* w, float e0, float e1)
{
  float c[5] = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  int i, j, result = 1;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if ((0 == dirn ? (i < pu && j <= pv) : (i <= pu && j < pv)) && 0 != result) {
        const int q = RAYCASTING_G(i, j), r = (0 == dirn ? RAYCASTING_G(i + 1, j) : RAYCASTING_G(i, j + 1));
        result = raycasting_cone(g[r] - g[q], g[r + 1] - g[q + 1], c);
      }
    }
  }
  if (0 != result) result = raycasting_bisector(c, w);
#if defined(RAYCASTING_RIGOROUS)
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if ((0 == dirn ? (i < pu && j <= pv) : (i <= pu && j < pv)) && 1 == result) {
        const int q = RAYCASTING_G(i, j), r = (0 == dirn ? RAYCASTING_G(i + 1, j) : RAYCASTING_G(i, j + 1));
        if (0 == raycasting_rising(w, g[r] - g[q], g[r + 1] - g[q + 1], e0, e1)) result = 2;
      }
    }
  }
#else
  (void)e0;
  (void)e1;
#endif
  return result;
}


/* Binomial coefficient (constant where the degrees are). */
inline float raycasting_binom(int n, int k)
{
  float result = 1.0f;
  int i;
  RAYCASTING_UNROLL(RAYCASTING_M) for (i = 1; i <= RAYCASTING_M; ++i) {
    if (i <= k) result = result * (float)(n - k + i) / (float)i;
  }
  return result;
}


/**
 * Coefficient (a, b) of det J over a piece (degree 2 pu - 1 by 2 pv - 1): the Bernstein coefficient
 * times C(2 pu - 1, a) C(2 pv - 1, b), from its net g: det J = l.(P_u ^ P_v) = f1_u f2_v - f1_v f2_u (Binet-Cauchy), a product of
 * differences of the net. The sum of magnitudes goes into mag (rounding), and with RAYCASTING_RIGOROUS the error
 * that differences erring by e0 and e1 (f1, f2) carry into the coefficient goes into prop.
 */
inline float raycasting_jcoef(const float* g, int pu, int pv, int a, int b, float* mag, float* prop, float e0, float e1)
{
  float sum = 0.0f, total = 0.0f, carried = 0.0f;
#if defined(RAYCASTING_RIGOROUS)
  const int carry = (0.0f != e0 || 0.0f != e1 ? 1 : 0); /* zero errors drop the work: x * 0 is not 0 for IEEE */
#endif
  int i, j;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) { /* f_u at (i, j), f_v at (k, l) */
    RAYCASTING_UNROLL(RAYCASTING_MU) for (i = 0; i < RAYCASTING_MU; ++i) {
      const int k = a - i, l = b - j;
      if (i < pu && j <= pv && 0 <= k && k <= pu && 0 <= l && l < pv) {
        const float s = raycasting_binom(pu - 1, i) * raycasting_binom(pu, k) * raycasting_binom(pv, j)
                      * raycasting_binom(pv - 1, l);
        const float du0 = g[RAYCASTING_G(i + 1, j)] - g[RAYCASTING_G(i, j)];
        const float du1 = g[RAYCASTING_G(i + 1, j) + 1] - g[RAYCASTING_G(i, j) + 1];
        const float dv0 = g[RAYCASTING_G(k, l + 1)] - g[RAYCASTING_G(k, l)];
        const float dv1 = g[RAYCASTING_G(k, l + 1) + 1] - g[RAYCASTING_G(k, l) + 1];
        const float x = du0 * dv1, y = du1 * dv0;
        sum += s * (x - y);
        total += s * (fabs(x) + fabs(y));
#if defined(RAYCASTING_RIGOROUS)
        if (0 != carry) carried += s * ((fabs(du0) + fabs(dv0)) * e1 + (fabs(du1) + fabs(dv1)) * e0);
#endif
      }
    }
  }
#if !defined(RAYCASTING_RIGOROUS)
  (void)e0;
  (void)e1;
#endif
  *mag = total;
  *prop = carried;
  return sum;
}


/**
 * Edges of a piece (net g) that collapse to one point (f1 and f2 equal along them): u = 0, u = 1, v = 0, and v = 1
 * as bits 1, 2, 4, and 8. Along such an edge, det J vanishes: it has the factor u, 1 - u, v, or 1 - v, and the
 * coefficients of the rest are those of det J (raycasting_jcoef) without the edge's line, which is zero.
 */
inline int raycasting_collapsed(const float* g, int pu, int pv)
{
  int i, k, result = 15; /* the last column and row (pu, pv) by constant indices: the net stays in registers */
  RAYCASTING_UNROLL(RAYCASTING_MV) for (i = 1; i <= RAYCASTING_MV; ++i) {
    if (i <= pv) {
      if (g[RAYCASTING_G(0, i)] != g[RAYCASTING_G(0, 0)] || g[RAYCASTING_G(0, i) + 1] != g[RAYCASTING_G(0, 0) + 1]) {
        result &= ~1;
      }
      RAYCASTING_UNROLL(RAYCASTING_MU) for (k = 1; k <= RAYCASTING_MU; ++k) {
        if (k == pu
          && (g[RAYCASTING_G(k, i)] != g[RAYCASTING_G(k, 0)] || g[RAYCASTING_G(k, i) + 1] != g[RAYCASTING_G(k, 0) + 1]))
        {
          result &= ~2;
        }
      }
    }
  }
  RAYCASTING_UNROLL(RAYCASTING_MU) for (i = 1; i <= RAYCASTING_MU; ++i) {
    if (i <= pu) {
      if (g[RAYCASTING_G(i, 0)] != g[RAYCASTING_G(0, 0)] || g[RAYCASTING_G(i, 0) + 1] != g[RAYCASTING_G(0, 0) + 1]) {
        result &= ~4;
      }
      RAYCASTING_UNROLL(RAYCASTING_MV) for (k = 1; k <= RAYCASTING_MV; ++k) {
        if (k == pv
          && (g[RAYCASTING_G(i, k)] != g[RAYCASTING_G(0, k)] || g[RAYCASTING_G(i, k) + 1] != g[RAYCASTING_G(0, k) + 1]))
        {
          result &= ~8;
        }
      }
    }
  }
  return result;
}


/**
 * Sign of det J over a piece (net g): 1 or -1 where every coefficient has it beyond the rounding errors, else 0.
 * Coefficients on the line of a collapsed edge are left out (the sign is that of the rest). With RAYCASTING_RIGOROUS,
 * the differences of the net err by e0 and e1 (f1, f2), and 2 means a sign only within the error they carry.
 */
inline int raycasting_jsign(const float* g, int pu, int pv, float e0, float e1)
{
  const float bound = (float)(4 * pu * pv + 8) * RAYCASTING_EPS;
  const int mask = raycasting_collapsed(g, pu, pv);
  int a, b, pos = 1, neg = 1, sure = 1;
  RAYCASTING_UNROLL(2 * RAYCASTING_MV) for (b = 0; b < 2 * RAYCASTING_MV; ++b) {
    RAYCASTING_UNROLL(2 * RAYCASTING_MU) for (a = 0; a < 2 * RAYCASTING_MU; ++a) {
      if (a < 2 * pu && b < 2 * pv && !RAYCASTING_ONEDGE(mask, a, b, pu, pv)) {
        float mag, prop;
        const float e = raycasting_jcoef(g, pu, pv, a, b, &mag, &prop, e0, e1);
        if (!(bound * mag < e)) pos = 0;
        if (!(-bound * mag > e)) neg = 0;
        if (!(bound * mag + prop < fabs(e))) sure = 0;
      }
    }
  }
  return (0 != pos ? (0 != sure ? 1 : 2) : (0 != neg ? (0 != sure ? -1 : 2) : 0));
}


#if defined(RAYCASTING_RIGOROUS)
/* differences (I, J) of (f1, f2) along u and along v, and polynomials R (two per row or column) for BEZIER_CUT */
# define RAYCASTING_DU(I, J) (2 * ((J) * RAYCASTING_MU + (I)))
# define RAYCASTING_DV(I, J) (2 * ((J) * (RAYCASTING_MU + 1) + (I)))
# define RAYCASTING_DUU(I, R) (RAYCASTING_DU(I, (R) >> 1) + ((R) & 1))
# define RAYCASTING_DUV(I, R) (RAYCASTING_DU((R) >> 1, I) + ((R) & 1))
# define RAYCASTING_DVU(I, R) (RAYCASTING_DV(I, (R) >> 1) + ((R) & 1))
# define RAYCASTING_DVV(I, R) (RAYCASTING_DV((R) >> 1, I) + ((R) & 1))
# define RAYCASTING_NDIFF (2 * (RAYCASTING_MU + 1) * (RAYCASTING_MV + 1))


/* Magnitudes of the projection of a candidate's control points per component (RAYCASTING_E). */
inline void raycasting_magnitudes(global const float* restrict net, raycasting_solve_t* st)
{
  int i, j, c;
  UNROLL_FORCE(4) for (c = 0; c < 4; ++c) st->mag[c] = 0.0f;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (i <= st->pu && j <= st->pv) {
        union {
          float4 v;
          float s[4];
        } x;
        float m0, m1, m2;
        x.v = vload4(j * (st->pu + 1) + i, net);
        m0 = fabs(RAYCASTING_N1(st, 0) * x.s[0]) + fabs(RAYCASTING_N1(st, 1) * x.s[1]) + fabs(RAYCASTING_N1(st, 2) * x.s[2])
          + fabs(RAYCASTING_OFS(st, 0) * x.s[3]);
        m1 = fabs(RAYCASTING_N2(st, 0) * x.s[0]) + fabs(RAYCASTING_N2(st, 1) * x.s[1]) + fabs(RAYCASTING_N2(st, 2) * x.s[2])
          + fabs(RAYCASTING_OFS(st, 1) * x.s[3]);
        m2 = fabs(RAYCASTING_DIR(st, 0) * x.s[0]) + fabs(RAYCASTING_DIR(st, 1) * x.s[1])
          + fabs(RAYCASTING_DIR(st, 2) * x.s[2]) + fabs(RAYCASTING_OFS(st, 2) * x.s[3]);
        st->mag[0] = fmax(st->mag[0], m0);
        st->mag[1] = fmax(st->mag[1], m1);
        st->mag[2] = fmax(st->mag[2], m2);
        st->mag[3] = fmax(st->mag[3], fabs(x.s[3]));
      }
    }
  }
  st->scale = 4.0f * RAYCASTING_UROUND; /* projection */
}


/**
 * Differences of (f1, f2) of the current piece along dirn, from the differences of the candidate's control points:
 * projected, cut to the piece (a hodograph), and scaled by the piece's width. Their errors (into e) shrink with the
 * piece, unlike those of differences of the piece's net (RAYCASTING_E).
 */
inline void raycasting_diffs(const raycasting_solve_t* st, int dirn, float* dd, float* e)
{
  const int pu = st->pu, pv = st->pv;
  const float width = (0 == dirn ? st->dom[1] - st->dom[0] : st->dom[3] - st->dom[2]);
  float m0 = 0.0f, m1 = 0.0f;
  int i, j;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (0 == dirn ? (i < pu && j <= pv) : (i <= pu && j < pv)) {
        const int k = (0 == dirn ? RAYCASTING_DU(i, j) : RAYCASTING_DV(i, j));
        union {
          float4 v;
          float s[4];
        } p, q;
        float x[4];
        int c;
        p.v = vload4(j * (pu + 1) + i, st->net);
        q.v = vload4(0 == dirn ? j * (pu + 1) + i + 1 : (j + 1) * (pu + 1) + i, st->net);
        UNROLL_FORCE(4) for (c = 0; c < 4; ++c) x[c] = q.s[c] - p.s[c];
        dd[k] = RAYCASTING_N1(st, 0) * x[0] + RAYCASTING_N1(st, 1) * x[1] + RAYCASTING_N1(st, 2) * x[2]
          + RAYCASTING_OFS(st, 0) * x[3];
        dd[k + 1] = RAYCASTING_N2(st, 0) * x[0] + RAYCASTING_N2(st, 1) * x[1] + RAYCASTING_N2(st, 2) * x[2]
          + RAYCASTING_OFS(st, 1) * x[3];
        m0 = fmax(m0, fabs(RAYCASTING_N1(st, 0) * x[0]) + fabs(RAYCASTING_N1(st, 1) * x[1])
          + fabs(RAYCASTING_N1(st, 2) * x[2]) + fabs(RAYCASTING_OFS(st, 0) * x[3]));
        m1 = fmax(m1, fabs(RAYCASTING_N2(st, 0) * x[0]) + fabs(RAYCASTING_N2(st, 1) * x[1])
          + fabs(RAYCASTING_N2(st, 2) * x[2]) + fabs(RAYCASTING_OFS(st, 1) * x[3]));
      }
    }
  }
  if (0 == dirn) {
    BEZIER_CUT(dd, RAYCASTING_DUU, pu - 1, RAYCASTING_MU, 2 * (pv + 1), 2 * (RAYCASTING_MV + 1), st->dom[0], st->dom[1])
    BEZIER_CUT(dd, RAYCASTING_DUV, pv, RAYCASTING_MV, 2 * pu, 2 * RAYCASTING_MU, st->dom[2], st->dom[3])
  }
  else {
    BEZIER_CUT(dd, RAYCASTING_DVU, pu, RAYCASTING_MU, 2 * pv, 2 * RAYCASTING_MV, st->dom[0], st->dom[1])
    BEZIER_CUT(dd, RAYCASTING_DVV, pv - 1, RAYCASTING_MV, 2 * (pu + 1), 2 * (RAYCASTING_MU + 1), st->dom[2], st->dom[3])
  }
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) { /* the width: a power of two */
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (0 == dirn ? (i < pu && j <= pv) : (i <= pu && j < pv)) {
        const int k = (0 == dirn ? RAYCASTING_DU(i, j) : RAYCASTING_DV(i, j));
        dd[k] *= width;
        dd[k + 1] *= width;
      }
    }
  }
  /* subtraction, projection (4), three roundings per level of both cuts */
  e[0] = width * RAYCASTING_UROUND * (float)(5 + 6 * (pu + pv)) * m0;
  e[1] = width * RAYCASTING_UROUND * (float)(5 + 6 * (pu + pv)) * m1;
}


/* Graph certificate (raycasting_graph) on the differences of raycasting_diffs: 1 only beyond their errors. */
inline int raycasting_sgraph(const raycasting_solve_t* st, int dirn, float* w)
{
  float dd[RAYCASTING_NDIFF], e[2], c[5] = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  const int pu = st->pu, pv = st->pv;
  int i, j, result = 1;
  raycasting_diffs(st, dirn, dd, e);
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if ((0 == dirn ? (i < pu && j <= pv) : (i <= pu && j < pv)) && 0 != result) {
        const int k = (0 == dirn ? RAYCASTING_DU(i, j) : RAYCASTING_DV(i, j));
        result = raycasting_cone(dd[k], dd[k + 1], c);
      }
    }
  }
  if (0 != result) result = raycasting_bisector(c, w);
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if ((0 == dirn ? (i < pu && j <= pv) : (i <= pu && j < pv)) && 0 != result) {
        const int k = (0 == dirn ? RAYCASTING_DU(i, j) : RAYCASTING_DV(i, j));
        result = raycasting_rising(w, dd[k], dd[k + 1], e[0], e[1]);
      }
    }
  }
  return result;
}


/* Sign of det J (raycasting_jsign) from the differences of raycasting_diffs: 1 or -1 only beyond their errors. */
inline int raycasting_sjsign(const raycasting_solve_t* st, const float* g)
{
  float du[RAYCASTING_NDIFF], dv[RAYCASTING_NDIFF], eu[2], ev[2];
  const int pu = st->pu, pv = st->pv, mask = raycasting_collapsed(g, pu, pv);
  const float bound = (float)(4 * pu * pv + 8) * RAYCASTING_EPS;
  int a, b, i, j, pos = 1, neg = 1;
  raycasting_diffs(st, 0, du, eu);
  raycasting_diffs(st, 1, dv, ev);
  RAYCASTING_UNROLL(2 * RAYCASTING_MV) for (b = 0; b < 2 * RAYCASTING_MV; ++b) {
    RAYCASTING_UNROLL(2 * RAYCASTING_MU) for (a = 0; a < 2 * RAYCASTING_MU; ++a) {
      if (a < 2 * pu && b < 2 * pv && !RAYCASTING_ONEDGE(mask, a, b, pu, pv)) {
        float sum = 0.0f, total = 0.0f, carried = 0.0f;
        RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
          RAYCASTING_UNROLL(RAYCASTING_MU) for (i = 0; i < RAYCASTING_MU; ++i) {
            const int k = a - i, l = b - j;
            if (i < pu && j <= pv && 0 <= k && k <= pu && 0 <= l && l < pv) {
              const float s = raycasting_binom(pu - 1, i) * raycasting_binom(pu, k) * raycasting_binom(pv, j)
                            * raycasting_binom(pv - 1, l);
              const float u0 = du[RAYCASTING_DU(i, j)], u1 = du[RAYCASTING_DU(i, j) + 1];
              const float v0 = dv[RAYCASTING_DV(k, l)], v1 = dv[RAYCASTING_DV(k, l) + 1];
              const float x = u0 * v1, y = u1 * v0;
              sum += s * (x - y);
              total += s * (fabs(x) + fabs(y));
              carried += s * (fabs(u0) * ev[1] + fabs(v1) * eu[0] + fabs(u1) * ev[0] + fabs(v0) * eu[1]);
            }
          }
        }
        if (!(bound * total + carried < sum)) pos = 0;
        if (!(-bound * total - carried > sum)) neg = 0;
      }
    }
  }
  return (0 != pos ? 1 : (0 != neg ? -1 : 0));
}
#endif


/* Sign of det J over the current piece (raycasting_jsign); with RAYCASTING_RIGOROUS, certain or 0. */
inline int raycasting_signj(const raycasting_solve_t* st, const float* g)
{
#if defined(RAYCASTING_RIGOROUS)
  const int result = raycasting_jsign(g, st->pu, st->pv, 2.0f * RAYCASTING_E(st, 0), 2.0f * RAYCASTING_E(st, 1));
  return (2 != result ? result : raycasting_sjsign(st, g)); /* undecided: from the differences */
#else
  return raycasting_jsign(g, st->pu, st->pv, 0.0f, 0.0f);
#endif
}


/* Direction (0: u, 1: v) of a graph certificate of the current piece and its w (raycasting_graph), else -1. */
inline int raycasting_direction(const raycasting_solve_t* st, const float* g, float* w)
{
#if defined(RAYCASTING_RIGOROUS)
  int result = -1, k;
  UNROLL_FORCE(2) for (k = 0; k < 2; ++k) {
    if (0 > result) {
      const int r = raycasting_graph(g, st->pu, st->pv, k, w, 2.0f * RAYCASTING_E(st, 0), 2.0f * RAYCASTING_E(st, 1));
      if (1 == r || (2 == r && 0 != raycasting_sgraph(st, k, w))) result = k; /* undecided: from the differences */
    }
  }
  return result;
#else
  return (0 != raycasting_graph(g, st->pu, st->pv, 0, w, 0.0f, 0.0f) ? 0
    : (0 != raycasting_graph(g, st->pu, st->pv, 1, w, 0.0f, 0.0f) ? 1 : -1));
#endif
}


#if defined(RAYCASTING_FOLD)
/* Bernstein coefficients of det J over a piece (net g) for raycasting_detj; returns a bound of their rounding errors. */
inline float raycasting_jnet(const float* g, int pu, int pv, float* e)
{
  float result = 0.0f;
  int a, b;
  RAYCASTING_UNROLL(2 * RAYCASTING_MV) for (b = 0; b < 2 * RAYCASTING_MV; ++b) {
    RAYCASTING_UNROLL(2 * RAYCASTING_MU) for (a = 0; a < 2 * RAYCASTING_MU; ++a) {
      if (a < 2 * pu && b < 2 * pv) {
        const float norm = 1.0f / (raycasting_binom(2 * pu - 1, a) * raycasting_binom(2 * pv - 1, b)); /* Bernstein */
        float mag, prop;
        e[RAYCASTING_D(a, b)] = norm * raycasting_jcoef(g, pu, pv, a, b, &mag, &prop, 0.0f, 0.0f);
        mag *= norm;
        result = (mag > result ? mag : result);
      }
    }
  }
  return (float)(4 * pu * pv + 8) * RAYCASTING_EPS * result;
}
#endif


/**
 * Sign of det J over a piece if certain (1 or -1), else 0, from its coefficients e. With RAYCASTING_FOLD, if det J changes sign and the section h = w.g is a graph along
 * dirn (h_a > 0), returns 2 where det J has at most one zero along every arc of the section
 * (fold): its derivative along an arc is K / h_a with K = D_b h_a - D_a h_b, and the range of K
 * (products of the ranges of the derivatives, i.e., of the differences of their Bernstein
 * coefficients) excludes zero.
 */
inline int raycasting_detj(const float* e, int pu, int pv, float bound, const float* g, int dirn, const float* w)
{
  const int mask = raycasting_collapsed(g, pu, pv);
  int i, j, pos = 1, neg = 1, result;
  RAYCASTING_UNROLL(2 * RAYCASTING_MV) for (j = 0; j < 2 * RAYCASTING_MV; ++j) { /* beyond the rounding errors */
    RAYCASTING_UNROLL(2 * RAYCASTING_MU) for (i = 0; i < 2 * RAYCASTING_MU; ++i) {
      if (i < 2 * pu && j < 2 * pv && !RAYCASTING_ONEDGE(mask, i, j, pu, pv)) {
        if (!(bound < e[RAYCASTING_D(i, j)])) pos = 0;
        if (!(-bound > e[RAYCASTING_D(i, j)])) neg = 0;
      }
    }
  }
  result = (0 != pos ? 1 : (0 != neg ? -1 : 0));
#if defined(RAYCASTING_FOLD)
  if (0 == result && 0 <= dirn) {
    float du0 = 1E30f, du1 = -1E30f, dv0 = 1E30f, dv1 = -1E30f, hu0 = 1E30f, hu1 = -1E30f, hv0 = 1E30f, hv1 = -1E30f;
    float da0, da1, db0, db1, ha0, ha1, hb0, hb1, k0, k1, p[4], q[4];
    const float ea = 4.0f * (float)(2 * pu + 2 * pv) * bound; /* rounding of the differences */
    int r;
    RAYCASTING_UNROLL(2 * RAYCASTING_MV) for (j = 0; j < 2 * RAYCASTING_MV; ++j) { /* differences of det J */
      RAYCASTING_UNROLL(2 * RAYCASTING_MU) for (i = 0; i < 2 * RAYCASTING_MU; ++i) {
        if (i + 1 < 2 * pu && j < 2 * pv) {
          const float x = (float)(2 * pu - 1) * (e[RAYCASTING_D(i + 1, j)] - e[RAYCASTING_D(i, j)]);
          du0 = (x < du0 ? x : du0);
          du1 = (x > du1 ? x : du1);
        }
        if (i < 2 * pu && j + 1 < 2 * pv) {
          const float x = (float)(2 * pv - 1) * (e[RAYCASTING_D(i, j + 1)] - e[RAYCASTING_D(i, j)]);
          dv0 = (x < dv0 ? x : dv0);
          dv1 = (x > dv1 ? x : dv1);
        }
      }
    }
    RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) { /* differences of h = w.g */
      RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
        const float h = w[0] * g[RAYCASTING_G(i, j)] + w[1] * g[RAYCASTING_G(i, j) + 1];
        if (i < pu && j <= pv) {
          const float x = (float)pu * (w[0] * g[RAYCASTING_G(i + 1, j)] + w[1] * g[RAYCASTING_G(i + 1, j) + 1] - h);
          hu0 = (x < hu0 ? x : hu0);
          hu1 = (x > hu1 ? x : hu1);
        }
        if (i <= pu && j < pv) {
          const float x = (float)pv * (w[0] * g[RAYCASTING_G(i, j + 1)] + w[1] * g[RAYCASTING_G(i, j + 1) + 1] - h);
          hv0 = (x < hv0 ? x : hv0);
          hv1 = (x > hv1 ? x : hv1);
        }
      }
    }
    da0 = (0 == dirn ? du0 : dv0) - ea; /* along a (dirn) and b */
    da1 = (0 == dirn ? du1 : dv1) + ea;
    db0 = (0 == dirn ? dv0 : du0) - ea;
    db1 = (0 == dirn ? dv1 : du1) + ea;
    ha0 = (0 == dirn ? hu0 : hv0);
    ha1 = (0 == dirn ? hu1 : hv1);
    hb0 = (0 == dirn ? hv0 : hu0);
    hb1 = (0 == dirn ? hv1 : hu1);
    p[0] = db0 * ha0; /* D_b h_a */
    p[1] = db0 * ha1;
    p[2] = db1 * ha0;
    p[3] = db1 * ha1;
    q[0] = da0 * hb0; /* D_a h_b */
    q[1] = da0 * hb1;
    q[2] = da1 * hb0;
    q[3] = da1 * hb1;
    k0 = k1 = p[0] - q[0];
    UNROLL_FORCE(4) for (i = 0; i < 4; ++i) {
      UNROLL_FORCE(4) for (r = 0; r < 4; ++r) {
        const float k = p[i] - q[r];
        k0 = (k < k0 ? k : k0);
        k1 = (k > k1 ? k : k1);
      }
    }
    if (0.0f < k0 || 0.0f > k1) result = 2;
  }
#endif
  return result;
}


/* (f1, f2) as gv, its Jacobian jac (row by row), and t of a net in ray space at (u, v); counts the evaluation. */
inline void raycasting_gj(raycasting_solve_t* st, const float* g, float u, float v, float* gv, float* jac)
{
  float bu[BEZIER_MAXDEG + 1], du[BEZIER_MAXDEG + 1], bv[BEZIER_MAXDEG + 1], dv[BEZIER_MAXDEG + 1];
  float p[2], fu[2], fv[2];
  int i, j, c;
  bezier_basis(u, st->pu, bu, du);
  bezier_basis(v, st->pv, bv, dv);
  UNROLL_FORCE(2) for (c = 0; c < 2; ++c) p[c] = 0.0f;
  fu[0] = fu[1] = fv[0] = fv[1] = 0.0f;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (i <= st->pu && j <= st->pv) {
        const float a = bu[i] * bv[j], b = du[i] * bv[j], e = bu[i] * dv[j];
        UNROLL_FORCE(2) for (c = 0; c < 2; ++c) {
          p[c] += a * g[RAYCASTING_G(i, j) + c];
          fu[c] += b * g[RAYCASTING_G(i, j) + c];
          fv[c] += e * g[RAYCASTING_G(i, j) + c];
        }
      }
    }
  }
  gv[0] = p[0];
  gv[1] = p[1];
  jac[0] = fu[0];
  jac[1] = fv[0];
  jac[2] = fu[1];
  jac[3] = fv[1];
  ++st->nevals;
}


/* (U, V, W) of a trim piece of degree n at t (control points c): the Bernstein sum by Horner's scheme. */
inline void raycasting_trimcurve(global const float* restrict c, int n, float t, float* x)
{
  const float s = 1.0f - t;
  float tn = 1.0f, nck = 1.0f;
  int i;
  x[0] = c[0] * s;
  x[1] = c[1] * s;
  x[2] = c[2] * s;
  for (i = 1; i < n; ++i) {
    tn *= t;
    nck = nck * (float)(n - i + 1) / (float)i;
    x[0] = (x[0] + tn * nck * c[3 * i + 0]) * s;
    x[1] = (x[1] + tn * nck * c[3 * i + 1]) * s;
    x[2] = (x[2] + tn * nck * c[3 * i + 2]) * s;
  }
  tn *= t;
  x[0] += tn * c[3 * n + 0];
  x[1] += tn * c[3 * n + 1];
  x[2] += tn * c[3 * n + 2];
}


/**
 * Whether the ray from (k, l) towards +u crosses trim piece c (monotone in v, positive weights):
 * v = l lies between both ends (half-open), and u there exceeds k (the root of V - l W).
 */
inline int raycasting_trimcross(global const float* restrict c, float k, float l)
{
  int result = 0;
  if ((c[3] <= l) != (c[4] <= l)) {
    if (k < c[1]) result = 1;
    else if (k < c[2]) {
      global const float* restrict const q = c + RAYCASTING_CURVE;
      const int n = (int)c[0];
      float a = 0.0f, b = 1.0f, fa = q[1] - l * q[2], fb = q[3 * n + 1] - l * q[3 * n + 2], x[3];
      int side = 0, i;
      UNROLL_FORCE(1) for (i = 0; i < RAYCASTING_NTRIM; ++i) { /* fixed trip count, done steps do nothing */
        if (RAYCASTING_ROOTTOL < b - a && fa != fb) {
          const float m = (a * fb - b * fa) / (fb - fa);
          float fm;
          raycasting_trimcurve(q, n, m, x);
          fm = x[1] - l * x[2];
          if (0.0f == fm) a = b = m;
          else if ((0.0f < fm) == (0.0f < fa)) {
            a = m;
            fa = fm;
            if (1 == side) fb *= 0.5f;
            side = 1;
          }
          else {
            b = m;
            fb = fm;
            if (-1 == side) fa *= 0.5f;
            side = -1;
          }
        }
      }
      raycasting_trimcurve(q, n, 0.5f * (a + b), x);
      result = (k * x[2] < x[0] ? 1 : 0);
    }
  }
  return result;
}


/**
 * Whether candidate c keeps a root at (x, y) of its net (innet), or else of its patch: mapped to the
 * knots, an odd number of crossings with the trim pieces (those of the candidate within its domain,
 * else those of its surface). Not trimmed, or within a domain no piece cuts: kept.
 */
inline int raycasting_keep(global const float* restrict curves, global const int* restrict tcurve,
  global const int* restrict titems, global const int* restrict trim, global const float* restrict tmap,
  global const float* restrict domain, int c, float x, float y, int innet)
{
  global const int* restrict const r = trim + RAYCASTING_TRIM * c;
  int result = 1;
  if (0 < r[3]) {
    const int within = (0 != innet || (domain[4 * c + 0] <= x && x <= domain[4 * c + 1] && domain[4 * c + 2] <= y
                                        && y <= domain[4 * c + 3]));
    if (0 == within || 0 < r[1]) {
      global const float* restrict const m = tmap + RAYCASTING_TMAP * c + (0 != innet ? 0 : 8);
      const float k = (m[0] * x + m[1]) / (m[2] * x + m[3]), l = (m[4] * y + m[5]) / (m[6] * y + m[7]);
      const int n = (0 != within ? r[1] : r[3]);
      int j;
      result = 0;
      for (j = 0; j < n; ++j) {
        const int piece = (0 != within ? titems[r[0] + j] : (r[2] + j));
        result ^= raycasting_trimcross(curves + tcurve[piece], k, l);
      }
    }
  }
  return result;
}


/**
 * Whether a root of Newton at (u, v) of the patch bounds the certified solver (solver 2): within the domain
 * of candidate c by a margin, and no trim piece cuts that domain (else the root may be trimmed away).
 */
inline int raycasting_bound(global const int* restrict trim, global const float* restrict domain, int c, float u,
  float v)
{
  global const float* restrict const m = domain + 4 * c;
  const float mu = RAYCASTING_MARGIN * (m[1] - m[0]), mv = RAYCASTING_MARGIN * (m[3] - m[2]);
  int result = ((m[0] + mu <= u && u <= m[1] - mu && m[2] + mv <= v && v <= m[3] - mv) ? 1 : 0);
  if (0 != RAYCASTING_TRIMMED && 0 != result) {
    global const int* restrict const r = trim + RAYCASTING_TRIM * c;
    if (0 < r[3] && 0 < r[1]) result = 0;
  }
  return result;
}


#if (1 < RAYCASTING_ROOTS)
/**
 * Inserts a root (t, and (u, v) of candidate st->cand) into the roots kept in order, unless one is
 * closer than RAYCASTING_MERGE (relative): the same intersection, found twice where pieces meet.
 * Once all roots wanted are kept, the last one bounds t (st->t).
 */
inline void raycasting_insert(raycasting_solve_t* st, float t, float u, float v)
{
  int k, pos = 0, same = 0;
  UNROLL_FORCE(RAYCASTING_ROOTS) for (k = 0; k < RAYCASTING_ROOTS; ++k) {
    if (k < st->nkept) {
      if (fabs(st->rt[k] - t) <= RAYCASTING_MERGE * t) same = 1;
      if (st->rt[k] < t) ++pos;
    }
  }
  if (0 == same) {
    UNROLL_FORCE(RAYCASTING_ROOTS) for (k = RAYCASTING_ROOTS - 1; 0 < k; --k) { /* behind pos: one further */
      if (pos < k && k < st->nroots) {
        st->rt[k] = st->rt[k - 1];
        st->ru[k] = st->ru[k - 1];
        st->rv[k] = st->rv[k - 1];
        st->rc[k] = st->rc[k - 1];
      }
    }
    UNROLL_FORCE(RAYCASTING_ROOTS) for (k = 0; k < RAYCASTING_ROOTS; ++k) {
      if (k == pos) {
        st->rt[k] = t;
        st->ru[k] = u;
        st->rv[k] = v;
        st->rc[k] = st->cand;
      }
    }
    if (st->nkept < st->nroots) ++st->nkept;
    UNROLL_FORCE(RAYCASTING_ROOTS) for (k = 0; k < RAYCASTING_ROOTS; ++k) {
      if (k == st->nroots - 1 && st->nkept == st->nroots) st->t = st->rt[k];
    }
    st->found = 1;
  }
}
#endif


/**
 * Keeps a root at (u, v) of the current piece (local parameters) if it is the nearest so far, and not trimmed away.
 * Its t comes from the candidate's net (st->net), hence the arc's Newton evaluates f1 and f2 of the piece only.
 */
inline void raycasting_record(raycasting_solve_t* st, float u, float v)
{
  const float su = st->dom[0] + (st->dom[1] - st->dom[0]) * u, sv = st->dom[2] + (st->dom[3] - st->dom[2]) * v;
  float p[4], pu[4], pv[4], t;
  bezier_patch(st->net, st->pu, st->pv, 4, su, sv, p, pu, pv); /* the root on the candidate */
  t = ((RAYCASTING_DIR(st, 0) * p[0] + RAYCASTING_DIR(st, 1) * p[1]
    + RAYCASTING_DIR(st, 2) * p[2]) + RAYCASTING_OFS(st, 2) * p[3]) / (p[3] * st->dd);
  if (st->tmin < t && (0.0f > st->t || t < st->t)) {
#if (0 != RAYCASTING_TRIMMED)
    if (0 == st->trim || 0 != raycasting_keep(st->curves, st->tcurve, st->titems, st->trim, st->tmap, 0, st->cand,
                                su, sv, 1))
#endif
    {
#if (1 < RAYCASTING_ROOTS)
      if (1 < st->nroots) raycasting_insert(st, t, su, sv);
      else
#endif
      {
        st->t = t;
        st->u = su;
        st->v = sv;
        st->found = 1;
      }
    }
  }
}


/**
 * Point of the section at b (dirn 0: v = b, else u = b): the root a of h = w.g, which increases
 * in a. Newton safeguarded by the bracket from a; hlo is h at a = 0. Leaves g, jac, and t of the
 * last evaluation.
 */
inline float raycasting_arcpoint(raycasting_solve_t* st, const float* f, int dirn, const float* w, float b, float a,
  float hlo, float* g, float* jac)
{
  float lo = 0.0f, hi = 1.0f;
  int it, done = 0;
  UNROLL_FORCE(1) for (it = 0; it < RAYCASTING_NSAFE; ++it) { /* fixed trip count: an early exit was miscompiled */
    if (0 == done) {
      float hv, ha, an;
      raycasting_gj(st, f, 0 == dirn ? a : b, 0 == dirn ? b : a, g, jac);
      hv = w[0] * g[0] + w[1] * g[1];
      ha = (0 == dirn ? w[0] * jac[0] + w[1] * jac[2] : w[0] * jac[1] + w[1] * jac[3]);
      if (0.0f != hv) {
        if (0.0f < hv * hlo) lo = a;
        else hi = a;
        an = (0.0f != ha ? a - hv / ha : 0.5f * (lo + hi));
        if (!(lo < an && an < hi)) an = 0.5f * (lo + hi);
        if (fabs(an - a) < 4.0f * RAYCASTING_EPS) done = 1;
        a = an;
      }
      else done = 1;
    }
  }
  return a;
}


/**
 * Root on an arc of the section over [ba, bb] where mu = w_perp.g is monotone and changes sign
 * (mua at ba, mub at bb; aa and ab are the section points). Newton in 2D from the interpolated
 * point within the bracket; returns zero if it leaves the bracket (the piece splits instead).
 */
inline int raycasting_arcroot(raycasting_solve_t* st, const float* f, int dirn, const float* w, float ba, float aa,
  float mua, float bb, float ab, float mub)
{
  const float frac = (0.0f != mua - mub ? mua / (mua - mub) : 0.5f);
  float a = aa + (ab - aa) * frac, b = ba + (bb - ba) * frac, g[2], jac[4];
  int it, done = 0; /* 1: converged, -1: left the bracket or singular */
  UNROLL_FORCE(1) for (it = 0; it < RAYCASTING_NLEAF; ++it) {
    if (0 == done) {
      float det;
      raycasting_gj(st, f, 0 == dirn ? a : b, 0 == dirn ? b : a, g, jac);
      det = jac[0] * jac[3] - jac[1] * jac[2];
      if (0.0f != det) {
        const float du = (jac[3] * g[0] - jac[1] * g[1]) / det, dv = (jac[0] * g[1] - jac[2] * g[0]) / det;
        a -= (0 == dirn ? du : dv);
        b -= (0 == dirn ? dv : du);
        if (!(ba <= b && b <= bb && -RAYCASTING_EPS <= a && a <= 1.0f + RAYCASTING_EPS)) done = -1;
        else if (fabs(du) + fabs(dv) < 16.0f * RAYCASTING_EPS) {
          raycasting_gj(st, f, 0 == dirn ? a : b, 0 == dirn ? b : a, g, jac);
          done = 1;
        }
      }
      else done = -1;
    }
  }
  if (1 == done) raycasting_record(st, 0 == dirn ? a : b, 0 == dirn ? b : a);
  return (1 == done ? 1 : 0);
}


/**
 * Turning point of mu on an arc over [ba, bb]: the zero of det J, which is monotone along the arc
 * (fold certificate) and changes sign (da at ba). Regula falsi (Illinois) in b, with the section
 * point solved at every step. Returns b, and a and mu there.
 */
inline float raycasting_turn(raycasting_solve_t* st, const float* f, int dirn, const float* w, float ba, float aa,
  float da, float bb, float db, float h0, float* at, float* mut)
{
  float lo = ba, hi = bb, dlo = da, dhi = db, b = 0.5f * (ba + bb), a = aa, g[2], jac[4];
  int it, side = 0, done = 0;
  UNROLL_FORCE(1) for (it = 0; it < RAYCASTING_NSAFE; ++it) {
    if (0 == done) {
      float dm;
      b = (0.0f != dlo - dhi ? lo + (hi - lo) * dlo / (dlo - dhi) : 0.5f * (lo + hi));
      if (!(lo < b && b < hi)) b = 0.5f * (lo + hi);
      a = raycasting_arcpoint(st, f, dirn, w, b, a, h0, g, jac);
      dm = jac[0] * jac[3] - jac[1] * jac[2];
      if (0.0f < dm * dlo) {
        lo = b;
        dlo = dm;
        if (1 == side) dhi *= 0.5f;
        side = 1;
      }
      else {
        hi = b;
        dhi = dm;
        if (-1 == side) dlo *= 0.5f;
        side = -1;
      }
      if (0.0f == dm || hi - lo < 4.0f * RAYCASTING_EPS) done = 1;
    }
  }
  *at = a;
  *mut = w[0] * g[1] - w[1] * g[0];
  return b;
}


/**
 * Polynomial along an edge of a piece (net g): h = w.g (perp 0) or mu = w_perp.g (perp 1) at its
 * control points. Edges: 0 (b = 0), 1 (a = 0), 2 (a = 1), 3 (b = 1); dirn 0: a = u and b = v, else
 * a = v and b = u. Indexes stay constant (all edges computed, one selected): no indirect access.
 */
inline void raycasting_edge(const float* g, int pu, int pv, int dirn, const float* w, int edge, int perp, float* out)
{
  const int ru = (1 == edge || 0 == edge) ? 0 : 1, rv = ru; /* lower or upper row */
  int x;
  RAYCASTING_UNROLL(RAYCASTING_M + 1) for (x = 0; x <= RAYCASTING_M; ++x) {
    float hu0 = 0.0f, hu1 = 0.0f, hv0 = 0.0f, hv1 = 0.0f; /* at (0, x), (pu, x), (x, 0), (x, pv) */
    if (x <= pv) {
      const float* const p = g + RAYCASTING_G(0, x);
      const float* const q = g + RAYCASTING_G(RAYCASTING_DEGU(pu), x);
      hu0 = (0 == perp ? w[0] * p[0] + w[1] * p[1] : w[0] * p[1] - w[1] * p[0]);
      hu1 = (0 == perp ? w[0] * q[0] + w[1] * q[1] : w[0] * q[1] - w[1] * q[0]);
    }
    if (x <= pu) {
      const float* const p = g + RAYCASTING_G(x, 0);
      const float* const q = g + RAYCASTING_G(x, RAYCASTING_DEGV(pv));
      hv0 = (0 == perp ? w[0] * p[0] + w[1] * p[1] : w[0] * p[1] - w[1] * p[0]);
      hv1 = (0 == perp ? w[0] * q[0] + w[1] * q[1] : w[0] * q[1] - w[1] * q[0]);
    }
    if (1 == edge || 2 == edge) out[x] = (0 == dirn ? (0 == ru ? hu0 : hu1) : (0 == rv ? hv0 : hv1)); /* a = 0, 1 */
    else out[x] = (0 == dirn ? (0 == rv ? hv0 : hv1) : (0 == ru ? hu0 : hu1)); /* b = 0, 1 */
  }
}


/**
 * Certified piece: the section h = w.g = 0 is a graph a(b) (h increases in a), and det J has one
 * sign, so mu = w_perp.g is monotone along each arc of the section, and every arc holds at most one
 * root. Arcs begin and end where the section meets the edges a = 0 and a = 1 (roots of h there) or
 * the edges b = 0 and b = 1; mu at these points (from the edge polynomials) brackets the root. With
 * a fold (det J has at most one zero along an arc), an arc whose ends differ in the sign of det J
 * splits at its zero (raycasting_turn) into two arcs of monotone mu. The ends are visited in order
 * of b (the next one is the least root beyond the previous end), and each is computed once.
 */
inline int raycasting_leaf(raycasting_solve_t* st, const float* g, int dirn, const float* w, int fold)
{
  const int pu = st->pu, pv = st->pv, nb = (0 == dirn ? pv : pu), na = (0 == dirn ? pu : pv);
  float r0[RAYCASTING_M], r1[RAYCASTING_M], bp = 0.0f, ap = 0.0f, mp = 0.0f; /* the previous end: b, a, and mu */
  int i, k, n0 = 0, n1 = 0, done = 0, result = 1;
#if defined(RAYCASTING_RIGOROUS) /* error of a value of an edge polynomial of h or mu */
  const float eh = fabs(w[0]) * RAYCASTING_E(st, 0) + fabs(w[1]) * RAYCASTING_E(st, 1)
    + RAYCASTING_UROUND * (float)(2 + 6 * RAYCASTING_M) * (fabs(w[0]) * st->mag[0] + fabs(w[1]) * st->mag[1]);
#endif
  UNROLL_FORCE(1) for (k = 0; k < 2; ++k) { /* roots of h along the edges a = 0 and a = 1 */
    float ee[RAYCASTING_M + 1], rr[RAYCASTING_M];
    int nn;
    raycasting_edge(g, pu, pv, dirn, w, 1 + k, 0, ee);
    nn = bezier_roots(ee, nb, rr, 0);
    RAYCASTING_UNROLL(RAYCASTING_M) for (i = 0; i < RAYCASTING_M; ++i) {
      if (0 == k) r0[i] = rr[i];
      else r1[i] = rr[i];
    }
    if (0 == k) n0 = nn;
    else n1 = nn;
  }
  UNROLL_FORCE(1) for (k = 0; k <= 2 * RAYCASTING_M + 1; ++k) { /* ends in order of b, an arc between two of them */
    if (0 == done) {
      float bc = 0.0f, ac, mc, x, hh[RAYCASTING_M + 1], mm[RAYCASTING_M + 1], rr[RAYCASTING_M];
      int tc = 0, deg; /* ends: 0 (b = 0), 1 (a = 0), 2 (a = 1), 3 (b = 1) */
      if (0 < k) { /* the next end: the least root beyond the previous one, else b = 1 */
        bc = 1.0f;
        tc = 3;
        RAYCASTING_UNROLL(RAYCASTING_M) for (i = 0; i < RAYCASTING_M; ++i) {
          if (i < n0 && bp < r0[i] && r0[i] < bc) {
            bc = r0[i];
            tc = 1;
          }
          if (i < n1 && bp < r1[i] && r1[i] < bc) {
            bc = r1[i];
            tc = 2;
          }
        }
      }
      raycasting_edge(g, pu, pv, dirn, w, tc, 1, mm); /* the end's edge */
      if (1 == tc || 2 == tc) { /* section point and mu at the end */
        ac = (float)(tc - 1);
        x = bc;
        deg = nb;
      }
      else {
        raycasting_edge(g, pu, pv, dirn, w, tc, 0, hh);
        ac = (0 < bezier_roots(hh, na, rr, 0) ? rr[0] : 0.5f);
        x = ac;
        deg = na;
      }
      mc = bezier_value(mm, deg, x);
      if (0 < k) {
        const float bm = 0.5f * (bp + bc);
        float h0, h1;
        raycasting_edge(g, pu, pv, dirn, w, 1, 0, hh);
        h0 = bezier_value(hh, nb, bm);
        raycasting_edge(g, pu, pv, dirn, w, 2, 0, hh);
        h1 = bezier_value(hh, nb, bm);
#if defined(RAYCASTING_RIGOROUS)
        if (bp < bc && !(eh < fabs(h0) && eh < fabs(h1))) { /* a sign within its error */
          ++st->unresolved;
          RAYCASTING_COUNT(st, RAYCASTING_TALLY_SIGN);
        }
#endif
        if (bp < bc && !(0.0f < h0 * h1)) { /* the section crosses the piece over (bp, bc) */
          float bt = bc, at = ac, mt = mc; /* a turning point of mu, if any */
          int s, np = 2;
          if (0 != fold) { /* det J at both ends: a turning point of mu between them? */
            float gv[2], jac[4], ja, jb;
            raycasting_gj(st, g, 0 == dirn ? ap : bp, 0 == dirn ? bp : ap, gv, jac);
            ja = jac[0] * jac[3] - jac[1] * jac[2];
            raycasting_gj(st, g, 0 == dirn ? ac : bc, 0 == dirn ? bc : ac, gv, jac);
            jb = jac[0] * jac[3] - jac[1] * jac[2];
            if (0.0f > ja * jb) { /* the turning point splits the arc */
              bt = raycasting_turn(st, g, dirn, w, bp, ap, ja, bc, jb, h0, &at, &mt);
              np = 3;
            }
          }
          UNROLL_FORCE(1) for (s = 0; s < 2; ++s) { /* arcs of monotone mu: [p, c], or [p, t] and [t, c] */
            const float b0 = (0 == s ? bp : bt), a0 = (0 == s ? ap : at), u0 = (0 == s ? mp : mt);
            const float b1 = (0 == s && 3 == np ? bt : bc), a1 = (0 == s && 3 == np ? at : ac);
            const float u1 = (0 == s && 3 == np ? mt : mc);
#if defined(RAYCASTING_RIGOROUS)
            if ((0 == s || 3 == np) && !(eh < fabs(u0) && eh < fabs(u1))) { /* within its error */
              ++st->unresolved;
              RAYCASTING_COUNT(st, RAYCASTING_TALLY_SIGN);
            }
#endif
            if ((0 == s || 3 == np) && !(0.0f < u0 * u1)) {
              if (0 == raycasting_arcroot(st, g, dirn, w, b0, a0, u0, b1, a1, u1)) result = 0;
            }
          }
        }
      }
      bp = bc;
      ap = ac;
      mp = mc;
      if (3 == tc) done = 1;
    }
  }
  return result;
}


/* Sets up the ray of the certified solver (no root yet, no work). */
inline void raycasting_solve_init(raycasting_solve_t* st, const float* eye, const float* dir, const float* n1,
  const float* n2, const float* d, float tmin)
{
  float a[4], b[4];
  int c;
  UNROLL_FORCE(3) for (c = 0; c < 3; ++c) {
    a[c] = n1[c];
    b[c] = n2[c];
    RAYCASTING_N1(st, c) = n1[c];
    RAYCASTING_N2(st, c) = n2[c];
    RAYCASTING_DIR(st, c) = dir[c];
  }
  a[3] = RAYCASTING_OFS(st, 0) = d[0];
  b[3] = RAYCASTING_OFS(st, 1) = d[1];
  RAYCASTING_OFS(st, 2) = -raycasting_dot(dir, eye);
  RAYCASTING_L(st, 0) = a[0] * b[1] - a[1] * b[0]; /* same order as the wedges of raycasting_net */
  RAYCASTING_L(st, 1) = a[0] * b[2] - a[2] * b[0];
  RAYCASTING_L(st, 2) = a[0] * b[3] - a[3] * b[0];
  RAYCASTING_L(st, 3) = a[1] * b[2] - a[2] * b[1];
  RAYCASTING_L(st, 4) = a[1] * b[3] - a[3] * b[1];
  RAYCASTING_L(st, 5) = a[2] * b[3] - a[3] * b[2];
  RAYCASTING_LNORM(st) = sqrt(RAYCASTING_L(st, 0) * RAYCASTING_L(st, 0) + RAYCASTING_L(st, 1) * RAYCASTING_L(st, 1)
    + RAYCASTING_L(st, 2) * RAYCASTING_L(st, 2) + RAYCASTING_L(st, 3) * RAYCASTING_L(st, 3)
                   + RAYCASTING_L(st, 4) * RAYCASTING_L(st, 4) + RAYCASTING_L(st, 5) * RAYCASTING_L(st, 5));
  st->dd = raycasting_dot(dir, dir);
  st->tmin = tmin;
  st->t = st->u = st->v = -1.0f;
  st->nodes = st->nevals = st->unresolved = st->cand = 0;
#if defined(RAYCASTING_TALLY)
  memset(st->tally, 0, sizeof(st->tally));
#endif
  st->curves = st->tmap = 0;
  st->tcurve = st->titems = st->trim = 0;
#if (1 < RAYCASTING_ROOTS)
  st->nroots = 1;
  st->nkept = 0;
#endif
}


/* Trimming of the certified solver: roots are kept by raycasting_keep (candidate st->cand). */
inline void raycasting_solve_trim(raycasting_solve_t* st, global const float* restrict curves,
  global const int* restrict tcurve, global const int* restrict titems, global const int* restrict trim,
  global const float* restrict tmap)
{
  st->curves = curves;
  st->tcurve = tcurve;
  st->titems = titems;
  st->trim = trim;
  st->tmap = tmap;
}


/* Projects the homogeneous control points (vload4) into ray space (f1, f2, f3, W). */
inline void raycasting_project(global const float* restrict net, const raycasting_solve_t* st, int pu, int pv,
  float* g)
{
  int i, j;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (i <= pu && j <= pv) {
        union {
          float4 v;
          float s[4];
        } x;
        float* const f = g + RAYCASTING_G(i, j);
        x.v = vload4(j * (pu + 1) + i, net);
        f[0] = RAYCASTING_N1(st, 0) * x.s[0] + RAYCASTING_N1(st, 1) * x.s[1] + RAYCASTING_N1(st, 2) * x.s[2]
          + RAYCASTING_OFS(st, 0) * x.s[3];
        f[1] = RAYCASTING_N2(st, 0) * x.s[0] + RAYCASTING_N2(st, 1) * x.s[1] + RAYCASTING_N2(st, 2) * x.s[2]
          + RAYCASTING_OFS(st, 1) * x.s[3];
        f[2] = RAYCASTING_DIR(st, 0) * x.s[0] + RAYCASTING_DIR(st, 1) * x.s[1] + RAYCASTING_DIR(st, 2) * x.s[2]
          + RAYCASTING_OFS(st, 2) * x.s[3];
        f[3] = x.s[3];
      }
    }
  }
}


/* Domain of a piece from its indices iu and iv after nu and nv halvings along u and v. */
inline void raycasting_domain(int iu, int iv, int nu, int nv, float* dom)
{
  const float du = 1.0f / (float)(1 << nu), dv = 1.0f / (float)(1 << nv);
  dom[0] = (float)iu * du;
  dom[1] = dom[0] + du;
  dom[2] = (float)iv * dv;
  dom[3] = dom[2] + dv;
}


/* Number of bits set in x (at most RAYCASTING_SPLITS). */
inline int raycasting_ones(int x)
{
  int i, result = 0;
  for (i = 0; i < RAYCASTING_SPLITS; ++i) result += ((x >> i) & 1);
  return result;
}


/* Whether det J of a piece (net g) varies more along v than along u, from its values at the corners. */
inline int raycasting_across(const float* g, int pu, int pv)
{
  const int c00 = RAYCASTING_G(0, 0), c10 = RAYCASTING_G(pu, 0), c01 = RAYCASTING_G(0, pv), c11 = RAYCASTING_G(pu, pv);
  const int a00 = RAYCASTING_G(1, 0), b00 = RAYCASTING_G(0, 1), a10 = RAYCASTING_G(pu - 1, 0), b10 = RAYCASTING_G(pu, 1);
  const int a01 = RAYCASTING_G(1, pv), b01 = RAYCASTING_G(0, pv - 1), a11 = RAYCASTING_G(pu - 1, pv);
  const int b11 = RAYCASTING_G(pu, pv - 1);
  const float e00 = (g[a00] - g[c00]) * (g[b00 + 1] - g[c00 + 1]) - (g[a00 + 1] - g[c00 + 1]) * (g[b00] - g[c00]);
  const float e10 = (g[c10] - g[a10]) * (g[b10 + 1] - g[c10 + 1]) - (g[c10 + 1] - g[a10 + 1]) * (g[b10] - g[c10]);
  const float e01 = (g[a01] - g[c01]) * (g[c01 + 1] - g[b01 + 1]) - (g[a01 + 1] - g[c01 + 1]) * (g[c01] - g[b01]);
  const float e11 = (g[c11] - g[a11]) * (g[c11 + 1] - g[b11 + 1]) - (g[c11 + 1] - g[a11 + 1]) * (g[c11] - g[b11]);
  return (fabs(e10 - e00) + fabs(e11 - e01) < fabs(e01 - e00) + fabs(e11 - e10) ? 1 : 0);
}


/**
 * Certified nearest root of the ray in a candidate (net: its homogeneous control points, global).
 * The net goes into ray space (f1, f2, f3, W); pieces are visited depth-first: a piece is excluded
 * if f1 or f2 has one sign, pruned if its t-range lies beyond the nearest root, solved if certified
 * (raycasting_graph along u or v, and det J of one sign over the candidate, decided before the loop,
 * or over the piece), and halved otherwise (raycasting_across, at most RAYCASTING_ASPECT more halvings
 * along u or v), in place.
 * At the depth limit, a piece with a graph is solved as if det J had one sign (counted as
 * unresolved). The coefficients of det J follow the piece where their sign is not the candidate's.
 * The half whose control points are nearer goes next; the other half waits as a bit of its level,
 * and is found again from the current piece's indices and directions of halving, then projected
 * and cut out. The search starts from the candidate, or from its piece iu0, iv0 after nu0 halvings
 * along u and nv0 along v (shells): those levels count toward the depth limit.
 */
INLINE_FORCE void raycasting_certified(global const float* restrict net, raycasting_solve_t* st, int iu0, int iv0, int nu0,
  int nv0)
{
  float g[RAYCASTING_NET];
#if defined(RAYCASTING_FOLD)
  float c[RAYCASTING_NDET];
#endif
  const int pu = st->pu, pv = st->pv;
  int iu = iu0, iv = iv0, nu = nu0, nv = nv0, level = nu0 + nv0; /* piece: indices, halvings along u and v */
  int dirs = ((1 << nv0) - 1) << nu0; /* v-halved levels: the start piece's u halvings come first */
  int pend = 0, active = 1, jsign, i, j; /* jsign: sign of det J over the candidate, 0 if mixed */
  st->net = net;
  raycasting_project(net, st, pu, pv, g);
#if defined(RAYCASTING_RIGOROUS)
  raycasting_magnitudes(net, st);
#endif
  raycasting_domain(iu, iv, nu, nv, st->dom);
  if (0 != level) { /* a start piece: cut out of the candidate */
    raycasting_piece(g, pu, pv, st->dom);
#if defined(RAYCASTING_RIGOROUS)
    st->scale = RAYCASTING_UROUND * (float)(4 + 6 * (pu + pv)); /* projection, then pu + pv halvings */
#endif
  }
  { /* sign of det J over the candidate: by the cone of its wedges if it decides, else by its coefficients */
    global const float* restrict const cone = net + 4 * (pu + 1) * (pv + 1);
    const float la = RAYCASTING_L(st, 0) * cone[0] + RAYCASTING_L(st, 1) * cone[1] + RAYCASTING_L(st, 2) * cone[2]
                   + RAYCASTING_L(st, 3) * cone[3] + RAYCASTING_L(st, 4) * cone[4] + RAYCASTING_L(st, 5) * cone[5];
#if defined(RAYCASTING_RIGOROUS) /* the margin of both dot products */
    const float lb = RAYCASTING_LNORM(st) * cone[6]
                   + 10.0f * RAYCASTING_UROUND * (RAYCASTING_LNORM(st) * cone[6] + fabs(RAYCASTING_L(st, 0) * cone[0])
                     + fabs(RAYCASTING_L(st, 1) * cone[1]) + fabs(RAYCASTING_L(st, 2) * cone[2])
                     + fabs(RAYCASTING_L(st, 3) * cone[3]) + fabs(RAYCASTING_L(st, 4) * cone[4])
                     + fabs(RAYCASTING_L(st, 5) * cone[5]));
#else
    const float lb = RAYCASTING_LNORM(st) * cone[6];
#endif
    jsign = (lb < la ? 1 : (-lb > la ? -1 : raycasting_signj(st, g)));
    RAYCASTING_COUNT(st, RAYCASTING_TALLY_CAND);
    RAYCASTING_COUNT(st, (lb < la || -lb > la) ? RAYCASTING_TALLY_CONE
      : (0 != jsign ? RAYCASTING_TALLY_COEF : RAYCASTING_TALLY_MIXED));
  }
  while (0 != active) {
    int split = 0, mixed = 0;
    ++st->nodes;
    RAYCASTING_COUNT(st, RAYCASTING_TALLY_DEPTH + min(level, RAYCASTING_TALLY_NDEPTH - 1)); /* pieces per level */
    if (0 == raycasting_onesign(g, 0, pu, pv, RAYCASTING_E(st, 0))
      && 0 == raycasting_onesign(g, 1, pu, pv, RAYCASTING_E(st, 1)))
    {
      if (0 != raycasting_tspan(g, pu, pv, st->dd, st->tmin, st->t, RAYCASTING_E(st, 2), RAYCASTING_E(st, 3))) {
        float w[2];
        const int dirn = raycasting_direction(st, g, w);
        if (0 <= dirn) {
#if defined(RAYCASTING_FOLD)
          const int sign = (0 != jsign ? jsign : raycasting_detj(c, pu, pv, raycasting_jnet(g, pu, pv, c), g, dirn, w));
#else
          const int sign = (0 != jsign ? jsign : (0 != level ? raycasting_signj(st, g) : 0));
#endif
          if (0 != sign || RAYCASTING_SPLITS <= level) { /* at the depth limit: without the certificate of det J */
#if defined(RAYCASTING_FOLD)
            const int solved = raycasting_leaf(st, g, dirn, w, 2 == sign ? 1 : 0);
#else
            const int solved = raycasting_leaf(st, g, dirn, w, 0);
#endif
            if (0 != sign && 0 == solved && RAYCASTING_SPLITS > level) split = 1; /* an arc's Newton left its bracket */
            else if (0 == sign || 0 == solved) {
              ++st->unresolved;
              if (0 == sign) RAYCASTING_COUNT(st, RAYCASTING_TALLY_LIMIT);
            }
          }
          else split = mixed = 1;
        }
        else if (RAYCASTING_SPLITS > level) split = 1;
        else {
          ++st->unresolved;
          RAYCASTING_COUNT(st, RAYCASTING_TALLY_LIMIT);
        }
      }
    }
    if (0 != split) { /* halves along u or v: the fewer so far (u first), or across det J's change if it is mixed */
      const int dirn = (0 != mixed && nu - nv < RAYCASTING_ASPECT && nv - nu < RAYCASTING_ASPECT
        ? raycasting_across(g, pu, pv) : (nu > nv ? 1 : 0));
      const int m = (0 == dirn ? pu : pv);
      float tl = 0.0f, tu = 0.0f, wl = 0.0f, wu = 0.0f; /* f3 and W of the control points in the lower and upper half */
      int upper;
      RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
        RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
          if (i <= pu && j <= pv) {
            const int index = (0 == dirn ? i : j);
            const float f = g[RAYCASTING_G(i, j) + 2], w = g[RAYCASTING_G(i, j) + 3];
            if (2 * index < m) {
              tl += f;
              wl += w;
            }
            if (2 * index > m) {
              tu += f;
              wu += w;
            }
          }
        }
      }
      upper = (tu * wl < tl * wu ? 1 : 0); /* nearer half first: tu / wu < tl / wl */
      pend |= 1 << level; /* the other half waits */
      if (0 == dirn) {
        iu = 2 * iu + upper;
        ++nu;
        dirs &= ~(1 << level);
      }
      else {
        iv = 2 * iv + upper;
        ++nv;
        dirs |= 1 << level;
      }
      ++level;
#if defined(RAYCASTING_RIGOROUS)
      st->scale += 6.0f * RAYCASTING_UROUND * (float)m; /* three roundings per level, 2 m levels */
#endif
      if (0 == dirn) {
        BEZIER_CUT(g, RAYCASTING_GU, pu, RAYCASTING_MU, 4 * (pv + 1), 4 * (RAYCASTING_MV + 1),
          0.5f * (float)upper, 0.5f + 0.5f * (float)upper)
      }
      else {
        BEZIER_CUT(g, RAYCASTING_GV, pv, RAYCASTING_MV, 4 * (pu + 1), 4 * (RAYCASTING_MU + 1),
          0.5f * (float)upper, 0.5f + 0.5f * (float)upper)
      }
      raycasting_domain(iu, iv, nu, nv, st->dom);
    }
    else if (0 != pend) { /* the other half at the deepest waiting level */
      int top, mu, mv;
      RAYCASTING_TOPBIT(pend, RAYCASTING_SPLITS, top)
      pend &= ~(1 << top);
      mv = raycasting_ones(dirs & ((2 << top) - 1)); /* halvings at level top + 1 */
      mu = top + 1 - mv;
      iu >>= nu - mu;
      iv >>= nv - mv;
      if (0 == ((dirs >> top) & 1)) iu ^= 1;
      else iv ^= 1;
      nu = mu;
      nv = mv;
      level = top + 1;
      raycasting_domain(iu, iv, nu, nv, st->dom);
      raycasting_project(net, st, pu, pv, g);
      raycasting_piece(g, pu, pv, st->dom);
#if defined(RAYCASTING_RIGOROUS)
      st->scale = RAYCASTING_UROUND * (float)(4 + 6 * (pu + pv)); /* projection, then pu + pv halvings */
#endif
    }
    else active = 0;
  }
}


/**
 * Whether a candidate's net (homogeneous control points, positive weights) misses the ray: the
 * distances to one of its planes (times W) are of one sign over all control points (convex hull).
 */
inline int raycasting_miss(global const float* restrict net, int pu, int pv, const float* n1, const float* n2,
  const float* d)
{
  int i, j, pos1 = 1, neg1 = 1, pos2 = 1, neg2 = 1;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (i <= pu && j <= pv) {
        union {
          float4 v;
          float s[4];
        } x;
        float f1, f2;
        x.v = vload4(j * (pu + 1) + i, net);
        f1 = n1[0] * x.s[0] + n1[1] * x.s[1] + n1[2] * x.s[2] + d[0] * x.s[3];
        f2 = n2[0] * x.s[0] + n2[1] * x.s[1] + n2[2] * x.s[2] + d[1] * x.s[3];
        if (!(0.0f < f1)) pos1 = 0;
        if (!(0.0f > f1)) neg1 = 0;
        if (!(0.0f < f2)) pos2 = 0;
        if (!(0.0f > f2)) neg2 = 0;
      }
    }
  }
  return (0 != (pos1 | neg1 | pos2 | neg2) ? 1 : 0);
}


#if !defined(RAYCASTING_SHADING) /* shading only (its own program): no solver */
/**
 * Whether the ray passes within eps of the triangle (a, b, c): it meets the triangle, or one of its
 * edges comes that close (the least distance of a line to a triangle it misses lies on an edge).
 */
inline int raycasting_near(global const float* restrict a, global const float* restrict b, global const float* restrict c,
  const float* eye, const float* dir, float eps)
{
  const float dd = raycasting_dot(dir, dir);
  float e1[3], e2[3], s[3], h[3], q[3], det;
  int result = 0, k, l;
  UNROLL_FORCE(3) for (l = 0; l < 3; ++l) {
    e1[l] = b[l] - a[l];
    e2[l] = c[l] - a[l];
    s[l] = eye[l] - a[l];
  }
  raycasting_cross(dir, e2, h);
  raycasting_cross(s, e1, q);
  det = raycasting_dot(e1, h);
  if (0.0f != det) { /* Moeller-Trumbore, edges included */
    const float b1 = raycasting_dot(s, h) / det, b2 = raycasting_dot(dir, q) / det;
    if (0.0f <= b1 && 0.0f <= b2 && b1 + b2 <= 1.0f && 0.0f <= raycasting_dot(e2, q) / det) result = 1;
  }
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) { /* edge p + s e and ray eye + t dir (t >= 0), a fixed trip count */
    global const float* restrict const p = (0 == k ? a : (1 == k ? b : c));
    global const float* restrict const r = (0 == k ? b : (1 == k ? c : a));
    float e[3], w[3], x[3], ee, ed, ew, dw, denom, sk, tk;
    UNROLL_FORCE(3) for (l = 0; l < 3; ++l) {
      e[l] = r[l] - p[l];
      w[l] = p[l] - eye[l];
    }
    ee = raycasting_dot(e, e);
    ed = raycasting_dot(e, dir);
    ew = raycasting_dot(e, w);
    dw = raycasting_dot(dir, w);
    denom = ee * dd - ed * ed;
    sk = (0.0f < denom ? clamp((ed * dw - ew * dd) / denom, 0.0f, 1.0f) : 0.0f);
    tk = (ed * sk + dw) / dd;
    if (0.0f > tk) {
      tk = 0.0f;
      sk = (0.0f < ee ? clamp(-ew / ee, 0.0f, 1.0f) : 0.0f);
    }
    UNROLL_FORCE(3) for (l = 0; l < 3; ++l) x[l] = w[l] + sk * e[l] - tk * dir[l];
    if (raycasting_dot(x, x) <= eps * eps) result = 1;
  }
  return result;
}


/**
 * Nearest root of every pixel over the candidates of one version (degrees) in its tile, nearest
 * first: by Newton (solver 0), certified (solver 1), certified from the pieces under the triangles
 * of a mesh that pass within eps of the ray (solver 3: shells), or Newton checked by certified (solver 2): a
 * root of Newton away from trim curves and the edges of its candidate (raycasting_bound) bounds
 * t slightly beyond it, and every candidate is certified below (queued). Newton skips a candidate
 * the ray misses (hull). A root the trim curves cut away is no root (raycasting_keep). The state of
 * a pixel carries over from the version before (version > 0): t, work, and patch (info), (u, v) of the root and
 * whether it is within the candidate's net (hit), and the candidate (cand). Pass 0 solves every
 * pixel (width x height work-items), pass 1 the pixels of even x and y (half each), and pass 2 the
 * others (one and a half width, half height), where the roots of the neighbours of pass 1 continue.
 */
REQD_WG(RAYCASTING_WGX, RAYCASTING_WGY, 1)
kernel void raycasting(global float* restrict info, global float* restrict hit, global int* restrict cand,
  global const float* restrict points, global const int* restrict patches, global const float* restrict domain,
  global const int* restrict patch, global const float* restrict nets, global const int* restrict first,
  global const float* restrict depth, global const int* restrict bounds, global const int* restrict offset,
  global const int* restrict items, global const int* restrict versions, global const float* restrict frame, int width,
  int height, int tile, int ntiles_x, int nversions, int version, int solver, int pass, global const float* restrict curves,
  global const int* restrict tcurve, global const int* restrict titems, global const int* restrict trim,
  global const float* restrict tmap, global const float* restrict box, global const uint* restrict bvhtree,
  global const ushort* restrict bvhqbox, global const int* restrict bvhitems, int root, global int* restrict tasks,
  global int* restrict counters, global int* restrict tbits, global int* restrict winner, int capacity,
  global float* restrict layers, global const float* restrict mvertex, global const int* restrict mtri,
  global const uint* restrict mtree, global const ushort* restrict mqbox, global const int* restrict mitems,
  global const int* restrict shells, int mroot, float eps)
{
  const int gx = (int)get_global_id(0), gy = (int)get_global_id(1); /* pass 2: odd row, then odd x of the even row */
  const int lid = (int)(get_local_id(1) * RAYCASTING_WGX + get_local_id(0));
#if (0 != RAYCASTING_SLM)
  local float rays[RAYCASTING_NRAY * RAYCASTING_WG];
#endif
  const int x = (1 == pass ? (2 * gx) : (2 == pass ? (gx < width ? gx : (2 * (gx - width) + 1)) : gx));
  const int y = (1 == pass ? (2 * gy) : (2 == pass ? (gx < width ? (2 * gy + 1) : (2 * gy)) : gy));
  { /* every work-item is a pixel: the host pads the image to whole work-groups */
    const int i = y * width + x, t = ((y / tile) * ntiles_x + x / tile) * nversions + version;
    const float tol = frame[12], tmin = frame[13];
    float eye[3], dir[3], inv[3], n1[3], n2[3], d[2];
    float tbest = -1.0f, ubest = 0.0f, vbest = 0.0f, nsteps = 0.0f, limit = RAYCASTING_FAR; /* limit: no root beyond */
    int c, k, best = -1, innet = 0; /* (u, v) within the candidate's net, else of the patch */
    tree_walk_t it;
    int tree;
    if (0 < version) {
      best = cand[i];
      tbest = info[3 * i + 0];
      nsteps = info[3 * i + 1];
      ubest = hit[3 * i + 0];
      vbest = hit[3 * i + 1];
      innet = (0.0f != hit[3 * i + 2] ? 1 : 0);
      if (0 <= best) limit = tbest;
    }
    raycasting_ray(frame, x, y, eye, dir);
    raycasting_planes(eye, dir, n1, n2, d);
    UNROLL_FORCE(3) for (k = 0; k < 3; ++k) { /* boxes: a direction without this component never leaves the slab */
      inv[k] = (1E-30f < dir[k] ? (1.0f / dir[k]) : (-1E-30f > dir[k] ? (1.0f / dir[k]) : 1E30f));
    }
    tree = (0 > root ? 0 : 1); /* by the tree, else the tile's list */
    tree_begin(&it, root, 0 != tree ? 0 : offset[t], 0 != tree ? 0 : offset[t + 1], dir);
    if (1 != RAYCASTING_SOLVE(solver)) { /* Newton (solver 2: certified where it is in doubt) */
      raycasting_solve_t st;
      int count = 0, coherent = 0, s;
      if (2 == RAYCASTING_SOLVE(solver)) {
        RAYCASTING_SLOT(st, rays, lid);
        raycasting_solve_init(&st, eye, dir, n1, n2, d, tmin);
        if (0 != RAYCASTING_TRIMMED) raycasting_solve_trim(&st, curves, tcurve, titems, trim, tmap);
      }
      if (2 == pass) { /* continuation where the coarse neighbours hit one patch: Newton from their roots */
        int same = 1, first_patch = -2;
        UNROLL_FORCE(1) for (s = 0; s < 4; ++s) { /* neighbours within the image (background: -1) */
          const int sx = (x & ~1) + 2 * (s & 1), sy = (y & ~1) + 2 * (s >> 1);
          if (sx < width && sy < height) {
            const int nb = cand[sy * width + sx], q = (0 <= nb ? patch[nb] : -1);
            if (-2 == first_patch) first_patch = q;
            else if (q != first_patch) same = 0;
          }
        }
        if (0 != same && 0 <= first_patch) {
          UNROLL_FORCE(1) for (s = 0; s < 4; ++s) { /* until a root: the neighbours' patch belongs to one version */
            const int sx = (x & ~1) + 2 * (s & 1), sy = (y & ~1) + 2 * (s >> 1), j = sy * width + sx;
            const int nb = ((0 == coherent && sx < width && sy < height) ? cand[j] : -1);
            if (0 <= nb && version == versions[nb] && 0.0f == hit[3 * j + 2]) { /* a root of Newton: (u, v) of the patch */
              global const int* restrict const p = patches + 4 * patch[nb];
              float u = hit[3 * j + 0], v = hit[3 * j + 1];
              float tt = raycasting_newton(points + 4 * p[0], RAYCASTING_DEGU(p[1]), RAYCASTING_DEGV(p[2]), eye,
                dir, n1, n2, d, tol, tmin, &u, &v, &count);
              if (0 != RAYCASTING_TRIMMED && 0 <= tt
                  && 0 == raycasting_keep(curves, tcurve, titems, trim, tmap, domain, nb, u, v, 0))
              {
                tt = -1.0f; /* trimmed away */
              }
              if (0 <= tt && 2 == RAYCASTING_SOLVE(solver)) { /* a sure root: bound, and the hit unless certified */
                if (tt * (1.0f + RAYCASTING_MARGIN) < limit && 0 != raycasting_bound(trim, domain, nb, u, v)) {
                  limit = tt * (1.0f + RAYCASTING_MARGIN);
                  tbest = tt;
                  ubest = u;
                  vbest = v;
                  best = nb;
                  innet = 0;
                }
              }
              else if (0 <= tt) {
                tbest = limit = tt;
                ubest = u;
                vbest = v;
                best = nb;
                innet = 0;
                coherent = RAYCASTING_COHERENT; /* trusted: no candidates (0: they are visited as well) */
              }
            }
          }
        }
      }
      while (0 == coherent /* continuation trusted */
             && 0 <= (c = tree_pnext(&it, bvhtree, bvhqbox, 0 != tree ? bvhitems : items, eye, inv, limit)))
      {
        if ((0 == tree /* tile: nearest first, i.e., no nearer root behind the limit, and the pixel within the bounds */
                ? (depth[c] <= limit && bounds[4 * c + 0] <= x && x <= bounds[4 * c + 1]
                    && bounds[4 * c + 2] <= y && y <= bounds[4 * c + 3])
                : (0 <= tree_enter(box + TREE_BOX * c, eye, inv, limit)))
            && 0 == raycasting_miss(nets + first[c], RAYCASTING_DEGU(patches[4 * patch[c] + 1]),
              RAYCASTING_DEGV(patches[4 * patch[c] + 2]), n1, n2, d))
        {
          global const int* restrict const p = patches + 4 * patch[c];
          float u = 0.5f * (domain[4 * c + 0] + domain[4 * c + 1]);
          float v = 0.5f * (domain[4 * c + 2] + domain[4 * c + 3]);
          float tt = raycasting_newton(points + 4 * p[0], RAYCASTING_DEGU(p[1]), RAYCASTING_DEGV(p[2]), eye, dir, n1, n2,
            d, tol, tmin, &u, &v, &count);
          if (0 != RAYCASTING_TRIMMED && 0 <= tt
              && 0 == raycasting_keep(curves, tcurve, titems, trim, tmap, domain, c, u, v, 0))
          {
            tt = -1.0f; /* trimmed away: certified (solver 2) looks for another root */
          }
          if (0 <= tt && 2 == RAYCASTING_SOLVE(solver)) { /* a sure root: bound, and the hit unless certified */
            if (tt * (1.0f + RAYCASTING_MARGIN) < limit && 0 != raycasting_bound(trim, domain, c, u, v)) {
              limit = tt * (1.0f + RAYCASTING_MARGIN);
              tbest = tt;
              ubest = u;
              vbest = v;
              best = c;
              innet = 0;
            }
          }
          else if (0 <= tt && tt < limit) {
            tbest = limit = tt;
            ubest = u;
            vbest = v;
            best = c;
            innet = 0;
          }
          if (2 == RAYCASTING_SOLVE(solver)) { /* certified below the limit (exact) */
            const int task = (0 < capacity ? atomic_inc(counters) : capacity); /* queued (raycasting_certify) */
            if (task < capacity) {
              tasks[2 * task + 0] = i;
              tasks[2 * task + 1] = c;
            }
#if !defined(RAYCASTING_SOLVER)
            else { /* inline: the host reference has no queue (a device queue too small grows instead) */
              st.t = (RAYCASTING_FAR > limit ? limit : -1.0f);
              st.pu = RAYCASTING_DEGU(p[1]);
              st.pv = RAYCASTING_DEGV(p[2]);
              st.found = 0;
              st.cand = c;
              raycasting_certified(nets + first[c], &st, 0, 0, 0, 0);
              if (0 != st.found) {
                tbest = limit = st.t;
                ubest = st.u;
                vbest = st.v;
                best = c;
                innet = 1;
              }
            }
#endif
          }
        }
      }
      nsteps += (float)count + (2 == RAYCASTING_SOLVE(solver) ? (float)st.nodes : 0.0f);
      RAYCASTING_SUM(2 == RAYCASTING_SOLVE(solver) ? &st : NULL);
    }
    if (1 == RAYCASTING_SOLVE(solver) || 3 == RAYCASTING_SOLVE(solver)) { /* certified: (u, v) of the nearest root */
      int rc0 = -1, rc1 = -1, rc2 = -1, rc3 = -1, rp0 = 0, rp1 = 0, rp2 = 0, rp3 = 0; /* shells: last pieces certified */
      raycasting_solve_t st;
      RAYCASTING_SLOT(st, rays, lid);
      raycasting_solve_init(&st, eye, dir, n1, n2, d, tmin);
      if (0 != RAYCASTING_TRIMMED) raycasting_solve_trim(&st, curves, tcurve, titems, trim, tmap);
      st.t = (0 <= best ? tbest : -1.0f); /* a root of a version before bounds t */
#if (1 < RAYCASTING_ROOTS)
      st.nroots = (int)frame[14];
      if (1 < st.nroots) { /* roots in order, those of a version before (layers) */
        st.t = -1.0f;
        UNROLL_FORCE(RAYCASTING_ROOTS) for (k = 0; k < RAYCASTING_ROOTS; ++k) {
          global const float* restrict const r = layers + 4 * (k * width * height + i);
          if (0 < version && k < st.nroots && 0.0f <= r[3]) {
            st.rt[k] = r[0];
            st.ru[k] = r[1];
            st.rv[k] = r[2];
            st.rc[k] = (int)r[3];
            st.nkept = k + 1;
          }
        }
        UNROLL_FORCE(RAYCASTING_ROOTS) for (k = 0; k < RAYCASTING_ROOTS; ++k) {
          if (k == st.nroots - 1 && st.nkept == st.nroots) st.t = st.rt[k];
        }
      }
#endif
      if (3 == RAYCASTING_SOLVE(solver)) tree_begin(&it, mroot, 0, 0, dir); /* shells: the mesh's tree (boxes plus eps) */
      while (0 <= (c = (3 == RAYCASTING_SOLVE(solver)
                         ? tree_pnext(&it, mtree, mqbox, mitems, eye, inv, 0 <= st.t ? st.t : RAYCASTING_FAR)
                         : tree_pnext(&it, bvhtree, bvhqbox, 0 != tree ? bvhitems : items, eye, inv,
                             0 <= st.t ? st.t : RAYCASTING_FAR))))
      {
        int sh = 0, shend = 0, piece = 0, cb = c; /* candidates of the item, and the pieces to start from */
        if (3 == RAYCASTING_SOLVE(solver)) { /* a triangle: its shells if the ray passes within eps of it */
          if (0 != raycasting_near(mvertex + 3 * mtri[4 * c + 0], mvertex + 3 * mtri[4 * c + 1],
                     mvertex + 3 * mtri[4 * c + 2], eye, dir, eps))
          {
            sh = mtri[4 * c + 3];
            shend = mtri[4 * c + 7];
          }
        }
        else if (0 == tree /* tile: nearest first, i.e., no nearer root behind the bound, and the pixel within the bounds */
              ? ((0 > st.t || depth[c] <= st.t) && bounds[4 * c + 0] <= x && x <= bounds[4 * c + 1]
                  && bounds[4 * c + 2] <= y && y <= bounds[4 * c + 3])
              : (0 <= tree_enter(box + TREE_BOX * c, eye, inv, 0 <= st.t ? st.t : RAYCASTING_FAR)))
        {
          shend = 1;
        }
        for (; sh < shend; ++sh) {
          if (3 == RAYCASTING_SOLVE(solver)) { /* a piece of neighbouring triangles is certified once */
            cb = shells[2 * sh + 0];
            piece = shells[2 * sh + 1];
            if ((rc0 == cb && rp0 == piece) || (rc1 == cb && rp1 == piece) || (rc2 == cb && rp2 == piece)
                || (rc3 == cb && rp3 == piece))
            {
              cb = -1;
            }
            else {
              rc3 = rc2; rp3 = rp2;
              rc2 = rc1; rp2 = rp1;
              rc1 = rc0; rp1 = rp0;
              rc0 = cb; rp0 = piece;
            }
          }
          if (3 != RAYCASTING_SOLVE(solver) || (0 <= cb && version == versions[cb])) {
            global const int* restrict const p = patches + 4 * patch[cb];
            st.pu = RAYCASTING_DEGU(p[1]);
            st.pv = RAYCASTING_DEGV(p[2]);
            st.found = 0;
            st.cand = cb;
            raycasting_certified(nets + first[cb], &st, piece & 255, (piece >> 8) & 255, (piece >> 16) & 255, piece >> 24);
            if (0 != st.found) {
              tbest = st.t;
              ubest = st.u;
              vbest = st.v;
              best = cb;
              innet = 1;
            }
          }
        }
      }
#if (1 < RAYCASTING_ROOTS)
      if (1 < st.nroots) { /* the nearest as with one root, and all of them in order (layers) */
        best = -1;
        UNROLL_FORCE(RAYCASTING_ROOTS) for (k = 0; k < RAYCASTING_ROOTS; ++k) {
          global float* restrict const r = layers + 4 * (k * width * height + i);
          if (0 == k && 0 < st.nkept) {
            tbest = st.rt[0];
            ubest = st.ru[0];
            vbest = st.rv[0];
            best = st.rc[0];
            innet = 1;
          }
          if (k < st.nroots) {
            r[0] = (k < st.nkept ? st.rt[k] : -1.0f);
            r[1] = (k < st.nkept ? st.ru[k] : 0.0f);
            r[2] = (k < st.nkept ? st.rv[k] : 0.0f);
            r[3] = (k < st.nkept ? (float)st.rc[k] : -1.0f);
          }
        }
      }
#endif
      nsteps += (float)st.nodes;
      RAYCASTING_SUM(&st);
    }
    info[3 * i + 0] = (0 <= best ? tbest : -1.0f);
    info[3 * i + 1] = nsteps;
    info[3 * i + 2] = (float)(0 <= best ? patch[best] : -1);
    hit[3 * i + 0] = ubest;
    hit[3 * i + 1] = vbest;
    hit[3 * i + 2] = (float)innet;
    cand[i] = best;
    if (0 < capacity) { /* queued certification: the limit bounds it, as bits of a nonnegative t */
      tbits[i] = as_int(limit);
      winner[i] = capacity;
    }
  }
}


/**
 * Certified solver over the queued candidates (pixel, candidate):
 * every work-item takes the next one when done with the last (load balance). The nearest root so
 * far of the pixel (tbits, lowered atomically) bounds it; a root goes into results (t, u, v).
 */
REQD_WG(RAYCASTING_WG, 1, 1)
kernel void raycasting_certify(global float* restrict results, global const int* restrict tasks,
  global int* restrict counters, global int* restrict tbits, global const int* restrict patches,
  global const int* restrict patch, global const float* restrict nets, global const int* restrict first,
  global const float* restrict frame, int width, int height, int capacity, global const float* restrict curves,
  global const int* restrict tcurve, global const int* restrict titems, global const int* restrict trim,
  global const float* restrict tmap)
{
  const int n = min(counters[0], capacity), lid = (int)get_local_id(0);
  const float tmin = frame[13];
#if (0 != RAYCASTING_SLM)
  local float rays[RAYCASTING_NRAY * RAYCASTING_WG];
#endif
  int k = atomic_inc(counters + 1);
  while (k < n) {
    const int i = tasks[2 * k + 0], c = tasks[2 * k + 1], x = i % width, y = i / width;
    const float bound = as_float(tbits[i]);
    global const int* restrict const p = patches + 4 * patch[c];
    float eye[3], dir[3], n1[3], n2[3], d[2];
    raycasting_solve_t st;
    raycasting_ray(frame, x, y, eye, dir);
    raycasting_planes(eye, dir, n1, n2, d);
    RAYCASTING_SLOT(st, rays, lid);
    raycasting_solve_init(&st, eye, dir, n1, n2, d, tmin);
    if (0 != RAYCASTING_TRIMMED) raycasting_solve_trim(&st, curves, tcurve, titems, trim, tmap);
    st.t = (RAYCASTING_FAR > bound ? bound : -1.0f);
    st.pu = RAYCASTING_DEGU(p[1]);
    st.pv = RAYCASTING_DEGV(p[2]);
    st.found = 0;
    st.cand = c;
    raycasting_certified(nets + first[c], &st, 0, 0, 0, 0);
    results[3 * k + 0] = (0 != st.found ? st.t : -1.0f);
    results[3 * k + 1] = st.u;
    results[3 * k + 2] = st.v;
    if (0 != st.found) atomic_min(tbits + i, as_int(st.t));
    k = atomic_inc(counters + 1);
  }
}


/* The queued root (task) a pixel keeps: the least t, and of equal ones the first task (winner, atomically). */
kernel void raycasting_settle(global int* restrict winner, global const float* restrict results,
  global const int* restrict tasks, global const int* restrict counters, global const int* restrict tbits, int capacity)
{
  const int k = (int)get_global_id(0);
  if (k < min(counters[0], capacity)) {
    const float t = results[3 * k];
    const int i = tasks[2 * k];
    if (0.0f <= t && as_int(t) == tbits[i]) atomic_min(winner + i, k);
  }
}


/**
 * Pixels whose queued root won: its t, patch, (u, v) within the candidate, and candidate. Then the queue is
 * empty again, and the most tasks a version asked for in this frame are kept (counters[2]: a queue too small).
 */
kernel void raycasting_resolve(global float* restrict info, global float* restrict hit, global int* restrict cand,
  global int* restrict counters, global const int* restrict winner, global const float* restrict results,
  global const int* restrict tasks, global const int* restrict patch, int npixels, int capacity)
{
  const int i = (int)get_global_id(0);
  if (i < npixels) {
    const int k = winner[i];
    if (k < capacity) {
      const int c = tasks[2 * k + 1];
      info[3 * i + 0] = results[3 * k + 0];
      info[3 * i + 2] = (float)patch[c];
      hit[3 * i + 0] = results[3 * k + 1];
      hit[3 * i + 1] = results[3 * k + 2];
      hit[3 * i + 2] = 1.0f;
      cand[i] = c;
    }
    if (0 == i) {
      counters[2] = max(counters[2], counters[0]);
      counters[0] = counters[1] = 0;
    }
  }
}

#endif /*!defined(RAYCASTING_SHADING)*/


/**
 * Color and opacity of a root (u, v) of candidate c (innet: within its net, else of the patch): Phong shading,
 * two-sided. A patch with corner attributes (one candidate) interpolates their normals and colors.
 */
inline void raycasting_color(global const float* restrict points, global const int* restrict patches,
  global const float* restrict materials, global const int* restrict patch, global const float* restrict nets,
  global const int* restrict first, global const float* restrict frame, global const int* restrict corner,
  global const float* restrict attribs, const float* eye, const float* dir, int c, float u, float v, int innet,
  float* color, float* opacity)
{
  global const int* restrict const p = patches + 4 * patch[c];
  global const float* restrict const m = materials + 14 * p[3];
  const int a = corner[patch[c]];
  float s[4], su[4], sv[4], nrm[3], light[3], hdir[3], view[3], pu[3], pv[3], dc[3], diff, spec, side;
  int k;
  bezier_patch(0 == innet ? (points + 4 * p[0]) : (nets + first[c]), p[1], p[2], 4, u, v, s, su, sv);
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) { /* tangents of X/W, times W */
    pu[k] = su[k] - s[k] / s[3] * su[3];
    pv[k] = sv[k] - s[k] / s[3] * sv[3];
  }
  raycasting_cross(pu, pv, nrm);
  raycasting_normalize(nrm);
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) view[k] = -dir[k];
  raycasting_normalize(view);
  side = (0.0f > raycasting_dot(nrm, view) ? -1.0f : 1.0f); /* the side toward the eye */
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) dc[k] = m[3 + k];
  if (0 <= a) { /* corners: bilinear in (u, v) */
    global const float* restrict const q = attribs + a;
    const float w0 = (1.0f - u) * (1.0f - v), w1 = u * (1.0f - v), w2 = (1.0f - u) * v, w3 = u * v;
    if (0.0f != q[0]) {
      float n[3];
      UNROLL_FORCE(3) for (k = 0; k < 3; ++k) n[k] = w0 * q[2 + k] + w1 * q[5 + k] + w2 * q[8 + k] + w3 * q[11 + k];
      raycasting_normalize(n);
      if (0.0f > raycasting_dot(n, nrm)) side = -side; /* on the side of the surface's normal */
      UNROLL_FORCE(3) for (k = 0; k < 3; ++k) nrm[k] = n[k];
    }
    if (0.0f != q[1]) {
      UNROLL_FORCE(3) for (k = 0; k < 3; ++k) dc[k] = w0 * q[14 + k] + w1 * q[17 + k] + w2 * q[20 + k] + w3 * q[23 + k];
    }
  }
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) nrm[k] *= side;
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) light[k] = view[k] + 0.5f * frame[6 + k] - 0.3f * frame[3 + k];
  raycasting_normalize(light);
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) hdir[k] = light[k] + view[k];
  raycasting_normalize(hdir);
  diff = raycasting_dot(nrm, light);
  diff = (0.0f < diff ? diff : 0.0f);
  spec = raycasting_dot(nrm, hdir);
  spec = (0.0f < spec && 0.0f < diff) ? (float)pow(spec, 1.0f + 127.0f * m[9]) : 0.0f;
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) color[k] = 0.3f * m[k] + diff * dc[k] + spec * m[6 + k] + m[10 + k];
  *opacity = (0.0f < frame[15] ? frame[15] : 1.0f - m[13]);
}


/**
 * Color of every pixel from its root (raycasting), with a light above the eye. With more than the nearest
 * root (frame[14]), the roots in order (layers) blend front to back, each as opaque as its material, or of
 * opacity frame[15] if positive.
 */
kernel void raycasting_shade(global uchar* restrict image, global const float* restrict hit,
  global const int* restrict cand, global const float* restrict points, global const int* restrict patches,
  global const float* restrict materials, global const int* restrict patch, global const float* restrict nets,
  global const int* restrict first, global const float* restrict frame, int width, int height,
  global const float* restrict layers, global const int* restrict corner, global const float* restrict attribs)
{
  const int x = (int)get_global_id(0), y = (int)get_global_id(1);
  if (x < width && y < height) {
    const int i = y * width + x, best = cand[i];
    const float g = 0.5f + 0.5f * (1.0f - 2.0f * ((float)y + 0.5f) / frame[17]); /* rows asked for, not padded */
    float color[3], eye[3], dir[3], opacity;
    int c;
    raycasting_ray(frame, x, y, eye, dir);
#if (1 < RAYCASTING_ROOTS)
    if (1 < (int)frame[14]) { /* front to back: what shines through is weighted by the opacity left */
      float through = 1.0f, layer[3];
      int k;
      color[0] = color[1] = color[2] = 0.0f;
      UNROLL_FORCE(RAYCASTING_ROOTS) for (k = 0; k < RAYCASTING_ROOTS; ++k) {
        global const float* restrict const r = layers + 4 * (k * width * height + i);
        if (k < (int)frame[14] && 0.0f <= r[3]) {
          raycasting_color(points, patches, materials, patch, nets, first, frame, corner, attribs, eye, dir, (int)r[3],
            r[1], r[2], 1, layer, &opacity);
          UNROLL_FORCE(3) for (c = 0; c < 3; ++c) color[c] += through * opacity * layer[c];
          through *= 1.0f - opacity;
        }
      }
      color[0] += through * (0.10f + 0.15f * g);
      color[1] += through * (0.12f + 0.18f * g);
      color[2] += through * (0.16f + 0.24f * g);
    }
    else
#endif
    if (0 <= best) {
      raycasting_color(points, patches, materials, patch, nets, first, frame, corner, attribs, eye, dir, best,
        hit[3 * i + 0], hit[3 * i + 1], 0.0f != hit[3 * i + 2] ? 1 : 0, color, &opacity);
    }
    else { /* background */
      color[0] = 0.10f + 0.15f * g;
      color[1] = 0.12f + 0.18f * g;
      color[2] = 0.16f + 0.24f * g;
    }
    UNROLL_FORCE(3) for (c = 0; c < 3; ++c) {
      const float a = (color[c] < 0.0f ? 0.0f : (color[c] > 1.0f ? 1.0f : color[c]));
      image[4 * i + c] = (uchar)(255.0f * a + 0.5f);
    }
    image[4 * i + 3] = (uchar)255;
  }
}
