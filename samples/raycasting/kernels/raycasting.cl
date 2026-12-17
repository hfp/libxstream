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
/* most levels of subdivision of a candidate (certified solver) */
#if !defined(RAYCASTING_SPLITS)
# define RAYCASTING_SPLITS 16
#endif
/* most more halvings of a piece in one direction than in the other (certified solver) */
#if !defined(RAYCASTING_ASPECT)
# define RAYCASTING_ASPECT 2
#endif
/* most levels of root isolation along an edge of a piece */
#if !defined(RAYCASTING_ISOLATE)
# define RAYCASTING_ISOLATE 20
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
/* steps to a root of an edge polynomial (Illinois), and the width of its bracket that ends them */
#if !defined(RAYCASTING_NROOT)
# define RAYCASTING_NROOT 12
#endif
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
/* box: least x, y, z, then largest x, y, z; node of a tree: nodes after its subtree (octants), items, axis, right */
#if !defined(RAYCASTING_BOX)
# define RAYCASTING_BOX 6
#endif
#if !defined(RAYCASTING_NODE)
# define RAYCASTING_NODE 12
#endif
/* beyond any t: no root found yet */
#define RAYCASTING_FAR 3.0E38f
/* solver 2: Newton's root bounds the certified solver slightly beyond it (relative), which finds it again */
#if !defined(RAYCASTING_MARGIN)
# define RAYCASTING_MARGIN 1.0E-3f
#endif
#if (16 < RAYCASTING_SPLITS) || (22 < RAYCASTING_ISOLATE)
# error "RAYCASTING_SPLITS or RAYCASTING_ISOLATE too large for the codes of pieces and intervals"
#endif
#define RAYCASTING_EPS 1.1920929E-7f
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


/**
 * In place: the segment [T0, T1] of each of N polynomials (MAXN at most) of degree DEG (MAXD at
 * most) in Bernstein form (de Casteljau), coefficient i of polynomial r at A[AT(i, r)]. The loops
 * run to the bounds and are guarded by N and DEG: unrolled, every index is a constant.
 */
#define RAYCASTING_CUT(A, AT, DEG, MAXD, N, MAXN, T0, T1) { \
  int cut_k_, cut_i_, cut_r_; \
  if (0.0f < (T0)) { /* right part at T0 */ \
    RAYCASTING_UNROLL(MAXN) for (cut_r_ = 0; cut_r_ < (MAXN); ++cut_r_) { \
      RAYCASTING_UNROLL(MAXD) for (cut_k_ = 1; cut_k_ <= (MAXD); ++cut_k_) { \
        RAYCASTING_UNROLL(MAXD) for (cut_i_ = 0; cut_i_ < (MAXD); ++cut_i_) { \
          if (cut_r_ < (N) && cut_k_ <= (DEG) && cut_i_ <= (DEG) - cut_k_) { \
            A[AT(cut_i_, cut_r_)] += (T0) * (A[AT(cut_i_ + 1, cut_r_)] - A[AT(cut_i_, cut_r_)]); \
          } \
        } \
      } \
    } \
  } \
  if (1.0f > (T1)) { /* left part, relative to [T0, 1] */ \
    const float cut_s_ = ((T1) - (T0)) / (1.0f - (T0)); \
    RAYCASTING_UNROLL(MAXN) for (cut_r_ = 0; cut_r_ < (MAXN); ++cut_r_) { \
      RAYCASTING_UNROLL(MAXD) for (cut_k_ = 1; cut_k_ <= (MAXD); ++cut_k_) { \
        RAYCASTING_UNROLL(MAXD) for (cut_i_ = (MAXD); cut_i_ >= 1; --cut_i_) { \
          if (cut_r_ < (N) && cut_k_ <= (DEG) && cut_k_ <= cut_i_ && cut_i_ <= (DEG)) { \
            A[AT(cut_i_, cut_r_)] = A[AT(cut_i_ - 1, cut_r_)] + cut_s_ * (A[AT(cut_i_, cut_r_)] - A[AT(cut_i_ - 1, cut_r_)]); \
          } \
        } \
      } \
    } \
  } \
}

/* coefficient i of polynomial r: along u (r: v-index and component), along v (r: u-index and component) */
#define RAYCASTING_GU(I, R) (RAYCASTING_G(I, (R) >> 2) + ((R) & 3))
#define RAYCASTING_GV(I, R) (RAYCASTING_G((R) >> 2, I) + ((R) & 3))
#define RAYCASTING_C1(I, R) (I)

/* Highest set bit of a non-zero mask below 1 << n (n at most 32). */
#define RAYCASTING_TOPBIT(MASK, N, RESULT) { \
  int topbit_l_; \
  RESULT = 0; \
  UNROLL_AUTO for (topbit_l_ = 0; topbit_l_ < (N); ++topbit_l_) { \
    if (0 != (((MASK) >> topbit_l_) & 1)) RESULT = topbit_l_; \
  } \
}


/**
 * Ray of the certified solver in ray space: planes (n1, d[0]) and (n2, d[1]), and the direction
 * with d[2] = -dir.eye, i.e., f3 = dir.X + d[2] W is t |dir|^2 W. The Pluecker coordinates l of
 * the ray are the wedge of both planes (homogeneous), so det J = l.(P_u ^ P_v). Keeps the nearest root t (with
 * (u, v) in the candidate, and found if the current candidate gave it), the domain of the current
 * piece within the candidate, and counts the work.
 */
typedef struct raycasting_solve_t {
  float n1[3], n2[3], dir[3], d[3], l[6], lnorm, dd, tmin, t, u, v, dom[4];
  int pu, pv, found, nodes, nevals, unresolved;
  global const float* net; /* the candidate's control points (homogeneous): t of a root */
  global const float* curves; /* trimming (raycasting_keep) of candidate cand, none if trim is NULL */
  global const int *tcurve, *titems, *trim;
  global const float* tmap;
  int cand;
#if (1 < RAYCASTING_ROOTS)
  float rt[RAYCASTING_ROOTS], ru[RAYCASTING_ROOTS], rv[RAYCASTING_ROOTS]; /* roots in order */
  int rc[RAYCASTING_ROOTS], nroots, nkept; /* candidate of a root, roots wanted (one: t only), and kept */
#endif
} raycasting_solve_t;


/* Candidates of a pixel: a tile's list (node < 0 from the start), or the leaves of a tree that the ray reaches. */
typedef struct raycasting_iter_t {
  int node, k, end, tree, octant; /* octant: signs of the ray's direction (x, y, z as bits) */
} raycasting_iter_t;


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


inline void raycasting_normalize(float* a)
{
  const float n2 = raycasting_dot(a, a);
  const float s = (0.0f < n2 ? 1.0f / (float)sqrt(n2) : 0.0f);
  a[0] *= s;
  a[1] *= s;
  a[2] *= s;
}


/* Ray of pixel (x, y): the eye, and a direction (not normalized) as the frame spans the image. */
inline void raycasting_ray(
  global const float* restrict frame, int x, int y, int width, int height, float* eye, float* dir)
{
  const float sx = 2.0f * ((float)x + 0.5f) / (float)width - 1.0f;
  const float sy = 1.0f - 2.0f * ((float)y + 0.5f) / (float)height;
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
    if (fabs(g[0]) + fabs(g[1]) <= tol * s[3]) done = 1;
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
  if (fabs(g[0]) + fabs(g[1]) <= tol * s[3]) done = 1;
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
      if (0.0f >= g[0] * ee[0] + g[1] * ee[1] || fabs(g[0]) + fabs(g[1]) <= tol * s[3]) done = 1;
      else if (-1.0f > *u || 2.0f < *u || -1.0f > *v || 2.0f < *v) done = -1;
    }
    else done = -1; /* singular point other than a root */
  }
  if (1 == done) result = raycasting_newton(cp, pu, pv, eye, dir, n1, n2, d, tol, tmin, u, v, nevals);
  return result;
}


/* In place: the segment [t0, t1] of a polynomial of the given degree (at most RAYCASTING_M). */
inline void raycasting_segment(float* c, int degree, float t0, float t1)
{
  RAYCASTING_CUT(c, RAYCASTING_C1, degree, RAYCASTING_M, 1, 1, t0, t1)
}


/* In place: the piece dom = [u0, u1] x [v0, v1] of a net in ray space. */
inline void raycasting_piece(float* g, int pu, int pv, const float* dom)
{
  RAYCASTING_CUT(g, RAYCASTING_GU, pu, RAYCASTING_MU, 4 * (pv + 1), 4 * (RAYCASTING_MV + 1), dom[0], dom[1])
  RAYCASTING_CUT(g, RAYCASTING_GV, pv, RAYCASTING_MV, 4 * (pu + 1), 4 * (RAYCASTING_MU + 1), dom[2], dom[3])
}


/* 1 if component c of the control points is positive, -1 if negative, 0 otherwise. */
inline int raycasting_onesign(const float* g, int c, int pu, int pv)
{
  int i, j, pos = 1, neg = 1;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (i <= pu && j <= pv) {
        const float x = g[RAYCASTING_G(i, j) + c];
        if (!(0.0f < x)) pos = 0;
        if (!(0.0f > x)) neg = 0;
      }
    }
  }
  return (0 != pos ? 1 : (0 != neg ? -1 : 0));
}


/**
 * Whether t over a piece (positive weights: within its control points') may fall into (tlo, thi),
 * where thi negative means no upper bound: f3 = t |dir|^2 W, compared without a division.
 */
inline int raycasting_tspan(const float* g, int pu, int pv, float dd, float tlo, float thi)
{
  const float a = tlo * dd, b = thi * dd;
  int i, j, above = 0, below = (0.0f > thi ? 1 : 0); /* thi negative: no upper bound */
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if (i <= pu && j <= pv) {
        const float f = g[RAYCASTING_G(i, j) + 2], w = g[RAYCASTING_G(i, j) + 3];
        if (f > a * w) above = 1;
        if (f < b * w) below = 1;
      }
    }
  }
  return (0 != above && 0 != below ? 1 : 0);
}


/**
 * Graph certificate along direction dirn (0: u, 1: v): if the differences of (f1, f2) between
 * neighbors along dirn lie in an open half-plane, w (unit, the bisector of their cone) makes
 * h = w.(f1, f2) strictly increasing along dirn, i.e., the section of the piece with the plane
 * of the pencil that w selects is a graph over the other direction. The cone of the differences
 * grows from its clockwise (a) and counterclockwise boundary (b) while it spans less than pi.
 */
inline int raycasting_graph(const float* g, int pu, int pv, int dirn, float* w)
{
  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  int i, j, result = 1, empty = 1;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) {
    RAYCASTING_UNROLL(RAYCASTING_MU + 1) for (i = 0; i <= RAYCASTING_MU; ++i) {
      if ((0 == dirn ? (i < pu && j <= pv) : (i <= pu && j < pv)) && 0 != result) {
        const int q = RAYCASTING_G(i, j), r = (0 == dirn ? RAYCASTING_G(i + 1, j) : RAYCASTING_G(i, j + 1));
        const float v0 = g[r] - g[q], v1 = g[r + 1] - g[q + 1]; /* signs of cross products: no need of unit length */
        const float av = a0 * v1 - a1 * v0, vb = v0 * b1 - v1 * b0; /* positive: v counterclockwise of a, b of v */
        if (0.0f == v0 && 0.0f == v1) result = 0; /* a zero difference: not strictly monotone */
        else if (0 != empty) {
          a0 = b0 = v0;
          a1 = b1 = v1;
          empty = 0;
        }
        else if (0.0f <= av && 0.0f <= vb && (0.0f < a0 * b1 - a1 * b0 || 0.0f < v0 * a0 + v1 * a1)) {} /* within */
        else if (0.0f > av && 0.0f < vb) { /* clockwise of a, and b within pi */
          a0 = v0;
          a1 = v1;
        }
        else if (0.0f < av && 0.0f > vb) { /* counterclockwise of b, and a within pi */
          b0 = v0;
          b1 = v1;
        }
        else result = 0;
      }
    }
  }
  if (0 != result) { /* bisector of the unit boundaries */
    const float la = (float)sqrt(a0 * a0 + a1 * a1), lb = (float)sqrt(b0 * b0 + b1 * b1);
    const float x = a0 * lb + b0 * la, y = a1 * lb + b1 * la, len2 = x * x + y * y;
    if (0.0f < len2) {
      const float s = 1.0f / (float)sqrt(len2);
      w[0] = x * s;
      w[1] = y * s;
    }
    else result = 0;
  }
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
 * differences of the net. The sum of magnitudes goes into mag (rounding).
 */
inline float raycasting_jcoef(const float* g, int pu, int pv, int a, int b, float* mag)
{
  float sum = 0.0f, total = 0.0f;
  int i, j;
  RAYCASTING_UNROLL(RAYCASTING_MV + 1) for (j = 0; j <= RAYCASTING_MV; ++j) { /* f_u at (i, j), f_v at (k, l) */
    RAYCASTING_UNROLL(RAYCASTING_MU) for (i = 0; i < RAYCASTING_MU; ++i) {
      const int k = a - i, l = b - j;
      if (i < pu && j <= pv && 0 <= k && k <= pu && 0 <= l && l < pv) {
        const float s = raycasting_binom(pu - 1, i) * raycasting_binom(pu, k) * raycasting_binom(pv, j)
                      * raycasting_binom(pv - 1, l);
        const float x = (g[RAYCASTING_G(i + 1, j)] - g[RAYCASTING_G(i, j)])
                      * (g[RAYCASTING_G(k, l + 1) + 1] - g[RAYCASTING_G(k, l) + 1]);
        const float y = (g[RAYCASTING_G(i + 1, j) + 1] - g[RAYCASTING_G(i, j) + 1])
                      * (g[RAYCASTING_G(k, l + 1)] - g[RAYCASTING_G(k, l)]);
        sum += s * (x - y);
        total += s * (fabs(x) + fabs(y));
      }
    }
  }
  *mag = total;
  return sum;
}


/**
 * Edges of a piece (net g) that collapse to one point (f1 and f2 equal along them): u = 0, u = 1, v = 0, and v = 1
 * as bits 1, 2, 4, and 8. Along such an edge, det J vanishes: it has the factor u, 1 - u, v, or 1 - v, and the
 * coefficients of the rest are those of det J (raycasting_jcoef) without the edge's line, which is zero.
 */
inline int raycasting_collapsed(const float* g, int pu, int pv)
{
  int i, result = 15;
  RAYCASTING_UNROLL(RAYCASTING_MV) for (i = 1; i <= RAYCASTING_MV; ++i) {
    if (i <= pv) {
      if (g[RAYCASTING_G(0, i)] != g[RAYCASTING_G(0, 0)] || g[RAYCASTING_G(0, i) + 1] != g[RAYCASTING_G(0, 0) + 1]) {
        result &= ~1;
      }
      if (g[RAYCASTING_G(pu, i)] != g[RAYCASTING_G(pu, 0)] || g[RAYCASTING_G(pu, i) + 1] != g[RAYCASTING_G(pu, 0) + 1]) {
        result &= ~2;
      }
    }
  }
  RAYCASTING_UNROLL(RAYCASTING_MU) for (i = 1; i <= RAYCASTING_MU; ++i) {
    if (i <= pu) {
      if (g[RAYCASTING_G(i, 0)] != g[RAYCASTING_G(0, 0)] || g[RAYCASTING_G(i, 0) + 1] != g[RAYCASTING_G(0, 0) + 1]) {
        result &= ~4;
      }
      if (g[RAYCASTING_G(i, pv)] != g[RAYCASTING_G(0, pv)] || g[RAYCASTING_G(i, pv) + 1] != g[RAYCASTING_G(0, pv) + 1]) {
        result &= ~8;
      }
    }
  }
  return result;
}


/**
 * Sign of det J over a piece (net g): 1 or -1 where every coefficient has it beyond the rounding errors, else 0.
 * Coefficients on the line of a collapsed edge are left out (the sign is that of the rest).
 */
inline int raycasting_jsign(const float* g, int pu, int pv)
{
  const float bound = (float)(4 * pu * pv + 8) * RAYCASTING_EPS;
  const int mask = raycasting_collapsed(g, pu, pv);
  int a, b, pos = 1, neg = 1;
  RAYCASTING_UNROLL(2 * RAYCASTING_MV) for (b = 0; b < 2 * RAYCASTING_MV; ++b) {
    RAYCASTING_UNROLL(2 * RAYCASTING_MU) for (a = 0; a < 2 * RAYCASTING_MU; ++a) {
      if (a < 2 * pu && b < 2 * pv && !RAYCASTING_ONEDGE(mask, a, b, pu, pv)) {
        float mag;
        const float e = raycasting_jcoef(g, pu, pv, a, b, &mag);
        if (!(bound * mag < e)) pos = 0;
        if (!(-bound * mag > e)) neg = 0;
      }
    }
  }
  return (0 != pos ? 1 : (0 != neg ? -1 : 0));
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
        float mag;
        e[RAYCASTING_D(a, b)] = norm * raycasting_jcoef(g, pu, pv, a, b, &mag);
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


/* Value at t of a polynomial (Bernstein coefficients, degree at most RAYCASTING_M). */
inline float raycasting_value(const float* c, int degree, float t)
{
  float w[RAYCASTING_M + 1];
  int i, k;
  RAYCASTING_UNROLL(RAYCASTING_M + 1) for (i = 0; i <= RAYCASTING_M; ++i) w[i] = c[i];
  RAYCASTING_UNROLL(RAYCASTING_M) for (k = 1; k <= RAYCASTING_M; ++k) {
    RAYCASTING_UNROLL(RAYCASTING_M) for (i = 0; i < RAYCASTING_M; ++i) {
      if (k <= degree && i <= degree - k) w[i] += t * (w[i + 1] - w[i]);
    }
  }
  return w[0];
}


/**
 * Roots in [0, 1] of a polynomial (Bernstein coefficients): intervals are halved until their
 * coefficients change sign at most once (Descartes), then Illinois finds the root (the point of
 * least value seen). Depth-first, the
 * lower half first: an interval is its index and level, and the upper halves still to visit are
 * a mask of their levels. Appends to out from n on (RAYCASTING_M in total), in increasing order,
 * and returns the count.
 */
inline int raycasting_roots(const float* c, int degree, float* out, int n)
{
  float w[RAYCASTING_M + 1];
  int code = 0, pend = 0, active = 1, i, it; /* code: index | level << 24 */
  while (0 != active) {
    const int level = code >> 24, index = code & 0xFFFFFF;
    const float size = 1.0f / (float)(1 << level), a = (float)index * size;
    int var = 0, s = 0, descend = 0;
    RAYCASTING_UNROLL(RAYCASTING_M + 1) for (i = 0; i <= RAYCASTING_M; ++i) w[i] = c[i];
    raycasting_segment(w, degree, a, a + size);
    RAYCASTING_UNROLL(RAYCASTING_M + 1) for (i = 0; i <= RAYCASTING_M; ++i) { /* sign changes */
      const int si = (0.0f < w[i] ? 1 : (0.0f > w[i] ? -1 : 0));
      if (i <= degree && 0 != si) {
        if (0 != s && si != s) ++var;
        s = si;
      }
    }
    if (0 != var && n < RAYCASTING_M) {
      if (1 == var || RAYCASTING_ISOLATE <= level) { /* Illinois (regula falsi) on the interval's polynomial */
        float x0 = 0.0f, x1 = 1.0f, f0 = w[0], f1 = 0.0f, x = 0.5f, fx = -1.0f; /* x: of the least |f| so far */
        int side = 0; /* end kept last time: halves its value when kept again */
        RAYCASTING_UNROLL(RAYCASTING_M + 1) for (i = 0; i <= RAYCASTING_M; ++i) { /* w[degree]: no indirect access */
          if (i == degree) f1 = w[i];
        }
        if (0.0f < f0 * f1) f1 = -f0; /* no sign change at the ends (several roots): bisection-like */
        UNROLL_FORCE(1) for (it = 0; it < RAYCASTING_NROOT; ++it) { /* fixed count: an early exit was miscompiled */
          if (RAYCASTING_ROOTTOL < x1 - x0 && 0.0f != f0 - f1) {
            const float xs = x1 - f1 * (x1 - x0) / (f1 - f0);
            const float xm = (x0 < xs && xs < x1) ? xs : 0.5f * (x0 + x1), fm = raycasting_value(w, degree, xm);
            if (0.0f > fx || fabs(fm) < fx) { /* a step that lands on the root leaves bisection the rest */
              x = xm;
              fx = fabs(fm);
            }
            if (0.0f < fm * f0) {
              x0 = xm;
              f0 = fm;
              if (1 == side) f1 *= 0.5f;
              side = 1;
            }
            else if (0.0f != fm) {
              x1 = xm;
              f1 = fm;
              if (-1 == side) f0 *= 0.5f;
              side = -1;
            }
            else x0 = x1 = xm; /* exact root */
          }
        }
        x = a + size * x;
        RAYCASTING_UNROLL(RAYCASTING_M) for (i = 0; i < RAYCASTING_M; ++i) {
          if (i == n) out[i] = x;
        }
        ++n;
      }
      else { /* the lower half next, the upper one waits */
        pend |= 1 << level;
        code = (2 * index) | ((level + 1) << 24);
        descend = 1;
      }
    }
    if (0 == descend) { /* the upper half of the deepest waiting level */
      if (0 != pend) {
        int top;
        RAYCASTING_TOPBIT(pend, RAYCASTING_ISOLATE + 1, top)
        pend &= ~(1 << top);
        code = (2 * (index >> (level - top)) + 1) | ((top + 1) << 24);
      }
      else active = 0;
    }
  }
  return n;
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
  t = (raycasting_dot(st->dir, p) + st->d[2] * p[3]) / (p[3] * st->dd);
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
  UNROLL_FORCE(1) for (k = 0; k < 2; ++k) { /* roots of h along the edges a = 0 and a = 1 */
    float ee[RAYCASTING_M + 1], rr[RAYCASTING_M];
    int nn;
    raycasting_edge(g, pu, pv, dirn, w, 1 + k, 0, ee);
    nn = raycasting_roots(ee, nb, rr, 0);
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
        ac = (0 < raycasting_roots(hh, na, rr, 0) ? rr[0] : 0.5f);
        x = ac;
        deg = na;
      }
      mc = raycasting_value(mm, deg, x);
      if (0 < k) {
        const float bm = 0.5f * (bp + bc);
        float h0, h1;
        raycasting_edge(g, pu, pv, dirn, w, 1, 0, hh);
        h0 = raycasting_value(hh, nb, bm);
        raycasting_edge(g, pu, pv, dirn, w, 2, 0, hh);
        h1 = raycasting_value(hh, nb, bm);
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
    st->n1[c] = n1[c];
    st->n2[c] = n2[c];
    st->dir[c] = dir[c];
  }
  a[3] = st->d[0] = d[0];
  b[3] = st->d[1] = d[1];
  st->d[2] = -raycasting_dot(dir, eye);
  st->l[0] = a[0] * b[1] - a[1] * b[0]; /* same order as the wedges of raycasting_net */
  st->l[1] = a[0] * b[2] - a[2] * b[0];
  st->l[2] = a[0] * b[3] - a[3] * b[0];
  st->l[3] = a[1] * b[2] - a[2] * b[1];
  st->l[4] = a[1] * b[3] - a[3] * b[1];
  st->l[5] = a[2] * b[3] - a[3] * b[2];
  st->lnorm = sqrt(st->l[0] * st->l[0] + st->l[1] * st->l[1] + st->l[2] * st->l[2] + st->l[3] * st->l[3]
                   + st->l[4] * st->l[4] + st->l[5] * st->l[5]);
  st->dd = raycasting_dot(dir, dir);
  st->tmin = tmin;
  st->t = st->u = st->v = -1.0f;
  st->nodes = st->nevals = st->unresolved = st->cand = 0;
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
        f[0] = st->n1[0] * x.s[0] + st->n1[1] * x.s[1] + st->n1[2] * x.s[2] + st->d[0] * x.s[3];
        f[1] = st->n2[0] * x.s[0] + st->n2[1] * x.s[1] + st->n2[2] * x.s[2] + st->d[1] * x.s[3];
        f[2] = st->dir[0] * x.s[0] + st->dir[1] * x.s[1] + st->dir[2] * x.s[2] + st->d[2] * x.s[3];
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
 * (raycasting_graph along u or v, and det J of one sign over the candidate or the piece), and halved
 * otherwise (raycasting_across, at most RAYCASTING_ASPECT more halvings along u or v), in place.
 * At the depth limit, a piece with a graph is solved as if det J had one sign (counted as
 * unresolved). The coefficients of det J follow the piece where their sign is not the candidate's.
 * The half whose control points are nearer goes next; the other half waits as a bit of its level,
 * and is found again from the current piece's indices and directions of halving, then projected
 * and cut out.
 */
INLINE_FORCE void raycasting_certified(global const float* restrict net, raycasting_solve_t* st)
{
  float g[RAYCASTING_NET];
#if defined(RAYCASTING_FOLD)
  float c[RAYCASTING_NDET];
#endif
  const int pu = st->pu, pv = st->pv;
  int iu = 0, iv = 0, nu = 0, nv = 0, level = 0, dirs = 0; /* piece: indices, halvings along u and v, v-halved levels */
  int pend = 0, active = 1, jsign = 2, i, j; /* sign of det J over the candidate: 2 not yet known, 0 mixed */
  st->net = net;
  raycasting_project(net, st, pu, pv, g);
  raycasting_domain(iu, iv, nu, nv, st->dom);
  while (0 != active) {
    int split = 0, mixed = 0;
    ++st->nodes;
    if (0 == raycasting_onesign(g, 0, pu, pv) && 0 == raycasting_onesign(g, 1, pu, pv)) {
      if (0 != raycasting_tspan(g, pu, pv, st->dd, st->tmin, st->t)) { /* t may fall into (tmin, t) */
        float w[2];
        const int dirn = (0 != raycasting_graph(g, pu, pv, 0, w) ? 0 : (0 != raycasting_graph(g, pu, pv, 1, w) ? 1 : -1));
        if (0 <= dirn && 2 == jsign) { /* sign of det J over the candidate: by the cone of its wedges if it decides */
          global const float* restrict const cone = net + 4 * (pu + 1) * (pv + 1);
          const float la = st->l[0] * cone[0] + st->l[1] * cone[1] + st->l[2] * cone[2] + st->l[3] * cone[3]
                         + st->l[4] * cone[4] + st->l[5] * cone[5];
          const float lb = st->lnorm * cone[6];
          jsign = (lb < la ? 1 : (-lb > la ? -1 : (0 == level ? raycasting_jsign(g, pu, pv) : 0)));
        }
        if (0 <= dirn) {
#if defined(RAYCASTING_FOLD)
          const int sign = (0 != jsign ? jsign : raycasting_detj(c, pu, pv, raycasting_jnet(g, pu, pv, c), g, dirn, w));
#else
          const int sign = (0 != jsign ? jsign : (0 != level ? raycasting_jsign(g, pu, pv) : 0));
#endif
          if (0 != sign || RAYCASTING_SPLITS <= level) { /* at the depth limit: without the certificate of det J */
#if defined(RAYCASTING_FOLD)
            const int solved = raycasting_leaf(st, g, dirn, w, 2 == sign ? 1 : 0);
#else
            const int solved = raycasting_leaf(st, g, dirn, w, 0);
#endif
            if (0 != sign && 0 == solved && RAYCASTING_SPLITS > level) split = 1; /* an arc's Newton left its bracket */
            else if (0 == sign || 0 == solved) ++st->unresolved;
          }
          else split = mixed = 1;
        }
        else if (RAYCASTING_SPLITS > level) split = 1;
        else ++st->unresolved;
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
      if (0 == dirn) {
        RAYCASTING_CUT(g, RAYCASTING_GU, pu, RAYCASTING_MU, 4 * (pv + 1), 4 * (RAYCASTING_MV + 1),
          0.5f * (float)upper, 0.5f + 0.5f * (float)upper)
      }
      else {
        RAYCASTING_CUT(g, RAYCASTING_GV, pv, RAYCASTING_MV, 4 * (pu + 1), 4 * (RAYCASTING_MU + 1),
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


/* Where the ray (inverse direction) enters a box before tmax, or a negative value where it does not. */
inline float raycasting_enter(global const float* restrict box, const float eye[3], const float inv[3], float tmax);
inline float raycasting_enter(global const float* restrict box, const float eye[3], const float inv[3], float tmax)
{
  float t0 = 0.0f, t1 = tmax;
  int k;
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) {
    const float a = (box[k] - eye[k]) * inv[k], b = (box[3 + k] - eye[k]) * inv[k];
    const float near = (a < b ? a : b), far = (a < b ? b : a);
    t0 = (near > t0 ? near : t0);
    t1 = (far < t1 ? far : t1);
  }
  return (t0 <= t1 ? t0 : -1.0f);
}


/* Next candidate (negative: none): a tree's nodes are visited near first, a subtree skipped where its box is missed. */
inline int raycasting_next(raycasting_iter_t* it, global const int* restrict items, global const float* restrict bvhbox,
  global const int* restrict bvhnode, global const int* restrict bvhitems, const float eye[3], const float inv[3],
  float tmax);
inline int raycasting_next(raycasting_iter_t* it, global const int* restrict items, global const float* restrict bvhbox,
  global const int* restrict bvhnode, global const int* restrict bvhitems, const float eye[3], const float inv[3],
  float tmax)
{
  int result = -1;
  while (it->k >= it->end && 0 <= it->node) { /* the next leaf the ray reaches */
    global const int* restrict const node = bvhnode + RAYCASTING_NODE * it->node;
    if (0 <= raycasting_enter(bvhbox + RAYCASTING_BOX * it->node, eye, inv, tmax)) {
      if (0 < node[9]) { /* leaf */
        it->k = node[8];
        it->end = node[8] + node[9];
        it->node = node[it->octant];
      }
      else it->node = (((it->octant >> node[10]) & 1) ? node[11] : (it->node + 1)); /* nearer child along the axis */
    }
    else it->node = node[it->octant]; /* missed: past the subtree */
  }
  if (it->k < it->end) result = (0 != it->tree ? bvhitems[it->k++] : items[it->k++]);
  return result;
}


#if !defined(RAYCASTING_SHADING) /* shading only (its own program): no solver */
/**
 * Nearest root of every pixel over the candidates of one version (degrees) in its tile, nearest
 * first: by Newton (solver 0), certified (solver 1), or Newton checked by certified (solver 2): a
 * root of Newton away from trim curves and the edges of its candidate (raycasting_bound) bounds
 * t slightly beyond it, and every candidate is certified below (queued). Newton skips a candidate
 * the ray misses (hull). A root the trim curves cut away is no root (raycasting_keep). The state of
 * a pixel carries over from the version before (version > 0): t, work, and patch (info), (u, v) of the root and
 * whether it is within the candidate's net (hit), and the candidate (cand). Pass 0 solves every
 * pixel (width x height work-items), pass 1 the pixels of even x and y (half each), and pass 2 the
 * others (one and a half width, half height), where the roots of the neighbours of pass 1 continue.
 */
kernel void raycasting(global float* restrict info, global float* restrict hit, global int* restrict cand,
  global const float* restrict points, global const int* restrict patches, global const float* restrict domain,
  global const int* restrict patch, global const float* restrict nets, global const int* restrict first,
  global const float* restrict depth, global const int* restrict bounds, global const int* restrict offset,
  global const int* restrict items, global const int* restrict versions, global const float* restrict frame, int width,
  int height, int tile, int ntiles_x, int nversions, int version, int solver, int pass, global const float* restrict curves,
  global const int* restrict tcurve, global const int* restrict titems, global const int* restrict trim,
  global const float* restrict tmap, global const float* restrict box, global const float* restrict bvhbox,
  global const int* restrict bvhnode, global const int* restrict bvhitems, int root, global int* restrict tasks,
  global int* restrict counters, global int* restrict tbits, global int* restrict winner, int capacity,
  global float* restrict layers)
{
  const int gx = (int)get_global_id(0), gy = (int)get_global_id(1); /* pass 2: odd row, then odd x of the even row */
  const int x = (1 == pass ? (2 * gx) : (2 == pass ? (gx < width ? gx : (2 * (gx - width) + 1)) : gx));
  const int y = (1 == pass ? (2 * gy) : (2 == pass ? (gx < width ? (2 * gy + 1) : (2 * gy)) : gy));
  if (x < width && y < height) {
    const int i = y * width + x, t = ((y / tile) * ntiles_x + x / tile) * nversions + version;
    const float tol = frame[12], tmin = frame[13];
    float eye[3], dir[3], inv[3], n1[3], n2[3], d[2];
    float tbest = -1.0f, ubest = 0.0f, vbest = 0.0f, nsteps = 0.0f, limit = RAYCASTING_FAR; /* limit: no root beyond */
    int c, k, best = -1, innet = 0; /* (u, v) within the candidate's net, else of the patch */
    raycasting_iter_t it;
    if (0 < version) {
      best = cand[i];
      tbest = info[3 * i + 0];
      nsteps = info[3 * i + 1];
      ubest = hit[3 * i + 0];
      vbest = hit[3 * i + 1];
      innet = (0.0f != hit[3 * i + 2] ? 1 : 0);
      if (0 <= best) limit = tbest;
    }
    raycasting_ray(frame, x, y, width, height, eye, dir);
    raycasting_planes(eye, dir, n1, n2, d);
    UNROLL_FORCE(3) for (k = 0; k < 3; ++k) { /* boxes: a direction without this component never leaves the slab */
      inv[k] = (1E-30f < dir[k] ? (1.0f / dir[k]) : (-1E-30f > dir[k] ? (1.0f / dir[k]) : 1E30f));
    }
    it.node = (0 > root ? -1 : root);
    it.k = (0 > root ? offset[t] : 0);
    it.end = (0 > root ? offset[t + 1] : 0);
    it.tree = (0 > root ? 0 : 1);
    it.octant = (0 > dir[0] ? 1 : 0) | (0 > dir[1] ? 2 : 0) | (0 > dir[2] ? 4 : 0);
    if (1 != RAYCASTING_SOLVE(solver)) { /* Newton (solver 2: certified where it is in doubt) */
      raycasting_solve_t st;
      int count = 0, coherent = 0, s;
      if (2 == RAYCASTING_SOLVE(solver)) {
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
             && 0 <= (c = raycasting_next(&it, items, bvhbox, bvhnode, bvhitems, eye, inv, limit)))
      {
        if ((0 == it.tree /* tile: nearest first, i.e., no nearer root behind the limit, and the pixel within the bounds */
                ? (depth[c] <= limit && bounds[4 * c + 0] <= x && x <= bounds[4 * c + 1]
                    && bounds[4 * c + 2] <= y && y <= bounds[4 * c + 3])
                : (0 <= raycasting_enter(box + RAYCASTING_BOX * c, eye, inv, limit)))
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
              raycasting_certified(nets + first[c], &st);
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
    }
    if (1 == RAYCASTING_SOLVE(solver)) { /* certified: (u, v) of the nearest root within its candidate */
      raycasting_solve_t st;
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
      while (0 <= (c = raycasting_next(&it, items, bvhbox, bvhnode, bvhitems, eye, inv,
                     0 <= st.t ? st.t : RAYCASTING_FAR)))
      {
        if (0 == it.tree /* tile: nearest first, i.e., no nearer root behind the bound, and the pixel within the bounds */
              ? ((0 > st.t || depth[c] <= st.t) && bounds[4 * c + 0] <= x && x <= bounds[4 * c + 1]
                  && bounds[4 * c + 2] <= y && y <= bounds[4 * c + 3])
              : (0 <= raycasting_enter(box + RAYCASTING_BOX * c, eye, inv, 0 <= st.t ? st.t : RAYCASTING_FAR)))
        {
          global const int* restrict const p = patches + 4 * patch[c];
          st.pu = RAYCASTING_DEGU(p[1]);
          st.pv = RAYCASTING_DEGV(p[2]);
          st.found = 0;
          st.cand = c;
          raycasting_certified(nets + first[c], &st);
          if (0 != st.found) {
            tbest = st.t;
            ubest = st.u;
            vbest = st.v;
            best = c;
            innet = 1;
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
kernel void raycasting_certify(global float* restrict results, global const int* restrict tasks,
  global int* restrict counters, global int* restrict tbits, global const int* restrict patches,
  global const int* restrict patch, global const float* restrict nets, global const int* restrict first,
  global const float* restrict frame, int width, int height, int capacity, global const float* restrict curves,
  global const int* restrict tcurve, global const int* restrict titems, global const int* restrict trim,
  global const float* restrict tmap)
{
  const int n = min(counters[0], capacity);
  const float tmin = frame[13];
  int k = atomic_inc(counters + 1);
  while (k < n) {
    const int i = tasks[2 * k + 0], c = tasks[2 * k + 1], x = i % width, y = i / width;
    const float bound = as_float(tbits[i]);
    global const int* restrict const p = patches + 4 * patch[c];
    float eye[3], dir[3], n1[3], n2[3], d[2];
    raycasting_solve_t st;
    raycasting_ray(frame, x, y, width, height, eye, dir);
    raycasting_planes(eye, dir, n1, n2, d);
    raycasting_solve_init(&st, eye, dir, n1, n2, d, tmin);
    if (0 != RAYCASTING_TRIMMED) raycasting_solve_trim(&st, curves, tcurve, titems, trim, tmap);
    st.t = (RAYCASTING_FAR > bound ? bound : -1.0f);
    st.pu = RAYCASTING_DEGU(p[1]);
    st.pv = RAYCASTING_DEGV(p[2]);
    st.found = 0;
    st.cand = c;
    raycasting_certified(nets + first[c], &st);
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
    const float g = 0.5f + 0.5f * (1.0f - 2.0f * ((float)y + 0.5f) / (float)height);
    float color[3], eye[3], dir[3], opacity;
    int c;
    raycasting_ray(frame, x, y, width, height, eye, dir);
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
