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
#if (16 < RAYCASTING_SPLITS) || (22 < RAYCASTING_ISOLATE)
# error "RAYCASTING_SPLITS or RAYCASTING_ISOLATE too large for the codes of pieces and intervals"
#endif
#define RAYCASTING_EPS 1.1920929E-7f
/* floats of a candidate in ray space: (f1, f2, f3, W) per control point */
#define RAYCASTING_NET (4 * (BEZIER_MAXDEG + 1) * (BEZIER_MAXDEG + 1))


/**
 * Ray of the certified solver in ray space: planes (n1, d[0]) and (n2, d[1]), and the direction
 * with d[2] = -dir.eye, i.e., f3 = dir.X + d[2] W is t |dir|^2 W. The Pluecker coordinates l of
 * the ray are the wedge of both planes (homogeneous), so det J = l.(P_u ^ P_v). Keeps the nearest root t (with
 * (u, v) in the candidate, and found if the current candidate gave it), the domain of the current
 * piece within the candidate, and counts the work.
 */
typedef struct raycasting_solve_t {
  float n1[3], n2[3], dir[3], d[3], l[6], dd, tmin, t, u, v, dom[4];
  int pu, pv, found, nodes, nevals, unresolved;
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
  for (c = 0; c < 3; ++c) {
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
    for (c = 0; c < 3; ++c) q[c] = s[c] / s[3] - eye[c];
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


/* In place: the segment [t0, t1] of a curve (de Casteljau), dim components per point. */
inline void raycasting_segment(float* c, int degree, int dim, float t0, float t1)
{
  int k, i, j;
  if (0.0f < t0) { /* right part at t0 */
    for (k = 1; k <= degree; ++k) {
      for (i = 0; i <= degree - k; ++i) {
        for (j = 0; j < dim; ++j) c[i * dim + j] += t0 * (c[(i + 1) * dim + j] - c[i * dim + j]);
      }
    }
  }
  if (1.0f > t1) { /* left part, relative to [t0, 1] */
    const float s = (t1 - t0) / (1.0f - t0);
    for (k = 1; k <= degree; ++k) {
      for (i = degree; i >= k; --i) {
        for (j = 0; j < dim; ++j) c[i * dim + j] = c[(i - 1) * dim + j] + s * (c[i * dim + j] - c[(i - 1) * dim + j]);
      }
    }
  }
}


/* In place: the piece dom = [u0, u1] x [v0, v1] of a net in ray space. */
inline void raycasting_piece(float* f, int pu, int pv, const float* dom)
{
  int r;
  if (0.0f < dom[0] || 1.0f > dom[1]) {
    for (r = 0; r <= pv; ++r) raycasting_segment(f + 4 * r * (pu + 1), pu, 4, dom[0], dom[1]);
  }
  if (0.0f < dom[2] || 1.0f > dom[3]) raycasting_segment(f, pv, 4 * (pu + 1), dom[2], dom[3]); /* rows as points */
}


/* 1 if the n values (stride apart) are positive, -1 if negative, 0 otherwise. */
inline int raycasting_onesign(const float* a, int n, int stride)
{
  int i, pos = 1, neg = 1;
  for (i = 0; i < n; ++i) {
    if (!(0.0f < a[i * stride])) pos = 0;
    if (!(0.0f > a[i * stride])) neg = 0;
  }
  return (0 != pos ? 1 : (0 != neg ? -1 : 0));
}


/* Range of t over a piece of n control points (positive weights: within theirs); returns the least t. */
inline float raycasting_trange(const float* f, int n, float dd, float* thi)
{
  float lo = f[2] / (f[3] * dd), hi = lo;
  int i;
  for (i = 1; i < n; ++i) {
    const float t = f[4 * i + 2] / (f[4 * i + 3] * dd);
    lo = (t < lo ? t : lo);
    hi = (t > hi ? t : hi);
  }
  *thi = hi;
  return lo;
}


/**
 * Graph certificate along direction dirn (0: u, 1: v): if the differences of (f1, f2) between
 * neighbors along dirn lie in an open half-plane, w (unit, the bisector of their cone) makes
 * h = w.(f1, f2) strictly increasing along dirn, i.e., the section of the piece with the plane
 * of the pencil that w selects is a graph over the other direction. The cone of the differences
 * grows from its clockwise (a) and counterclockwise boundary (b) while it spans less than pi.
 */
inline int raycasting_graph(const float* f, int pu, int pv, int dirn, float* w)
{
  const int ni = (0 == dirn ? pu : pu + 1), nj = (0 == dirn ? pv + 1 : pv), step = (0 == dirn ? 4 : 4 * (pu + 1));
  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  int i, j, result = 1, empty = 1;
  for (j = 0; j < nj; ++j) {
    for (i = 0; i < ni; ++i) {
      const float* const q = f + 4 * (j * (pu + 1) + i);
      const float x = q[step] - q[0], y = q[step + 1] - q[1], len2 = x * x + y * y;
      if (0 != result && 0.0f < len2) {
        const float s = 1.0f / (float)sqrt(len2), v0 = x * s, v1 = y * s;
        const float av = a0 * v1 - a1 * v0, vb = v0 * b1 - v1 * b0; /* positive: v counterclockwise of a, b of v */
        if (0 != empty) {
          a0 = b0 = v0;
          a1 = b1 = v1;
          empty = 0;
        }
        else if (0.0f <= av && 0.0f <= vb && 0.0f < v0 * (a0 + b0) + v1 * (a1 + b1)) {} /* within the cone */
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
      else result = 0; /* a zero difference: not strictly monotone */
    }
  }
  if (0 != result) {
    const float x = a0 + b0, y = a1 + b1, len2 = x * x + y * y;
    if (0.0f < len2) {
      const float s = 1.0f / (float)sqrt(len2);
      w[0] = x * s;
      w[1] = y * s;
    }
    else result = 0;
  }
  return result;
}


/**
 * Bernstein coefficients of det J over a candidate (2 pu by 2 pv, up to the factor pu pv): the
 * ray's Pluecker coordinates times the wedges of the candidate's derivatives (raycasting_net).
 * Returns a bound of the rounding errors (a few epsilon of the largest sum of magnitudes).
 */
inline float raycasting_detjnet(global const float* restrict wedge, const raycasting_solve_t* st, int n, float* c)
{
  float result = 0.0f;
  int i, m;
  for (i = 0; i < n; ++i) {
    global const float* restrict const q = wedge + 6 * i;
    float sum = 0.0f, mag = 0.0f;
    for (m = 0; m < 6; ++m) {
      sum += st->l[m] * q[m];
      mag += fabs(st->l[m] * q[m]);
    }
    c[i] = sum;
    result = (mag > result ? mag : result);
  }
  return 16.0f * RAYCASTING_EPS * result;
}


/**
 * Ranges of the differences along u (r[0], r[1]) and v (r[2], r[3]) of a net of n0 by n1 values
 * (u fast), times su and sv: plain values (w is NULL), or w.(f1, f2) of points in ray space.
 */
inline void raycasting_diffrange(const float* e, int n0, int n1, float su, float sv, const float* w, float* r)
{
  const int stride = (NULL == w ? 1 : 4);
  int i, j;
  r[0] = r[2] = 1E30f;
  r[1] = r[3] = -1E30f;
  for (j = 0; j < n1; ++j) {
    for (i = 0; i < n0; ++i) {
      const float* const q = e + stride * (j * n0 + i);
      const float x = (NULL == w ? q[0] : (w[0] * q[0] + w[1] * q[1]));
      if (i + 1 < n0) {
        const float y = (NULL == w ? q[stride] : (w[0] * q[stride] + w[1] * q[stride + 1]));
        r[0] = fmin(r[0], su * (y - x));
        r[1] = fmax(r[1], su * (y - x));
      }
      if (j + 1 < n1) {
        const float* const z = q + stride * n0;
        const float y = (NULL == w ? z[0] : (w[0] * z[0] + w[1] * z[1]));
        r[2] = fmin(r[2], sv * (y - x));
        r[3] = fmax(r[3], sv * (y - x));
      }
    }
  }
}


/**
 * Sign of det J over the piece dom if certain (1 or -1), else 0, from the candidate's coefficients
 * c cut out. If det J changes sign and the section h = w.g is a graph along dirn (h_a > 0), returns
 * 2 where det J has at most one zero along every arc of the section (fold): its derivative along an
 * arc is K / h_a with K = D_b h_a - D_a h_b, and the range of K (products of the ranges of the
 * derivatives, i.e., of the differences of their Bernstein coefficients) excludes zero.
 */
inline int raycasting_detj(const float* c, int pu, int pv, const float* dom, float bound, const float* g, int dirn,
  const float* w)
{
  float e[4 * BEZIER_MAXDEG * BEZIER_MAXDEG];
  const int nu = 2 * pu, n = nu * 2 * pv;
  int i, r, pos = 1, neg = 1, result;
  for (i = 0; i < n; ++i) e[i] = c[i];
  if (0.0f < dom[0] || 1.0f > dom[1]) {
    for (r = 0; r < 2 * pv; ++r) raycasting_segment(e + r * nu, nu - 1, 1, dom[0], dom[1]);
  }
  if (0.0f < dom[2] || 1.0f > dom[3]) raycasting_segment(e, 2 * pv - 1, nu, dom[2], dom[3]);
  for (i = 0; i < n; ++i) { /* beyond the rounding errors */
    if (!(bound < e[i])) pos = 0;
    if (!(-bound > e[i])) neg = 0;
  }
  result = (0 != pos ? 1 : (0 != neg ? -1 : 0));
#if defined(RAYCASTING_FOLD)
  if (0 == result && 0 <= dirn) {
    const int ia = 2 * dirn, ib = 2 - 2 * dirn; /* ranges along a and b */
    float dr[4], hr[4], k0, k1, p[4], q[4], ea;
    raycasting_diffrange(e, nu, 2 * pv, (float)(nu - 1), (float)(2 * pv - 1), NULL, dr);
    raycasting_diffrange(g, pu + 1, pv + 1, (float)pu, (float)pv, w, hr); /* of h = w.g */
    ea = 4.0f * (float)(nu + 2 * pv) * bound; /* rounding of the differences */
    p[0] = (dr[ib] - ea) * hr[ia]; /* D_b h_a */
    p[1] = (dr[ib] - ea) * hr[ia + 1];
    p[2] = (dr[ib + 1] + ea) * hr[ia];
    p[3] = (dr[ib + 1] + ea) * hr[ia + 1];
    q[0] = (dr[ia] - ea) * hr[ib]; /* D_a h_b */
    q[1] = (dr[ia] - ea) * hr[ib + 1];
    q[2] = (dr[ia + 1] + ea) * hr[ib];
    q[3] = (dr[ia + 1] + ea) * hr[ib + 1];
    k0 = k1 = p[0] - q[0];
    for (i = 0; i < 4; ++i) {
      for (r = 0; r < 4; ++r) {
        k0 = fmin(k0, p[i] - q[r]);
        k1 = fmax(k1, p[i] - q[r]);
      }
    }
    if (0.0f < k0 || 0.0f > k1) result = 2;
  }
#endif
  return result;
}


/* (f1, f2) as g, its Jacobian jac (row by row), and t of a net in ray space at (u, v); counts the evaluation. */
inline void raycasting_gj(raycasting_solve_t* st, const float* f, float u, float v, float* g, float* jac, float* t)
{
  float bu[BEZIER_MAXDEG + 1], du[BEZIER_MAXDEG + 1], bv[BEZIER_MAXDEG + 1], dv[BEZIER_MAXDEG + 1];
  float p[4], fu[2], fv[2];
  int i, j, c;
  bezier_basis(u, st->pu, bu, du);
  bezier_basis(v, st->pv, bv, dv);
  for (c = 0; c < 4; ++c) p[c] = 0.0f;
  fu[0] = fu[1] = fv[0] = fv[1] = 0.0f;
  for (j = 0; j <= st->pv; ++j) {
    for (i = 0; i <= st->pu; ++i) {
      const float* const q = f + 4 * (j * (st->pu + 1) + i);
      const float a = bu[i] * bv[j], b = du[i] * bv[j], e = bu[i] * dv[j];
      for (c = 0; c < 4; ++c) p[c] += a * q[c];
      for (c = 0; c < 2; ++c) {
        fu[c] += b * q[c];
        fv[c] += e * q[c];
      }
    }
  }
  g[0] = p[0];
  g[1] = p[1];
  jac[0] = fu[0];
  jac[1] = fv[0];
  jac[2] = fu[1];
  jac[3] = fv[1];
  *t = p[2] / (p[3] * st->dd);
  ++st->nevals;
}


/* Value at t of a polynomial (Bernstein coefficients). */
inline float raycasting_value(const float* c, int degree, float t)
{
  float w[BEZIER_MAXDEG + 1];
  int i, k;
  for (i = 0; i <= degree; ++i) w[i] = c[i];
  for (k = 1; k <= degree; ++k) {
    for (i = 0; i <= degree - k; ++i) w[i] += t * (w[i + 1] - w[i]);
  }
  return w[0];
}


/**
 * Roots in [0, 1] of a polynomial (Bernstein coefficients): intervals are halved until their
 * coefficients change sign at most once (Descartes), then the root is bisected. Intervals wait
 * on a stack as their index and level (dyadic). Appends to out from n on, at most maxn in total,
 * and returns the count.
 */
inline int raycasting_roots(const float* c, int degree, float* out, int n, int maxn)
{
  float w[BEZIER_MAXDEG + 1];
  int stack[RAYCASTING_ISOLATE + 2], sp = 1, i, it;
  stack[0] = 0; /* index | level << 24 */
  while (0 < sp) {
    const int code = stack[--sp], level = code >> 24, index = code & 0xFFFFFF;
    const float size = 1.0f / (float)(1 << level), a = (float)index * size;
    int var = 0, s = 0;
    for (i = 0; i <= degree; ++i) w[i] = c[i];
    raycasting_segment(w, degree, 1, a, a + size);
    for (i = 0; i <= degree; ++i) { /* sign changes */
      const int si = (0.0f < w[i] ? 1 : (0.0f > w[i] ? -1 : 0));
      if (0 != si) {
        if (0 != s && si != s) ++var;
        s = si;
      }
    }
    if (0 != var && n < maxn) {
      if (1 == var || RAYCASTING_ISOLATE <= level) { /* bisection of the interval's polynomial */
        float x0 = 0.0f, x1 = 1.0f, f0 = w[0];
        for (it = 0; it < 24; ++it) {
          const float xm = 0.5f * (x0 + x1), fm = raycasting_value(w, degree, xm);
          if (0.0f < fm * f0) {
            x0 = xm;
            f0 = fm;
          }
          else x1 = xm;
        }
        out[n++] = a + size * 0.5f * (x0 + x1);
      }
      else { /* halves: the lower one next */
        stack[sp++] = (2 * index + 1) | ((level + 1) << 24);
        stack[sp++] = (2 * index) | ((level + 1) << 24);
      }
    }
  }
  return n;
}


/* Keeps a root at (u, v) of the current piece (local parameters) if it is the nearest so far. */
inline void raycasting_record(raycasting_solve_t* st, float t, float u, float v)
{
  if (st->tmin < t && (0.0f > st->t || t < st->t)) {
    st->t = t;
    st->u = st->dom[0] + (st->dom[1] - st->dom[0]) * u;
    st->v = st->dom[2] + (st->dom[3] - st->dom[2]) * v;
    st->found = 1;
  }
}


/**
 * Point of the section at b (dirn 0: v = b, else u = b): the root a of h = w.g, which increases
 * in a. Newton safeguarded by the bracket from a; hlo is h at a = 0. Leaves g, jac, and t of the
 * last evaluation.
 */
inline float raycasting_arcpoint(raycasting_solve_t* st, const float* f, int dirn, const float* w, float b, float a,
  float hlo, float* g, float* jac, float* t)
{
  float lo = 0.0f, hi = 1.0f;
  int it, done = 0;
  for (it = 0; it < RAYCASTING_NSAFE; ++it) { /* fixed trip count: an early exit was miscompiled */
    if (0 == done) {
      float hv, ha, an;
      raycasting_gj(st, f, 0 == dirn ? a : b, 0 == dirn ? b : a, g, jac, t);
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
 * Root on the arc of the section over [ba, bb]: mu = w_perp.g is monotone along the arc (det J
 * has one sign), and changes sign between its ends (mua at ba). Newton in b, safeguarded by the
 * bracket, with the section point a(b) solved at every step.
 */
inline void raycasting_nested(raycasting_solve_t* st, const float* f, int dirn, const float* w, float ba, float bb,
  float aa, float mua, float h0)
{
  float lo = ba, hi = bb, b = 0.5f * (ba + bb), a = aa, ra = aa, rb = b, g[2], jac[4], t = -1.0f;
  int it, done = 0;
  for (it = 0; it < RAYCASTING_NSAFE; ++it) {
    if (0 == done) {
      float mu, ma, mb, ha, hb, dmu, bn;
      a = raycasting_arcpoint(st, f, dirn, w, b, a, h0, g, jac, &t);
      ra = a;
      rb = b;
      mu = w[0] * g[1] - w[1] * g[0];
      ha = (0 == dirn ? w[0] * jac[0] + w[1] * jac[2] : w[0] * jac[1] + w[1] * jac[3]);
      hb = (0 == dirn ? w[0] * jac[1] + w[1] * jac[3] : w[0] * jac[0] + w[1] * jac[2]);
      ma = (0 == dirn ? w[0] * jac[2] - w[1] * jac[0] : w[0] * jac[3] - w[1] * jac[1]);
      mb = (0 == dirn ? w[0] * jac[3] - w[1] * jac[1] : w[0] * jac[2] - w[1] * jac[0]);
      if (0.0f != mu) {
        if (0.0f < mu * mua) lo = b;
        else hi = b;
        dmu = (0.0f != ha ? (mb * ha - ma * hb) / ha : 0.0f); /* d(mu)/db along the arc */
        bn = (0.0f != dmu ? b - mu / dmu : 0.5f * (lo + hi));
        if (!(lo < bn && bn < hi)) bn = 0.5f * (lo + hi);
        if (fabs(bn - b) < 4.0f * RAYCASTING_EPS) done = 1;
        b = bn;
      }
      else done = 1;
    }
  }
  raycasting_record(st, t, 0 == dirn ? ra : rb, 0 == dirn ? rb : ra);
}


/**
 * Root on an arc of the section over [ba, bb] where mu = w_perp.g is monotone and changes sign
 * (mua at ba, mub at bb; aa and ab are the section points). Newton in 2D from the interpolated
 * point within the bracket, else nested Newton along the arc.
 */
inline void raycasting_arcroot(raycasting_solve_t* st, const float* f, int dirn, const float* w, float ba, float aa,
  float mua, float bb, float ab, float mub, float h0)
{
  const float frac = (0.0f != mua - mub ? mua / (mua - mub) : 0.5f);
  float a = aa + (ab - aa) * frac, b = ba + (bb - ba) * frac, g[2], jac[4], t = -1.0f;
  int it, done = 0; /* 1: converged, -1: left the bracket or singular */
  for (it = 0; it < RAYCASTING_NLEAF; ++it) {
    if (0 == done) {
      float det;
      raycasting_gj(st, f, 0 == dirn ? a : b, 0 == dirn ? b : a, g, jac, &t);
      det = jac[0] * jac[3] - jac[1] * jac[2];
      if (0.0f != det) {
        const float du = (jac[3] * g[0] - jac[1] * g[1]) / det, dv = (jac[0] * g[1] - jac[2] * g[0]) / det;
        a -= (0 == dirn ? du : dv);
        b -= (0 == dirn ? dv : du);
        if (!(ba <= b && b <= bb && -RAYCASTING_EPS <= a && a <= 1.0f + RAYCASTING_EPS)) done = -1;
        else if (fabs(du) + fabs(dv) < 16.0f * RAYCASTING_EPS) {
          raycasting_gj(st, f, 0 == dirn ? a : b, 0 == dirn ? b : a, g, jac, &t);
          done = 1;
        }
      }
      else done = -1;
    }
  }
  if (1 == done) raycasting_record(st, t, 0 == dirn ? a : b, 0 == dirn ? b : a);
  else raycasting_nested(st, f, dirn, w, ba, bb, aa, mua, h0);
}


/**
 * Turning point of mu on an arc over [ba, bb]: the zero of det J, which is monotone along the arc
 * (fold certificate) and changes sign (da at ba). Regula falsi (Illinois) in b, with the section
 * point solved at every step. Returns b, and a and mu there.
 */
inline float raycasting_turn(raycasting_solve_t* st, const float* f, int dirn, const float* w, float ba, float aa,
  float da, float bb, float db, float h0, float* at, float* mut)
{
  float lo = ba, hi = bb, dlo = da, dhi = db, b = 0.5f * (ba + bb), a = aa, g[2], jac[4], t;
  int it, side = 0, done = 0;
  for (it = 0; it < RAYCASTING_NSAFE; ++it) {
    if (0 == done) {
      float dm;
      b = (0.0f != dlo - dhi ? lo + (hi - lo) * dlo / (dlo - dhi) : 0.5f * (lo + hi));
      if (!(lo < b && b < hi)) b = 0.5f * (lo + hi);
      a = raycasting_arcpoint(st, f, dirn, w, b, a, h0, g, jac, &t);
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
 * Certified piece: the section h = w.g = 0 is a graph a(b) (h increases in a), and det J has one
 * sign, so mu = w_perp.g is monotone along each arc of the section, and every arc holds at most one
 * root. Arcs begin and end where the section meets the edges a = 0 and a = 1 (roots of h there) or
 * the edges b = 0 and b = 1; mu at these points (from the edge polynomials) brackets the root. With
 * a fold (det J has at most one zero along an arc), an arc whose ends differ in the sign of det J
 * splits at its zero (raycasting_turn) into two arcs of monotone mu.
 */
inline void raycasting_leaf(raycasting_solve_t* st, const float* f, int dirn, const float* w, int fold)
{
  const int pu = st->pu, pv = st->pv, nb = (0 == dirn ? pv : pu), na = (0 == dirn ? pu : pv);
  float e0[BEZIER_MAXDEG + 1], e1[BEZIER_MAXDEG + 1], m0[BEZIER_MAXDEG + 1], m1[BEZIER_MAXDEG + 1];
  float hb0[BEZIER_MAXDEG + 1], hb1[BEZIER_MAXDEG + 1], mb0[BEZIER_MAXDEG + 1], mb1[BEZIER_MAXDEG + 1];
  float br[2 * BEZIER_MAXDEG + 2];
  int typ[2 * BEZIER_MAXDEG + 2], i, k, nbr, n1;
  for (i = 0; i <= nb; ++i) { /* h and mu along the edges a = 0 and a = 1, functions of b */
    const int i0 = (0 == dirn ? i * (pu + 1) : i), i1 = (0 == dirn ? i * (pu + 1) + pu : pv * (pu + 1) + i);
    e0[i] = w[0] * f[4 * i0] + w[1] * f[4 * i0 + 1];
    m0[i] = w[0] * f[4 * i0 + 1] - w[1] * f[4 * i0];
    e1[i] = w[0] * f[4 * i1] + w[1] * f[4 * i1 + 1];
    m1[i] = w[0] * f[4 * i1 + 1] - w[1] * f[4 * i1];
  }
  for (i = 0; i <= na; ++i) { /* along the edges b = 0 and b = 1, functions of a */
    const int i0 = (0 == dirn ? i : i * (pu + 1)), i1 = (0 == dirn ? pv * (pu + 1) + i : i * (pu + 1) + pu);
    hb0[i] = w[0] * f[4 * i0] + w[1] * f[4 * i0 + 1];
    mb0[i] = w[0] * f[4 * i0 + 1] - w[1] * f[4 * i0];
    hb1[i] = w[0] * f[4 * i1] + w[1] * f[4 * i1 + 1];
    mb1[i] = w[0] * f[4 * i1 + 1] - w[1] * f[4 * i1];
  }
  br[0] = 0.0f; /* ends of the arcs in b: typ 0 (b = 0), 1 (a = 0), 2 (a = 1), 3 (b = 1) */
  typ[0] = 0;
  nbr = raycasting_roots(e0, nb, br, 1, 2 * BEZIER_MAXDEG + 1);
  for (i = 1; i < nbr; ++i) typ[i] = 1;
  n1 = nbr;
  nbr = raycasting_roots(e1, nb, br, nbr, 2 * BEZIER_MAXDEG + 1);
  for (i = n1; i < nbr; ++i) typ[i] = 2;
  br[nbr] = 1.0f;
  typ[nbr++] = 3;
  for (i = 1; i < nbr; ++i) { /* in order of b */
    const float x = br[i];
    const int y = typ[i];
    for (k = i; 0 < k && br[k - 1] > x; --k) {
      br[k] = br[k - 1];
      typ[k] = typ[k - 1];
    }
    br[k] = x;
    typ[k] = y;
  }
  for (k = 0; k + 1 < nbr; ++k) {
    const float ba = br[k], bb = br[k + 1], bm = 0.5f * (ba + bb);
    const float h0 = raycasting_value(e0, nb, bm), h1 = raycasting_value(e1, nb, bm);
    if (ba < bb && !(0.0f < h0 * h1)) { /* the section crosses the piece over (ba, bb) */
      float aa = 0.0f, ab = 0.0f, mua = 0.0f, mub = 0.0f, pb[3], pa[3], pm[3]; /* points of the arcs */
      int s, j, np = 2;
      for (s = 0; s < 2; ++s) { /* section point and mu at both ends */
        const float b = (0 == s ? ba : bb);
        const int ty = typ[0 == s ? k : k + 1];
        float a, mu, r[1];
        if (1 == ty) {
          a = 0.0f;
          mu = raycasting_value(m0, nb, b);
        }
        else if (2 == ty) {
          a = 1.0f;
          mu = raycasting_value(m1, nb, b);
        }
        else {
          a = (0 < raycasting_roots(0 == ty ? hb0 : hb1, na, r, 0, 1) ? r[0] : 0.5f);
          mu = raycasting_value(0 == ty ? mb0 : mb1, na, a);
        }
        if (0 == s) {
          aa = a;
          mua = mu;
        }
        else {
          ab = a;
          mub = mu;
        }
      }
      pb[0] = ba;
      pa[0] = aa;
      pm[0] = mua;
      pb[1] = bb;
      pa[1] = ab;
      pm[1] = mub;
      if (0 != fold) { /* det J at both ends: a turning point of mu between them? */
        float g[2], jac[4], t, ja, jb;
        raycasting_gj(st, f, 0 == dirn ? aa : ba, 0 == dirn ? ba : aa, g, jac, &t);
        ja = jac[0] * jac[3] - jac[1] * jac[2];
        raycasting_gj(st, f, 0 == dirn ? ab : bb, 0 == dirn ? bb : ab, g, jac, &t);
        jb = jac[0] * jac[3] - jac[1] * jac[2];
        if (0.0f > ja * jb) { /* the turning point splits the arc */
          pb[2] = bb;
          pa[2] = ab;
          pm[2] = mub;
          pb[1] = raycasting_turn(st, f, dirn, w, ba, aa, ja, bb, jb, h0, pa + 1, pm + 1);
          np = 3;
        }
      }
      for (j = 0; j + 1 < np; ++j) { /* arcs of monotone mu */
        if (!(0.0f < pm[j] * pm[j + 1])) {
          raycasting_arcroot(st, f, dirn, w, pb[j], pa[j], pm[j], pb[j + 1], pa[j + 1], pm[j + 1], h0);
        }
      }
    }
  }
}


/* Sets up the ray of the certified solver (no root yet, no work). */
inline void raycasting_solve_init(raycasting_solve_t* st, const float* eye, const float* dir, const float* n1,
  const float* n2, const float* d, float tmin)
{
  float a[4], b[4];
  int c;
  for (c = 0; c < 3; ++c) {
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
  st->dd = raycasting_dot(dir, dir);
  st->tmin = tmin;
  st->t = st->u = st->v = -1.0f;
  st->nodes = st->nevals = st->unresolved = 0;
}


/* Projects n homogeneous control points into ray space (f1, f2, f3, W). */
inline void raycasting_project(global const float* restrict net, const raycasting_solve_t* st, int n, float* f)
{
  int i;
  for (i = 0; i < n; ++i) {
    global const float* restrict const x = net + 4 * i;
    f[4 * i + 0] = st->n1[0] * x[0] + st->n1[1] * x[1] + st->n1[2] * x[2] + st->d[0] * x[3];
    f[4 * i + 1] = st->n2[0] * x[0] + st->n2[1] * x[1] + st->n2[2] * x[2] + st->d[1] * x[3];
    f[4 * i + 2] = st->dir[0] * x[0] + st->dir[1] * x[1] + st->dir[2] * x[2] + st->d[2] * x[3];
    f[4 * i + 3] = x[3];
  }
}


/* Domain of a piece from its code: index in u (bits 0-7) and v (bits 8-15), level (bits 16 on). */
inline void raycasting_domain(int code, float* dom)
{
  const int level = code >> 16;
  const float du = 1.0f / (float)(1 << ((level + 1) >> 1)), dv = 1.0f / (float)(1 << (level >> 1));
  dom[0] = (float)(code & 255) * du;
  dom[1] = dom[0] + du;
  dom[2] = (float)((code >> 8) & 255) * dv;
  dom[3] = dom[2] + dv;
}


/**
 * Certified nearest root of the ray in a candidate (net: its homogeneous control points, global).
 * The net goes into ray space (f1, f2, f3, W); pieces are visited depth-first: a piece is excluded
 * if f1 or f2 has one sign, pruned if its t-range lies beyond the nearest root, solved if certified
 * (raycasting_graph along u or v, and det J of one sign over the candidate or the piece), and halved
 * otherwise (u and v alternate), in place. At the depth limit, a piece with a graph is solved as if
 * det J had one sign (counted as unresolved). The half whose control points are nearer goes next, the other waits on a stack (its
 * code, and the parent's least t); a piece taken from the stack is projected and cut out again.
 */
inline void raycasting_certified(global const float* restrict net, raycasting_solve_t* st)
{
  float g[RAYCASTING_NET], c[4 * BEZIER_MAXDEG * BEZIER_MAXDEG], bound[RAYCASTING_SPLITS], sub[4];
  const int pu = st->pu, pv = st->pv, n = (pu + 1) * (pv + 1);
  float cbound = 0.0f;
  int stack[RAYCASTING_SPLITS], code = 0, sp = 0, active = 1, jsign = 2, i; /* jsign 2: c not yet known */
  raycasting_project(net, st, n, g);
  raycasting_domain(code, st->dom);
  while (0 != active) {
    const int level = code >> 16;
    float tlo = 0.0f;
    int split = 0;
    ++st->nodes;
    if (0 == raycasting_onesign(g, n, 4) && 0 == raycasting_onesign(g + 1, n, 4)) {
      float thi;
      tlo = raycasting_trange(g, n, st->dd, &thi);
      if ((0.0f > st->t || tlo < st->t) && st->tmin < thi) {
        float w[2];
        const int dirn = (0 != raycasting_graph(g, pu, pv, 0, w) ? 0 : (0 != raycasting_graph(g, pu, pv, 1, w) ? 1 : -1));
        if (0 <= dirn && 2 == jsign) { /* det J over the candidate: its sign holds for every piece */
          const float whole[4] = {0.0f, 1.0f, 0.0f, 1.0f};
          cbound = raycasting_detjnet(net + 4 * n, st, 4 * pu * pv, c);
          jsign = raycasting_detj(c, pu, pv, whole, cbound, g, -1, w);
        }
        if (0 <= dirn) {
          const int sign = (0 != jsign ? jsign : raycasting_detj(c, pu, pv, st->dom, cbound, g, dirn, w));
#if defined(RAYCASTING_FOLD)
          if (0 != sign) raycasting_leaf(st, g, dirn, w, 2 == sign ? 1 : 0);
#else
          if (0 != sign) raycasting_leaf(st, g, dirn, w, 0);
#endif
          else if (RAYCASTING_SPLITS > level) split = 1;
          else { /* at the depth limit: solved without the certificate of det J */
            raycasting_leaf(st, g, dirn, w, 0);
            ++st->unresolved;
          }
        }
        else if (RAYCASTING_SPLITS > level) split = 1;
        else ++st->unresolved;
      }
    }
    if (0 != split) { /* halves along u (even level) or v */
      const int dirn = (level & 1), m = (0 == dirn ? pu : pv);
      const int lower = (0 == dirn ? (2 * (code & 255)) | (code & 0xFF00) : (code & 255) | ((2 * ((code >> 8) & 255)) << 8));
      float tl = 0.0f, tu = 0.0f; /* t (times W) of the control points in the lower and upper half */
      int upper;
      for (i = 0; i < n; ++i) {
        const int index = (0 == dirn ? i % (pu + 1) : i / (pu + 1));
        const float t = g[4 * i + 2] / g[4 * i + 3];
        if (2 * index < m) tl += t;
        if (2 * index > m) tu += t;
      }
      upper = (tu < tl ? 1 : 0);
      stack[sp] = (lower + (0 == dirn ? 1 : 256) * (1 - upper)) | ((level + 1) << 16);
      bound[sp++] = tlo;
      code = (lower + (0 == dirn ? 1 : 256) * upper) | ((level + 1) << 16);
      sub[0] = sub[2] = 0.0f;
      sub[1] = sub[3] = 1.0f;
      sub[2 * dirn + 1 - upper] = 0.5f;
      raycasting_piece(g, pu, pv, sub);
      raycasting_domain(code, st->dom);
    }
    else { /* the next piece that may still hold a nearer root */
      active = 0;
      while (0 < sp && 0 == active) {
        --sp;
        if (0.0f > st->t || bound[sp] < st->t) {
          code = stack[sp];
          raycasting_domain(code, st->dom);
          raycasting_project(net, st, n, g);
          raycasting_piece(g, pu, pv, st->dom);
          active = 1;
        }
      }
    }
  }
}


/**
 * One work-item per pixel: the nearest intersection of its ray with the candidates binned to the
 * pixel's tile (front to back, a candidate beyond the nearest root so far is skipped), by Newton from every candidate's center (solver 0) or certified
 * (solver 1, raycasting_certified). Writes the color and three floats of information: t (negative:
 * none), the work (Newton steps, or pieces visited), and the intersected patch (negative: none).
 */
kernel void raycasting(global uchar* restrict image, global float* restrict info, global const float* restrict points,
  global const int* restrict patches, global const float* restrict materials,
  global const float* restrict domain, global const int* restrict patch,
  global const float* restrict nets, global const int* restrict first, global const float* restrict depth,
  global const int* restrict offset, global const int* restrict items,
  global const float* restrict frame, int width, int height, int tile, int ntiles_x, int solver)
{
  const int x = (int)get_global_id(0), y = (int)get_global_id(1);
  if (x < width && y < height) {
    const float sy = 1.0f - 2.0f * ((float)y + 0.5f) / (float)height, tol = frame[12], tmin = frame[13];
    const int t = (y / tile) * ntiles_x + x / tile;
    float eye[3], dir[3], n1[3], n2[3], d[2], s[4], su[4], sv[4], nrm[3], color[3];
    float tbest = -1.0f, ubest = 0.0f, vbest = 0.0f;
    int c, k, best = -1, nsteps = 0;
    raycasting_ray(frame, x, y, width, height, eye, dir);
    raycasting_planes(eye, dir, n1, n2, d);
    if (0 == solver) {
      for (k = offset[t]; k < offset[t + 1]; ++k) {
        const int cand = items[k];
        if (0 > best || depth[cand] <= tbest) { /* nearest first: no nearer root behind tbest */
          global const int* restrict const p = patches + 4 * patch[cand];
          float u = 0.5f * (domain[4 * cand + 0] + domain[4 * cand + 1]);
          float v = 0.5f * (domain[4 * cand + 2] + domain[4 * cand + 3]);
          const float tt = raycasting_newton(points + 4 * p[0], p[1], p[2], eye, dir, n1, n2, d, tol, tmin, &u, &v, &nsteps);
          if (0 <= tt && (0 > best || tt < tbest)) {
            tbest = tt;
            ubest = u;
            vbest = v;
            best = cand;
          }
        }
      }
    }
    else { /* (u, v) of the nearest root within its candidate */
      raycasting_solve_t st;
      raycasting_solve_init(&st, eye, dir, n1, n2, d, tmin);
      for (k = offset[t]; k < offset[t + 1]; ++k) {
        const int cand = items[k];
        if (0 > best || depth[cand] <= tbest) { /* nearest first: no nearer root behind tbest */
          global const int* restrict const p = patches + 4 * patch[cand];
          st.pu = p[1];
          st.pv = p[2];
          st.found = 0;
          raycasting_certified(nets + first[cand], &st);
          if (0 != st.found) {
            tbest = st.t;
            ubest = st.u;
            vbest = st.v;
            best = cand;
          }
        }
      }
      nsteps = st.nodes;
    }
    if (0 <= best) { /* Phong shading, two-sided, with a light above the eye */
      global const int* restrict const p = patches + 4 * patch[best];
      global const float* restrict const m = materials + 10 * p[3];
      float light[3], hdir[3], view[3], pu[3], pv[3], diff, spec;
      bezier_patch(0 == solver ? (points + 4 * p[0]) : (nets + first[best]), p[1], p[2], 4, ubest, vbest, s, su, sv);
      for (c = 0; c < 3; ++c) { /* tangents of X/W, times W */
        pu[c] = su[c] - s[c] / s[3] * su[3];
        pv[c] = sv[c] - s[c] / s[3] * sv[3];
      }
      raycasting_cross(pu, pv, nrm);
      raycasting_normalize(nrm);
      for (c = 0; c < 3; ++c) view[c] = -dir[c];
      raycasting_normalize(view);
      if (0.0f > raycasting_dot(nrm, view)) {
        for (c = 0; c < 3; ++c) nrm[c] = -nrm[c];
      }
      for (c = 0; c < 3; ++c) light[c] = view[c] + 0.5f * frame[6 + c] - 0.3f * frame[3 + c];
      raycasting_normalize(light);
      for (c = 0; c < 3; ++c) hdir[c] = light[c] + view[c];
      raycasting_normalize(hdir);
      diff = raycasting_dot(nrm, light);
      diff = (0.0f < diff ? diff : 0.0f);
      spec = raycasting_dot(nrm, hdir);
      spec = (0.0f < spec && 0.0f < diff) ? (float)pow(spec, 1.0f + 127.0f * m[9]) : 0.0f;
      for (c = 0; c < 3; ++c) color[c] = 0.3f * m[c] + diff * m[3 + c] + spec * m[6 + c];
    }
    else { /* background */
      const float g = 0.5f + 0.5f * sy;
      color[0] = 0.10f + 0.15f * g;
      color[1] = 0.12f + 0.18f * g;
      color[2] = 0.16f + 0.24f * g;
    }
    for (c = 0; c < 3; ++c) {
      const float a = (color[c] < 0.0f ? 0.0f : (color[c] > 1.0f ? 1.0f : color[c]));
      image[4 * (y * width + x) + c] = (uchar)(255.0f * a + 0.5f);
    }
    image[4 * (y * width + x) + 3] = (uchar)255;
    info[3 * (y * width + x) + 0] = (0 <= best ? tbest : -1.0f);
    info[3 * (y * width + x) + 1] = (float)nsteps;
    info[3 * (y * width + x) + 2] = (float)(0 <= best ? patch[best] : -1);
  }
}
