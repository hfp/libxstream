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


/**
 * One work-item per pixel: the nearest intersection of its ray found by Newton from every
 * candidate binned to the pixel's tile. Writes the color and three floats of information:
 * t (negative: none), Newton steps, and the intersected patch (negative: none).
 */
kernel void raycasting(global uchar* restrict image, global float* restrict info, global const float* restrict points,
  global const int* restrict patches, global const float* restrict materials,
  global const float* restrict domain, global const int* restrict patch,
  global const int* restrict offset, global const int* restrict items,
  global const float* restrict frame, int width, int height, int tile, int ntiles_x)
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
    for (k = offset[t]; k < offset[t + 1]; ++k) {
      const int cand = items[k];
      global const int* restrict const p = patches + 4 * patch[cand];
      float u = 0.5f * (domain[4 * cand + 0] + domain[4 * cand + 1]), v = 0.5f * (domain[4 * cand + 2] + domain[4 * cand + 3]);
      const float tt = raycasting_newton(points + 4 * p[0], p[1], p[2], eye, dir, n1, n2, d, tol, tmin, &u, &v, &nsteps);
      if (0 <= tt && (0 > best || tt < tbest)) {
        tbest = tt;
        ubest = u;
        vbest = v;
        best = cand;
      }
    }
    if (0 <= best) { /* Phong shading, two-sided, with a light above the eye */
      global const int* restrict const p = patches + 4 * patch[best];
      global const float* restrict const m = materials + 10 * p[3];
      float light[3], hdir[3], view[3], pu[3], pv[3], diff, spec;
      bezier_patch(points + 4 * p[0], p[1], p[2], 4, ubest, vbest, s, su, sv);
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
