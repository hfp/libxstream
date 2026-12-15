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

/* Newton iterations per candidate */
#if !defined(RAYCASTING_NITER)
# define RAYCASTING_NITER 8
#endif
/* how far (parameter) a solution may lie outside of [0, 1] */
#if !defined(RAYCASTING_SLACK)
# define RAYCASTING_SLACK 1E-4f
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


/**
 * One work-item per pixel: the ray is the intersection of two planes (n1, n2),
 * and Newton solves for the patch parameters where both plane distances vanish,
 * starting from the center of every candidate binned to the pixel's tile.
 */
kernel void raycasting(global uchar* restrict image, global const float* restrict points,
  global const int* restrict patches, global const float* restrict materials,
  global const float* restrict domain, global const int* restrict patch,
  global const int* restrict offset, global const int* restrict items,
  global const float* restrict frame, int width, int height, int tile, int ntiles_x)
{
  const int x = (int)get_global_id(0), y = (int)get_global_id(1);
  if (x < width && y < height) {
    const float sx = 2.0f * ((float)x + 0.5f) / (float)width - 1.0f;
    const float sy = 1.0f - 2.0f * ((float)y + 0.5f) / (float)height;
    const float tol = frame[12], tmin = frame[13];
    const int t = (y / tile) * ntiles_x + x / tile;
    float eye[3], dir[3], n1[3], n2[3], s[3], su[3], sv[3], nrm[3], color[3];
    float d1, d2, tbest = -1.0f, ubest = 0.0f, vbest = 0.0f, dd;
    int c, k, it, best = -1;
    for (c = 0; c < 3; ++c) {
      eye[c] = frame[c];
      dir[c] = frame[9 + c] + sx * frame[3 + c] + sy * frame[6 + c];
    }
    dd = raycasting_dot(dir, dir);
    /* n1 perpendicular to the ray, avoiding its largest component */
    if (fabs(dir[0]) > fabs(dir[1]) && fabs(dir[0]) > fabs(dir[2])) {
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
    d1 = -raycasting_dot(n1, eye);
    d2 = -raycasting_dot(n2, eye);
    for (k = offset[t]; k < offset[t + 1]; ++k) {
      const int cand = items[k];
      global const int* restrict const p = patches + 4 * patch[cand];
      global const float* restrict const cp = points + 3 * p[0];
      global const float* restrict const dom = domain + 4 * cand;
      float u = 0.5f * (dom[0] + dom[1]), v = 0.5f * (dom[2] + dom[3]);
      float f1 = 1.0f, f2 = 1.0f;
      for (it = 0; it < RAYCASTING_NITER; ++it) {
        float j11, j12, j21, j22, det;
        bezier_patch(cp, p[1], p[2], 3, u, v, s, su, sv);
        f1 = raycasting_dot(n1, s) + d1;
        f2 = raycasting_dot(n2, s) + d2;
        j11 = raycasting_dot(n1, su);
        j12 = raycasting_dot(n1, sv);
        j21 = raycasting_dot(n2, su);
        j22 = raycasting_dot(n2, sv);
        det = j11 * j22 - j12 * j21;
        if (0.0f != det) {
          u -= (f1 * j22 - f2 * j12) / det;
          v -= (j11 * f2 - j21 * f1) / det;
          u = (u < -1.0f ? -1.0f : (u > 2.0f ? 2.0f : u)); /* keep diverging steps bounded */
          v = (v < -1.0f ? -1.0f : (v > 2.0f ? 2.0f : v));
        }
        else it = RAYCASTING_NITER;
      }
      if (-RAYCASTING_SLACK <= u && u <= 1.0f + RAYCASTING_SLACK && -RAYCASTING_SLACK <= v
          && v <= 1.0f + RAYCASTING_SLACK)
      {
        bezier_patch(cp, p[1], p[2], 3, u, v, s, su, sv);
        f1 = raycasting_dot(n1, s) + d1;
        f2 = raycasting_dot(n2, s) + d2;
        if (fabs(f1) + fabs(f2) <= tol) {
          float q[3], tt;
          for (c = 0; c < 3; ++c) q[c] = s[c] - eye[c];
          tt = raycasting_dot(q, dir) / dd;
          if (tmin < tt && (0 > best || tt < tbest)) {
            tbest = tt;
            ubest = u;
            vbest = v;
            best = cand;
          }
        }
      }
    }
    if (0 <= best) { /* Phong shading, two-sided, with a light above the eye */
      global const int* restrict const p = patches + 4 * patch[best];
      global const float* restrict const m = materials + 10 * p[3];
      float light[3], hdir[3], view[3], diff, spec;
      bezier_patch(points + 3 * p[0], p[1], p[2], 3, ubest, vbest, s, su, sv);
      raycasting_cross(su, sv, nrm);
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
  }
}
