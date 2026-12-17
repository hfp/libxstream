/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Reference intersections: subdivision of every patch until its control points lie within the
 * tolerance of the ray (convex hull, positive weights), excluding pieces whose plane distances
 * share a sign, and pieces behind the nearest intersection found so far. */
#include "raycasting.h"
#include <libxs/libxs_math.h>
#include <string.h>
#if defined(_OPENMP)
# include <omp.h>
#endif

/* deepest subdivision (halvings in u and v together) */
#if !defined(RAYCASTING_REF_DEPTH)
# define RAYCASTING_REF_DEPTH 48
#endif
#define RAYCASTING_REF_NET (RAYCASTING_POINT * (RAYCASTING_MAXDEG + 1) * (RAYCASTING_MAXDEG + 1))


typedef struct raycasting_ref_ray_t {
  double eye[3], dir[3], n1[3], n2[3], d1, d2, dd, tol, tmin;
} raycasting_ref_ray_t;

typedef struct raycasting_ref_node_t {
  double net[RAYCASTING_REF_NET];
  double domain[4]; /* u0, u1, v0, v1 of the piece */
  int depth;
} raycasting_ref_node_t;

/* Roots of a ray in order: at most nroots, those closer than merge (relative to t) being one. */
typedef struct raycasting_ref_roots_t {
  double t[RAYCASTING_MAXROOTS], merge;
  int patch[RAYCASTING_MAXROOTS], nroots, nkept;
} raycasting_ref_roots_t;


/* Planes through the ray as the kernel sets them up, in double precision. */
static void raycasting_ref_setup(raycasting_ref_ray_t* ray, const float eye[3], const float dir[3], double tol, double tmin);
static void raycasting_ref_setup(raycasting_ref_ray_t* ray, const float eye[3], const float dir[3], double tol, double tmin)
{
  double len;
  int c;
  for (c = 0; c < 3; ++c) {
    ray->eye[c] = eye[c];
    ray->dir[c] = dir[c];
  }
  if (fabs(ray->dir[0]) > fabs(ray->dir[1]) && fabs(ray->dir[0]) > fabs(ray->dir[2])) {
    ray->n1[0] = ray->dir[1];
    ray->n1[1] = -ray->dir[0];
    ray->n1[2] = 0;
  }
  else {
    ray->n1[0] = 0;
    ray->n1[1] = ray->dir[2];
    ray->n1[2] = -ray->dir[1];
  }
  len = sqrt(ray->n1[0] * ray->n1[0] + ray->n1[1] * ray->n1[1] + ray->n1[2] * ray->n1[2]);
  for (c = 0; c < 3; ++c) ray->n1[c] /= len;
  ray->n2[0] = ray->n1[1] * ray->dir[2] - ray->n1[2] * ray->dir[1];
  ray->n2[1] = ray->n1[2] * ray->dir[0] - ray->n1[0] * ray->dir[2];
  ray->n2[2] = ray->n1[0] * ray->dir[1] - ray->n1[1] * ray->dir[0];
  len = sqrt(ray->n2[0] * ray->n2[0] + ray->n2[1] * ray->n2[1] + ray->n2[2] * ray->n2[2]);
  for (c = 0; c < 3; ++c) ray->n2[c] /= len;
  ray->d1 = -(ray->n1[0] * ray->eye[0] + ray->n1[1] * ray->eye[1] + ray->n1[2] * ray->eye[2]);
  ray->d2 = -(ray->n2[0] * ray->eye[0] + ray->n2[1] * ray->eye[1] + ray->n2[2] * ray->eye[2]);
  ray->dd = ray->dir[0] * ray->dir[0] + ray->dir[1] * ray->dir[1] + ray->dir[2] * ray->dir[2];
  ray->tol = tol;
  ray->tmin = tmin;
}


/**
 * Nearest intersection (t, or tbest if none is nearer) of the ray and one patch, and its
 * parameters (uv, unless NULL; kept if none is nearer); counts the nodes visited. With a scene,
 * patch p of it is trimmed (raycasting_scene_kept).
 */
static double raycasting_ref_patch(raycasting_ref_node_t stack[], const raycasting_ref_ray_t* ray, const float points[],
  int pu, int pv, double tbest, double uv[2], int* nodes, const raycasting_scene_t* scene, int p);
static double raycasting_ref_patch(raycasting_ref_node_t stack[], const raycasting_ref_ray_t* ray, const float points[],
  int pu, int pv, double tbest, double uv[2], int* nodes, const raycasting_scene_t* scene, int p)
{
  const int n = (pu + 1) * (pv + 1), rowsize = RAYCASTING_POINT * (pu + 1);
  int top = 0, i, r;
  for (i = 0; i < RAYCASTING_POINT * n; ++i) stack[0].net[i] = points[i];
  stack[0].domain[0] = stack[0].domain[2] = 0;
  stack[0].domain[1] = stack[0].domain[3] = 1;
  stack[0].depth = 0;
  while (0 <= top) {
    raycasting_ref_node_t* const node = stack + top;
    double f1lo = 1E300, f1hi = -1E300, f2lo = 1E300, f2hi = -1E300, tlo = 1E300, thi = -1E300, fmax = 0;
    ++*nodes;
    for (i = 0; i < n; ++i) {
      const double* const q = node->net + RAYCASTING_POINT * i;
      const double w = q[3], px = q[0] / w, py = q[1] / w, pz = q[2] / w;
      const double f1 = ray->n1[0] * px + ray->n1[1] * py + ray->n1[2] * pz + ray->d1;
      const double f2 = ray->n2[0] * px + ray->n2[1] * py + ray->n2[2] * pz + ray->d2;
      const double t = ((px - ray->eye[0]) * ray->dir[0] + (py - ray->eye[1]) * ray->dir[1]
                         + (pz - ray->eye[2]) * ray->dir[2]) / ray->dd;
      f1lo = LIBXS_MIN(f1lo, f1);
      f1hi = LIBXS_MAX(f1hi, f1);
      f2lo = LIBXS_MIN(f2lo, f2);
      f2hi = LIBXS_MAX(f2hi, f2);
      tlo = LIBXS_MIN(tlo, t);
      thi = LIBXS_MAX(thi, t);
      fmax = LIBXS_MAX(fmax, LIBXS_MAX(fabs(f1), fabs(f2)));
    }
    if (0 < f1lo || 0 > f1hi || 0 < f2lo || 0 > f2hi || ray->tmin >= thi || (0 <= tbest && tbest <= tlo)) {
      --top; /* no intersection in this piece, or none nearer */
    }
    else if ((fmax <= ray->tol && (thi - tlo) * sqrt(ray->dd) <= ray->tol) || RAYCASTING_REF_DEPTH <= node->depth) {
      const double t = 0.5 * (tlo + thi);
      if (ray->tmin < t && (0 > tbest || t < tbest)
          && (NULL == scene
              || 0 != raycasting_scene_kept(scene, p, 0.5 * (node->domain[0] + node->domain[1]),
                0.5 * (node->domain[2] + node->domain[3]))))
      {
        tbest = t;
        if (NULL != uv) {
          uv[0] = 0.5 * (node->domain[0] + node->domain[1]);
          uv[1] = 0.5 * (node->domain[2] + node->domain[3]);
        }
      }
      --top;
    }
    else { /* halves in u (even depth) or v (odd depth): left in place, right on top */
      raycasting_ref_node_t* const next = node + 1;
      const int a = 2 * (node->depth & 1); /* first bound of the halved parameter */
      const double mid = 0.5 * (node->domain[a] + node->domain[a + 1]);
      if (0 == a) {
        for (r = 0; r <= pv; ++r) {
          libxs_bezier_split(node->net + rowsize * r, next->net + rowsize * r, node->net + rowsize * r, pu,
            RAYCASTING_POINT, 0.5);
        }
      }
      else libxs_bezier_split(node->net, next->net, node->net, pv, rowsize, 0.5);
      memcpy(next->domain, node->domain, sizeof(node->domain));
      node->domain[a + 1] = next->domain[a] = mid;
      next->depth = ++node->depth;
      ++top;
    }
  }
  return tbest;
}


/* Inserts root t of patch p in order, unless one is closer than roots->merge (relative). */
static void raycasting_ref_insert(raycasting_ref_roots_t* roots, double t, int p);
static void raycasting_ref_insert(raycasting_ref_roots_t* roots, double t, int p)
{
  int k, pos = 0, same = 0;
  for (k = 0; k < roots->nkept; ++k) {
    if (fabs(roots->t[k] - t) <= roots->merge * t) same = 1;
    if (roots->t[k] < t) ++pos;
  }
  if (0 == same && pos < roots->nroots) {
    for (k = LIBXS_MIN(roots->nkept, roots->nroots - 1); pos < k; --k) {
      roots->t[k] = roots->t[k - 1];
      roots->patch[k] = roots->patch[k - 1];
    }
    roots->t[pos] = t;
    roots->patch[pos] = p;
    if (roots->nkept < roots->nroots) ++roots->nkept;
  }
}


/* Roots of the ray and patch p (subdivision as raycasting_ref_patch) into the roots kept in order. */
static void raycasting_ref_all(raycasting_ref_node_t stack[], const raycasting_ref_ray_t* ray, const float points[],
  int pu, int pv, raycasting_ref_roots_t* roots, int* nodes, const raycasting_scene_t* scene, int p);
static void raycasting_ref_all(raycasting_ref_node_t stack[], const raycasting_ref_ray_t* ray, const float points[],
  int pu, int pv, raycasting_ref_roots_t* roots, int* nodes, const raycasting_scene_t* scene, int p)
{
  const int n = (pu + 1) * (pv + 1), rowsize = RAYCASTING_POINT * (pu + 1);
  int top = 0, i, r;
  for (i = 0; i < RAYCASTING_POINT * n; ++i) stack[0].net[i] = points[i];
  stack[0].domain[0] = stack[0].domain[2] = 0;
  stack[0].domain[1] = stack[0].domain[3] = 1;
  stack[0].depth = 0;
  while (0 <= top) {
    raycasting_ref_node_t* const node = stack + top;
    const double bound = (roots->nkept == roots->nroots ? roots->t[roots->nroots - 1] : -1);
    double f1lo = 1E300, f1hi = -1E300, f2lo = 1E300, f2hi = -1E300, tlo = 1E300, thi = -1E300, fmax = 0;
    ++*nodes;
    for (i = 0; i < n; ++i) {
      const double* const q = node->net + RAYCASTING_POINT * i;
      const double w = q[3], px = q[0] / w, py = q[1] / w, pz = q[2] / w;
      const double f1 = ray->n1[0] * px + ray->n1[1] * py + ray->n1[2] * pz + ray->d1;
      const double f2 = ray->n2[0] * px + ray->n2[1] * py + ray->n2[2] * pz + ray->d2;
      const double t = ((px - ray->eye[0]) * ray->dir[0] + (py - ray->eye[1]) * ray->dir[1]
                         + (pz - ray->eye[2]) * ray->dir[2]) / ray->dd;
      f1lo = LIBXS_MIN(f1lo, f1);
      f1hi = LIBXS_MAX(f1hi, f1);
      f2lo = LIBXS_MIN(f2lo, f2);
      f2hi = LIBXS_MAX(f2hi, f2);
      tlo = LIBXS_MIN(tlo, t);
      thi = LIBXS_MAX(thi, t);
      fmax = LIBXS_MAX(fmax, LIBXS_MAX(fabs(f1), fabs(f2)));
    }
    if (0 < f1lo || 0 > f1hi || 0 < f2lo || 0 > f2hi || ray->tmin >= thi || (0 <= bound && bound * (1 + roots->merge) <= tlo)) {
      --top; /* no intersection in this piece, or none among the roots wanted */
    }
    else if ((fmax <= ray->tol && (thi - tlo) * sqrt(ray->dd) <= ray->tol) || RAYCASTING_REF_DEPTH <= node->depth) {
      const double t = 0.5 * (tlo + thi);
      if (ray->tmin < t
          && (NULL == scene
              || 0 != raycasting_scene_kept(scene, p, 0.5 * (node->domain[0] + node->domain[1]),
                0.5 * (node->domain[2] + node->domain[3]))))
      {
        raycasting_ref_insert(roots, t, p);
      }
      --top;
    }
    else { /* halves in u (even depth) or v (odd depth): left in place, right on top */
      raycasting_ref_node_t* const next = node + 1;
      const int a = 2 * (node->depth & 1); /* first bound of the halved parameter */
      const double mid = 0.5 * (node->domain[a] + node->domain[a + 1]);
      if (0 == a) {
        for (r = 0; r <= pv; ++r) {
          libxs_bezier_split(node->net + rowsize * r, next->net + rowsize * r, node->net + rowsize * r, pu,
            RAYCASTING_POINT, 0.5);
        }
      }
      else libxs_bezier_split(node->net, next->net, node->net, pv, rowsize, 0.5);
      memcpy(next->domain, node->domain, sizeof(node->domain));
      node->domain[a + 1] = next->domain[a] = mid;
      next->depth = ++node->depth;
      ++top;
    }
  }
}


double raycasting_ref_intersect(const float eye[3], const float dir[3], double tol, double tmin, const float points[],
  int pu, int pv, double uv[2], int* nodes)
{
  raycasting_ref_node_t* const stack = (raycasting_ref_node_t*)malloc(
    sizeof(raycasting_ref_node_t) * (RAYCASTING_REF_DEPTH + 2));
  double result = -1;
  int count = 0;
  if (NULL != stack) {
    raycasting_ref_ray_t ray;
    raycasting_ref_setup(&ray, eye, dir, tol, tmin);
    result = raycasting_ref_patch(stack, &ray, points, pu, pv, -1, uv, &count, NULL, 0);
    free(stack);
  }
  else count = -1;
  if (NULL != nodes) *nodes = count;
  return result;
}


int raycasting_ref_render(float info[], const raycasting_scene_t* scene, const float frame[], int width, int height)
{
#if defined(_OPENMP)
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  const int npixels = width * height, nstack = RAYCASTING_REF_DEPTH + 2;
  raycasting_ref_node_t* const stacks = (raycasting_ref_node_t*)malloc(sizeof(raycasting_ref_node_t) * nstack * nthreads);
  int result = (NULL != stacks ? EXIT_SUCCESS : EXIT_FAILURE), i;
  if (EXIT_SUCCESS == result) {
#if defined(_OPENMP)
#   pragma omp parallel for schedule(dynamic, 16)
#endif
    for (i = 0; i < npixels; ++i) {
#if defined(_OPENMP)
      raycasting_ref_node_t* const stack = stacks + (size_t)nstack * omp_get_thread_num();
#else
      raycasting_ref_node_t* const stack = stacks;
#endif
      raycasting_ref_ray_t ray;
      float eye[3], dir[3];
      double tbest = -1;
      int nodes = 0, best = -1, p;
      raycasting_cpu_ray(eye, dir, frame, i % width, i / width, width, height); /* the kernel's ray */
      raycasting_ref_setup(&ray, eye, dir, frame[12], frame[13]);
      for (p = 0; p < scene->npatches; ++p) {
        const int* const patch = scene->patches + RAYCASTING_PATCH * p;
        const double t = raycasting_ref_patch(
          stack, &ray, scene->points + RAYCASTING_POINT * patch[0], patch[1], patch[2], tbest, NULL, &nodes, scene, p);
        if (t != tbest) {
          tbest = t;
          best = p;
        }
      }
      info[RAYCASTING_INFO * i + 0] = (float)tbest;
      info[RAYCASTING_INFO * i + 1] = (float)nodes;
      info[RAYCASTING_INFO * i + 2] = (float)best;
    }
  }
  free(stacks);
  return result;
}


int raycasting_ref_layers(float layers[], const raycasting_scene_t* scene, const float frame[], int width, int height,
  int nroots)
{
#if defined(_OPENMP)
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  const int npixels = width * height, nstack = RAYCASTING_REF_DEPTH + 2, n = LIBXS_CLMP(nroots, 1, RAYCASTING_MAXROOTS);
  raycasting_ref_node_t* const stacks = (raycasting_ref_node_t*)malloc(sizeof(raycasting_ref_node_t) * nstack * nthreads);
  int result = (NULL != stacks ? EXIT_SUCCESS : EXIT_FAILURE), i;
  if (EXIT_SUCCESS == result) {
#if defined(_OPENMP)
#   pragma omp parallel for schedule(dynamic, 16)
#endif
    for (i = 0; i < npixels; ++i) {
#if defined(_OPENMP)
      raycasting_ref_node_t* const stack = stacks + (size_t)nstack * omp_get_thread_num();
#else
      raycasting_ref_node_t* const stack = stacks;
#endif
      raycasting_ref_ray_t ray;
      raycasting_ref_roots_t roots;
      float eye[3], dir[3];
      int nodes = 0, p, k;
      raycasting_cpu_ray(eye, dir, frame, i % width, i / width, width, height); /* the kernel's ray */
      raycasting_ref_setup(&ray, eye, dir, frame[12], frame[13]);
      roots.merge = RAYCASTING_MERGE; /* leaves of one root spread along the ray where it meets the surface at a slant */
      roots.nroots = n;
      roots.nkept = 0;
      for (p = 0; p < scene->npatches; ++p) {
        const int* const patch = scene->patches + RAYCASTING_PATCH * p;
        raycasting_ref_all(stack, &ray, scene->points + RAYCASTING_POINT * patch[0], patch[1], patch[2], &roots, &nodes,
          scene, p);
      }
      for (k = 0; k < n; ++k) {
        float* const r = layers + RAYCASTING_LAYER * ((size_t)k * npixels + i);
        r[0] = (float)(k < roots.nkept ? roots.t[k] : -1);
        r[1] = r[2] = 0;
        r[3] = (float)(k < roots.nkept ? roots.patch[k] : -1);
      }
    }
  }
  free(stacks);
  return result;
}
