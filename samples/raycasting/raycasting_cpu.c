/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include "raycasting.h"
#include <libxstream/libxstream_opencl.h>

/* any degree of a patch */
#if !defined(BEZIER_MAXDEG)
# define BEZIER_MAXDEG RAYCASTING_DEGLIMIT
#endif

/* counters of the certificate: summed per pixel (raycasting_cpu_add) */
#if !defined(RAYCASTING_TALLY)
# define RAYCASTING_TALLY(ST) raycasting_cpu_add(ST)
#endif

#include <libxstream/opencl/libxstream_cpu_begin.h>
#include "kernels/raycasting.cl"
#include <libxstream/opencl/libxstream_cpu_end.h>

static double raycasting_cpu_sums[RAYCASTING_NTALLY];


void raycasting_cpu_add(const void* st)
{
  if (NULL != st) {
    const int* const tally = ((const raycasting_solve_t*)st)->tally;
    int k;
    for (k = 0; k < RAYCASTING_NTALLY; ++k) {
      if (0 != tally[k]) {
#if defined(_OPENMP)
#       pragma omp atomic
#endif
        raycasting_cpu_sums[k] += tally[k];
      }
    }
  }
}


void raycasting_cpu_tally(double tally[], int reset)
{
  int k;
  for (k = 0; k < RAYCASTING_NTALLY; ++k) {
    if (NULL != tally) tally[k] = raycasting_cpu_sums[k];
    if (0 != reset) raycasting_cpu_sums[k] = 0;
  }
}


int raycasting_cpu_render(unsigned char image[], float info[], const raycasting_scene_t* scene,
  const raycasting_bins_t* bins, const raycasting_shells_t* shells, const float frame[], int width, int height, int solver,
  int continuation)
{
  const int npixels = width * height, nroots = LIBXS_CLMP((int)frame[14], 1, RAYCASTING_MAXROOTS);
  float* const hit = (float*)malloc(sizeof(float) * 3 * LIBXS_MAX(npixels, 1));
  int* const cand = (int*)malloc(sizeof(int) * LIBXS_MAX(npixels, 1));
  float* const layers = (float*)malloc(sizeof(float) * RAYCASTING_LAYER * nroots * LIBXS_MAX(npixels, 1));
  const int result = ((NULL != hit && NULL != cand && NULL != layers) ? EXIT_SUCCESS : EXIT_FAILURE);
  const int pass0 = (0 != continuation ? 1 : 0), pass1 = (0 != continuation ? 2 : 0);
  int pass, v, i;
  for (pass = pass0; pass <= pass1 && EXIT_SUCCESS == result; ++pass) { /* continuation: coarse pixels first */
    const int gw = (1 == pass ? (width + 1) / 2 : (2 == pass ? width + width / 2 : width));
    const int gh = (0 == pass ? height : (height + 1) / 2), n = gw * gh; /* work-items of the pass */
    for (v = 0; v < bins->nversions && EXIT_SUCCESS == result; ++v) { /* one launch per version */
#if defined(_OPENMP)
#     pragma omp parallel for schedule(dynamic, 64)
#endif
      for (i = 0; i < n; ++i) {
        LIBXSTREAM_CPU_WORKITEM(i % gw, i / gw, 0, 0, 0, 1, 1);
        raycasting(info, hit, cand, scene->points, scene->patches, bins->domain, bins->patch, bins->nets, bins->first,
          bins->depth, bins->bounds, bins->offset, bins->items, bins->version, frame, width, height, bins->tile,
          bins->ntiles_x, bins->nversions, v, solver, pass, scene->curves, scene->tcurve, bins->titems, bins->trim,
          bins->tmap, bins->box, bins->bvhbox, bins->bvhnode, bins->bvhitems, 0 != bins->bvh ? bins->bvhroot[v] : -1,
          NULL /*tasks*/, NULL /*counters*/, NULL /*tbits*/, NULL /*winner*/, 0 /*capacity: inline*/, layers,
          NULL != shells ? shells->mesh.vertex : NULL, NULL != shells ? shells->tri : NULL,
          NULL != shells ? shells->mesh.nodebox : NULL, NULL != shells ? shells->mesh.node : NULL,
          NULL != shells ? shells->mesh.items : NULL, NULL != shells ? shells->shell : NULL,
          (NULL != shells && 0 < shells->mesh.nnodes) ? 0 : -1, NULL != shells ? (float)shells->eps : 0.0f);
      }
    }
  }
  if (EXIT_SUCCESS == result) {
#if defined(_OPENMP)
#   pragma omp parallel for schedule(dynamic, 64)
#endif
    for (i = 0; i < npixels; ++i) {
      LIBXSTREAM_CPU_WORKITEM(i % width, i / width, 0, 0, 0, 1, 1);
      raycasting_shade(image, hit, cand, scene->points, scene->patches, scene->materials, bins->patch, bins->nets,
        bins->first, frame, width, height, layers, scene->corner, scene->attribs);
    }
  }
  free(hit);
  free(cand);
  free(layers);
  return result;
}


void raycasting_cpu_ray(float eye[3], float dir[3], const float frame[], int x, int y)
{
  raycasting_ray(frame, x, y, eye, dir);
}


float raycasting_cpu_solve(int solver, float h, const float e[2], const float eye[3], const float dir[3], float tol,
  float tmin, const float points[], int pu, int pv, const float domain[], int ncand, int* nevals)
{
  const float none[2] = {0, 0};
  float n1[3], n2[3], d[2], result = -1.0f;
  int k, count = 0;
  raycasting_planes(eye, dir, n1, n2, d);
  for (k = 0; k < ncand; ++k) {
    const float* const dom = domain + RAYCASTING_DOMAIN * k;
    float u = 0.5f * (dom[0] + dom[1]), v = 0.5f * (dom[2] + dom[3]), t;
    if (0 == solver) t = raycasting_newton(points, pu, pv, eye, dir, n1, n2, d, tol, tmin, &u, &v, &count);
    else t = raycasting_branin(points, pu, pv, h, NULL != e ? e : none, eye, dir, n1, n2, d, tol, tmin, &u, &v, &count);
    if (0 <= t && (0 > result || t < result)) result = t;
  }
  if (NULL != nevals) *nevals = count;
  return result;
}


float raycasting_cpu_certified(const float eye[3], const float dir[3], float tmin, const float nets[], int pu, int pv,
  int ncand, float tnear, int* nevals, int* nodes, int* unresolved)
{
  float n1[3], n2[3], d[2], result = -1.0f;
  raycasting_solve_t st;
  int k;
  raycasting_planes(eye, dir, n1, n2, d);
  raycasting_solve_init(&st, eye, dir, n1, n2, d, tmin);
  st.t = tnear;
  st.pu = pu;
  st.pv = pv;
  for (k = 0; k < ncand; ++k) {
    st.found = 0;
    raycasting_certified(nets + RAYCASTING_NETSIZE(pu, pv) * k, &st, 0, 0, 0, 0);
    if (0 != st.found) result = st.t;
  }
  if (NULL != nevals) *nevals = st.nevals;
  if (NULL != nodes) *nodes = st.nodes;
  if (NULL != unresolved) *unresolved = st.unresolved;
  return result;
}
