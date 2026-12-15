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

#include <libxstream/opencl/libxstream_cpu_begin.h>
#include "kernels/raycasting.cl"
#include <libxstream/opencl/libxstream_cpu_end.h>


int raycasting_cpu_render(unsigned char image[], float info[], const raycasting_scene_t* scene,
  const raycasting_bins_t* bins, const float frame[], int width, int height)
{
  const int npixels = width * height;
  int i;
#if defined(_OPENMP)
# pragma omp parallel for schedule(dynamic, 64)
#endif
  for (i = 0; i < npixels; ++i) {
    LIBXSTREAM_CPU_WORKITEM(i % width, i / width, 0, 0, 0, 1, 1);
    raycasting(image, info, scene->points, scene->patches, scene->materials, bins->domain, bins->patch,
      bins->offset, bins->items, frame, width, height, bins->tile, bins->ntiles_x);
  }
  return EXIT_SUCCESS;
}


void raycasting_cpu_ray(float eye[3], float dir[3], const float frame[], int x, int y, int width, int height)
{
  raycasting_ray(frame, x, y, width, height, eye, dir);
}


float raycasting_cpu_newton(const float eye[3], const float dir[3], float tol, float tmin, const float points[],
  int pu, int pv, const float domain[], int ncand, int* nsteps)
{
  float n1[3], n2[3], d[2], result = -1.0f;
  int k, count = 0;
  raycasting_planes(eye, dir, n1, n2, d);
  for (k = 0; k < ncand; ++k) {
    float u, v;
    const float t = raycasting_newton(
      points, pu, pv, domain + RAYCASTING_DOMAIN * k, eye, dir, n1, n2, d, tol, tmin, &u, &v, &count);
    if (0 <= t && (0 > result || t < result)) result = t;
  }
  if (NULL != nsteps) *nsteps = count;
  return result;
}
