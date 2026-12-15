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


int raycasting_cpu_render(unsigned char image[], const raycasting_scene_t* scene, const raycasting_bins_t* bins,
  const float frame[], int width, int height)
{
  const int npixels = width * height;
  int i;
#if defined(_OPENMP)
# pragma omp parallel for schedule(dynamic, 64)
#endif
  for (i = 0; i < npixels; ++i) {
    LIBXSTREAM_CPU_WORKITEM(i % width, i / width, 0, 0, 0, 1, 1);
    raycasting(image, scene->points, scene->patches, scene->materials, bins->domain, bins->patch,
      bins->offset, bins->items, frame, width, height, bins->tile, bins->ntiles_x);
  }
  return EXIT_SUCCESS;
}
