/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef GRID_OPENCL_H
#define GRID_OPENCL_H

/* per-task records shared by grid_opencl.c and the kernels */
#define GRID_OPENCL_NI 15
#define GRID_OPENCL_ND 18
#define GRID_OPENCL_NG 12
#define GRID_OPENCL_NB 10

/* CP2K's grid_prepare_pab.h expects the includer to define the store */
typedef struct {
  int n1;
  double* data;
} cab_store;

/* first image of the unwrapped range [lo, ...] that maps to grid index g */
static inline int grid_image(const int g, const int lo, const int n)
{
  int u = g; /* no integer division: boxes start within a few periods of the grid */
  while (u < lo) u += n;
  while (lo <= u - n) u -= n;
  return u;
}

/**
 * Local points [lo, end) of a task along an axis (0: x, 1: y, 2: z) of a local grid with n points: a border
 * mask (bit 2 axis: low side, bit 2 axis + 1: high side) excludes the border_width points of a flagged side (REF).
 */
static inline int grid_border_lo(const int mask, const int axis, const int width)
{
  return (0 != (mask & (1 << (2 * axis))) ? width : 0);
}

static inline int grid_border_end(const int mask, const int axis, const int n, const int width)
{
  return n - (0 != (mask & (2 << (2 * axis))) ? width : 0);
}

#endif /*GRID_OPENCL_H*/
