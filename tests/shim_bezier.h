/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef SHIM_BEZIER_H
#define SHIM_BEZIER_H

/* The kernel of shim_bezier.c, in OpenCL C: included between libxstream_cpu_begin.h and libxstream_cpu_end.h */
#define BEZIER_MAXDEG 20
#include <libxstream/opencl/libxstream_bezier.h>


/* Roots in [0, 1] of the polynomial of the given degree (Bernstein form), and their count */
kernel void shim_bezier_roots(global const float* restrict coef, const int degree, global float* restrict roots,
  global int* restrict count)
{
  float c[BEZIER_MAXDEG + 1], r[BEZIER_MAXDEG];
  int i, n;
  for (i = 0; i <= BEZIER_MAXDEG; ++i) c[i] = (i <= degree ? coef[i] : 0.0f);
  n = bezier_roots(c, degree, r, 0);
  for (i = 0; i < n; ++i) roots[i] = r[i];
  count[0] = n;
}

#endif /*SHIM_BEZIER_H*/
