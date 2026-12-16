/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXSTREAM_OPENCL_BEZIER_H
#define LIBXSTREAM_OPENCL_BEZIER_H

#include "libxstream_common.h"

/**
 * Bezier curves and patches as LIBXS keeps them (libxs_bezier_eval), on the device. Loops run to
 * BEZIER_MAXDEG and are guarded by the degree: unrolled, every index into the private basis is a
 * constant, which keeps it in registers. A kernel built for one degree sets BEZIER_MAXDEG to it.
 */
#if !defined(BEZIER_REAL)
# define BEZIER_REAL float
#endif
/* highest degree: the size of the basis a patch keeps in private memory */
#if !defined(BEZIER_MAXDEG)
# define BEZIER_MAXDEG 7
#endif
/* most components per control point: loops over components run to it, guarded by dim */
#if !defined(BEZIER_MAXDIM)
# define BEZIER_MAXDIM 4
#endif


/* Bernstein basis (b) and its derivative (d) of the given degree at t, BEZIER_MAXDEG + 1 values each (zero beyond the degree). */
inline void bezier_basis(BEZIER_REAL t, int degree, BEZIER_REAL* b, BEZIER_REAL* d)
{
  const BEZIER_REAL s = (BEZIER_REAL)1 - t;
  BEZIER_REAL saved, tmp;
  int k, i;
  b[0] = (BEZIER_REAL)1;
  UNROLL_FORCE(BEZIER_MAXDEG) for (i = 1; i <= BEZIER_MAXDEG; ++i) b[i] = (BEZIER_REAL)0;
  UNROLL_FORCE(BEZIER_MAXDEG) for (k = 1; k < BEZIER_MAXDEG; ++k) { /* degree - 1 first, for the derivative */
    if (k < degree) {
      saved = (BEZIER_REAL)0;
      UNROLL_FORCE(BEZIER_MAXDEG) for (i = 0; i < BEZIER_MAXDEG; ++i) {
        if (i < k) {
          tmp = b[i];
          b[i] = saved + s * tmp;
          saved = t * tmp;
        }
      }
      b[k] = saved;
    }
  }
  UNROLL_FORCE(BEZIER_MAXDEG + 1) for (i = 0; i <= BEZIER_MAXDEG; ++i) {
    d[i] = (BEZIER_REAL)degree * ((0 < i ? b[i - 1] : (BEZIER_REAL)0) - (i < degree ? b[i] : (BEZIER_REAL)0));
  }
  if (0 < degree) {
    saved = (BEZIER_REAL)0;
    UNROLL_FORCE(BEZIER_MAXDEG) for (i = 0; i < BEZIER_MAXDEG; ++i) {
      if (i < degree) {
        tmp = b[i];
        b[i] = saved + s * tmp;
        saved = t * tmp;
      }
    }
    UNROLL_FORCE(BEZIER_MAXDEG) for (i = 1; i <= BEZIER_MAXDEG; ++i) {
      if (i == degree) b[i] = saved;
    }
  }
}


/**
 * Point (s) and partial derivatives (su, sv) of a tensor-product patch at (u, v),
 * dim components each (at most BEZIER_MAXDIM): (degree_u + 1) x (degree_v + 1) control
 * points stored row by row (u varies fastest), dim interleaved components per point.
 */
inline void bezier_patch(global const BEZIER_REAL* restrict ctrl, int degree_u, int degree_v, int dim,
  BEZIER_REAL u, BEZIER_REAL v, BEZIER_REAL* s, BEZIER_REAL* su, BEZIER_REAL* sv)
{
  BEZIER_REAL bu[BEZIER_MAXDEG + 1], du[BEZIER_MAXDEG + 1];
  BEZIER_REAL bv[BEZIER_MAXDEG + 1], dv[BEZIER_MAXDEG + 1];
  int i, j, c;
  bezier_basis(u, degree_u, bu, du);
  bezier_basis(v, degree_v, bv, dv);
  UNROLL_FORCE(BEZIER_MAXDIM) for (c = 0; c < BEZIER_MAXDIM; ++c) {
    if (c < dim) s[c] = su[c] = sv[c] = (BEZIER_REAL)0;
  }
  UNROLL_FORCE(BEZIER_MAXDEG + 1) for (j = 0; j <= BEZIER_MAXDEG; ++j) {
    UNROLL_FORCE(BEZIER_MAXDEG + 1) for (i = 0; i <= BEZIER_MAXDEG; ++i) {
      if (j <= degree_v && i <= degree_u) {
        global const BEZIER_REAL* restrict const q = ctrl + dim * (j * (degree_u + 1) + i);
        const BEZIER_REAL a = bu[i] * bv[j], b = du[i] * bv[j], e = bu[i] * dv[j];
        UNROLL_FORCE(BEZIER_MAXDIM) for (c = 0; c < BEZIER_MAXDIM; ++c) {
          if (c < dim) {
            s[c] += a * q[c];
            su[c] += b * q[c];
            sv[c] += e * q[c];
          }
        }
      }
    }
  }
}

#endif /*LIBXSTREAM_OPENCL_BEZIER_H*/
