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
/* loops bounded by the degree: unrolled up to degree 3 (beyond, forced unrolling stalls some builds) */
#if !defined(BEZIER_UNROLL)
# if (BEZIER_MAXDEG <= 3)
#   define BEZIER_UNROLL(N) UNROLL_FORCE(N)
# else
#   define BEZIER_UNROLL(N) UNROLL_AUTO
# endif
#endif
/* roots (bezier_roots): most levels of halving, steps of the refinement, and the width of a bracket that ends them */
#if !defined(BEZIER_ISOLATE)
# define BEZIER_ISOLATE 20
#endif
#if !defined(BEZIER_NSTEPS)
# define BEZIER_NSTEPS 12
#endif
#if !defined(BEZIER_ROOTTOL)
# define BEZIER_ROOTTOL ((BEZIER_REAL)1E-6)
#endif
#if (22 < BEZIER_ISOLATE)
# error "BEZIER_ISOLATE too large for the codes of intervals"
#endif

/**
 * In place: the segment [T0, T1] of each of N polynomials (MAXN at most) of degree DEG (MAXD at
 * most) in Bernstein form (de Casteljau), coefficient i of polynomial r at A[AT(i, r)], e.g., a
 * halving with [0, 0.5] or [0.5, 1]. The loops run to the bounds and are guarded by N and DEG:
 * unrolled (BEZIER_UNROLL), every index is a constant, which keeps a private A in registers. A
 * patch is cut along u with r running over the rows and components (AT(i, r) addresses point i of
 * row r / dim), and along v likewise with the columns.
 */
#define BEZIER_CUT(A, AT, DEG, MAXD, N, MAXN, T0, T1) { \
  int cut_k_, cut_i_, cut_r_; \
  if ((BEZIER_REAL)0 < (T0)) { /* right part at T0 */ \
    BEZIER_UNROLL(MAXN) for (cut_r_ = 0; cut_r_ < (MAXN); ++cut_r_) { \
      BEZIER_UNROLL(MAXD) for (cut_k_ = 1; cut_k_ <= (MAXD); ++cut_k_) { \
        BEZIER_UNROLL(MAXD) for (cut_i_ = 0; cut_i_ < (MAXD); ++cut_i_) { \
          if (cut_r_ < (N) && cut_k_ <= (DEG) && cut_i_ <= (DEG) - cut_k_) { \
            A[AT(cut_i_, cut_r_)] += (T0) * (A[AT(cut_i_ + 1, cut_r_)] - A[AT(cut_i_, cut_r_)]); \
          } \
        } \
      } \
    } \
  } \
  if ((BEZIER_REAL)1 > (T1)) { /* left part, relative to [T0, 1] */ \
    const BEZIER_REAL cut_s_ = ((T1) - (T0)) / ((BEZIER_REAL)1 - (T0)); \
    BEZIER_UNROLL(MAXN) for (cut_r_ = 0; cut_r_ < (MAXN); ++cut_r_) { \
      BEZIER_UNROLL(MAXD) for (cut_k_ = 1; cut_k_ <= (MAXD); ++cut_k_) { \
        BEZIER_UNROLL(MAXD) for (cut_i_ = (MAXD); cut_i_ >= 1; --cut_i_) { \
          if (cut_r_ < (N) && cut_k_ <= (DEG) && cut_k_ <= cut_i_ && cut_i_ <= (DEG)) { \
            A[AT(cut_i_, cut_r_)] = A[AT(cut_i_ - 1, cut_r_)] + cut_s_ * (A[AT(cut_i_, cut_r_)] - A[AT(cut_i_ - 1, cut_r_)]); \
          } \
        } \
      } \
    } \
  } \
}
/* coefficient i of a single polynomial (BEZIER_CUT) */
#define BEZIER_AT1(I, R) (I)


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

/* Polynomial (Bernstein form, degree + 1 of BEZIER_MAXDEG + 1 coefficients) over [t0, t1] instead of [0, 1], in place (de Casteljau). */
inline void bezier_segment(BEZIER_REAL* c, int degree, BEZIER_REAL t0, BEZIER_REAL t1)
{
  BEZIER_CUT(c, BEZIER_AT1, degree, BEZIER_MAXDEG, 1, 1, t0, t1)
}


/* Value at t of a polynomial in Bernstein form (degree + 1 of BEZIER_MAXDEG + 1 coefficients), by de Casteljau. */
inline BEZIER_REAL bezier_value(const BEZIER_REAL* c, int degree, BEZIER_REAL t)
{
  BEZIER_REAL w[BEZIER_MAXDEG + 1];
  int i, k;
  BEZIER_UNROLL(BEZIER_MAXDEG + 1) for (i = 0; i <= BEZIER_MAXDEG; ++i) w[i] = c[i];
  BEZIER_UNROLL(BEZIER_MAXDEG) for (k = 1; k <= BEZIER_MAXDEG; ++k) {
    BEZIER_UNROLL(BEZIER_MAXDEG) for (i = 0; i < BEZIER_MAXDEG; ++i) {
      if (k <= degree && i <= degree - k) w[i] += t * (w[i + 1] - w[i]);
    }
  }
  return w[0];
}


/**
 * Roots in [0, 1] of a polynomial in Bernstein form (as libxs_bezier_roots), in increasing order:
 * intervals are halved until their coefficients change sign at most once (or BEZIER_ISOLATE
 * levels), then Illinois refines the root in BEZIER_NSTEPS steps, and a secant on the values at
 * the ends of the final bracket gives the root (the least value is no measure of distance).
 * Depth-first, the lower half first: an interval is its index and level, and the upper halves
 * still to visit are a mask of their levels. Appends to out from n on (BEZIER_MAXDEG in total),
 * and returns the count.
 */
inline int bezier_roots(const BEZIER_REAL* c, int degree, BEZIER_REAL* out, int n)
{
  BEZIER_REAL w[BEZIER_MAXDEG + 1];
  int code = 0, pend = 0, active = 1, i, it; /* code: index | level << 24 */
  while (0 != active) {
    const int level = code >> 24, index = code & 0xFFFFFF;
    const BEZIER_REAL size = (BEZIER_REAL)1 / (BEZIER_REAL)(1 << level), a = (BEZIER_REAL)index * size;
    int var = 0, s = 0, descend = 0;
    BEZIER_UNROLL(BEZIER_MAXDEG + 1) for (i = 0; i <= BEZIER_MAXDEG; ++i) w[i] = c[i];
    bezier_segment(w, degree, a, a + size);
    BEZIER_UNROLL(BEZIER_MAXDEG + 1) for (i = 0; i <= BEZIER_MAXDEG; ++i) { /* sign changes */
      const int si = ((BEZIER_REAL)0 < w[i] ? 1 : ((BEZIER_REAL)0 > w[i] ? -1 : 0));
      if (i <= degree && 0 != si) {
        if (0 != s && si != s) ++var;
        s = si;
      }
    }
    if (0 != var && n < BEZIER_MAXDEG) {
      if (1 == var || BEZIER_ISOLATE <= level) { /* Illinois (regula falsi) on the interval's polynomial */
        BEZIER_REAL x0 = 0, x1 = 1, f0 = w[0], f1 = 0, g0 = w[0], g1 = 0, x; /* g: values at the ends, not scaled */
        int side = 0; /* end kept last time: halves its value when kept again */
        BEZIER_UNROLL(BEZIER_MAXDEG + 1) for (i = 0; i <= BEZIER_MAXDEG; ++i) { /* w[degree]: no indirect access */
          if (i == degree) f1 = g1 = w[i];
        }
        if ((BEZIER_REAL)0 < f0 * f1) f1 = -f0; /* no sign change at the ends (several roots): bisection-like */
        UNROLL_FORCE(1) for (it = 0; it < BEZIER_NSTEPS; ++it) { /* fixed count: an early exit was miscompiled */
          if (BEZIER_ROOTTOL < x1 - x0 && (BEZIER_REAL)0 != f0 - f1) {
            const BEZIER_REAL xs = x1 - f1 * (x1 - x0) / (f1 - f0);
            const BEZIER_REAL xm = (x0 < xs && xs < x1) ? xs : (BEZIER_REAL)0.5 * (x0 + x1);
            const BEZIER_REAL fm = bezier_value(w, degree, xm);
            if ((BEZIER_REAL)0 < fm * f0) {
              x0 = xm;
              f0 = g0 = fm;
              if (1 == side) f1 *= (BEZIER_REAL)0.5;
              side = 1;
            }
            else if ((BEZIER_REAL)0 != fm) {
              x1 = xm;
              f1 = g1 = fm;
              if (-1 == side) f0 *= (BEZIER_REAL)0.5;
              side = -1;
            }
            else x0 = x1 = xm; /* exact root */
          }
        }
        x = ((BEZIER_REAL)0 > g0 * g1 ? x0 - g0 * (x1 - x0) / (g1 - g0) : (fabs(g0) <= fabs(g1) ? x0 : x1));
        x = a + size * x;
        BEZIER_UNROLL(BEZIER_MAXDEG) for (i = 0; i < BEZIER_MAXDEG; ++i) {
          if (i == n) out[i] = x;
        }
        ++n;
      }
      else { /* the lower half next, the upper one waits */
        pend |= 1 << level;
        code = (2 * index) | ((level + 1) << 24);
        descend = 1;
      }
    }
    if (0 == descend) { /* the upper half of the deepest waiting level */
      if (0 != pend) {
        int top = 0, l;
        UNROLL_AUTO for (l = 0; l <= BEZIER_ISOLATE; ++l) {
          if (0 != ((pend >> l) & 1)) top = l;
        }
        pend &= ~(1 << top);
        code = (2 * (index >> (level - top)) + 1) | ((top + 1) << 24);
      }
      else active = 0;
    }
  }
  return n;
}

#endif /*LIBXSTREAM_OPENCL_BEZIER_H*/
