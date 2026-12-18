/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/

/**
 * The roots of a polynomial in Bernstein form (opencl/libxstream_bezier.h) through
 * the host shim, in single precision: roots next to an end, roots beside a cluster
 * of others just outside [0, 1] (badly scaled brackets), polynomials after Rump
 * whose values cancel to noise around a root at a halving point, and Wilkinson's
 * polynomial of degree 20, whose rounding to single precision leaves 14 real roots
 * (the outer ones are checked). The coefficients of Rump and Wilkinson are the
 * correctly rounded values (double precision).
 */

#include <libxs/libxs_macros.h>
#include <math.h>
#include <stdio.h>

#include <libxstream/opencl/libxstream_cpu_begin.h>
#include "shim_bezier.h"
#include <libxstream/opencl/libxstream_cpu_end.h>

/* largest distance from the roots wanted, as measured with margin */
#define SHIM_TOL_LINEAR 1E-6
#define SHIM_TOL_SCALED 1E-5
#define SHIM_TOL_RUMP 1E-6
#define SHIM_TOL_WILKINSON 1E-3


static int shim_bezier_launch(const float* coef, int degree, float* roots)
{
  int count = 0;
  LIBXSTREAM_CPU_GRID(1, 1, 1);
  LIBXSTREAM_CPU_WORKITEM(0, 0, 0, 0, 0, 1, 1);
  shim_bezier_roots(coef, degree, roots, &count);
  return count;
}


/* Bernstein coefficients (degree nroots, single precision) of the product of (t - roots[k]) */
static void shim_bezier_from_roots(float coef[], const double roots[], int nroots)
{
  double c[21];
  int n, j;
  c[0] = 1;
  for (n = 0; n < nroots; ++n) { /* times (1 - t) (-r) + t (1 - r) */
    const double l0 = -roots[n], l1 = 1 - roots[n];
    c[n + 1] = c[n] * l1;
    for (j = n; 0 < j; --j) c[j] = ((n + 1 - j) * c[j] * l0 + j * c[j - 1] * l1) / (n + 1);
    c[0] *= l0;
  }
  for (n = 0; n <= nroots; ++n) coef[n] = (float)c[n];
}


/* The roots of coef (degree) are want (nwant of them, within tol) */
static int shim_bezier_check(const char* name, const float* coef, int degree, const double want[], int nwant, double tol)
{
  float roots[20];
  const int n = shim_bezier_launch(coef, degree, roots);
  int result = EXIT_SUCCESS, i;
  if (n != nwant) {
    fprintf(stderr, "shim: bezier (%s): %i roots, expected %i\n", name, n, nwant);
    result = EXIT_FAILURE;
  }
  for (i = 0; i < n && EXIT_SUCCESS == result; ++i) {
    if (tol < fabs(roots[i] - want[i])) {
      fprintf(stderr, "shim: bezier (%s): root %i at %.9g, expected %.9g\n", name, i, roots[i], want[i]);
      result = EXIT_FAILURE;
    }
  }
  return result;
}


int main(void)
{
  static const double rump_half[] = {
    -1.2664507829602483e+38, -9.8508105412827352e+37, -7.0367943919768448e+37, -4.2224593547064855e+37,
    -1.4078054024913097e+37, 1.4071674916510479e+37, 4.2224593547049715e+37, 7.038070213656864e+37,
    9.8540000954951468e+37, 1.2670249027210264e+38
  };
  static const double rump_38[] = {
    -9.4989190165118667e+37, -6.6849028554027386e+37, -3.8705678097007682e+37, -1.0559138524261151e+37,
    1.759059043403082e+37, 4.5743509047707022e+37, 7.3899617586626441e+37, 1.0205891632066824e+38,
    1.3022140551973182e+38, 1.5838708545373669e+38
  };
  static const double rump_narrow[] = {
    -1.2370483732179178e+35, -9.6214879556095419e+34, -6.872491874860398e+34, -4.1234954899317257e+34,
    -1.3744988008234974e+34, 1.3744981924643112e+34, 4.1234954899317257e+34, 6.8724930915787707e+34,
    9.6214909974054705e+34, 1.2370489207411852e+35
  };
  static const double wilkinson[] = {
    8.7445753072965504e-09, -2.4289165329040658e-08, 5.7835723049815771e-08, -1.2069835416641299e-07,
    2.2396345167272908e-07, -3.7317943567254429e-07, 5.6229326967385456e-07, -7.699850397270919e-07,
    9.6161013746874175e-07, -1.0978024735498947e-06, 1.1471928790446529e-06, -1.0978024735498947e-06,
    9.6161013746874175e-07, -7.699850397270919e-07, 5.6229326967385456e-07, -3.7317943567254429e-07,
    2.2396345167272908e-07, -1.2069835416641299e-07, 5.7835723049815771e-08, -2.4289165329040658e-08,
    8.7445753072965504e-09
  };
  /* simple roots in [0, 1] (first), with the others just outside */
  static const double near0[] = {1E-5, -0.01, -0.02}, near1[] = {0.99999, 1.01, 1.02};
  static const double flat[] = {0.3, 5, 6, 7}, mixed[] = {0.7, -0.001, -0.002, -0.003, -0.004, -0.005};
  static const double mixed2[] = {0.2, 1.001, 1.002, 1.003, 1.004, 1.005};
  static const double tiny[] = {1.0 / 3, -1E-4, -2E-4, -3E-4, -4E-4, -5E-4, -6E-4};
  const double* const scaled[] = {near0, near1, flat, mixed, mixed2, tiny};
  const int nscaled[] = {3, 3, 4, 6, 6, 7};
  const char* const names[] = {"near 0", "near 1", "flat", "mixed", "mixed 2", "tiny"};
  const double* const rump[] = {rump_half, rump_38, rump_narrow};
  const double rumpw[] = {0.5, 0.375, 0.5};
  const float linear[] = {-0.3f, 0.7f};
  const double linearw = 0.3;
  float coef[21], roots[20];
  int result = shim_bezier_check("linear", linear, 1, &linearw, 1, SHIM_TOL_LINEAR), i, k, n;
  for (k = 0; k < 6 && EXIT_SUCCESS == result; ++k) {
    shim_bezier_from_roots(coef, scaled[k], nscaled[k]);
    result = shim_bezier_check(names[k], coef, nscaled[k], scaled[k], 1, SHIM_TOL_SCALED);
  }
  for (k = 0; k < 3 && EXIT_SUCCESS == result; ++k) {
    for (i = 0; i < 10; ++i) coef[i] = (float)rump[k][i];
    result = shim_bezier_check("Rump", coef, 9, rumpw + k, 1, SHIM_TOL_RUMP);
  }
  if (EXIT_SUCCESS == result) { /* Wilkinson: the four least and the four largest roots, nothing beyond the 14 real ones */
    for (i = 0; i < 21; ++i) coef[i] = (float)wilkinson[i];
    n = shim_bezier_launch(coef, 20, roots);
    if (n < 8 || 14 < n) {
      fprintf(stderr, "shim: bezier (Wilkinson): %i roots, expected 8 to 14\n", n);
      result = EXIT_FAILURE;
    }
    for (i = 0; i < 4 && EXIT_SUCCESS == result; ++i) {
      if (SHIM_TOL_WILKINSON < fabs(roots[i] - (i + 1) / 21.0) || SHIM_TOL_WILKINSON < fabs(roots[n - 1 - i] - (20 - i) / 21.0)) {
        fprintf(stderr, "shim: bezier (Wilkinson): roots %i and %i at %.9g and %.9g\n", i, n - 1 - i, roots[i], roots[n - 1 - i]);
        result = EXIT_FAILURE;
      }
    }
  }
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
