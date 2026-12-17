/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Writes scenes of geometrically hard Bezier patches (Open Inventor): a grid of patches of one kind,
 * each varied by the seed and turned in space, such that the orbit of the camera sees all sides. */
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#define RAYCASTING_EVIL_MAXDEG 7
#define RAYCASTING_EVIL_GRID 3
#define RAYCASTING_EVIL_PI 3.14159265358979323846


typedef struct raycasting_evil_t {
  double p[(RAYCASTING_EVIL_MAXDEG + 1) * (RAYCASTING_EVIL_MAXDEG + 1)][4]; /* x, y, z (Cartesian), w */
  unsigned int state;
  int degree;
} raycasting_evil_t;


/* Uniform in [0, 1) by a linear congruential generator (the same sequence everywhere). */
static double raycasting_evil_rand(raycasting_evil_t* evil);
static double raycasting_evil_rand(raycasting_evil_t* evil)
{
  evil->state = evil->state * 1103515245u + 12345u;
  return (double)((evil->state >> 8) & 0xFFFFFF) / 16777216.0;
}


/**
 * Control points of one patch over [-0.5, 0.5]^2 (x, y), heights z, and weights:
 * fold: random heights up to the severity s, which folds the surface for oblique views.
 * pinch: one edge collapsed to a point, the opposite one narrowed by s (a degenerate Jacobian).
 * overlap: the rows go forward, back past the start, and forward again (several roots per ray).
 * layers: two sheets with the same random heights, apart by 10^(-1 - 4 s) (nearest of two roots).
 * weights: inner weights of 10^(3 s), which pull the surface toward their control points.
 * twist: the far edge turned by s * pi against the near one, the middle collapsing toward the axis.
 * Returns the number of sheets (layers: 2).
 */
static int raycasting_evil_patch(raycasting_evil_t* evil, const char kind[], double s, int sheet);
static int raycasting_evil_patch(raycasting_evil_t* evil, const char kind[], double s, int sheet)
{
  const int n = evil->degree;
  int result = 1, i, j;
  for (j = 0; j <= n; ++j) {
    for (i = 0; i <= n; ++i) {
      double* const q = evil->p[j * (n + 1) + i];
      const double u = (double)i / n - 0.5, v = (double)j / n - 0.5;
      q[0] = u;
      q[1] = v;
      q[2] = 0;
      q[3] = 1;
      if (0 == strcmp("fold", kind)) q[2] = s * (2 * raycasting_evil_rand(evil) - 1);
      else if (0 == strcmp("pinch", kind)) {
        const double z = 0.2 * (2 * raycasting_evil_rand(evil) - 1);
        q[0] = u * (1 - (double)j / n) * (1 - s); /* v = -0.5: narrowed by s, v = 0.5: a point */
        q[2] = (n != j ? z : 0);
      }
      else if (0 == strcmp("overlap", kind)) { /* x of the rows: forward, back past the start, forward */
        const double t = (double)j / n;
        q[1] = -0.5 + (t < 1.0 / 3 ? 3 * t : (t < 2.0 / 3 ? 1 - 3 * (1 + s) * (t - 1.0 / 3) : -s + 3 * (1 + s) * (t - 2.0 / 3)));
        q[2] = 0.3 * t + 0.05 * (2 * raycasting_evil_rand(evil) - 1);
      }
      else if (0 == strcmp("layers", kind)) {
        q[2] = 0.2 * sin(2 * RAYCASTING_EVIL_PI * (u + v)) + sheet * pow(10, -1 - 4 * s);
        result = 2;
      }
      else if (0 == strcmp("weights", kind)) {
        q[2] = 0.3 * (2 * raycasting_evil_rand(evil) - 1);
        if (0 < i && i < n && 0 < j && j < n) q[3] = pow(10, 3 * s * raycasting_evil_rand(evil));
      }
      else if (0 == strcmp("twist", kind)) {
        const double a = s * RAYCASTING_EVIL_PI * (v + 0.5);
        q[0] = u * cos(a);
        q[2] = u * sin(a);
      }
      else result = 0;
    }
  }
  return result;
}


/* Writes a patch turned by a random rotation and moved to (x, y). */
static void raycasting_evil_write(FILE* file, raycasting_evil_t* evil, double x, double y);
static void raycasting_evil_write(FILE* file, raycasting_evil_t* evil, double x, double y)
{
  const int n = evil->degree, npoints = (n + 1) * (n + 1);
  const double a = 2 * RAYCASTING_EVIL_PI * raycasting_evil_rand(evil), b = acos(2 * raycasting_evil_rand(evil) - 1);
  const double c = 2 * RAYCASTING_EVIL_PI * raycasting_evil_rand(evil);
  const double cc = cos(c), sc = sin(c);
  double ax[3];
  int k;
  ax[0] = sin(b) * cos(a);
  ax[1] = sin(b) * sin(a);
  ax[2] = cos(b);
  fprintf(file, "Separator {\n  Material { diffuseColor %.3f %.3f %.3f specularColor 0.5 0.5 0.5 shininess 0.3 }\n",
    0.3 + 0.6 * raycasting_evil_rand(evil), 0.3 + 0.6 * raycasting_evil_rand(evil), 0.3 + 0.6 * raycasting_evil_rand(evil));
  fprintf(file, "  Coordinate4 {\n    point [\n");
  for (k = 0; k < npoints; ++k) { /* Rodrigues' rotation about ax by c */
    const double* const q = evil->p[k];
    const double d = ax[0] * q[0] + ax[1] * q[1] + ax[2] * q[2];
    double r[3];
    r[0] = q[0] * cc + (ax[1] * q[2] - ax[2] * q[1]) * sc + ax[0] * d * (1 - cc) + x;
    r[1] = q[1] * cc + (ax[2] * q[0] - ax[0] * q[2]) * sc + ax[1] * d * (1 - cc) + y;
    r[2] = q[2] * cc + (ax[0] * q[1] - ax[1] * q[0]) * sc + ax[2] * d * (1 - cc);
    fprintf(file, "      %.9g %.9g %.9g %.9g%s\n", r[0] * q[3], r[1] * q[3], r[2] * q[3], q[3], k + 1 < npoints ? "," : "");
  }
  fprintf(file, "    ]\n  }\n  NurbsSurface {\n    numUControlPoints %i\n    numVControlPoints %i\n", n + 1, n + 1);
  fprintf(file, "    uKnotVector [");
  for (k = 0; k < 2 * (n + 1); ++k) fprintf(file, " %i%s", k <= n ? 0 : 1, k + 1 < 2 * (n + 1) ? "," : "");
  fprintf(file, " ]\n    vKnotVector [");
  for (k = 0; k < 2 * (n + 1); ++k) fprintf(file, " %i%s", k <= n ? 0 : 1, k + 1 < 2 * (n + 1) ? "," : "");
  fprintf(file, " ]\n  }\n}\n");
}


int main(int argc, char* argv[])
{
  const char* const kind = (1 < argc ? argv[1] : "fold");
  const unsigned int seed = (unsigned int)(2 < argc ? atoi(argv[2]) : 1);
  const double severity = (3 < argc ? atof(argv[3]) : 0.5);
  const int degree = (4 < argc ? atoi(argv[4]) : 3);
  int result = EXIT_SUCCESS, i, j, sheet, nsheets;
  raycasting_evil_t evil;
  memset(&evil, 0, sizeof(evil));
  evil.state = seed;
  evil.degree = degree;
  if (1 <= degree && RAYCASTING_EVIL_MAXDEG >= degree && 0 <= severity && 1 >= severity
      && 0 != raycasting_evil_patch(&evil, kind, severity, 0))
  {
    evil.state = seed; /* the probe above drew numbers */
    fprintf(stdout, "#Inventor V2.1 ascii\n\n# %s, seed %u, severity %g, degree %i (raycasting_evil)\n\n", kind, seed,
      severity, degree);
    for (j = 0; j < RAYCASTING_EVIL_GRID; ++j) {
      for (i = 0; i < RAYCASTING_EVIL_GRID; ++i) {
        const unsigned int state = evil.state;
        nsheets = 1;
        for (sheet = 0; sheet < nsheets; ++sheet) {
          evil.state = state; /* sheets share the random numbers, and the rotation */
          nsheets = raycasting_evil_patch(&evil, kind, severity, sheet);
          raycasting_evil_write(stdout, &evil, 1.6 * (i - 0.5 * (RAYCASTING_EVIL_GRID - 1)),
            1.6 * (j - 0.5 * (RAYCASTING_EVIL_GRID - 1)));
        }
      }
    }
  }
  else {
    fprintf(stderr, "Usage: %s [fold|pinch|overlap|layers|weights|twist [seed [severity (0..1) [degree (1..%i)]]]]\n",
      argv[0], RAYCASTING_EVIL_MAXDEG);
    result = EXIT_FAILURE;
  }
  return result;
}
