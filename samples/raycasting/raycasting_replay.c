/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Replays harvested cases (RAYCASTING_HARVEST) on the host: every solver intersects the ray of a case
 * with its patch, and solves the case if it agrees with the reference (the same t, or none if false). */
#include "raycasting.h"
#include <string.h>

/* kinds of a case: missed, false, other */
#define RAYCASTING_REPLAY_KINDS 3
/* solvers: the kernel's Newton from the candidates it tried, subdivision, and Newton from the exact parameters */
#define RAYCASTING_REPLAY_SOLVERS 3


int main(int argc, char* argv[])
{
  const char* const filename = (1 < argc ? argv[1] : "raycasting.cases");
  const char* const names[RAYCASTING_REPLAY_SOLVERS] = {"newton (kernel)", "subdivision", "newton (exact start)"};
  const char* const units[RAYCASTING_REPLAY_SOLVERS] = {"steps", "nodes", "steps"};
  int count[RAYCASTING_REPLAY_KINDS], solved[RAYCASTING_REPLAY_SOLVERS][RAYCASTING_REPLAY_KINDS];
  double work[RAYCASTING_REPLAY_SOLVERS];
  raycasting_cases_t cases;
  int result = raycasting_cases_read(&cases, filename), unbinned = 0, i, k, s;
  memset(count, 0, sizeof(count));
  memset(solved, 0, sizeof(solved));
  memset(work, 0, sizeof(work));
  for (i = 0; i < cases.ncases && EXIT_SUCCESS == result; ++i) {
    const raycasting_case_t* const c = cases.cases + i;
    if (0 <= c->kind && RAYCASTING_REPLAY_KINDS > c->kind) {
      const int* const p = cases.scene.patches + RAYCASTING_PATCH * c->patch;
      const float* const points = cases.scene.points + RAYCASTING_POINT * p[0];
      const double tref = (1 == c->kind ? -1.0 : c->tref); /* false: the patch has no intersection */
      double t[RAYCASTING_REPLAY_SOLVERS], uv[2] = {0.5, 0.5};
      float start[RAYCASTING_DOMAIN];
      int n[RAYCASTING_REPLAY_SOLVERS];
      t[0] = raycasting_cpu_newton(c->eye, c->dir, c->tol, c->tmin, points, p[1], p[2],
        cases.domain + RAYCASTING_DOMAIN * c->cand, c->ncand, n + 0);
      t[1] = raycasting_ref_intersect(c->eye, c->dir, c->tol, c->tmin, points, p[1], p[2], uv, n + 1);
      start[0] = start[1] = (float)uv[0]; /* a candidate of a single point: its center */
      start[2] = start[3] = (float)uv[1];
      t[2] = raycasting_cpu_newton(c->eye, c->dir, c->tol, c->tmin, points, p[1], p[2], start, 1, n + 2);
      for (s = 0; s < RAYCASTING_REPLAY_SOLVERS; ++s) {
        if (0 > raycasting_cases_kind(t[s], tref)) ++solved[s][c->kind];
        work[s] += n[s];
      }
      if (0 == c->ncand) ++unbinned;
      ++count[c->kind];
    }
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    const double ncases = LIBXS_MAX(cases.ncases, 1);
    printf("replay: %s: %i cases (missed %i, false %i, other %i), %i without candidates\n", filename, cases.ncases,
      count[0], count[1], count[2], unbinned);
    for (s = 0; s < RAYCASTING_REPLAY_SOLVERS; ++s) {
      int total = 0;
      for (k = 0; k < RAYCASTING_REPLAY_KINDS; ++k) total += solved[s][k];
      printf("%s: solved %.2f%% (missed %.2f%%, false %.2f%%, other %.2f%%) %s/case=%.1f\n", names[s],
        100.0 * total / ncases, 100.0 * solved[s][0] / LIBXS_MAX(count[0], 1),
        100.0 * solved[s][1] / LIBXS_MAX(count[1], 1), 100.0 * solved[s][2] / LIBXS_MAX(count[2], 1), units[s],
        work[s] / ncases);
    }
  }
  raycasting_cases_release(&cases);
  if (EXIT_SUCCESS != result) fprintf(stderr, "ERROR: replay failed\n");
  return (EXIT_SUCCESS == result ? EXIT_SUCCESS : EXIT_FAILURE);
}
