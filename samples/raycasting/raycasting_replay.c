/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Replays harvested cases (RAYCASTING_HARVEST) on the host, pixel by pixel: every solver intersects the ray of a
 * pixel with the patches of its cases (one case per pixel, or one per patch of the tile), and solves the pixel if
 * the nearest intersection agrees with the reference (the same t, or none). */
#include "raycasting.h"
#include <libxs/libxs_timer.h>
#include <string.h>

/* kinds of a pixel (device against the reference): agrees, missed, false, other */
#define RAYCASTING_REPLAY_KINDS 4
/**
 * Solvers: the kernel's Newton from the candidates it tried, subdivision, Newton from the exact
 * parameters, Branin, Branin along the best of RAYCASTING_REPLAY_PLANES planes (oracle), and the
 * kernel's certified solver.
 */
#define RAYCASTING_REPLAY_SOLVERS 6
#define RAYCASTING_REPLAY_PLANES 8


static int raycasting_replay_less(const void* a, const void* b);
static int raycasting_replay_less(const void* a, const void* b)
{
  const int x = *(const int*)a, y = *(const int*)b;
  return (x < y ? -1 : (x > y ? 1 : 0));
}


int main(int argc, char* argv[])
{
  const char* const filename = (1 < argc ? argv[1] : "raycasting.cases");
  const double h = (2 < argc ? atof(argv[2]) : 0.05); /* Branin: length of a step (parameter) */
  const char* const which = (3 < argc ? argv[3] : "0,1,2,3,4,5"); /* solvers to run */
  const char* const names[RAYCASTING_REPLAY_SOLVERS] = {
    "newton (kernel)", "subdivision", "newton (exact start)", "branin (candidates)", "branin (best plane)", "certified"};
  const char* const units[RAYCASTING_REPLAY_SOLVERS] = {"evals", "nodes", "evals", "evals", "evals", "evals"};
  const char* const kinds[RAYCASTING_REPLAY_KINDS] = {"agrees", "missed", "false", "other"};
  int count[RAYCASTING_REPLAY_KINDS], solved[RAYCASTING_REPLAY_SOLVERS][RAYCASTING_REPLAY_KINDS];
  int run[RAYCASTING_REPLAY_SOLVERS];
  double work[RAYCASTING_REPLAY_SOLVERS], seconds[RAYCASTING_REPLAY_SOLVERS], pieces = 0, unresolved = 0;
  raycasting_cases_t cases;
  float* nets = NULL;
  int* pixwork[RAYCASTING_REPLAY_SOLVERS]; /* work of every pixel, for its distribution */
  int result = raycasting_cases_read(&cases, filename), npixels = 0, ncases = 0, maxnets = 0, i = 0, k, s;
  memset(count, 0, sizeof(count));
  memset(solved, 0, sizeof(solved));
  memset(work, 0, sizeof(work));
  memset(seconds, 0, sizeof(seconds));
  for (s = 0; s < RAYCASTING_REPLAY_SOLVERS; ++s) {
    const char* const c = strchr(which, '0' + s);
    run[s] = (NULL != c && (c == which || ',' == c[-1]) && (',' == c[1] || '\0' == c[1]));
    pixwork[s] = (int*)malloc(sizeof(int) * LIBXS_MAX(cases.ncases, 1)); /* pixels do not outnumber cases */
    if (NULL == pixwork[s]) result = EXIT_FAILURE;
  }
  while (i < cases.ncases && EXIT_SUCCESS == result) { /* a pixel: its cases follow each other */
    const raycasting_case_t* const c0 = cases.cases + i;
    double t[RAYCASTING_REPLAY_SOLVERS];
    int j = i;
    for (s = 0; s < RAYCASTING_REPLAY_SOLVERS; ++s) {
      t[s] = -1;
      pixwork[s][npixels] = 0;
    }
    if (-1 > c0->kind || RAYCASTING_REPLAY_KINDS - 1 <= c0->kind) result = EXIT_FAILURE;
    for (; j < cases.ncases && EXIT_SUCCESS == result && cases.cases[j].frame == c0->frame && cases.cases[j].x == c0->x
           && cases.cases[j].y == c0->y;
         ++j)
    {
      const raycasting_case_t* const c = cases.cases + j;
      const int* const p = cases.scene.patches + RAYCASTING_PATCH * c->patch;
      const float* const points = cases.scene.points + RAYCASTING_POINT * p[0];
      const float* const domain = cases.domain + RAYCASTING_DOMAIN * c->cand;
      const int size = RAYCASTING_NETSIZE(p[1], p[2]);
      double tc[RAYCASTING_REPLAY_SOLVERS], uv[2] = {0.5, 0.5};
      int nc[RAYCASTING_REPLAY_SOLVERS];
      for (s = 0; s < RAYCASTING_REPLAY_SOLVERS; ++s) {
        libxs_timer_tick_t start = libxs_timer_tick();
        tc[s] = -1;
        nc[s] = 0;
        if (0 == s && 0 != run[s]) {
          tc[s] = raycasting_cpu_solve(0, 0, NULL, c->eye, c->dir, c->tol, c->tmin, points, p[1], p[2], domain, c->ncand, nc + s);
        }
        else if ((1 == s || 2 == s) && (0 != run[1] || 0 != run[2])) {
          if (1 == s) tc[s] = raycasting_ref_intersect(c->eye, c->dir, c->tol, c->tmin, points, p[1], p[2], uv, nc + s);
          else if (0 != run[2]) { /* a candidate of a single point: its center */
            float single[RAYCASTING_DOMAIN];
            single[0] = single[1] = (float)uv[0];
            single[2] = single[3] = (float)uv[1];
            tc[s] = raycasting_cpu_solve(0, 0, NULL, c->eye, c->dir, c->tol, c->tmin, points, p[1], p[2], single, 1, nc + s);
          }
        }
        else if ((3 == s || 4 == s) && (0 != run[3] || 0 != run[4])) {
          if (3 == s) {
            tc[s] = raycasting_cpu_solve(1, (float)h, NULL, c->eye, c->dir, c->tol, c->tmin, points, p[1], p[2], domain,
              c->ncand, nc + s);
          }
          else if (0 != run[4]) { /* oracle: Branin's plane, or any plane of the pencil that agrees */
            int q;
            tc[s] = tc[3];
            nc[s] = nc[3];
            for (q = 0; q < RAYCASTING_REPLAY_PLANES; ++q) {
              const double angle = 3.14159265358979323846 * q / RAYCASTING_REPLAY_PLANES;
              float e[2], tq;
              int nq = 0;
              e[0] = (float)cos(angle);
              e[1] = (float)sin(angle);
              tq = raycasting_cpu_solve(1, (float)h, e, c->eye, c->dir, c->tol, c->tmin, points, p[1], p[2], domain,
                c->ncand, &nq);
              if (0 <= raycasting_cases_kind(tc[s], c0->tref) && 0 > raycasting_cases_kind(tq, c0->tref)) tc[s] = tq;
              nc[s] += nq;
            }
          }
        }
        else if (5 == s && 0 != run[s]) {
          int nodes = 0, nunres = 0;
          if (maxnets < size * c->ncand) { /* grows, never shrinks */
            free(nets);
            maxnets = size * c->ncand;
            nets = (float*)malloc(sizeof(float) * maxnets);
            if (NULL == nets) result = EXIT_FAILURE;
          }
          for (k = 0; k < c->ncand && EXIT_SUCCESS == result; ++k) {
            raycasting_net(nets + size * k, points, p[1], p[2], domain + RAYCASTING_DOMAIN * k, NULL);
          }
          if (EXIT_SUCCESS == result) { /* pruned by the nearest root of the pixel's other patches */
            tc[s] = raycasting_cpu_certified(c->eye, c->dir, c->tmin, nets, p[1], p[2], c->ncand, (float)t[s], nc + s,
              &nodes, &nunres);
          }
          pieces += nodes;
          unresolved += nunres;
          pixwork[s][npixels] += nodes;
        }
        seconds[s] += libxs_timer_duration(start, libxs_timer_tick());
        if (0 <= tc[s] && (0 > t[s] || tc[s] < t[s])) t[s] = tc[s];
        if (5 != s) pixwork[s][npixels] += nc[s];
        work[s] += nc[s];
      }
      ++ncases;
    }
    if (EXIT_SUCCESS == result) {
      for (s = 0; s < RAYCASTING_REPLAY_SOLVERS; ++s) {
        if (0 > raycasting_cases_kind(t[s], c0->tref)) ++solved[s][c0->kind + 1];
      }
      ++count[c0->kind + 1];
      ++npixels;
    }
    i = j;
  }
  if (EXIT_SUCCESS == result) {
    const double np = LIBXS_MAX(npixels, 1);
    printf("replay: %s (branin step %g): %i pixels (", filename, h, npixels);
    for (k = 0; k < RAYCASTING_REPLAY_KINDS; ++k) printf("%s%s %i", 0 < k ? ", " : "", kinds[k], count[k]);
    printf("), %i cases\n", ncases);
    for (s = 0; s < RAYCASTING_REPLAY_SOLVERS; ++s) {
      if (0 != run[s]) {
        int total = 0, sep = 0;
        for (k = 0; k < RAYCASTING_REPLAY_KINDS; ++k) total += solved[s][k];
        printf("%s: solved %.3f%% (", names[s], 100.0 * total / np);
        for (k = 0; k < RAYCASTING_REPLAY_KINDS; ++k) {
          if (0 < count[k]) {
            printf("%s%s %.3f%%", 0 != sep ? ", " : "", kinds[k], 100.0 * solved[s][k] / count[k]);
            sep = 1;
          }
        }
        printf(") %s/pixel=%.1f us/pixel=%.2f", units[s], work[s] / np, 1E6 * seconds[s] / np);
        if (5 == s) printf(" pieces/pixel=%.1f unresolved/pixel=%.3f", pieces / np, unresolved / np);
        if (0 < npixels) { /* distribution of the work (pieces for the certified solver) */
          qsort(pixwork[s], npixels, sizeof(int), raycasting_replay_less);
          printf(" (%s p50=%i p99=%i max=%i)", 5 == s ? "pieces" : units[s], pixwork[s][npixels / 2],
            pixwork[s][(int)(0.99 * npixels)], pixwork[s][npixels - 1]);
        }
        printf("\n");
      }
    }
  }
  free(nets);
  for (s = 0; s < RAYCASTING_REPLAY_SOLVERS; ++s) free(pixwork[s]);
  raycasting_cases_release(&cases);
  if (EXIT_SUCCESS != result) fprintf(stderr, "ERROR: replay failed\n");
  return (EXIT_SUCCESS == result ? EXIT_SUCCESS : EXIT_FAILURE);
}
