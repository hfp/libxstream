/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Cases to replay: a text file of the patches (written once) and of the failing pixels (or of all),
 * each with its ray, the reference and the device result, and the candidates the kernel tried. */
#include "raycasting.h"
#include <string.h>

#define RAYCASTING_CASES_WORD 64


static int raycasting_cases_grow(void** data, int* capacity, int size, int count, size_t typesize);
static int raycasting_cases_grow(void** data, int* capacity, int size, int count, size_t typesize)
{
  int result = EXIT_SUCCESS;
  if (*capacity < size + count) {
    const int n = LIBXS_MAX(2 * *capacity, size + count);
    void* const p = realloc(*data, typesize * n);
    if (NULL != p) {
      *data = p;
      *capacity = n;
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


int raycasting_cases_kind(double t, double tref)
{
  return ((0 > t && 0 <= tref) ? 0
          : ((0 <= t && 0 > tref) ? 1 : ((0 <= t && 0 <= tref && fabs(t - tref) > 1E-3 * tref) ? 2 : -1)));
}


int raycasting_cases_open(raycasting_cases_t* cases, const char filename[], const char scene[], const double reparam[2],
  int all)
{
  int result = ((NULL != cases && NULL != filename && NULL != scene) ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS == result) {
    memset(cases, 0, sizeof(*cases));
    cases->all = all;
    cases->file = fopen(filename, "w");
    if (NULL != cases->file) {
      fprintf(cases->file, "# raycasting cases of %s, reparametrized by %g %g\n", scene, reparam[0], reparam[1]);
      fprintf(cases->file, "# patch index degree_u degree_v, then the homogeneous control points (u fastest)\n");
      fprintf(cases->file, "# case kind (-1: agrees, 0: missed, 1: false, 2: other) frame x y patch device_patch t_ref t_device\n");
      fprintf(cases->file, "#   tol t_min eye[3] dir[3] ncandidates, then u0 u1 v0 v1 of every candidate\n");
      if (0 != all) fprintf(cases->file, "# all pixels: a case per patch among the candidates of the pixel's tile\n");
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


/* Writes the case of a pixel for one patch: the patch (once), the ray, and the patch's candidates in the tile. */
static int raycasting_cases_write(raycasting_cases_t* cases, const raycasting_scene_t* scene, const raycasting_bins_t* bins,
  const float frame[], int f, int x, int y, int width, int height, int kind, int patch, const float dev[], const float exp[]);
static int raycasting_cases_write(raycasting_cases_t* cases, const raycasting_scene_t* scene, const raycasting_bins_t* bins,
  const float frame[], int f, int x, int y, int width, int height, int kind, int patch, const float dev[], const float exp[])
{
  const int t = (y / bins->tile) * bins->ntiles_x + x / bins->tile;
  const int* const p = scene->patches + RAYCASTING_PATCH * patch;
  int result = EXIT_SUCCESS, ncand = 0, k, q;
  float eye[3], dir[3];
  if (0 == cases->written[patch]) {
    const int n = RAYCASTING_POINT * (p[1] + 1) * (p[2] + 1);
    fprintf(cases->file, "patch %i %i %i", patch, p[1], p[2]);
    for (q = 0; q < n; ++q) fprintf(cases->file, " %.9g", scene->points[RAYCASTING_POINT * p[0] + q]);
    fprintf(cases->file, "\n");
    cases->written[patch] = 1;
  }
  for (k = bins->offset[t * bins->nversions]; k < bins->offset[(t + 1) * bins->nversions]; ++k) {
    if (patch == bins->patch[bins->items[k]]) ++ncand;
  }
  raycasting_cpu_ray(eye, dir, frame, x, y, width, height);
  fprintf(cases->file, "case %i %i %i %i %i %i %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %i", kind, f, x, y, patch,
    (int)dev[2], exp[0], dev[0], frame[12], frame[13], eye[0], eye[1], eye[2], dir[0], dir[1], dir[2], ncand);
  for (k = bins->offset[t * bins->nversions]; k < bins->offset[(t + 1) * bins->nversions]; ++k) {
    const int cand = bins->items[k];
    if (patch == bins->patch[cand]) {
      for (q = 0; q < RAYCASTING_DOMAIN; ++q) fprintf(cases->file, " %.9g", bins->domain[RAYCASTING_DOMAIN * cand + q]);
    }
  }
  if (0 > fprintf(cases->file, "\n")) result = EXIT_FAILURE;
  ++cases->ncases;
  return result;
}


int raycasting_cases_harvest(raycasting_cases_t* cases, const raycasting_scene_t* scene, const raycasting_bins_t* bins,
  const float frame[], int f, int width, int height, const float info[], const float ref[])
{
  int result = ((NULL != cases && NULL != cases->file) ? EXIT_SUCCESS : EXIT_FAILURE), i, k;
  if (EXIT_SUCCESS == result && NULL == cases->written) {
    cases->written = (char*)calloc(LIBXS_MAX(scene->npatches, 1), 1);
    cases->seen = (int*)malloc(sizeof(int) * LIBXS_MAX(scene->npatches, 1));
    if (NULL != cases->seen) for (i = 0; i < scene->npatches; ++i) cases->seen[i] = -1;
    if (NULL == cases->written || NULL == cases->seen) result = EXIT_FAILURE;
  }
  for (i = 0; i < width * height && EXIT_SUCCESS == result; ++i) {
    const float* const dev = info + RAYCASTING_INFO * i;
    const float* const exp = ref + RAYCASTING_INFO * i;
    const int kind = raycasting_cases_kind(dev[0], exp[0]), x = i % width, y = i / width;
    if (0 != cases->all) { /* every patch among the tile's candidates, each once per pixel */
      const int t = (y / bins->tile) * bins->ntiles_x + x / bins->tile, stamp = f * width * height + i;
      for (k = bins->offset[t * bins->nversions]; k < bins->offset[(t + 1) * bins->nversions] && EXIT_SUCCESS == result; ++k) {
        const int patch = bins->patch[bins->items[k]];
        if (stamp != cases->seen[patch]) {
          cases->seen[patch] = stamp;
          result = raycasting_cases_write(cases, scene, bins, frame, f, x, y, width, height, kind, patch, dev, exp);
        }
      }
    }
    else {
      const int patch = (1 == kind ? (int)dev[2] : (int)exp[2]);
      if (0 <= kind && 0 <= patch && patch < scene->npatches) {
        result = raycasting_cases_write(cases, scene, bins, frame, f, x, y, width, height, kind, patch, dev, exp);
      }
    }
  }
  return result;
}


/* Reads a patch (after the word "patch"); the patches it is read into keep the order of the file. */
static int raycasting_cases_patch(raycasting_cases_t* cases, FILE* file);
static int raycasting_cases_patch(raycasting_cases_t* cases, FILE* file)
{
  raycasting_scene_t* const scene = &cases->scene;
  int index = -1, pu = 0, pv = 0, n = 0, q;
  int result = ((3 == fscanf(file, "%i %i %i", &index, &pu, &pv) && 0 <= index && 1 <= pu && RAYCASTING_DEGLIMIT >= pu
                  && 1 <= pv && RAYCASTING_DEGLIMIT >= pv) ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS == result) {
    n = (pu + 1) * (pv + 1);
    result = raycasting_cases_grow((void**)&scene->points, &scene->maxpoints, RAYCASTING_POINT * scene->npoints,
      RAYCASTING_POINT * n, sizeof(float));
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_cases_grow(
      (void**)&scene->patches, &scene->maxpatches, RAYCASTING_PATCH * scene->npatches, RAYCASTING_PATCH, sizeof(int));
  }
  if (EXIT_SUCCESS == result && cases->nmap <= index) {
    const int nmap = cases->nmap;
    result = raycasting_cases_grow((void**)&cases->map, &cases->nmap, nmap, index + 1 - nmap, sizeof(int));
    for (q = nmap; q < cases->nmap && EXIT_SUCCESS == result; ++q) cases->map[q] = -1;
  }
  for (q = 0; q < RAYCASTING_POINT * n && EXIT_SUCCESS == result; ++q) {
    if (1 != fscanf(file, "%f", scene->points + RAYCASTING_POINT * scene->npoints + q)) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    int* const patch = scene->patches + RAYCASTING_PATCH * scene->npatches;
    patch[0] = scene->npoints;
    patch[1] = pu;
    patch[2] = pv;
    patch[3] = 0;
    cases->map[index] = scene->npatches++;
    scene->npoints += n;
  }
  return result;
}


/* Reads a case (after the word "case"); its patch must have been read before. */
static int raycasting_cases_case(raycasting_cases_t* cases, FILE* file);
static int raycasting_cases_case(raycasting_cases_t* cases, FILE* file)
{
  raycasting_case_t c;
  int result = EXIT_SUCCESS, q;
  memset(&c, 0, sizeof(c));
  if (6 != fscanf(file, "%i %i %i %i %i %i", &c.kind, &c.frame, &c.x, &c.y, &c.patch, &c.devpatch)
      || 4 != fscanf(file, "%f %f %f %f", &c.tref, &c.tdev, &c.tol, &c.tmin)
      || 6 != fscanf(file, "%f %f %f %f %f %f", c.eye, c.eye + 1, c.eye + 2, c.dir, c.dir + 1, c.dir + 2)
      || 1 != fscanf(file, "%i", &c.ncand) || 0 > c.ncand || 0 > c.patch || cases->nmap <= c.patch
      || 0 > cases->map[c.patch])
  {
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    c.patch = cases->map[c.patch];
    c.cand = cases->ndomain / RAYCASTING_DOMAIN;
    result = raycasting_cases_grow(
      (void**)&cases->domain, &cases->maxdomain, cases->ndomain, RAYCASTING_DOMAIN * c.ncand, sizeof(float));
  }
  for (q = 0; q < RAYCASTING_DOMAIN * c.ncand && EXIT_SUCCESS == result; ++q) {
    if (1 != fscanf(file, "%f", cases->domain + cases->ndomain + q)) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_cases_grow((void**)&cases->cases, &cases->maxcases, cases->ncases, 1, sizeof(raycasting_case_t));
  }
  if (EXIT_SUCCESS == result) {
    cases->ndomain += RAYCASTING_DOMAIN * c.ncand;
    cases->cases[cases->ncases++] = c;
  }
  return result;
}


int raycasting_cases_read(raycasting_cases_t* cases, const char filename[])
{
  FILE* const file = (NULL != filename ? fopen(filename, "r") : NULL);
  char word[RAYCASTING_CASES_WORD];
  int result = ((NULL != cases && NULL != file) ? EXIT_SUCCESS : EXIT_FAILURE), c;
  if (NULL != cases) memset(cases, 0, sizeof(*cases));
  while (EXIT_SUCCESS == result && 1 == fscanf(file, "%63s", word)) {
    if ('#' == word[0]) { /* comment until the end of the line */
      c = fgetc(file);
      while (EOF != c && '\n' != c) c = fgetc(file);
    }
    else if (0 == strcmp("patch", word)) result = raycasting_cases_patch(cases, file);
    else if (0 == strcmp("case", word)) result = raycasting_cases_case(cases, file);
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS != result) fprintf(stderr, "ERROR: cannot read the cases of \"%s\"\n", NULL != filename ? filename : "");
  if (NULL != file) fclose(file);
  return result;
}


void raycasting_cases_release(raycasting_cases_t* cases)
{
  if (NULL != cases) {
    if (NULL != cases->file) fclose(cases->file);
    free(cases->written);
    free(cases->seen);
    raycasting_scene_release(&cases->scene);
    free(cases->cases);
    free(cases->domain);
    free(cases->map);
    memset(cases, 0, sizeof(*cases));
  }
}
