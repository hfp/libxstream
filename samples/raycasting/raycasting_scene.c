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
#include <libxs/libxs_math.h>
#include <string.h>
#include <ctype.h>

#define RAYCASTING_TOKEN 256
#define RAYCASTING_DEPTH 64
#define RAYCASTING_NAMES 64
/* knots closer than this (relative to the parameter range) are merged */
#define RAYCASTING_KNOTTOL 1E-9
/* largest number of control points of a candidate (sub-patch) */
#define RAYCASTING_HULL ((RAYCASTING_MAXDEG + 1) * (RAYCASTING_MAXDEG + 1))


typedef enum raycasting_node_t {
  raycasting_node_other,
  raycasting_node_separator,
  raycasting_node_coord3,
  raycasting_node_coord4,
  raycasting_node_material,
  raycasting_node_nurbs
} raycasting_node_t;

typedef struct raycasting_lexer_t {
  const char* text;
  size_t size, pos;
  char token[RAYCASTING_TOKEN];
  int kind, pending; /* kind: 0 (end), '{', '}', '[', ']', 'w' (word), or 's' (string) */
} raycasting_lexer_t;

typedef struct raycasting_frame_t {
  raycasting_node_t kind;
  int def, coord_start, coord_count, material;
} raycasting_frame_t;

typedef struct raycasting_name_t {
  char name[RAYCASTING_TOKEN];
  int material;
} raycasting_name_t;

typedef struct raycasting_array_t {
  double* data;
  int size, capacity;
} raycasting_array_t;

typedef struct raycasting_parser_t {
  raycasting_lexer_t lex;
  raycasting_frame_t stack[RAYCASTING_DEPTH];
  raycasting_name_t names[RAYCASTING_NAMES];
  raycasting_array_t values, pool, uknots, vknots;
  int depth, nnames, coord_start, coord_count, material, nu, nv;
  const double* reparam;
  int normalize, repair, nrepair, uniform[2]; /* uniform: clamped uniform knots in u and v */
} raycasting_parser_t;


/* Candidate on screen: its depth and pixel bounds. */
typedef struct raycasting_onscreen_t {
  double depth;
  int bounds[4], k;
} raycasting_onscreen_t;


static int raycasting_lex(raycasting_lexer_t* lex);
static int raycasting_lex(raycasting_lexer_t* lex)
{
  if (0 == lex->pending) {
    const char* const s = lex->text;
    size_t i = lex->pos;
    int n = 0;
    while (i < lex->size && (0 != isspace((unsigned char)s[i]) || ',' == s[i] || '#' == s[i] || '\0' == s[i])) {
      if ('#' == s[i]) {
        while (i < lex->size && '\n' != s[i]) ++i;
      }
      else ++i;
    }
    if (i >= lex->size) lex->kind = 0;
    else if ('{' == s[i] || '}' == s[i] || '[' == s[i] || ']' == s[i]) {
      lex->kind = s[i];
      ++i;
    }
    else if ('"' == s[i]) {
      lex->kind = 's';
      for (++i; i < lex->size && '"' != s[i]; ++i) {
        if ('\\' == s[i] && i + 1 < lex->size) ++i;
        if (n < RAYCASTING_TOKEN - 1) lex->token[n++] = s[i];
      }
      if (i < lex->size) ++i;
    }
    else {
      lex->kind = 'w';
      for (; i < lex->size && 0 == isspace((unsigned char)s[i]) && NULL == strchr(",{}[]\"#", s[i]); ++i) {
        if (n < RAYCASTING_TOKEN - 1) lex->token[n++] = s[i];
      }
    }
    lex->token[n] = '\0';
    lex->pos = i;
  }
  else lex->pending = 0;
  return lex->kind;
}


static int raycasting_array_push(raycasting_array_t* array, double value);
static int raycasting_array_push(raycasting_array_t* array, double value)
{
  int result = EXIT_SUCCESS;
  if (array->size == array->capacity) {
    const int capacity = LIBXS_MAX(2 * array->capacity, 64);
    double* const data = (double*)realloc(array->data, sizeof(double) * capacity);
    if (NULL != data) {
      array->data = data;
      array->capacity = capacity;
    }
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) array->data[array->size++] = value;
  return result;
}


/**
 * Reads a bracketed list, or else count numbers, into parser->values. A word that is not a finite
 * number fails, or with nnan given, counts into *nnan (e.g., "nan0x7ffffe00" exported into a knot vector).
 */
static int raycasting_values(raycasting_parser_t* parser, int count, int* nnan);
static int raycasting_values(raycasting_parser_t* parser, int count, int* nnan)
{
  raycasting_lexer_t* const lex = &parser->lex;
  int result = EXIT_SUCCESS, kind = raycasting_lex(lex), i = 0;
  char* end = NULL;
  parser->values.size = 0;
  if ('[' == kind) {
    for (kind = raycasting_lex(lex); 'w' == kind && EXIT_SUCCESS == result; kind = raycasting_lex(lex)) {
      const char* const word = lex->token + ('-' == lex->token[0] || '+' == lex->token[0] ? 1 : 0);
      const int finite = ('n' != tolower((unsigned char)word[0]) && 'i' != tolower((unsigned char)word[0]));
      result = raycasting_array_push(&parser->values, strtod(lex->token, &end));
      if (EXIT_SUCCESS == result && ('\0' != *end || 0 == finite)) { /* not a number, or NaN/Inf (by the word) */
        if (NULL != nnan) ++*nnan;
        else result = EXIT_FAILURE;
      }
    }
    if (']' != kind) result = EXIT_FAILURE;
  }
  else {
    for (; i < count && 'w' == kind && EXIT_SUCCESS == result; ++i) {
      result = raycasting_array_push(&parser->values, strtod(lex->token, &end));
      if (EXIT_SUCCESS == result && '\0' != *end) result = EXIT_FAILURE;
      if (i + 1 < count) kind = raycasting_lex(lex);
    }
    if (i < count) result = EXIT_FAILURE;
  }
  return result;
}


static int raycasting_grow(void** data, int* capacity, int size, int count, size_t typesize);
static int raycasting_grow(void** data, int* capacity, int size, int count, size_t typesize)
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


/* Default material of Open Inventor. */
static int raycasting_material(raycasting_scene_t* scene);
static int raycasting_material(raycasting_scene_t* scene)
{
  int result = raycasting_grow(
    (void**)&scene->materials, &scene->maxmaterials, scene->nmaterials * RAYCASTING_MATERIAL, RAYCASTING_MATERIAL,
    sizeof(float));
  if (EXIT_SUCCESS == result) {
    float* const m = scene->materials + scene->nmaterials * RAYCASTING_MATERIAL;
    m[0] = m[1] = m[2] = 0.2f;
    m[3] = m[4] = m[5] = 0.8f;
    m[6] = m[7] = m[8] = 0.0f;
    m[9] = 0.2f;
    result = scene->nmaterials++;
  }
  else result = -1;
  return result;
}


/* Appends patch (a, b) of a grid of Bezier patches; weights must be positive. */
static int raycasting_append(raycasting_scene_t* scene, const double* grid, int nu, int pu, int pv, int a, int b,
  int material, const double reparam[2], int normalize);
static int raycasting_append(raycasting_scene_t* scene, const double* grid, int nu, int pu, int pv, int a, int b,
  int material, const double reparam[2], int normalize)
{
  const int npoints = (pu + 1) * (pv + 1);
  double cu = reparam[0], cv = reparam[1];
  int result = EXIT_SUCCESS, valid = 1, i, j, c;
  for (j = 0; j <= pv; ++j) {
    for (i = 0; i <= pu; ++i) {
      if (0 >= grid[RAYCASTING_POINT * ((size_t)(b * pv + j) * nu + (a * pu + i)) + 3]) valid = 0;
    }
  }
  if (0 != valid && 0 != normalize) { /* Moebius: weights times cu^i cv^j, end weights agree (geometric mean) */
    double lu = 0, lv = 0;
#define RAYCASTING_W(I, J) grid[RAYCASTING_POINT * ((size_t)(b * pv + (J)) * nu + (a * pu + (I))) + 3]
    for (j = 0; j <= pv; ++j) lu += log(RAYCASTING_W(0, j) / RAYCASTING_W(pu, j));
    for (i = 0; i <= pu; ++i) lv += log(RAYCASTING_W(i, 0) / RAYCASTING_W(i, pv));
#undef RAYCASTING_W
    if (0 < pu) cu = exp(lu / ((pv + 1) * (double)pu));
    if (0 < pv) cv = exp(lv / ((pu + 1) * (double)pv));
  }
  if (0 != valid) {
    result = raycasting_grow((void**)&scene->points, &scene->maxpoints, RAYCASTING_POINT * scene->npoints,
      RAYCASTING_POINT * npoints, sizeof(float));
  }
  else fprintf(stderr, "WARN: patch skipped (weights must be positive)\n");
  if (EXIT_SUCCESS == result && 0 != valid) {
    result = raycasting_grow(
      (void**)&scene->patches, &scene->maxpatches, RAYCASTING_PATCH * scene->npatches, RAYCASTING_PATCH, sizeof(int));
  }
  if (EXIT_SUCCESS == result && 0 != valid) {
    int* const patch = scene->patches + RAYCASTING_PATCH * scene->npatches;
    float* const dst = scene->points + RAYCASTING_POINT * scene->npoints;
    for (j = 0; j <= pv; ++j) {
      for (i = 0; i <= pu; ++i) {
        const double* const src = grid + RAYCASTING_POINT * ((size_t)(b * pv + j) * nu + (a * pu + i));
        const double scale = pow(cu, i) * pow(cv, j);
        for (c = 0; c < RAYCASTING_POINT; ++c) dst[RAYCASTING_POINT * (j * (pu + 1) + i) + c] = (float)(scale * src[c]);
        for (c = 0; c < 3; ++c) {
          const float value = (float)(src[c] / src[3]);
          if (0 == scene->npatches && 0 == i && 0 == j) scene->lo[c] = scene->hi[c] = value;
          else {
            scene->lo[c] = LIBXS_MIN(scene->lo[c], value);
            scene->hi[c] = LIBXS_MAX(scene->hi[c], value);
          }
        }
      }
    }
    patch[0] = scene->npoints;
    patch[1] = pu;
    patch[2] = pv;
    patch[3] = material;
    scene->npoints += npoints;
    ++scene->npatches;
  }
  return result;
}


/* Swaps the fast and the slow index of a grid of points. */
static void raycasting_transpose(double* dst, const double* src, int nfast, int nslow);
static void raycasting_transpose(double* dst, const double* src, int nfast, int nslow)
{
  int i, j;
  for (j = 0; j < nslow; ++j) {
    for (i = 0; i < nfast; ++i) {
      memcpy(dst + RAYCASTING_POINT * ((size_t)i * nslow + j), src + RAYCASTING_POINT * ((size_t)j * nfast + i),
        sizeof(double) * RAYCASTING_POINT);
    }
  }
}


/* B-spline to Bezier along the slow index of a grid (n rows of m points each), into a new grid. */
static int raycasting_decompose(double** dst, int* nseg, const raycasting_array_t* knots, int uniform, const double* src, int n, int m);
static int raycasting_decompose(double** dst, int* nseg, const raycasting_array_t* knots, int uniform, const double* src, int n, int m)
{
  const double* const u = (0 == uniform ? knots->data : NULL); /* NULL: clamped uniform */
  const int p = knots->size - n - 1;
  const int dim = RAYCASTING_POINT * m;
  int result = libxs_bspline_bezier(NULL, nseg, u, knots->size, src, n, dim, RAYCASTING_KNOTTOL);
  *dst = NULL;
  if (EXIT_SUCCESS == result) {
    *dst = (double*)malloc(sizeof(double) * dim * (p * *nseg + 1));
    if (NULL != *dst) result = libxs_bspline_bezier(*dst, nseg, u, knots->size, src, n, dim, RAYCASTING_KNOTTOL);
    else result = EXIT_FAILURE;
  }
  return result;
}


/* Turns the current NURBS surface into Bezier patches (decomposed in v, then in u, homogeneous). */
static int raycasting_nurbs(raycasting_parser_t* parser, raycasting_scene_t* scene, const double reparam[2]);
static int raycasting_nurbs(raycasting_parser_t* parser, raycasting_scene_t* scene, const double reparam[2])
{
  const int nu = parser->nu, nv = parser->nv, pu = parser->uknots.size - nu - 1, pv = parser->vknots.size - nv - 1;
  double *vgrid = NULL, *tgrid = NULL, *ugrid = NULL;
  int result = EXIT_SUCCESS, valid = 0, su = 0, sv = 0, i, j;
  if (1 <= pu && RAYCASTING_MAXDEG >= pu && 1 <= pv && RAYCASTING_MAXDEG >= pv && 0 < nu && 0 < nv
      && parser->coord_count >= nu * nv)
  {
    const double* const src = parser->pool.data + RAYCASTING_POINT * (size_t)parser->coord_start;
    valid = (EXIT_SUCCESS == raycasting_decompose(&vgrid, &sv, &parser->vknots, parser->uniform[1], src, nv, nu) ? 1 : 0);
    if (0 != valid) {
      const int nv2 = pv * sv + 1;
      tgrid = (double*)malloc(sizeof(double) * RAYCASTING_POINT * nu * nv2);
      if (NULL != tgrid) {
        raycasting_transpose(tgrid, vgrid, nu, nv2); /* u becomes the slow index */
        valid = (EXIT_SUCCESS == raycasting_decompose(&ugrid, &su, &parser->uknots, parser->uniform[0], tgrid, nu, nv2) ? 1 : 0);
      }
      else result = EXIT_FAILURE;
      if (0 != valid && EXIT_SUCCESS == result) {
        const int nu2 = pu * su + 1;
        free(tgrid);
        tgrid = (double*)malloc(sizeof(double) * RAYCASTING_POINT * nu2 * nv2);
        if (NULL != tgrid) raycasting_transpose(tgrid, ugrid, nv2, nu2); /* back to u fastest */
        else result = EXIT_FAILURE;
        for (j = 0; j < sv && EXIT_SUCCESS == result; ++j) {
          for (i = 0; i < su && EXIT_SUCCESS == result; ++i) {
            result = raycasting_append(scene, tgrid, nu2, pu, pv, i, j, parser->material, reparam, parser->normalize);
          }
        }
      }
    }
  }
  if (EXIT_SUCCESS == result && 0 == valid) {
    fprintf(stderr, "WARN: NurbsSurface skipped (unclamped, degree, or control points)\n");
  }
  free(vgrid);
  free(tgrid);
  free(ugrid);
  return result;
}


static int raycasting_field(raycasting_parser_t* parser, raycasting_scene_t* scene, raycasting_node_t kind, const char name[]);
static int raycasting_field(raycasting_parser_t* parser, raycasting_scene_t* scene, raycasting_node_t kind, const char name[])
{
  int result = EXIT_SUCCESS, i, c;
  if ((raycasting_node_coord3 == kind || raycasting_node_coord4 == kind) && 0 == strcmp("point", name)) {
    const int dim = (raycasting_node_coord3 == kind ? 3 : 4);
    result = raycasting_values(parser, dim, NULL);
    if (EXIT_SUCCESS == result) {
      const int n = parser->values.size / dim;
      parser->coord_start = parser->pool.size / RAYCASTING_POINT;
      parser->coord_count = n;
      for (i = 0; i < n && EXIT_SUCCESS == result; ++i) { /* homogeneous as Coordinate4 holds them */
        const double* const v = parser->values.data + (size_t)dim * i;
        for (c = 0; c < 3 && EXIT_SUCCESS == result; ++c) result = raycasting_array_push(&parser->pool, v[c]);
        if (EXIT_SUCCESS == result) result = raycasting_array_push(&parser->pool, 4 == dim ? v[3] : 1.0);
      }
    }
  }
  else if (raycasting_node_material == kind) {
    float* const m = scene->materials + parser->material * RAYCASTING_MATERIAL;
    const char* const fields[] = {"ambientColor", "diffuseColor", "specularColor", "shininess"};
    for (i = 0; i < 4; ++i) {
      if (0 == strcmp(fields[i], name)) {
        const int n = (3 > i ? 3 : 1);
        result = raycasting_values(parser, n, NULL);
        for (c = 0; c < n && c < parser->values.size && EXIT_SUCCESS == result; ++c) {
          m[3 * i + c] = (float)parser->values.data[c];
        }
      }
    }
  }
  else if (raycasting_node_nurbs == kind) {
    if (0 == strcmp("numUControlPoints", name) || 0 == strcmp("numVControlPoints", name)) {
      result = raycasting_values(parser, 1, NULL);
      if (EXIT_SUCCESS == result) {
        if ('U' == name[3]) parser->nu = (int)parser->values.data[0];
        else parser->nv = (int)parser->values.data[0];
      }
    }
    else if (0 == strcmp("uKnotVector", name) || 0 == strcmp("vKnotVector", name)) {
      raycasting_array_t* const knots = ('u' == name[0] ? &parser->uknots : &parser->vknots);
      const int axis = ('u' == name[0] ? 0 : 1);
      int nnan = 0;
      result = raycasting_values(parser, 1, &nnan);
      knots->size = 0;
      parser->uniform[axis] = 0;
      if (0 == nnan || (0 != parser->repair && parser->values.size == nnan)) {
        const double* const k = parser->values.data;
        const int n = parser->values.size;
        int descending = (0 != parser->repair && 0 == nnan && 1 < n && k[n - 1] < k[0]);
        for (i = 1; i < n && 0 != descending; ++i) descending = (k[i] <= k[i - 1]);
        for (i = 0; i < n && EXIT_SUCCESS == result; ++i) { /* descending: mirrored (exact if symmetric) */
          result = raycasting_array_push(knots, 0 != descending ? (k[0] + k[n - 1] - k[i]) : (0 == nnan ? k[i] : 0));
        }
        if (0 != nnan) parser->uniform[axis] = 1; /* no number at all: clamped uniform */
        if (0 != nnan || 0 != descending) ++parser->nrepair;
      } /* else: no knots, the surface is skipped */
    }
  }
  return result;
}


static int raycasting_node(raycasting_parser_t* parser, raycasting_scene_t* scene, const char name[], int def);
static int raycasting_node(raycasting_parser_t* parser, raycasting_scene_t* scene, const char name[], int def)
{
  int result = (RAYCASTING_DEPTH > parser->depth ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS == result) {
    raycasting_frame_t* const frame = parser->stack + parser->depth++;
    frame->kind = raycasting_node_other;
    frame->def = def;
    frame->coord_start = parser->coord_start;
    frame->coord_count = parser->coord_count;
    frame->material = parser->material;
    if (0 == strcmp("Separator", name)) frame->kind = raycasting_node_separator;
    else if (0 == strcmp("Coordinate3", name)) frame->kind = raycasting_node_coord3;
    else if (0 == strcmp("Coordinate4", name)) frame->kind = raycasting_node_coord4;
    else if (0 == strcmp("NurbsSurface", name)) {
      frame->kind = raycasting_node_nurbs;
      parser->nu = parser->nv = parser->uknots.size = parser->vknots.size = 0;
      parser->uniform[0] = parser->uniform[1] = 0;
    }
    else if (0 == strcmp("Material", name)) {
      const int material = raycasting_material(scene);
      frame->kind = raycasting_node_material;
      if (0 <= material) parser->material = material;
      else result = EXIT_FAILURE;
    }
  }
  return result;
}


static int raycasting_close(raycasting_parser_t* parser, raycasting_scene_t* scene);
static int raycasting_close(raycasting_parser_t* parser, raycasting_scene_t* scene)
{
  int result = (0 < parser->depth ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS == result) {
    const raycasting_frame_t* const frame = parser->stack + --parser->depth;
    if (raycasting_node_nurbs == frame->kind) result = raycasting_nurbs(parser, scene, parser->reparam);
    if (0 <= frame->def) parser->names[frame->def].material = parser->material;
    if (raycasting_node_separator == frame->kind) {
      parser->coord_start = frame->coord_start;
      parser->coord_count = frame->coord_count;
      parser->material = frame->material;
    }
  }
  return result;
}


static int raycasting_parse(raycasting_parser_t* parser, raycasting_scene_t* scene);
static int raycasting_parse(raycasting_parser_t* parser, raycasting_scene_t* scene)
{
  raycasting_lexer_t* const lex = &parser->lex;
  int result = EXIT_SUCCESS, def = -1, kind, i;
  char word[RAYCASTING_TOKEN];
  for (kind = raycasting_lex(lex); 0 != kind && EXIT_SUCCESS == result; kind = raycasting_lex(lex)) {
    if ('w' == kind) {
      strcpy(word, lex->token);
      kind = raycasting_lex(lex);
      if (0 == strcmp("DEF", word) && 'w' == kind && RAYCASTING_NAMES > parser->nnames) {
        def = parser->nnames++;
        strcpy(parser->names[def].name, lex->token);
        parser->names[def].material = -1;
      }
      else if (0 == strcmp("USE", word) && 'w' == kind) {
        for (i = 0; i < parser->nnames; ++i) {
          if (0 == strcmp(parser->names[i].name, lex->token) && 0 <= parser->names[i].material) {
            parser->material = parser->names[i].material;
          }
        }
      }
      else if ('{' == kind) {
        result = raycasting_node(parser, scene, word, def);
        def = -1;
      }
      else {
        lex->pending = 1;
        if (0 < parser->depth) result = raycasting_field(parser, scene, parser->stack[parser->depth - 1].kind, word);
      }
    }
    else if ('}' == kind) result = raycasting_close(parser, scene);
    else if ('[' == kind) { /* value of a field that is not read */
      while (0 != kind && ']' != kind) kind = raycasting_lex(lex);
    }
  }
  if (EXIT_SUCCESS == result && 0 != parser->depth) result = EXIT_FAILURE;
  return result;
}


/* Non-zero if the header (first line) says "binary", which is not read. */
static int raycasting_binary(const char text[], long size);
static int raycasting_binary(const char text[], long size)
{
  long i = 0;
  int result = 0;
  for (; i + 6 <= size && '\n' != text[i] && 0 == result; ++i) result = (0 == strncmp(text + i, "binary", 6));
  if (0 != result) fprintf(stderr, "ERROR: binary Open Inventor is not supported\n");
  return result;
}


int raycasting_scene_load(raycasting_scene_t* scene, const char filename[], const double reparam[2], int normalize, int repair)
{
  FILE* const file = fopen(filename, "rb");
  raycasting_parser_t* const parser = (raycasting_parser_t*)calloc(1, sizeof(raycasting_parser_t));
  char* text = NULL;
  long size = -1;
  int result = ((NULL != file && NULL != parser && NULL != scene && NULL != reparam && 0 < reparam[0] && 0 < reparam[1])
                  ? EXIT_SUCCESS : EXIT_FAILURE);
  if (NULL != scene) memset(scene, 0, sizeof(*scene));
  if (EXIT_SUCCESS == result && 0 == fseek(file, 0, SEEK_END)) size = ftell(file);
  if (0 < size && 0 == fseek(file, 0, SEEK_SET)) text = (char*)malloc(size);
  if (NULL != text && (size_t)size == fread(text, 1, size, file) && 0 == raycasting_binary(text, size)) {
    parser->lex.text = text;
    parser->lex.size = (size_t)size;
    parser->reparam = reparam;
    parser->normalize = normalize;
    parser->repair = repair;
    parser->material = raycasting_material(scene);
    if (0 <= parser->material) result = raycasting_parse(parser, scene);
    else result = EXIT_FAILURE;
  }
  else result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result && 0 != parser->nrepair) {
    fprintf(stderr, "WARN: %i knot vectors repaired in \"%s\" (no numbers: clamped uniform, descending: mirrored)\n",
      parser->nrepair, filename);
  }
  if (EXIT_SUCCESS == result && 0 == scene->npatches) result = EXIT_FAILURE;
  if (EXIT_SUCCESS != result) {
    fprintf(stderr, "ERROR: cannot read NURBS surfaces from \"%s\"\n", filename);
    raycasting_scene_release(scene);
  }
  if (NULL != parser) {
    free(parser->values.data);
    free(parser->pool.data);
    free(parser->uknots.data);
    free(parser->vknots.data);
    free(parser);
  }
  if (NULL != file) fclose(file);
  free(text);
  return result;
}


void raycasting_scene_release(raycasting_scene_t* scene)
{
  if (NULL != scene) {
    free(scene->points);
    free(scene->patches);
    free(scene->materials);
    memset(scene, 0, sizeof(*scene));
  }
}


void raycasting_camera(float frame[], const raycasting_scene_t* scene, double angle, int up, int width, int height)
{
  const double fov = 40.0 * 3.14159265358979323846 / 180.0, elevation = 20.0 * 3.14159265358979323846 / 180.0;
  const double t = tan(0.5 * fov), aspect = (double)width / height;
  const int a = (up % 3 + 3) % 3, b = (a + 1) % 3, c = (a + 2) % 3;
  double center[3], eye[3], fwd[3], right[3], vup[3], ext = 0, len;
  int i;
  for (i = 0; i < 3; ++i) {
    const double d = scene->hi[i] - scene->lo[i];
    center[i] = 0.5 * (scene->hi[i] + scene->lo[i]);
    ext += d * d;
  }
  ext = 0.5 * sqrt(ext); /* radius of the bounding sphere */
  len = 1.05 * ext / sin(0.5 * fov);
  eye[a] = center[a] + len * sin(elevation);
  eye[b] = center[b] + len * cos(elevation) * sin(angle);
  eye[c] = center[c] + len * cos(elevation) * cos(angle);
  for (i = 0; i < 3; ++i) fwd[i] = (center[i] - eye[i]) / len;
  vup[0] = vup[1] = vup[2] = 0;
  vup[a] = 1;
  right[0] = fwd[1] * vup[2] - fwd[2] * vup[1];
  right[1] = fwd[2] * vup[0] - fwd[0] * vup[2];
  right[2] = fwd[0] * vup[1] - fwd[1] * vup[0];
  len = sqrt(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]);
  for (i = 0; i < 3; ++i) right[i] /= len;
  vup[0] = right[1] * fwd[2] - right[2] * fwd[1];
  vup[1] = right[2] * fwd[0] - right[0] * fwd[2];
  vup[2] = right[0] * fwd[1] - right[1] * fwd[0];
  for (i = 0; i < 3; ++i) {
    frame[0 + i] = (float)eye[i];
    frame[3 + i] = (float)(right[i] * t * aspect);
    frame[6 + i] = (float)(vup[i] * t);
    frame[9 + i] = (float)fwd[i];
  }
  frame[12] = (float)(1E-5 * ext); /* Newton tolerance (distance to the ray) */
  frame[13] = (float)(1E-4 * ext); /* t_min */
  frame[14] = frame[15] = 0;
}


/* Binomial coefficient. */
static double raycasting_binom(int n, int k);
static double raycasting_binom(int n, int k)
{
  double result = 1;
  int i;
  for (i = 1; i <= k; ++i) result = result * (n - k + i) / i;
  return result;
}


void raycasting_net(float net[], const float points[], int pu, int pv, const float domain[])
{
  const int n = (pu + 1) * (pv + 1), nu = 2 * pu;
  double x[RAYCASTING_POINT * RAYCASTING_HULL], w[24 * RAYCASTING_MAXDEG * RAYCASTING_MAXDEG];
  double lu = 0, lv = 0, cu = 1, cv = 1;
  int r, q, i, j, k, l, c;
  for (q = 0; q < RAYCASTING_POINT * n; ++q) x[q] = points[q];
  for (r = 0; r <= pv; ++r) {
    double* const row = x + RAYCASTING_POINT * r * (pu + 1);
    libxs_bezier_segment(row, row, pu, RAYCASTING_POINT, domain[0], domain[1]);
  }
  libxs_bezier_segment(x, x, pv, RAYCASTING_POINT * (pu + 1), domain[2], domain[3]); /* whole rows as points */
#define RAYCASTING_X(I, J) (x + RAYCASTING_POINT * ((J) * (pu + 1) + (I)))
  for (j = 0; j <= pv; ++j) lu += log(RAYCASTING_X(0, j)[3] / RAYCASTING_X(pu, j)[3]);
  for (i = 0; i <= pu; ++i) lv += log(RAYCASTING_X(i, 0)[3] / RAYCASTING_X(i, pv)[3]);
  if (0 < pu) cu = exp(lu / ((pv + 1) * (double)pu));
  if (0 < pv) cv = exp(lv / ((pu + 1) * (double)pv));
  for (j = 0; j <= pv; ++j) {
    for (i = 0; i <= pu; ++i) {
      const double scale = pow(cu, i) * pow(cv, j);
      for (c = 0; c < RAYCASTING_POINT; ++c) {
        RAYCASTING_X(i, j)[c] *= scale;
        net[RAYCASTING_POINT * (j * (pu + 1) + i) + c] = (float)RAYCASTING_X(i, j)[c];
      }
    }
  }
  for (q = 0; q < 24 * pu * pv; ++q) w[q] = 0;
  for (j = 0; j <= pv; ++j) { /* (P_u ^ P_v)(a, b): sum over i + k = a and j + l = b */
    for (i = 0; i < pu; ++i) {
      double du[RAYCASTING_POINT];
      for (c = 0; c < RAYCASTING_POINT; ++c) du[c] = RAYCASTING_X(i + 1, j)[c] - RAYCASTING_X(i, j)[c];
      for (l = 0; l < pv; ++l) {
        for (k = 0; k <= pu; ++k) {
          const double s = raycasting_binom(pu - 1, i) * raycasting_binom(pu, k) * raycasting_binom(pv, j)
                         * raycasting_binom(pv - 1, l);
          double dv[RAYCASTING_POINT];
          double* const y = w + 6 * ((j + l) * nu + i + k);
          for (c = 0; c < RAYCASTING_POINT; ++c) dv[c] = RAYCASTING_X(k, l + 1)[c] - RAYCASTING_X(k, l)[c];
          y[0] += s * (du[0] * dv[1] - du[1] * dv[0]);
          y[1] += s * (du[0] * dv[2] - du[2] * dv[0]);
          y[2] += s * (du[0] * dv[3] - du[3] * dv[0]);
          y[3] += s * (du[1] * dv[2] - du[2] * dv[1]);
          y[4] += s * (du[1] * dv[3] - du[3] * dv[1]);
          y[5] += s * (du[2] * dv[3] - du[3] * dv[2]);
        }
      }
    }
  }
#undef RAYCASTING_X
  for (l = 0; l < 2 * pv; ++l) { /* Bernstein coefficients (subdivision needs them), up to the factor pu pv */
    for (k = 0; k < nu; ++k) {
      const double s = 1.0 / (raycasting_binom(nu - 1, k) * raycasting_binom(2 * pv - 1, l));
      for (c = 0; c < 6; ++c) net[RAYCASTING_POINT * n + 6 * (l * nu + k) + c] = (float)(s * w[6 * (l * nu + k) + c]);
    }
  }
}


int raycasting_scene_maxdeg(const raycasting_scene_t* scene)
{
  int result = 1, p;
  for (p = 0; p < scene->npatches; ++p) {
    const int* const patch = scene->patches + RAYCASTING_PATCH * p;
    result = LIBXS_MAX(result, LIBXS_MAX(patch[1], patch[2]));
  }
  return result;
}


/* Versions of the kernel: a pair of degrees each (most candidates first), and any degrees if pairs remain. */
static int raycasting_versions(raycasting_bins_t* bins, const raycasting_scene_t* scene, int maxversions)
{
  const int maxdeg = raycasting_scene_maxdeg(scene), npairs = (maxdeg + 1) * (maxdeg + 1);
  int* const count = (int*)calloc(npairs, sizeof(int));
  int result = (NULL != count ? EXIT_SUCCESS : EXIT_FAILURE), nused = 0, p, v;
  const int nmax = LIBXS_CLMP(maxversions, 1, RAYCASTING_MAXVERSIONS);
  for (p = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) {
    const int* const patch = scene->patches + RAYCASTING_PATCH * p;
    if (0 == count[patch[2] * (maxdeg + 1) + patch[1]]++) ++nused;
  }
  bins->nversions = 0;
  for (v = 0; v < (nused <= nmax ? nused : (nmax - 1)) && EXIT_SUCCESS == result; ++v) { /* most patches first */
    int best = 0;
    for (p = 1; p < npairs; ++p) {
      if (count[best] < count[p]) best = p;
    }
    bins->versions[2 * v + 0] = best % (maxdeg + 1);
    bins->versions[2 * v + 1] = best / (maxdeg + 1);
    count[best] = 0;
    ++bins->nversions;
  }
  if (EXIT_SUCCESS == result && nmax < nused) { /* any degrees: the remaining pairs */
    bins->versions[2 * bins->nversions + 0] = bins->versions[2 * bins->nversions + 1] = 0;
    ++bins->nversions;
  }
  if (EXIT_SUCCESS == result && 0 == bins->nversions) { /* no patches */
    bins->versions[0] = bins->versions[1] = 0;
    bins->nversions = 1;
  }
  free(count);
  return result;
}


int raycasting_bins_init(raycasting_bins_t* bins, const raycasting_scene_t* scene, int nsub, int width, int height,
  int tile, int maxversions)
{
  const int ncandidates = scene->npatches * nsub * nsub;
  int result = ((NULL != bins && 0 < nsub && 0 < tile) ? EXIT_SUCCESS : EXIT_FAILURE), p, i, j, k;
  size_t nfloats = 0;
  if (NULL != bins) memset(bins, 0, sizeof(*bins));
  if (EXIT_SUCCESS == result) result = raycasting_versions(bins, scene, maxversions);
  if (EXIT_SUCCESS == result) {
    bins->patches = scene->patches;
    bins->tile = tile;
    bins->ntiles_x = (width + tile - 1) / tile;
    bins->ntiles_y = (height + tile - 1) / tile;
    bins->ncandidates = ncandidates;
    bins->domain = (float*)malloc(sizeof(float) * RAYCASTING_DOMAIN * ncandidates);
    bins->patch = (int*)malloc(sizeof(int) * ncandidates);
    for (p = 0; p < scene->npatches; ++p) {
      nfloats += (size_t)nsub * nsub * RAYCASTING_NETSIZE(scene->patches[RAYCASTING_PATCH * p + 1],
        scene->patches[RAYCASTING_PATCH * p + 2]);
    }
    bins->nets = (float*)malloc(sizeof(float) * LIBXS_MAX(nfloats, 1));
    bins->first = (int*)malloc(sizeof(int) * (ncandidates + 1));
    bins->depth = (float*)malloc(sizeof(float) * LIBXS_MAX(ncandidates, 1));
    bins->version = (int*)malloc(sizeof(int) * LIBXS_MAX(ncandidates, 1));
    bins->bounds = (int*)malloc(sizeof(int) * 4 * LIBXS_MAX(ncandidates, 1));
    bins->offset = (int*)malloc(sizeof(int) * (bins->ntiles_x * bins->ntiles_y * bins->nversions + 1));
    if (NULL == bins->domain || NULL == bins->patch || NULL == bins->nets || NULL == bins->first || NULL == bins->depth
        || NULL == bins->version || NULL == bins->bounds || NULL == bins->offset)
    {
      result = EXIT_FAILURE;
    }
  }
  for (p = 0, k = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) {
    const int* const patch = scene->patches + RAYCASTING_PATCH * p;
    const int size = RAYCASTING_NETSIZE(patch[1], patch[2]);
    int version = bins->nversions - 1; /* any degrees, unless a version has the patch's */
    for (i = 0; i < bins->nversions; ++i) {
      if (patch[1] == bins->versions[2 * i] && patch[2] == bins->versions[2 * i + 1]) version = i;
    }
    for (j = 0; j < nsub; ++j) {
      for (i = 0; i < nsub; ++i, ++k) {
        float* const domain = bins->domain + RAYCASTING_DOMAIN * k;
        domain[0] = (float)i / nsub;
        domain[1] = (float)(i + 1) / nsub;
        domain[2] = (float)j / nsub;
        domain[3] = (float)(j + 1) / nsub;
        bins->patch[k] = p;
        bins->version[k] = version;
        if (0 == k) bins->first[0] = 0;
        bins->first[k + 1] = bins->first[k] + size;
        raycasting_net(bins->nets + bins->first[k], scene->points + RAYCASTING_POINT * patch[0], patch[1], patch[2], domain);
      }
    }
  }
  if (EXIT_SUCCESS == result) bins->first[0] = 0; /* also without candidates */
  if (EXIT_SUCCESS != result) raycasting_bins_release(bins);
  return result;
}


/**
 * Pixel bounds of a candidate (net of n homogeneous points), or 0 if it is off-screen; behind the eye
 * means the whole screen. The depth is the least distance of a control point along the view direction.
 */
static int raycasting_bounds(const float net[], int n, const float frame[], int width, int height, int bounds[4],
  double* depth);
static int raycasting_bounds(const float net[], int n, const float frame[], int width, int height, int bounds[4],
  double* depth)
{
  const float* const eye = frame;
  const float* const right = frame + 3;
  const float* const up = frame + 6;
  const float* const fwd = frame + 9;
  const double rr = right[0] * right[0] + right[1] * right[1] + right[2] * right[2];
  const double uu = up[0] * up[0] + up[1] * up[1] + up[2] * up[2];
  double x0 = 1E30, x1 = -1E30, y0 = 1E30, y1 = -1E30;
  int result = 1, i;
  *depth = 1E30;
  for (i = 0; i < n && 0 != result; ++i) {
    const float* const q = net + RAYCASTING_POINT * i; /* positive weights: X/W bound the candidate */
    const double qx = q[0] / q[3] - eye[0], qy = q[1] / q[3] - eye[1], qz = q[2] / q[3] - eye[2];
    const double z = qx * fwd[0] + qy * fwd[1] + qz * fwd[2];
    *depth = LIBXS_MIN(*depth, z);
    if (z > frame[13]) {
      const double fx = (qx * right[0] + qy * right[1] + qz * right[2]) / (z * rr);
      const double fy = (qx * up[0] + qy * up[1] + qz * up[2]) / (z * uu);
      x0 = LIBXS_MIN(x0, fx);
      x1 = LIBXS_MAX(x1, fx);
      y0 = LIBXS_MIN(y0, fy);
      y1 = LIBXS_MAX(y1, fy);
    }
    else result = -1;
  }
  if (0 < result) {
    bounds[0] = (int)floor((x0 + 1) * 0.5 * width - 0.5);
    bounds[1] = (int)ceil((x1 + 1) * 0.5 * width - 0.5);
    bounds[2] = (int)floor((1 - y1) * 0.5 * height - 0.5);
    bounds[3] = (int)ceil((1 - y0) * 0.5 * height - 0.5);
    if (0 > bounds[1] || width <= bounds[0] || 0 > bounds[3] || height <= bounds[2]) result = 0;
  }
  else {
    bounds[0] = bounds[2] = 0;
    bounds[1] = width - 1;
    bounds[3] = height - 1;
    result = 1;
    *depth = -1E30; /* first */
  }
  if (0 != result) {
    bounds[0] = LIBXS_MAX(bounds[0], 0);
    bounds[1] = LIBXS_MIN(bounds[1], width - 1);
    bounds[2] = LIBXS_MAX(bounds[2], 0);
    bounds[3] = LIBXS_MIN(bounds[3], height - 1);
  }
  return result;
}


static int raycasting_nearer(const void* a, const void* b);
static int raycasting_nearer(const void* a, const void* b)
{
  const double x = ((const raycasting_onscreen_t*)a)->depth, y = ((const raycasting_onscreen_t*)b)->depth;
  return (x < y ? -1 : (x > y ? 1 : (((const raycasting_onscreen_t*)a)->k - ((const raycasting_onscreen_t*)b)->k)));
}


int raycasting_bins_update(raycasting_bins_t* bins, const float frame[], int width, int height)
{
  const int nversions = bins->nversions, nbins = bins->ntiles_x * bins->ntiles_y * nversions;
  raycasting_onscreen_t* const visible = (raycasting_onscreen_t*)malloc(
    sizeof(raycasting_onscreen_t) * LIBXS_MAX(bins->ncandidates, 1));
  int result = (NULL != visible ? EXIT_SUCCESS : EXIT_FAILURE), nvisible = 0, k, t, x, y;
  int* const offset = bins->offset;
  for (k = 0; k < bins->ncandidates && EXIT_SUCCESS == result; ++k) {
    raycasting_onscreen_t* const v = visible + nvisible;
    const int* const patch = bins->patches + RAYCASTING_PATCH * bins->patch[k];
    const int n = (patch[1] + 1) * (patch[2] + 1);
    if (0 != raycasting_bounds(bins->nets + bins->first[k], n, frame, width, height, v->bounds,
               &v->depth))
    {
      int* const b = bins->bounds + 4 * k; /* a pixel wider: the device rounds otherwise */
      bins->depth[k] = (float)(v->depth - 1E-6 * fabs(v->depth)); /* rounded down */
      b[0] = v->bounds[0] - 1;
      b[1] = v->bounds[1] + 1;
      b[2] = v->bounds[2] - 1;
      b[3] = v->bounds[3] + 1;
      v->k = k;
      ++nvisible;
    }
  }
  if (EXIT_SUCCESS == result) { /* tiles are filled front to back, a version after another */
    qsort(visible, nvisible, sizeof(raycasting_onscreen_t), raycasting_nearer);
    memset(offset, 0, sizeof(int) * (nbins + 1));
    for (k = 0; k < nvisible; ++k) {
      const int* const bounds = visible[k].bounds;
      const int version = bins->version[visible[k].k];
      for (y = bounds[2] / bins->tile; y <= bounds[3] / bins->tile; ++y) {
        for (x = bounds[0] / bins->tile; x <= bounds[1] / bins->tile; ++x) {
          ++offset[(y * bins->ntiles_x + x) * nversions + version + 1];
        }
      }
    }
    for (t = 0; t < nbins; ++t) offset[t + 1] += offset[t];
    bins->nitems = offset[nbins];
    result = raycasting_grow((void**)&bins->items, &bins->maxitems, 0, LIBXS_MAX(bins->nitems, 1), sizeof(int));
  }
  if (EXIT_SUCCESS == result) {
    for (k = 0; k < nvisible; ++k) {
      const int* const bounds = visible[k].bounds;
      const int version = bins->version[visible[k].k];
      for (y = bounds[2] / bins->tile; y <= bounds[3] / bins->tile; ++y) {
        for (x = bounds[0] / bins->tile; x <= bounds[1] / bins->tile; ++x) {
          bins->items[offset[(y * bins->ntiles_x + x) * nversions + version]++] = visible[k].k;
        }
      }
    }
    for (t = nbins; 0 < t; --t) offset[t] = offset[t - 1]; /* filling advanced each offset to the next bin's */
    offset[0] = 0;
  }
  free(visible);
  return result;
}


void raycasting_bins_release(raycasting_bins_t* bins)
{
  if (NULL != bins) {
    free(bins->domain);
    free(bins->patch);
    free(bins->nets);
    free(bins->first);
    free(bins->depth);
    free(bins->version);
    free(bins->bounds);
    free(bins->offset);
    free(bins->items);
    memset(bins, 0, sizeof(*bins));
  }
}
