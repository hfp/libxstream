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
#include <libxs/libxs_perm.h>
#include <string.h>
#include <ctype.h>

#define RAYCASTING_TOKEN 256
#define RAYCASTING_DEPTH 64
#define RAYCASTING_NAMES 64
/* knots closer than this (relative to the parameter range) are merged */
#define RAYCASTING_KNOTTOL 1E-9
/* sqrt(1/2), and sqrt(2) / 4 (exact shapes) */
#define RAYCASTING_C 0.70710678118654752440
#define RAYCASTING_A 0.35355339059327376220
/* largest number of control points of a candidate (sub-patch) */
#define RAYCASTING_HULL ((RAYCASTING_MAXDEG + 1) * (RAYCASTING_MAXDEG + 1))
/* highest degree of a trim curve */
#define RAYCASTING_TRIMDEG 15
/* halvings of a trim curve at most until its pieces are monotone in v */
#define RAYCASTING_TRIMSPLIT 16
/* points of trim loops closer than this (relative to their magnitude) meet */
#define RAYCASTING_TRIMTOL 1E-6
/* linkage of a profile: starts the list of loops, starts a loop, or continues the loop */
#define RAYCASTING_START_FIRST 0
#define RAYCASTING_START_NEW 1
#define RAYCASTING_ADD_TO_CURRENT 2


/* shape nodes of Open Inventor the reader ignores (raycasting_shapes, ledger) */
#define RAYCASTING_NSHAPES 15


typedef enum raycasting_node_t {
  raycasting_node_other,
  raycasting_node_separator,
  raycasting_node_coord3,
  raycasting_node_coord4,
  raycasting_node_material,
  raycasting_node_nurbs,
  raycasting_node_pcoord2,
  raycasting_node_pcoord3,
  raycasting_node_profile,
  raycasting_node_xseparator, /* TransformSeparator: scopes the transform only */
  raycasting_node_shape, /* Sphere, Cube, Cylinder, or Cone (exact patches) */
  raycasting_node_xform /* Rotation, RotationXYZ, Translation, Scale, Transform, or MatrixTransform */
} raycasting_node_t;

typedef struct raycasting_lexer_t {
  const char* text;
  size_t size, pos;
  char token[RAYCASTING_TOKEN];
  int kind, pending; /* kind: 0 (end), '{', '}', '[', ']', 'w' (word), or 's' (string) */
} raycasting_lexer_t;

/* Fields of a transform node (Inventor defaults until read): what the node is, then its fields. */
typedef struct raycasting_xfields_t {
  double translation[3], rotation[4], scale[3], orientation[4], center[3], matrix[16], angle;
  int kind, axis; /* kind: 'R' (Rotation), 'A' (RotationXYZ), 'T', 'S', 'F' (Transform), 'M' (MatrixTransform) */
} raycasting_xfields_t;

typedef struct raycasting_frame_t {
  double xform[12]; /* transform (restored at the end of a Separator) */
  raycasting_node_t kind;
  int def, coord_start, coord_count, material;
  int pc_start, pc_count, nprof, pfirst, nprofiles; /* profile state (restored at the end of a Separator) */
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
  double xform[12]; /* affine transform of the points: rows of (A | t), applied as A x + t w */
  raycasting_xfields_t xfields;
  int depth, nnames, coord_start, coord_count, material, nu, nv;
  const double* reparam;
  int elevate; /* degrees raised to 1, 3, 7, or 15, up to maxdeg (fewer versions of the kernel) */
  int maxdeg, nlower, lowered; /* higher degrees lowered to maxdeg (surfaces counted; lowered: the current one) */
  double tolerance, lowerr; /* of lowering, relative to the extent of a surface, and the largest error */
  int normalize, repair, nrepair, uniform[2]; /* uniform: clamped uniform knots in u and v */
  /* profiles: coordinates (U, V, W), records (linkage, points, knots, then both), the profile being read */
  raycasting_array_t pcoords, profiles, pindex, pknots;
  int* prof; /* first double of every record in profiles; the current list of profiles is [pfirst, nprof) */
  int nprof, maxprof, pfirst, pc_start, pc_count, plinkage, pinvalid, plinear;
  int trim, repaired, ntrimskip; /* repaired: the knots of the current surface */
  int nskip, nweights; /* surfaces skipped, and patches skipped (weights) */
  int *surface, maxsurface, nsurfaces; /* surface of every patch (palette, ledger) */
  int nignored[RAYCASTING_NSHAPES]; /* shape nodes ignored (raycasting_shapes) */
  double sfields[3]; /* of a shape: radius (or width), height, depth */
  int shape, parts; /* shape: 'S'phere, 'C'ube, c'Y'linder, co'N'e; parts: sides (1), top (2), bottom (4) */
} raycasting_parser_t;


/* Profile as Bezier segments (homogeneous U, V, W): degree p, nseg segments of p + 1 points (shared ends). */
typedef struct raycasting_chain_t {
  double* bez;
  int p, nseg, used;
} raycasting_chain_t;


/* Candidate on screen: its depth and pixel bounds. */
typedef struct raycasting_onscreen_t {
  double depth;
  int bounds[4], k;
} raycasting_onscreen_t;


static const char* const raycasting_shapes[RAYCASTING_NSHAPES] = {"AsciiText", "FaceSet", "Image", "IndexedFaceSet",
  "IndexedLineSet", "IndexedNurbsCurve", "IndexedNurbsSurface", "IndexedTriangleStripSet", "LineSet", "NurbsCurve",
  "PointSet", "QuadMesh", "Text2", "Text3", "TriangleStripSet"};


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


/* Degree a patch is raised to (elevate): 1, 3, 7, or 15 but at most maxdeg, else as given. */
static int raycasting_bucket(int degree, int elevate, int maxdeg);
static int raycasting_bucket(int degree, int elevate, int maxdeg)
{
  int bucket = 1;
  while (bucket < degree) bucket = 2 * bucket + 1;
  return (0 != elevate ? LIBXS_MIN(bucket, maxdeg) : degree);
}


/**
 * Appends patch (a, b) of a grid of Bezier patches; weights must be positive (else skipped and counted). Its
 * knots (box: u0, u1, v0, v1) and the trim pieces of its surface (trim: first, count) map its (u, v) to the trim curves.
 * With elevate, the degrees are raised (raycasting_bucket): the same surface, by more control points.
 * Degrees must be at most maxdeg.
 */
static int raycasting_append(raycasting_scene_t* scene, const double* grid, int nu, int pu, int pv, int a, int b,
  int material, const double reparam[2], int normalize, int elevate, int maxdeg, const double box[4], const int trim[2],
  int* nskip);
static int raycasting_append(raycasting_scene_t* scene, const double* grid, int nu, int pu, int pv, int a, int b,
  int material, const double reparam[2], int normalize, int elevate, int maxdeg, const double box[4], const int trim[2],
  int* nskip)
{
  const int eu = raycasting_bucket(pu, elevate, maxdeg), ev = raycasting_bucket(pv, elevate, maxdeg);
  const int npoints = (eu + 1) * (ev + 1);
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
  else ++*nskip;
  if (EXIT_SUCCESS == result && 0 != valid) {
    result = raycasting_grow(
      (void**)&scene->patches, &scene->maxpatches, RAYCASTING_PATCH * scene->npatches, RAYCASTING_PATCH, sizeof(int));
  }
  if (EXIT_SUCCESS == result && 0 != valid) {
    result = raycasting_grow((void**)&scene->trims, &scene->maxtrims, 2 * scene->npatches, 2, sizeof(int));
  }
  if (EXIT_SUCCESS == result && 0 != valid) {
    result = raycasting_grow((void**)&scene->tmaps, &scene->maxtmaps, 8 * scene->npatches, 8, sizeof(double));
  }
  if (EXIT_SUCCESS == result && 0 != valid) { /* weights times c^i: u of the patch is c s / (1 + (c - 1) s) of s */
    double* const m = scene->tmaps + 8 * scene->npatches;
    scene->trims[2 * scene->npatches + 0] = trim[0];
    scene->trims[2 * scene->npatches + 1] = trim[1];
    m[0] = box[1] * cu - box[0];
    m[1] = box[0];
    m[2] = cu - 1;
    m[3] = 1;
    m[4] = box[3] * cv - box[2];
    m[5] = box[2];
    m[6] = cv - 1;
    m[7] = 1;
  }
  if (EXIT_SUCCESS == result && 0 != valid) {
    /* net of (RAYCASTING_MAXDEG + 1)^2 points (row by row): the patch, then raised in u (rows) and in v (columns) */
    double net[RAYCASTING_POINT * (RAYCASTING_MAXDEG + 1) * (RAYCASTING_MAXDEG + 1)];
    double column[RAYCASTING_POINT * (RAYCASTING_MAXDEG + 1)];
    int* const patch = scene->patches + RAYCASTING_PATCH * scene->npatches;
    float* const dst = scene->points + RAYCASTING_POINT * scene->npoints;
    int d, k;
#define RAYCASTING_NET(I, J) (net + RAYCASTING_POINT * ((J) * (RAYCASTING_MAXDEG + 1) + (I)))
    for (j = 0; j <= pv; ++j) {
      for (i = 0; i <= pu; ++i) {
        const double* const src = grid + RAYCASTING_POINT * ((size_t)(b * pv + j) * nu + (a * pu + i));
        const double scale = pow(cu, i) * pow(cv, j);
        for (c = 0; c < RAYCASTING_POINT; ++c) RAYCASTING_NET(i, j)[c] = scale * src[c];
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
    for (j = 0; j <= pv; ++j) { /* rows: degree pu to eu */
      for (d = pu; d < eu; ++d) libxs_bezier_elevate(RAYCASTING_NET(0, j), RAYCASTING_NET(0, j), d, RAYCASTING_POINT);
    }
    for (i = 0; i <= eu && pv < ev; ++i) { /* columns: degree pv to ev */
      for (j = 0; j <= pv; ++j) memcpy(column + RAYCASTING_POINT * j, RAYCASTING_NET(i, j), sizeof(double) * RAYCASTING_POINT);
      for (d = pv; d < ev; ++d) libxs_bezier_elevate(column, column, d, RAYCASTING_POINT);
      for (j = 0; j <= ev; ++j) memcpy(RAYCASTING_NET(i, j), column + RAYCASTING_POINT * j, sizeof(double) * RAYCASTING_POINT);
    }
    for (j = 0; j <= ev; ++j) {
      for (i = 0; i <= eu; ++i) {
        for (k = 0; k < RAYCASTING_POINT; ++k) dst[RAYCASTING_POINT * (j * (eu + 1) + i) + k] = (float)RAYCASTING_NET(i, j)[k];
      }
    }
#undef RAYCASTING_NET
    patch[0] = scene->npoints;
    patch[1] = eu;
    patch[2] = ev;
    patch[3] = material;
    scene->npoints += npoints;
    ++scene->npatches;
  }
  return result;
}


/* Binomial coefficient (exact up to well beyond the degrees of a patch). */
static double raycasting_choose(int n, int k);
static double raycasting_choose(int n, int k)
{
  double result = 1;
  int i;
  if (0 <= k && k <= n) {
    for (i = 1; i <= LIBXS_MIN(k, n - k); ++i) result = result * (n - LIBXS_MIN(k, n - k) + i) / i;
  }
  else result = 0;
  return result;
}


/**
 * Curve of degree n (n + 1 points of dim components) to degree m < n: least squares of the control points
 * raised back to degree n, end points kept (neighbouring patches stay closed). Output: m + 1 points.
 */
static int raycasting_reduce(double out[], const double in[], int n, int m, int dim);
static int raycasting_reduce(double out[], const double in[], int n, int m, int dim)
{
  const int k = m - 1; /* unknowns: inner points */
  double* const e = (double*)malloc(sizeof(double) * ((size_t)(n + 1) * (m + 1) + (size_t)k * k + (size_t)k * dim));
  int result = (NULL != e ? EXIT_SUCCESS : EXIT_FAILURE), r, i, j, c;
  if (EXIT_SUCCESS == result) {
    double *const a = e + (size_t)(n + 1) * (m + 1), *const rhs = a + (size_t)k * k;
    for (r = 0; r <= n; ++r) { /* raising from m to n: point r is the sum of e[r][i] times point i */
      for (i = 0; i <= m; ++i) {
        e[r * (m + 1) + i] = raycasting_choose(m, i) * raycasting_choose(n - m, r - i) / raycasting_choose(n, r);
      }
    }
    memcpy(out, in, sizeof(double) * dim);
    memcpy(out + (size_t)m * dim, in + (size_t)n * dim, sizeof(double) * dim);
    for (i = 0; i < k; ++i) { /* normal equations of the inner points */
      for (j = 0; j < k; ++j) {
        double sum = 0;
        for (r = 0; r <= n; ++r) sum += e[r * (m + 1) + i + 1] * e[r * (m + 1) + j + 1];
        a[i * k + j] = sum;
      }
      for (c = 0; c < dim; ++c) {
        double sum = 0;
        for (r = 0; r <= n; ++r) {
          const double fixed = e[r * (m + 1)] * out[c] + e[r * (m + 1) + m] * out[(size_t)m * dim + c];
          sum += e[r * (m + 1) + i + 1] * (in[(size_t)r * dim + c] - fixed);
        }
        rhs[(size_t)i * dim + c] = sum;
      }
    }
    for (i = 0; i < k && EXIT_SUCCESS == result; ++i) { /* Cholesky: a = L L^T (lower part) */
      for (j = 0; j <= i; ++j) {
        double sum = a[i * k + j];
        for (r = 0; r < j; ++r) sum -= a[i * k + r] * a[j * k + r];
        if (i != j) a[i * k + j] = sum / a[j * k + j];
        else if (0 < sum) a[i * k + i] = sqrt(sum);
        else result = EXIT_FAILURE;
      }
    }
    for (c = 0; c < dim && EXIT_SUCCESS == result; ++c) {
      for (i = 0; i < k; ++i) { /* forward */
        double sum = rhs[(size_t)i * dim + c];
        for (r = 0; r < i; ++r) sum -= a[i * k + r] * rhs[(size_t)r * dim + c];
        rhs[(size_t)i * dim + c] = sum / a[i * k + i];
      }
      for (i = k - 1; 0 <= i; --i) { /* backward */
        double sum = rhs[(size_t)i * dim + c];
        for (r = i + 1; r < k; ++r) sum -= a[r * k + i] * rhs[(size_t)r * dim + c];
        rhs[(size_t)i * dim + c] = sum / a[i * k + i];
        out[(size_t)(i + 1) * dim + c] = rhs[(size_t)i * dim + c];
      }
    }
  }
  free(e);
  return result;
}


/**
 * Bound of the distance between the rational surfaces of two nets of the same degrees (n points each, homogeneous):
 * the given one (p) and an approximation (q) raised back to the same degrees. Infinite unless all weights are positive.
 */
static double raycasting_deviation(const double p[], const double q[], int n);
static double raycasting_deviation(const double p[], const double q[], int n)
{
  double center[3] = {0, 0, 0}, dxyz = 0, dw = 0, radius = 0, wmin = 0, result = HUGE_VAL;
  int valid = 1, i, c;
  for (i = 0; i < n && 0 != valid; ++i) {
    if (0 < p[RAYCASTING_POINT * i + 3] && 0 < q[RAYCASTING_POINT * i + 3]) {
      for (c = 0; c < 3; ++c) center[c] += p[RAYCASTING_POINT * i + c] / (n * p[RAYCASTING_POINT * i + 3]);
    }
    else valid = 0;
  }
  for (i = 0; i < n && 0 != valid; ++i) { /* p/w - q/v = ((p - q) - c (w - v)) / w + (q/v - c) (v - w) / w */
    const double *const a = p + RAYCASTING_POINT * i, *const b = q + RAYCASTING_POINT * i;
    double d2 = 0, r2 = 0;
    for (c = 0; c < 3; ++c) {
      const double d = (a[c] - b[c]) - center[c] * (a[3] - b[3]), r = b[c] / b[3] - center[c];
      d2 += d * d;
      r2 += r * r;
    }
    dxyz = LIBXS_MAX(dxyz, sqrt(d2));
    dw = LIBXS_MAX(dw, fabs(a[3] - b[3]));
    radius = LIBXS_MAX(radius, sqrt(r2));
    wmin = (0 == i ? a[3] : LIBXS_MIN(wmin, a[3]));
  }
  if (0 != valid) result = (dxyz + radius * dw) / wmin;
  return result;
}


/* Raises every curve (rows of count curves of degree m, dim components) to degree n: out holds n + 1 points each. */
static void raycasting_raise(double out[], const double in[], int count, int m, int n, int dim);
static void raycasting_raise(double out[], const double in[], int count, int m, int n, int dim)
{
  int i, d;
  for (i = 0; i < count; ++i) {
    double* const curve = out + (size_t)i * (n + 1) * dim;
    memcpy(curve, in + (size_t)i * (m + 1) * dim, sizeof(double) * (m + 1) * dim);
    for (d = m; d < n; ++d) libxs_bezier_elevate(curve, curve, d, dim);
  }
}


/**
 * Patch (net of degrees pu and pv, u fastest) above maxdeg: lowered to maxdeg and appended, or halved (in its
 * knots, box) where the error exceeds tol (absolute), down to RAYCASTING_LOWERDEPTH halvings.
 */
static int raycasting_lower(raycasting_parser_t* parser, raycasting_scene_t* scene, const double net[], int pu, int pv,
  const double box[4], const int trim[2], double tol, double extent, int depth);
static int raycasting_lower(raycasting_parser_t* parser, raycasting_scene_t* scene, const double net[], int pu, int pv,
  const double box[4], const int trim[2], double tol, double extent, int depth)
{
  const int mu = LIBXS_MIN(pu, parser->maxdeg), mv = LIBXS_MIN(pv, parser->maxdeg), nu = pu + 1, nv = pv + 1;
  const size_t nnet = (size_t)RAYCASTING_POINT * nu * nv;
  /* rows lowered (rows), then columns (low), each raised back (back), and halves (split) */
  double* const rows = (double*)malloc(sizeof(double) * 5 * nnet);
  double *const low = rows + nnet, *const back = low + nnet, *const split = back + nnet;
  double erru = 0, errv = 0, err = HUGE_VAL;
  int result = (NULL != rows ? EXIT_SUCCESS : EXIT_FAILURE), j;
  for (j = 0; j < nv && EXIT_SUCCESS == result; ++j) { /* rows: degree pu to mu */
    const double* const row = net + (size_t)RAYCASTING_POINT * nu * j;
    if (mu < pu) result = raycasting_reduce(rows + (size_t)RAYCASTING_POINT * (mu + 1) * j, row, pu, mu, RAYCASTING_POINT);
    else memcpy(rows + (size_t)RAYCASTING_POINT * (mu + 1) * j, row, sizeof(double) * RAYCASTING_POINT * nu);
  }
  if (EXIT_SUCCESS == result && mu < pu) {
    raycasting_raise(back, rows, nv, mu, pu, RAYCASTING_POINT);
    erru = raycasting_deviation(net, back, nu * nv);
  }
  if (EXIT_SUCCESS == result) { /* columns: degree pv to mv (a curve of rows) */
    if (mv < pv) result = raycasting_reduce(low, rows, pv, mv, RAYCASTING_POINT * (mu + 1));
    else memcpy(low, rows, sizeof(double) * RAYCASTING_POINT * (mu + 1) * nv);
  }
  if (EXIT_SUCCESS == result && mv < pv) {
    raycasting_raise(back, low, 1, mv, pv, RAYCASTING_POINT * (mu + 1));
    errv = raycasting_deviation(rows, back, (mu + 1) * nv);
  }
  if (EXIT_SUCCESS == result) { /* error of both: raised back to pu and pv */
    raycasting_raise(back, low, 1, mv, pv, RAYCASTING_POINT * (mu + 1));
    raycasting_raise(split, back, nv, mu, pu, RAYCASTING_POINT);
    err = raycasting_deviation(net, split, nu * nv);
  }
  if (EXIT_SUCCESS == result && tol < err && RAYCASTING_LOWERDEPTH > depth) { /* halved where the error is larger */
    double half[4];
    int h;
    memcpy(half, box, sizeof(half));
    if (erru >= errv) { /* in u: every row */
      for (j = 0; j < nv; ++j) {
        libxs_bezier_split(split + (size_t)RAYCASTING_POINT * nu * j, back + (size_t)RAYCASTING_POINT * nu * j,
          net + (size_t)RAYCASTING_POINT * nu * j, pu, RAYCASTING_POINT, 0.5);
      }
      half[1] = half[0] + 0.5 * (box[1] - box[0]);
    }
    else { /* in v: the net is a curve of rows */
      libxs_bezier_split(split, back, net, pv, RAYCASTING_POINT * nu, 0.5);
      half[3] = half[2] + 0.5 * (box[3] - box[2]);
    }
    for (h = 0; h < 2 && EXIT_SUCCESS == result; ++h) {
      result = raycasting_lower(parser, scene, 0 == h ? split : back, pu, pv, half, trim, tol, extent, depth + 1);
      if (erru >= errv) {
        half[0] = half[1];
        half[1] = box[1];
      }
      else {
        half[2] = half[3];
        half[3] = box[3];
      }
    }
  }
  else if (EXIT_SUCCESS == result) {
    parser->lowerr = LIBXS_MAX(parser->lowerr, err / extent);
    result = raycasting_append(scene, low, mu + 1, mu, mv, 0, 0, parser->material, parser->reparam, parser->normalize,
      parser->elevate, parser->maxdeg, box, trim, &parser->nweights);
  }
  free(rows);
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


/**
 * Ends of the Bezier segments of a knot vector over its domain [k_p, k_ncontrol], clamped or not
 * (knots merged like libxs_bspline_bezier): nseg + 1 values.
 */
static void raycasting_breaks(double breaks[], const raycasting_array_t* knots, int ncontrol);
static void raycasting_breaks(double breaks[], const raycasting_array_t* knots, int ncontrol)
{
  const double* const k = knots->data;
  const int n = knots->size, p = n - ncontrol - 1;
  const double eps = RAYCASTING_KNOTTOL * (k[n - 1] - k[0]);
  double prev = k[0], a = k[0], b = k[n - 1];
  int m = 1, i;
  for (i = 0; i < n; ++i) { /* domain of the merged knots */
    const double u = (0 < i && k[i] - prev <= eps ? prev : k[i]);
    if (p == i) a = u;
    if (n - 1 - p == i) b = u;
    prev = u;
  }
  breaks[0] = a;
  for (i = 0, prev = k[0]; i < n; ++i) {
    const double u = (0 < i && k[i] - prev <= eps ? prev : k[i]);
    if (a < u && u < b && (0 == i || u != prev)) breaks[m++] = u;
    prev = u;
  }
  breaks[m] = b;
}


/* Appends a piece of a trim curve (homogeneous U, V, W, positive weights), halved until monotone in v. */
static int raycasting_curve(raycasting_scene_t* scene, const double ctrl[], int degree, int depth);
static int raycasting_curve(raycasting_scene_t* scene, const double ctrl[], int degree, int depth)
{
  int result = EXIT_SUCCESS, up = 1, down = 1, i;
  for (i = 1; i <= degree; ++i) {
    const double a = ctrl[3 * i - 2] / ctrl[3 * i - 1], b = ctrl[3 * i + 1] / ctrl[3 * i + 2];
    if (b < a) up = 0;
    if (a < b) down = 0;
  }
  if (0 != (up | down) || RAYCASTING_TRIMSPLIT <= depth) { /* monotone control points: monotone curve */
    const int size = RAYCASTING_CURVE + 3 * (degree + 1);
    result = raycasting_grow((void**)&scene->curves, &scene->maxcurves, scene->ncurvefloats, size, sizeof(float));
    if (EXIT_SUCCESS == result) {
      result = raycasting_grow((void**)&scene->tcurve, &scene->maxtcurve, scene->ncurves + 1, 1, sizeof(int));
    }
    if (EXIT_SUCCESS == result) {
      float* const c = scene->curves + scene->ncurvefloats;
      double umin = ctrl[0] / ctrl[2], umax = umin;
      for (i = 1; i <= degree; ++i) {
        const double u = ctrl[3 * i] / ctrl[3 * i + 2];
        umin = LIBXS_MIN(umin, u);
        umax = LIBXS_MAX(umax, u);
      }
      c[0] = (float)degree;
      c[1] = (float)umin;
      c[2] = (float)umax;
      c[3] = (float)(ctrl[1] / ctrl[2]);
      c[4] = (float)(ctrl[3 * degree + 1] / ctrl[3 * degree + 2]);
      for (i = 0; i < 3 * (degree + 1); ++i) c[RAYCASTING_CURVE + i] = (float)ctrl[i];
      scene->tcurve[scene->ncurves] = scene->ncurvefloats;
      scene->ncurvefloats += size;
      scene->tcurve[++scene->ncurves] = scene->ncurvefloats;
    }
  }
  else {
    double left[3 * (RAYCASTING_TRIMDEG + 1)], right[3 * (RAYCASTING_TRIMDEG + 1)];
    result = libxs_bezier_split(left, right, ctrl, degree, 3, 0.5);
    if (EXIT_SUCCESS == result) result = raycasting_curve(scene, left, degree, depth + 1);
    if (EXIT_SUCCESS == result) result = raycasting_curve(scene, right, degree, depth + 1);
  }
  return result;
}


/* Position of (u, v) along the boundary of dom (u0, u1, v0, v1) counterclockwise from (u0, v0), negative if off it. */
static double raycasting_perimeter(const double dom[4], double u, double v);
static double raycasting_perimeter(const double dom[4], double u, double v)
{
  const double w = dom[1] - dom[0], h = dom[3] - dom[2], eps = RAYCASTING_TRIMTOL * (1 + LIBXS_MAX(w, h));
  double result = -1;
  if (fabs(v - dom[2]) <= eps) result = LIBXS_MAX(u - dom[0], 0);
  else if (fabs(u - dom[1]) <= eps) result = w + LIBXS_MAX(v - dom[2], 0);
  else if (fabs(v - dom[3]) <= eps) result = w + h + LIBXS_MAX(dom[1] - u, 0);
  else if (fabs(u - dom[0]) <= eps) result = 2 * w + h + LIBXS_MAX(dom[3] - v, 0);
  return result;
}


/**
 * Closes a gap of a trim loop from point a to point b (homogeneous): along the boundary of the
 * domain dom (u0, u1, v0, v1) the shorter way if both lie on it (around corners), else by a line.
 */
static int raycasting_bridge(raycasting_scene_t* scene, const double a[3], const double b[3], const double dom[4]);
static int raycasting_bridge(raycasting_scene_t* scene, const double a[3], const double b[3], const double dom[4])
{
  const double au = a[0] / a[2], av = a[1] / a[2], bu = b[0] / b[2], bv = b[1] / b[2];
  const double w = dom[1] - dom[0], h = dom[3] - dom[2], perimeter = 2 * (w + h);
  const double sa = raycasting_perimeter(dom, au, av), sb = raycasting_perimeter(dom, bu, bv);
  double line[6];
  int result = EXIT_SUCCESS, i;
  line[0] = au;
  line[1] = av;
  line[2] = line[5] = 1;
  if (0 <= sa && 0 <= sb && 0 < w && 0 < h) { /* the corners between, the shorter way */
    const double ahead = fmod(sb - sa + perimeter, perimeter);
    const int forward = (ahead <= perimeter - ahead);
    const double length = (0 != forward ? ahead : (perimeter - ahead));
    double dist[4], last = 0;
    int k;
    for (k = 0; k < 4; ++k) { /* corners (u1, v0), (u1, v1), (u0, v1), (u0, v0) at w, w + h, 2 w + h, 2 (w + h) */
      const double s = (0 == k ? w : (1 == k ? (w + h) : (2 == k ? (2 * w + h) : perimeter)));
      dist[k] = fmod((0 != forward ? (s - sa) : (sa - s)) + 2 * perimeter, perimeter);
    }
    for (i = 0; i < 4 && EXIT_SUCCESS == result; ++i) { /* nearest corner beyond the last one */
      int next = -1;
      for (k = 0; k < 4; ++k) {
        if (last < dist[k] && dist[k] < length && (0 > next || dist[k] < dist[next])) next = k;
      }
      if (0 <= next) {
        line[3] = (1 == next || 0 == next ? dom[1] : dom[0]);
        line[4] = (1 == next || 2 == next ? dom[3] : dom[2]);
        result = raycasting_curve(scene, line, 1, 0);
        line[0] = line[3];
        line[1] = line[4];
        last = dist[next];
      }
    }
  }
  line[3] = bu;
  line[4] = bv;
  if (EXIT_SUCCESS == result) result = raycasting_curve(scene, line, 1, 0);
  ++scene->ngaps;
  return result;
}


/* Distance of points a and b (homogeneous), relative to their magnitude. */
static double raycasting_gap(const double a[3], const double b[3]);
static double raycasting_gap(const double a[3], const double b[3])
{
  const double au = a[0] / a[2], av = a[1] / a[2], bu = b[0] / b[2], bv = b[1] / b[2];
  const double scale = 1 + LIBXS_MAX(LIBXS_MAX(fabs(au), fabs(av)), LIBXS_MAX(fabs(bu), fabs(bv)));
  return LIBXS_MAX(fabs(au - bu), fabs(av - bv)) / scale;
}


/* Profile r of the current list as Bezier segments (bez allocated), or nseg zero if it is invalid. */
static int raycasting_segments(const raycasting_parser_t* parser, int r, raycasting_chain_t* chain);
static int raycasting_segments(const raycasting_parser_t* parser, int r, raycasting_chain_t* chain)
{
  const double* const rec = parser->profiles.data + parser->prof[r];
  const int np = (int)rec[1], nk = (int)rec[2], p = (0 < nk ? (nk - np - 1) : 1);
  const double* const ctrl = rec + 3;
  int result = EXIT_SUCCESS, valid = (2 <= np && 1 <= p && RAYCASTING_TRIMDEG >= p), nseg = 0, i;
  for (i = 0; i < np && 0 != valid; ++i) valid = (0 < ctrl[3 * i + 2]);
  chain->bez = NULL;
  chain->p = p;
  chain->used = 0;
  if (0 != valid && 0 < nk) { /* B-spline to Bezier */
    valid = (EXIT_SUCCESS == libxs_bspline_bezier(NULL, &nseg, ctrl + 3 * np, nk, ctrl, np, 3, RAYCASTING_KNOTTOL));
    if (0 != valid) chain->bez = (double*)malloc(sizeof(double) * 3 * (p * nseg + 1));
    if (0 != valid && NULL != chain->bez) {
      valid = (EXIT_SUCCESS == libxs_bspline_bezier(chain->bez, &nseg, ctrl + 3 * np, nk, ctrl, np, 3, RAYCASTING_KNOTTOL));
    }
    else if (0 != valid) result = EXIT_FAILURE;
  }
  else if (0 != valid) { /* polyline */
    nseg = np - 1;
    chain->bez = (double*)malloc(sizeof(double) * 3 * np);
    if (NULL != chain->bez) memcpy(chain->bez, ctrl, sizeof(double) * 3 * np);
    else result = EXIT_FAILURE;
  }
  chain->nseg = (0 != valid && EXIT_SUCCESS == result ? nseg : 0);
  return result;
}


/* Reverses the direction of a chain of segments. */
static void raycasting_reverse(raycasting_chain_t* chain);
static void raycasting_reverse(raycasting_chain_t* chain)
{
  const int n = chain->p * chain->nseg + 1;
  int i, c;
  for (i = 0; i < n / 2; ++i) {
    for (c = 0; c < 3; ++c) {
      const double x = chain->bez[3 * i + c];
      chain->bez[3 * i + c] = chain->bez[3 * (n - 1 - i) + c];
      chain->bez[3 * (n - 1 - i) + c] = x;
    }
  }
}


/**
 * Trim loops of the current profiles as pieces of the scene (trim: first, count). The profiles of a
 * loop (linkage) are chained in order, but one that meets the end comes first (reversed if needed,
 * duplicates dropped), and a gap that remains is closed (repair, raycasting_bridge). The count is zero without profiles, or if a profile
 * is invalid or a gap remains (no repair).
 */
static int raycasting_loops(raycasting_parser_t* parser, raycasting_scene_t* scene, int trim[2]);
static int raycasting_loops(raycasting_parser_t* parser, raycasting_scene_t* scene, int trim[2])
{
  const int first = scene->ncurves, nfloats = scene->ncurvefloats, n = parser->nprof - parser->pfirst;
  raycasting_chain_t* const chains = (raycasting_chain_t*)calloc(LIBXS_MAX(n, 1), sizeof(raycasting_chain_t));
  double dom[4]; /* knots of the surface */
  int result = (NULL != chains ? EXIT_SUCCESS : EXIT_FAILURE), valid = 1, a = 0, b, i, j, k;
  dom[0] = parser->uknots.data[0];
  dom[1] = parser->uknots.data[parser->uknots.size - 1];
  dom[2] = parser->vknots.data[0];
  dom[3] = parser->vknots.data[parser->vknots.size - 1];
  for (i = 0; i < n && EXIT_SUCCESS == result && 0 != valid; ++i) {
    result = raycasting_segments(parser, parser->pfirst + i, chains + i);
    if (0 == chains[i].nseg) valid = 0;
  }
  while (a < n && EXIT_SUCCESS == result && 0 != valid) { /* a loop: profiles a to b - 1 (linkage) */
    for (b = a + 1; b < n && RAYCASTING_ADD_TO_CURRENT == (int)parser->profiles.data[parser->prof[parser->pfirst + b]];) ++b;
    for (i = a; i < b; ++i) { /* duplicates: the same points (either direction) as a profile before */
      const int np = chains[i].p * chains[i].nseg + 1;
      for (j = a; j < i && 0 == chains[i].used; ++j) {
        if (chains[j].p == chains[i].p && chains[j].nseg == chains[i].nseg) {
          int same = 1, flip = 1;
          for (k = 0; k < 3 * np && (0 != same || 0 != flip); ++k) {
            if (chains[i].bez[k] != chains[j].bez[k]) same = 0;
            if (chains[i].bez[k] != chains[j].bez[3 * (np - 1 - k / 3) + k % 3]) flip = 0;
          }
          if (0 != same || 0 != flip) chains[i].used = 1;
        }
      }
    }
    for (i = a; i < b && 0 != chains[i].used;) ++i; /* the first profile (not a duplicate) starts the cycle */
    if (i < b) {
      const double* const start = chains[i].bez;
      double end[3];
      int c = i, flip = 0;
      while (0 <= c && EXIT_SUCCESS == result && 0 != valid) {
        const raycasting_chain_t* const chain = chains + c;
        int next = -1;
        if (0 != flip) raycasting_reverse(chains + c);
        if (c != i && RAYCASTING_TRIMTOL < raycasting_gap(end, chain->bez)) { /* a gap */
          if (0 != parser->repair) result = raycasting_bridge(scene, end, chain->bez, dom);
          else valid = 0;
        }
        for (k = 0; k < chain->nseg && EXIT_SUCCESS == result; ++k) {
          result = raycasting_curve(scene, chain->bez + 3 * chain->p * k, chain->p, 0);
        }
        memcpy(end, chain->bez + 3 * chain->p * chain->nseg, sizeof(end));
        chains[c].used = 1;
        for (j = a; j < b && 0 > next; ++j) { /* a profile that meets the end (either direction) */
          if (0 == chains[j].used) {
            if (raycasting_gap(end, chains[j].bez) <= RAYCASTING_TRIMTOL) {
              next = j;
              flip = 0;
            }
            else if (raycasting_gap(end, chains[j].bez + 3 * chains[j].p * chains[j].nseg) <= RAYCASTING_TRIMTOL) {
              next = j;
              flip = 1;
            }
          }
        }
        for (j = a; j < b && 0 > next; ++j) { /* else the next one in order, its nearer end first */
          if (0 == chains[j].used) {
            next = j;
            flip = (raycasting_gap(end, chains[j].bez + 3 * chains[j].p * chains[j].nseg) < raycasting_gap(end, chains[j].bez));
          }
        }
        if (0 > next && RAYCASTING_TRIMTOL < raycasting_gap(end, start)) { /* closes the cycle */
          if (0 != parser->repair) result = raycasting_bridge(scene, end, start, dom);
          else valid = 0;
        }
        c = next;
      }
    }
    a = b;
  }
  for (i = 0; i < n && NULL != chains; ++i) free(chains[i].bez);
  free(chains);
  trim[0] = first;
  trim[1] = scene->ncurves - first;
  if (0 == valid) { /* not trimmed */
    scene->ncurves = first;
    scene->ncurvefloats = nfloats;
    trim[1] = 0;
    ++parser->ntrimskip;
  }
  return result;
}


/* Rotation about an axis (any length, zero: none) by an angle (radians), as the transform m (rows of A | t). */
static void raycasting_xform_rotation(double m[12], const double axis[3], double angle);
static void raycasting_xform_rotation(double m[12], const double axis[3], double angle)
{
  const double len = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
  const double c = (0 < len ? cos(angle) : 1.0), s = (0 < len ? sin(angle) : 0.0);
  double k[3];
  int i, j;
  for (i = 0; i < 3; ++i) k[i] = (0 < len ? axis[i] / len : 0);
  for (i = 0; i < 3; ++i) {
    for (j = 0; j < 3; ++j) m[4 * i + j] = (i == j ? c : 0.0) + (1.0 - c) * k[i] * k[j];
    m[4 * i + 3] = 0;
  }
  m[1] -= s * k[2]; /* plus the cross-product matrix of k, times s */
  m[2] += s * k[1];
  m[4] += s * k[2];
  m[6] -= s * k[0];
  m[8] -= s * k[1];
  m[9] += s * k[0];
}


/* Product c = a b of two transforms (rows of A | t): b applies first; c may be a or b. */
static void raycasting_xform_mul(double c[12], const double a[12], const double b[12]);
static void raycasting_xform_mul(double c[12], const double a[12], const double b[12])
{
  double r[12];
  int i, j;
  for (i = 0; i < 3; ++i) {
    for (j = 0; j < 4; ++j) {
      r[4 * i + j] = a[4 * i + 0] * b[0 + j] + a[4 * i + 1] * b[4 + j] + a[4 * i + 2] * b[8 + j] + (3 == j ? a[4 * i + 3] : 0);
    }
  }
  memcpy(c, r, sizeof(r));
}


/* Transform as diagonal (scale, ones by default) and translation (zero by default). */
static void raycasting_xform_affine(double m[12], const double scale[3], const double translation[3]);
static void raycasting_xform_affine(double m[12], const double scale[3], const double translation[3])
{
  int i, j;
  for (i = 0; i < 3; ++i) {
    for (j = 0; j < 3; ++j) m[4 * i + j] = (i == j ? (NULL != scale ? scale[i] : 1.0) : 0.0);
    m[4 * i + 3] = (NULL != translation ? translation[i] : 0.0);
  }
}


/* Applies a transform node (fields read) to the parser's transform: the node's transform applies first. */
static void raycasting_xform_node(raycasting_parser_t* parser);
static void raycasting_xform_node(raycasting_parser_t* parser)
{
  const raycasting_xfields_t* const f = &parser->xfields;
  double m[12], n[12];
  int i;
  if ('R' == f->kind) raycasting_xform_rotation(m, f->rotation, f->rotation[3]);
  else if ('A' == f->kind) {
    double axis[3];
    for (i = 0; i < 3; ++i) axis[i] = (i == f->axis ? 1.0 : 0.0);
    raycasting_xform_rotation(m, axis, f->angle);
  }
  else if ('T' == f->kind) raycasting_xform_affine(m, NULL, f->translation);
  else if ('S' == f->kind) raycasting_xform_affine(m, f->scale, NULL);
  else if ('M' == f->kind) { /* row vectors (Inventor): x M, translation in the last row */
    for (i = 0; i < 3; ++i) {
      m[4 * i + 0] = f->matrix[0 + i];
      m[4 * i + 1] = f->matrix[4 + i];
      m[4 * i + 2] = f->matrix[8 + i];
      m[4 * i + 3] = f->matrix[12 + i];
    }
  }
  else { /* Transform: T C R SR S SR^-1 C^-1 */
    double minus[3];
    for (i = 0; i < 3; ++i) minus[i] = -f->center[i];
    raycasting_xform_affine(m, NULL, f->translation);
    raycasting_xform_affine(n, NULL, f->center);
    raycasting_xform_mul(m, m, n);
    raycasting_xform_rotation(n, f->rotation, f->rotation[3]);
    raycasting_xform_mul(m, m, n);
    raycasting_xform_rotation(n, f->orientation, f->orientation[3]);
    raycasting_xform_mul(m, m, n);
    raycasting_xform_affine(n, f->scale, NULL);
    raycasting_xform_mul(m, m, n);
    raycasting_xform_rotation(n, f->orientation, -f->orientation[3]);
    raycasting_xform_mul(m, m, n);
    raycasting_xform_affine(n, NULL, minus);
    raycasting_xform_mul(m, m, n);
  }
  raycasting_xform_mul(parser->xform, parser->xform, m);
}


/* Turns the current NURBS surface into Bezier patches (decomposed in v, then in u, homogeneous). */
static int raycasting_nurbs(raycasting_parser_t* parser, raycasting_scene_t* scene, const double reparam[2]);
static int raycasting_nurbs(raycasting_parser_t* parser, raycasting_scene_t* scene, const double reparam[2])
{
  const int nu = parser->nu, nv = parser->nv, pu = parser->uknots.size - nu - 1, pv = parser->vknots.size - nv - 1;
  const int first = scene->npatches;
  double *vgrid = NULL, *tgrid = NULL, *ugrid = NULL, *moved = NULL, *net = NULL, extent = 1;
  int result = EXIT_SUCCESS, valid = 0, su = 0, sv = 0, i, j;
  if (1 <= pu && RAYCASTING_MAXLOWER >= pu && 1 <= pv && RAYCASTING_MAXLOWER >= pv && 0 < nu && 0 < nv
      && parser->coord_count >= nu * nv)
  {
    const double* src = parser->pool.data + RAYCASTING_POINT * (size_t)parser->coord_start;
    const double* const m = parser->xform;
    if (1 != m[0] || 0 != m[1] || 0 != m[2] || 0 != m[3] || 0 != m[4] || 1 != m[5] || 0 != m[6] || 0 != m[7] || 0 != m[8]
        || 0 != m[9] || 1 != m[10] || 0 != m[11])
    { /* transformed: homogeneous points (x w, y w, z w, w) become (A x w + t w, w) */
      moved = (double*)malloc(sizeof(double) * RAYCASTING_POINT * nu * nv);
      if (NULL != moved) {
        for (i = 0; i < nu * nv; ++i) {
          const double* const p = src + RAYCASTING_POINT * (size_t)i;
          double* const q = moved + RAYCASTING_POINT * (size_t)i;
          for (j = 0; j < 3; ++j) q[j] = m[4 * j + 0] * p[0] + m[4 * j + 1] * p[1] + m[4 * j + 2] * p[2] + m[4 * j + 3] * p[3];
          q[3] = p[3];
        }
        src = moved;
      }
      else result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      valid = (EXIT_SUCCESS == raycasting_decompose(&vgrid, &sv, &parser->vknots, parser->uniform[1], src, nv, nu) ? 1 : 0);
    }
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
        double* const breaks = (double*)malloc(sizeof(double) * (su + sv + 2)); /* u, then v */
        int trim[2] = {0, 0};
        free(tgrid);
        tgrid = (double*)malloc(sizeof(double) * RAYCASTING_POINT * nu2 * nv2);
        if (NULL != tgrid && NULL != breaks) {
          raycasting_transpose(tgrid, ugrid, nv2, nu2); /* back to u fastest */
          if (0 != parser->trim && parser->pfirst < parser->nprof) { /* trimmed (knots as given) */
            if (0 == parser->repaired && 0 == parser->uniform[0] && 0 == parser->uniform[1]) {
              result = raycasting_loops(parser, scene, trim);
              if (0 < trim[1]) ++scene->ntrimmed;
            }
            else ++parser->ntrimskip;
          }
          raycasting_breaks(breaks, &parser->uknots, nu);
          raycasting_breaks(breaks + su + 1, &parser->vknots, nv);
        }
        else result = EXIT_FAILURE;
        if (EXIT_SUCCESS == result && (parser->maxdeg < pu || parser->maxdeg < pv)) { /* lowered: one patch at a time */
          net = (double*)malloc(sizeof(double) * RAYCASTING_POINT * (pu + 1) * (pv + 1));
          if (NULL != net) {
            double lo[3], hi[3];
            int k, c;
            for (k = 0; k < nu2 * nv2; ++k) { /* extent of the surface (its control points) */
              const double* const point = tgrid + RAYCASTING_POINT * (size_t)k;
              for (c = 0; c < 3; ++c) {
                const double value = point[c] / point[3];
                lo[c] = (0 == k ? value : LIBXS_MIN(lo[c], value));
                hi[c] = (0 == k ? value : LIBXS_MAX(hi[c], value));
              }
            }
            extent = sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1])
                          + (hi[2] - lo[2]) * (hi[2] - lo[2]));
            if (!(0 < extent)) extent = 1;
            ++parser->nlower;
          }
          else result = EXIT_FAILURE;
        }
        for (j = 0; j < sv && EXIT_SUCCESS == result; ++j) {
          for (i = 0; i < su && EXIT_SUCCESS == result; ++i) {
            double box[4];
            box[0] = breaks[i];
            box[1] = breaks[i + 1];
            box[2] = breaks[su + 1 + j];
            box[3] = breaks[su + 2 + j];
            if (NULL == net) {
              result = raycasting_append(scene, tgrid, nu2, pu, pv, i, j, parser->material, reparam, parser->normalize,
                parser->elevate, parser->maxdeg, box, trim, &parser->nweights);
            }
            else {
              int k;
              for (k = 0; k <= pv; ++k) {
                memcpy(net + (size_t)RAYCASTING_POINT * (pu + 1) * k,
                  tgrid + RAYCASTING_POINT * ((size_t)(j * pv + k) * nu2 + (size_t)i * pu),
                  sizeof(double) * RAYCASTING_POINT * (pu + 1));
              }
              result = raycasting_lower(parser, scene, net, pu, pv, box, trim, parser->tolerance * extent, extent, 0);
            }
          }
        }
        free(breaks);
      }
    }
  }
  if (EXIT_SUCCESS == result && 0 == valid) ++parser->nskip;
  else if (EXIT_SUCCESS == result && first == scene->npatches) ++scene->nempty; /* all patches dropped (weights) */
  if (EXIT_SUCCESS == result && first < scene->npatches) { /* patches of one more surface (its place in the file) */
    result = raycasting_grow((void**)&parser->surface, &parser->maxsurface, first, scene->npatches - first, sizeof(int));
    for (i = first; i < scene->npatches && EXIT_SUCCESS == result; ++i) parser->surface[i] = scene->nfile - 1;
    ++parser->nsurfaces;
  }
  free(vgrid);
  free(tgrid);
  free(ugrid);
  free(moved);
  free(net);
  return result;
}


/* Product of two scalar Bernstein patches of degrees pu and pv (u fastest): degrees 2 pu and 2 pv. */
static void raycasting_bmul(double out[], const double a[], const double b[], int pu, int pv);
static void raycasting_bmul(double out[], const double a[], const double b[], int pu, int pv)
{
  const int nu = 2 * pu + 1;
  int i, j, k, l;
  for (i = 0; i < nu * (2 * pv + 1); ++i) out[i] = 0;
  for (j = 0; j <= pv; ++j) {
    for (l = 0; l <= pv; ++l) {
      const double fv = raycasting_choose(pv, j) * raycasting_choose(pv, l) / raycasting_choose(2 * pv, j + l);
      for (i = 0; i <= pu; ++i) {
        for (k = 0; k <= pu; ++k) {
          const double fu = raycasting_choose(pu, i) * raycasting_choose(pu, k) / raycasting_choose(2 * pu, i + k);
          out[(j + l) * nu + i + k] += fu * fv * a[j * (pu + 1) + i] * b[l * (pu + 1) + k];
        }
      }
    }
  }
}


/* Patch of a shape (homogeneous net, u fastest): transformed, then appended or lowered. */
static int raycasting_place(raycasting_parser_t* parser, raycasting_scene_t* scene, double net[], int pu, int pv);
static int raycasting_place(raycasting_parser_t* parser, raycasting_scene_t* scene, double net[], int pu, int pv)
{
  const double* const m = parser->xform;
  const double box[4] = {0, 1, 0, 1};
  const int trim[2] = {0, 0}, n = (pu + 1) * (pv + 1);
  double lo[3], hi[3], extent;
  int result, i, c;
  for (i = 0; i < n; ++i) { /* (A x w + t w, w), and the extent */
    double* const p = net + RAYCASTING_POINT * i;
    double q[3];
    for (c = 0; c < 3; ++c) q[c] = m[4 * c + 0] * p[0] + m[4 * c + 1] * p[1] + m[4 * c + 2] * p[2] + m[4 * c + 3] * p[3];
    for (c = 0; c < 3; ++c) {
      p[c] = q[c];
      lo[c] = (0 == i ? q[c] / p[3] : LIBXS_MIN(lo[c], q[c] / p[3]));
      hi[c] = (0 == i ? q[c] / p[3] : LIBXS_MAX(hi[c], q[c] / p[3]));
    }
  }
  extent = sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
  if (!(0 < extent)) extent = 1;
  if (parser->maxdeg >= pu && parser->maxdeg >= pv) {
    result = raycasting_append(scene, net, pu + 1, pu, pv, 0, 0, parser->material, parser->reparam, parser->normalize,
      parser->elevate, parser->maxdeg, box, trim, &parser->nweights);
  }
  else {
    result = raycasting_lower(parser, scene, net, pu, pv, box, trim, parser->tolerance * extent, extent, 0);
    parser->lowered = 1;
  }
  return result;
}


/**
 * Patches of a disk (radius r) in the plane, homogeneous (x w, y w, w): an inner square (k = 0, degrees 1 and 1),
 * and a ring of four pieces (k = 1..4, degrees 2 and 1) between the square and quarter circles. None of them
 * collapses an edge. Returns the degree in u.
 */
static int raycasting_disk(double net[], int k, double r);
static int raycasting_disk(double net[], int k, double r)
{
  /* unit radius: square of half-width a = sqrt(2) / 4, quarter circle (c = sqrt(1/2)), homogeneous */
  const double square[] = {-RAYCASTING_A, -RAYCASTING_A, 1, RAYCASTING_A, -RAYCASTING_A, 1, -RAYCASTING_A, RAYCASTING_A, 1,
    RAYCASTING_A, RAYCASTING_A, 1};
  const double ring[] = {RAYCASTING_A, -RAYCASTING_A, 1, 0.25, 0, RAYCASTING_C, RAYCASTING_A, RAYCASTING_A, 1, RAYCASTING_C,
    -RAYCASTING_C, 1, 1, 0, RAYCASTING_C, RAYCASTING_C, RAYCASTING_C, 1};
  const double ck = cos(0.5 * M_PI * (k - 1)), sk = sin(0.5 * M_PI * (k - 1));
  const double* const src = (0 == k ? square : ring);
  int i;
  for (i = 0; i < (0 == k ? 4 : 6); ++i) { /* scaled by r, and rotated by (k - 1) quarter turns */
    net[3 * i + 0] = r * (ck * src[3 * i + 0] - sk * src[3 * i + 1]);
    net[3 * i + 1] = r * (sk * src[3 * i + 0] + ck * src[3 * i + 1]);
    net[3 * i + 2] = src[3 * i + 2];
  }
  return (0 == k ? 1 : 2);
}


/**
 * Sphere, Cube, Cylinder, or Cone as exact patches (Inventor: centered, axis y). A sphere maps the patches of
 * a disk onto either hemisphere (inverse stereographic projection: degrees doubled), which keeps every edge.
 * Only the apex of a cone collapses an edge (a point of the surface itself).
 */
static int raycasting_shape(raycasting_parser_t* parser, raycasting_scene_t* scene);
static int raycasting_shape(raycasting_parser_t* parser, raycasting_scene_t* scene)
{
  const double r = parser->sfields[0], h = 0.5 * parser->sfields[1];
  const int first = scene->npatches;
  double net[RAYCASTING_POINT * 5 * 3], disk[3 * 3 * 2], f[3][3 * 2], g[5][5 * 3];
  int result = EXIT_SUCCESS, k, i, j, s;
  parser->lowered = 0;
  if ('C' == parser->shape) { /* six bilinear faces */
    double e[3];
    e[0] = 0.5 * parser->sfields[0];
    e[1] = h;
    e[2] = 0.5 * parser->sfields[2];
    for (k = 0; k < 6 && EXIT_SUCCESS == result; ++k) {
      const int axis = k / 2, a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
      for (j = 0; j < 2; ++j) {
        for (i = 0; i < 2; ++i) {
          double* const p = net + RAYCASTING_POINT * (2 * j + i);
          p[axis] = (0 == k % 2 ? -e[axis] : e[axis]);
          p[a1] = (0 == i ? -e[a1] : e[a1]);
          p[a2] = (0 == j ? -e[a2] : e[a2]);
          p[3] = 1;
        }
      }
      result = raycasting_place(parser, scene, net, 1, 1);
    }
  }
  else if ('S' == parser->shape) { /* (2 S W, 2 T W, W^2 - S^2 - T^2, W^2 + S^2 + T^2) of a disk (S, T, W) */
    for (s = 0; s < 2; ++s) {
      for (k = 0; k < 5 && EXIT_SUCCESS == result; ++k) {
        const int du = raycasting_disk(disk, k, 1), nd = (du + 1) * 2, nh = (2 * du + 1) * 3;
        for (i = 0; i < nd; ++i) {
          for (j = 0; j < 3; ++j) f[j][i] = disk[3 * i + j];
        }
        raycasting_bmul(g[0], f[0], f[2], du, 1); /* S W */
        raycasting_bmul(g[1], f[1], f[2], du, 1); /* T W */
        raycasting_bmul(g[2], f[2], f[2], du, 1); /* W^2 */
        raycasting_bmul(g[3], f[0], f[0], du, 1); /* S^2 */
        raycasting_bmul(g[4], f[1], f[1], du, 1); /* T^2 */
        for (i = 0; i < nh; ++i) {
          double* const p = net + RAYCASTING_POINT * i;
          p[0] = 2 * r * g[0][i];
          p[1] = (0 == s ? 1 : -1) * r * (g[2][i] - g[3][i] - g[4][i]); /* hemisphere of y */
          p[2] = 2 * r * g[1][i];
          p[3] = g[2][i] + g[3][i] + g[4][i];
        }
        result = raycasting_place(parser, scene, net, 2 * du, 2);
      }
    }
  }
  else { /* cylinder or cone: sides (four quarters), and caps (disks) */
    const double top = ('N' == parser->shape ? 0 : r);
    const double arc[] = {RAYCASTING_C, -RAYCASTING_C, 1, 1, 0, RAYCASTING_C, RAYCASTING_C, RAYCASTING_C, 1}; /* (x w, z w, w) */
    for (k = 0; k < 4 && EXIT_SUCCESS == result && 0 != (1 & parser->parts); ++k) {
      const double ck = cos(0.5 * M_PI * k), sk = sin(0.5 * M_PI * k);
      for (j = 0; j < 2; ++j) { /* bottom (v = 0), then top; a cone's top collapses to its apex */
        const double scale = (0 == j ? r : top);
        for (i = 0; i < 3; ++i) {
          double* const p = net + RAYCASTING_POINT * (3 * j + i);
          const double x = arc[3 * i + 0] * scale, z = arc[3 * i + 1] * scale, w = arc[3 * i + 2];
          p[0] = ck * x - sk * z;
          p[1] = (0 == j ? -h : h) * (0 == j || 0 != top ? w : 1); /* apex: one point (degree 1 along the height) */
          p[2] = sk * x + ck * z;
          p[3] = (0 == j || 0 != top ? w : 1);
        }
      }
      result = raycasting_place(parser, scene, net, 2, 1);
    }
    for (s = 0; s < 2; ++s) { /* bottom, top */
      if ((0 == s ? 0 != (4 & parser->parts) : (0 != (2 & parser->parts) && 'Y' == parser->shape))) {
        for (k = 0; k < 5 && EXIT_SUCCESS == result; ++k) {
          const int du = raycasting_disk(disk, k, r);
          for (i = 0; i < (du + 1) * 2; ++i) {
            double* const p = net + RAYCASTING_POINT * i;
            p[0] = disk[3 * i + 0];
            p[1] = (0 == s ? -h : h) * disk[3 * i + 2];
            p[2] = disk[3 * i + 1];
            p[3] = disk[3 * i + 2];
          }
          result = raycasting_place(parser, scene, net, du, 1);
        }
      }
    }
  }
  if (0 != parser->lowered) ++parser->nlower;
  if (EXIT_SUCCESS == result && first == scene->npatches) ++scene->nempty; /* no parts */
  if (EXIT_SUCCESS == result && first < scene->npatches) { /* one more surface (its place in the file) */
    result = raycasting_grow((void**)&parser->surface, &parser->maxsurface, first, scene->npatches - first, sizeof(int));
    for (i = first; i < scene->npatches && EXIT_SUCCESS == result; ++i) parser->surface[i] = scene->nfile - 1;
    ++parser->nsurfaces;
  }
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
  else if ((raycasting_node_pcoord2 == kind || raycasting_node_pcoord3 == kind) && 0 == strcmp("point", name)) {
    const int dim = (raycasting_node_pcoord2 == kind ? 2 : 3);
    int nnan = 0;
    result = raycasting_values(parser, dim, &nnan);
    if (EXIT_SUCCESS == result) {
      const int n = parser->values.size / dim;
      parser->pc_start = parser->pcoords.size / 3;
      parser->pc_count = (0 == nnan ? n : 0); /* not a number: profiles of these coordinates are invalid */
      for (i = 0; i < n && EXIT_SUCCESS == result; ++i) { /* homogeneous (U, V, W) */
        const double* const v = parser->values.data + (size_t)dim * i;
        for (c = 0; c < 2 && EXIT_SUCCESS == result; ++c) result = raycasting_array_push(&parser->pcoords, v[c]);
        if (EXIT_SUCCESS == result) result = raycasting_array_push(&parser->pcoords, 3 == dim ? v[2] : 1.0);
      }
    }
  }
  else if (raycasting_node_profile == kind) {
    if (0 == strcmp("index", name) || 0 == strcmp("knotVector", name)) {
      raycasting_array_t* const dst = ('i' == name[0] ? &parser->pindex : &parser->pknots);
      int nnan = 0;
      result = raycasting_values(parser, 1, &nnan);
      dst->size = 0;
      for (i = 0; i < parser->values.size && EXIT_SUCCESS == result; ++i) {
        result = raycasting_array_push(dst, parser->values.data[i]);
      }
      if (0 != nnan) parser->pinvalid = 1;
    }
    else if (0 == strcmp("linkage", name)) {
      if ('w' == raycasting_lex(&parser->lex)) {
        if (0 == strcmp("START_NEW", parser->lex.token)) parser->plinkage = RAYCASTING_START_NEW;
        else if (0 == strcmp("ADD_TO_CURRENT", parser->lex.token)) parser->plinkage = RAYCASTING_ADD_TO_CURRENT;
        else parser->plinkage = RAYCASTING_START_FIRST;
      }
      else result = EXIT_FAILURE;
    }
  }
  else if (raycasting_node_xform == kind) {
    raycasting_xfields_t* const f = &parser->xfields;
    const char* const fields[] = {"translation", "rotation", "scaleFactor", "scaleOrientation", "center", "matrix", "angle"};
    const int counts[] = {3, 4, 3, 4, 3, 16, 1};
    double* dst[7];
    dst[0] = f->translation;
    dst[1] = f->rotation;
    dst[2] = f->scale;
    dst[3] = f->orientation;
    dst[4] = f->center;
    dst[5] = f->matrix;
    dst[6] = &f->angle;
    for (i = 0; i < 7; ++i) {
      if (0 == strcmp(fields[i], name)) {
        result = raycasting_values(parser, counts[i], NULL);
        for (c = 0; c < counts[i] && EXIT_SUCCESS == result; ++c) {
          if (c < parser->values.size) dst[i][c] = parser->values.data[c];
          else result = EXIT_FAILURE;
        }
      }
    }
    if (0 == strcmp("axis", name)) { /* RotationXYZ: X, Y, or Z */
      if ('w' == raycasting_lex(&parser->lex)) f->axis = LIBXS_CLMP(toupper((unsigned char)parser->lex.token[0]) - 'X', 0, 2);
      else result = EXIT_FAILURE;
    }
  }
  else if (raycasting_node_shape == kind) {
    if (0 == strcmp("parts", name)) { /* e.g., ALL, SIDES, or (SIDES | TOP) */
      const char* const token = parser->lex.token;
      int next = raycasting_lex(&parser->lex), list = ('w' == next && '(' == token[0]);
      parser->parts = 0;
      while ('w' == next) {
        if (NULL != strstr(token, "SIDES")) parser->parts |= 1;
        if (NULL != strstr(token, "TOP")) parser->parts |= 2;
        if (NULL != strstr(token, "BOTTOM")) parser->parts |= 4;
        if (NULL != strstr(token, "ALL")) parser->parts |= 7;
        next = ((0 != list && NULL == strchr(token, ')')) ? raycasting_lex(&parser->lex) : 0);
      }
      if (0 != list && 0 != next) result = EXIT_FAILURE;
    }
    else {
      const char* const fields[] = {"radius", "bottomRadius", "width", "height", "depth"};
      const int slot[] = {0, 0, 0, 1, 2};
      for (i = 0; i < 5; ++i) {
        if (0 == strcmp(fields[i], name)) {
          result = raycasting_values(parser, 1, NULL);
          if (EXIT_SUCCESS == result) parser->sfields[slot[i]] = parser->values.data[0];
        }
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
        if (0 != nnan || 0 != descending) {
          ++parser->nrepair;
          parser->repaired = 1;
        }
      } /* else: no knots, the surface is skipped */
    }
  }
  return result;
}


/* Keeps the profile just read as a record (its points copied): invalid ones keep no points. */
static int raycasting_profile(raycasting_parser_t* parser);
static int raycasting_profile(raycasting_parser_t* parser)
{
  const int np = parser->pindex.size, nk = (0 != parser->plinear ? 0 : parser->pknots.size);
  int result = raycasting_grow((void**)&parser->prof, &parser->maxprof, parser->nprof, 1, sizeof(int));
  int valid = (0 == parser->pinvalid && 0 < np && (0 != parser->plinear || np < nk)), i, c;
  for (i = 0; i < np && 0 != valid; ++i) {
    const double index = parser->pindex.data[i];
    valid = (0 <= index && index < parser->pc_count && index == floor(index));
  }
  if (EXIT_SUCCESS == result) {
    if (RAYCASTING_START_FIRST == parser->plinkage) parser->pfirst = parser->nprof;
    parser->prof[parser->nprof++] = parser->profiles.size;
    result = raycasting_array_push(&parser->profiles, parser->plinkage);
  }
  if (EXIT_SUCCESS == result) result = raycasting_array_push(&parser->profiles, 0 != valid ? np : 0);
  if (EXIT_SUCCESS == result) result = raycasting_array_push(&parser->profiles, 0 != valid ? nk : 0);
  for (i = 0; i < np && 0 != valid && EXIT_SUCCESS == result; ++i) {
    const double* const v = parser->pcoords.data + 3 * ((size_t)parser->pc_start + (int)parser->pindex.data[i]);
    for (c = 0; c < 3 && EXIT_SUCCESS == result; ++c) result = raycasting_array_push(&parser->profiles, v[c]);
  }
  for (i = 0; i < nk && 0 != valid && EXIT_SUCCESS == result; ++i) {
    result = raycasting_array_push(&parser->profiles, parser->pknots.data[i]);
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
    frame->pc_start = parser->pc_start;
    frame->pc_count = parser->pc_count;
    frame->nprof = parser->nprof;
    frame->pfirst = parser->pfirst;
    frame->nprofiles = parser->profiles.size;
    memcpy(frame->xform, parser->xform, sizeof(frame->xform));
    if (0 == strcmp("Separator", name)) frame->kind = raycasting_node_separator;
    else if (0 == strcmp("TransformSeparator", name)) frame->kind = raycasting_node_xseparator;
    else if (0 == strcmp("Rotation", name) || 0 == strcmp("RotationXYZ", name) || 0 == strcmp("Translation", name)
             || 0 == strcmp("Scale", name) || 0 == strcmp("Transform", name) || 0 == strcmp("MatrixTransform", name))
    {
      raycasting_xfields_t* const f = &parser->xfields;
      const double zero[4] = {0, 0, 1, 0}; /* rotation: axis z, angle zero */
      int i;
      frame->kind = raycasting_node_xform;
      memset(f, 0, sizeof(*f));
      memcpy(f->rotation, zero, sizeof(zero));
      memcpy(f->orientation, zero, sizeof(zero));
      f->scale[0] = f->scale[1] = f->scale[2] = 1;
      for (i = 0; i < 4; ++i) f->matrix[5 * i] = 1;
      f->kind = ('M' == name[0] ? 'M' : ('S' == name[0] ? 'S' : ('R' == name[0] ? ('\0' == name[8] ? 'R' : 'A')
                                                                                 : ('\0' == name[9] ? 'F' : 'T'))));
    }
    else if (0 == strcmp("ProfileCoordinate2", name)) frame->kind = raycasting_node_pcoord2;
    else if (0 == strcmp("ProfileCoordinate3", name)) frame->kind = raycasting_node_pcoord3;
    else if (0 == strcmp("NurbsProfile", name) || 0 == strcmp("LinearProfile", name)) {
      frame->kind = raycasting_node_profile;
      parser->pindex.size = parser->pknots.size = 0;
      parser->plinkage = RAYCASTING_START_FIRST;
      parser->pinvalid = 0;
      parser->plinear = ('L' == name[0]);
    }
    else if (0 == strcmp("Sphere", name) || 0 == strcmp("Cube", name) || 0 == strcmp("Cylinder", name)
             || 0 == strcmp("Cone", name))
    { /* Inventor's defaults: radius 1, width, height, and depth 2, all parts */
      frame->kind = raycasting_node_shape;
      parser->shape = ('S' == name[0] ? 'S' : ('u' == name[1] ? 'C' : ('y' == name[1] ? 'Y' : 'N')));
      parser->sfields[0] = ('C' == parser->shape ? 2 : 1);
      parser->sfields[1] = parser->sfields[2] = 2;
      parser->parts = 7;
      ++scene->nfile;
    }
    else if (0 == strcmp("Coordinate3", name)) frame->kind = raycasting_node_coord3;
    else if (0 == strcmp("Coordinate4", name)) frame->kind = raycasting_node_coord4;
    else if (0 == strcmp("NurbsSurface", name)) {
      frame->kind = raycasting_node_nurbs;
      parser->nu = parser->nv = parser->uknots.size = parser->vknots.size = 0;
      parser->uniform[0] = parser->uniform[1] = parser->repaired = 0;
      ++scene->nfile;
    }
    else if (0 == strcmp("Material", name)) {
      const int material = raycasting_material(scene);
      frame->kind = raycasting_node_material;
      if (0 <= material) parser->material = material;
      else result = EXIT_FAILURE;
    }
    else { /* a shape node not read (ledger) */
      int i;
      for (i = 0; i < RAYCASTING_NSHAPES; ++i) {
        if (0 == strcmp(raycasting_shapes[i], name)) ++parser->nignored[i];
      }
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
    else if (raycasting_node_shape == frame->kind) result = raycasting_shape(parser, scene);
    else if (raycasting_node_profile == frame->kind) result = raycasting_profile(parser);
    else if (raycasting_node_xform == frame->kind) raycasting_xform_node(parser);
    else if (raycasting_node_xseparator == frame->kind) memcpy(parser->xform, frame->xform, sizeof(parser->xform));
    if (0 <= frame->def) parser->names[frame->def].material = parser->material;
    if (raycasting_node_separator == frame->kind) {
      memcpy(parser->xform, frame->xform, sizeof(parser->xform));
      parser->coord_start = frame->coord_start;
      parser->coord_count = frame->coord_count;
      parser->material = frame->material;
      parser->pc_start = frame->pc_start;
      parser->pc_count = frame->pc_count;
      parser->nprof = frame->nprof; /* profiles of the Separator are gone */
      parser->pfirst = frame->pfirst;
      parser->profiles.size = frame->nprofiles;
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


/* Axis that points up: 2 (z) if an Info node mentions IGES (CAD conversion), otherwise 1 (y, Open Inventor). */
static int raycasting_up(const char text[], size_t size);
static int raycasting_up(const char text[], size_t size)
{
  size_t i = 0, j;
  int result = 1, quoted = 0, info = 0;
  for (; i < size && 1 == result; ++i) {
    if ('"' == text[i]) {
      quoted = !quoted;
      if (0 != quoted && 0 != info) { /* string of an Info node: look for "IGES" as a word */
        for (j = i + 1; j + 4 <= size && '"' != text[j] && 1 == result; ++j) {
          if (0 == isalpha((unsigned char)text[j - 1]) && 'i' == tolower((unsigned char)text[j])
              && 'g' == tolower((unsigned char)text[j + 1]) && 'e' == tolower((unsigned char)text[j + 2])
              && 's' == tolower((unsigned char)text[j + 3]))
          {
            result = 2;
          }
        }
      }
      if (0 == quoted) info = 0;
    }
    else if (0 == quoted && i + 4 <= size && 0 == strncmp(text + i, "Info", 4)
             && (0 == i || 0 == isalnum((unsigned char)text[i - 1]))
             && (i + 4 == size || 0 == isalnum((unsigned char)text[i + 4])))
    {
      info = 1;
    }
  }
  return result;
}


/**
 * Colors per surface (palette) where asked (1), or the materials as given (0), or else one gray with
 * a highlight where the materials of all patches are black (the file holds no colors to keep).
 */
static int raycasting_palette(raycasting_scene_t* scene, const int surface[], int palette, const char filename[]);
static int raycasting_palette(raycasting_scene_t* scene, const int surface[], int palette, const char filename[])
{
  static const float colors[][3] = {{0.36f, 0.52f, 0.72f}, {0.78f, 0.50f, 0.32f}, {0.50f, 0.66f, 0.46f},
    {0.82f, 0.74f, 0.52f}, {0.48f, 0.50f, 0.60f}, {0.72f, 0.38f, 0.32f}, {0.30f, 0.62f, 0.62f}, {0.58f, 0.42f, 0.62f}};
  const int ncolors = (int)(sizeof(colors) / sizeof(*colors));
  int result = EXIT_SUCCESS, black = 1, p, k, c;
  for (p = 0; p < scene->npatches && 0 != black; ++p) { /* ambient, diffuse, and specular color */
    const float* const m = scene->materials + RAYCASTING_MATERIAL * scene->patches[RAYCASTING_PATCH * p + 3];
    for (k = 0; k < 9; ++k) {
      if (0.02f < m[k]) black = 0;
    }
  }
  if (1 == palette || (0 != palette && 0 != black)) {
    const int base = scene->nmaterials, n = (1 == palette ? ncolors : 1);
    for (k = 0; k < n && EXIT_SUCCESS == result; ++k) {
      const int material = raycasting_material(scene);
      if (0 <= material) {
        float* const m = scene->materials + RAYCASTING_MATERIAL * material;
        for (c = 0; c < 3; ++c) {
          m[c] = m[3 + c] = (1 == palette ? colors[k][c] : (0.70f + 0.03f * c));
          m[6 + c] = 0.25f;
        }
        m[9] = 0.25f;
      }
      else result = EXIT_FAILURE;
    }
    for (p = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) {
      scene->patches[RAYCASTING_PATCH * p + 3] = base + surface[p] % n;
    }
    if (EXIT_SUCCESS == result && 1 != palette) {
      fprintf(stderr, "WARN: materials of \"%s\" are black, gray instead (RAYCASTING_PALETTE=0: as given)\n", filename);
    }
  }
  return result;
}


int raycasting_scene_load(raycasting_scene_t* scene, const char filename[], const double reparam[2], int normalize,
  int repair, int trim, int palette, int elevate, int maxdeg, double tolerance)
{
  FILE* const file = fopen(filename, "rb");
  raycasting_parser_t* const parser = (raycasting_parser_t*)calloc(1, sizeof(raycasting_parser_t));
  char* text = NULL;
  long size = -1;
  int result = ((NULL != file && NULL != parser && NULL != scene && NULL != reparam && 0 < reparam[0] && 0 < reparam[1]
                  && 1 <= maxdeg && RAYCASTING_MAXDEG >= maxdeg && 0 < tolerance) ? EXIT_SUCCESS : EXIT_FAILURE);
  if (NULL != scene) memset(scene, 0, sizeof(*scene));
  if (EXIT_SUCCESS == result && 0 == fseek(file, 0, SEEK_END)) size = ftell(file);
  if (0 < size && 0 == fseek(file, 0, SEEK_SET)) text = (char*)malloc(size);
  if (NULL != text && (size_t)size == fread(text, 1, size, file) && 0 == raycasting_binary(text, size)) {
    parser->lex.text = text;
    parser->lex.size = (size_t)size;
    parser->reparam = reparam;
    parser->normalize = normalize;
    parser->elevate = elevate;
    parser->maxdeg = maxdeg;
    parser->tolerance = tolerance;
    parser->repair = repair;
    parser->trim = trim;
    parser->material = raycasting_material(scene);
    raycasting_xform_affine(parser->xform, NULL, NULL);
    scene->up = raycasting_up(text, (size_t)size);
    if (0 <= parser->material) result = raycasting_parse(parser, scene);
    else result = EXIT_FAILURE;
  }
  else result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result && 0 != parser->nskip) {
    fprintf(stderr, "WARN: %i NurbsSurfaces skipped in \"%s\" (knots, degree, or control points)\n", parser->nskip,
      filename);
  }
  if (EXIT_SUCCESS == result && 0 != parser->nlower) {
    fprintf(stderr, "WARN: %i surfaces lowered to degree %i in \"%s\" (largest error %.1e of a surface's extent)\n",
      parser->nlower, maxdeg, filename, parser->lowerr);
  }
  if (EXIT_SUCCESS == result && 0 != parser->nweights) {
    fprintf(stderr, "WARN: %i patches skipped in \"%s\" (weights must be positive)\n", parser->nweights, filename);
  }
  if (EXIT_SUCCESS == result && 0 != parser->nrepair) {
    fprintf(stderr, "WARN: %i knot vectors repaired in \"%s\" (no numbers: clamped uniform, descending: mirrored)\n",
      parser->nrepair, filename);
  }
  if (EXIT_SUCCESS == result && 0 != scene->ngaps) {
    fprintf(stderr, "WARN: %i gaps of trim loops closed by lines in \"%s\"\n", scene->ngaps, filename);
  }
  if (EXIT_SUCCESS == result && 0 != parser->ntrimskip) {
    fprintf(stderr, "WARN: %i surfaces not trimmed in \"%s\" (invalid profiles, gaps, or repaired knots)\n",
      parser->ntrimskip, filename);
  }
  if (EXIT_SUCCESS == result && 0 == scene->npatches) result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result) result = raycasting_palette(scene, parser->surface, palette, filename);
  if (EXIT_SUCCESS == result) { /* ledger: every surface of the file read, skipped, or without patches */
    int i, n = 0;
    scene->surface = parser->surface;
    parser->surface = NULL;
    scene->nread = parser->nsurfaces;
    scene->nskipped = parser->nskip;
    scene->nlowered = parser->nlower;
    for (i = 0; i < RAYCASTING_NSHAPES; ++i) {
      if (0 != parser->nignored[i] && n + 48 < RAYCASTING_IGNORED) {
        n += sprintf(scene->ignored + n, "%s%s %i", 0 != n ? ", " : "", raycasting_shapes[i], parser->nignored[i]);
      }
      scene->nignored += parser->nignored[i];
    }
  }
  if (EXIT_SUCCESS != result) {
    fprintf(stderr, "ERROR: cannot read NURBS surfaces from \"%s\"\n", filename);
    raycasting_scene_release(scene);
  }
  if (NULL != parser) {
    free(parser->values.data);
    free(parser->pool.data);
    free(parser->uknots.data);
    free(parser->vknots.data);
    free(parser->pcoords.data);
    free(parser->profiles.data);
    free(parser->pindex.data);
    free(parser->pknots.data);
    free(parser->prof);
    free(parser->surface);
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
    free(scene->curves);
    free(scene->tcurve);
    free(scene->trims);
    free(scene->tmaps);
    free(scene->surface);
    memset(scene, 0, sizeof(*scene));
  }
}


/* Whether the trim pieces [first, first + count) keep (k, l) of the knots: odd winding number (on a curve: kept). */
static int raycasting_inside(const raycasting_scene_t* scene, int first, int count, double k, double l);
static int raycasting_inside(const raycasting_scene_t* scene, int first, int count, double k, double l)
{
  double sum = 0, point[2], ctrl[3 * (RAYCASTING_TRIMDEG + 1)];
  int result = 1, onto = 0, r, i;
  point[0] = k;
  point[1] = l;
  for (r = first; r < first + count && 0 == onto; ++r) {
    const float* const c = scene->curves + scene->tcurve[r];
    const int n = (int)c[0];
    double angle;
    for (i = 0; i < 3 * (n + 1); ++i) ctrl[i] = c[RAYCASTING_CURVE + i];
    if (EXIT_SUCCESS == libxs_bezier_angle(&angle, ctrl, n, 3, point)) sum += angle;
    else onto = 1;
  }
  if (0 == onto) result = (int)(1 & labs((long)floor(sum / 6.283185307179586 + 0.5)));
  return result;
}


int raycasting_scene_kept(const raycasting_scene_t* scene, int p, double u, double v)
{
  int result = 1;
  if (0 < scene->trims[2 * p + 1]) {
    const double* const m = scene->tmaps + 8 * p;
    result = raycasting_inside(scene, scene->trims[2 * p], scene->trims[2 * p + 1], (m[0] * u + m[1]) / (m[2] * u + m[3]),
      (m[4] * v + m[5]) / (m[6] * v + m[7]));
  }
  return result;
}


void raycasting_camera(float frame[], const raycasting_scene_t* scene, double angle, int up, int width, int height)
{
  const double fov = 40.0 * M_PI / 180.0, elevation = 20.0 * M_PI / 180.0;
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


void raycasting_net(float net[], const float points[], int pu, int pv, const float domain[], double scale[2])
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
  if (NULL != scale) {
    scale[0] = cu;
    scale[1] = cv;
  }
  for (j = 0; j <= pv; ++j) {
    for (i = 0; i <= pu; ++i) {
      const double s = pow(cu, i) * pow(cv, j);
      for (c = 0; c < RAYCASTING_POINT; ++c) {
        RAYCASTING_X(i, j)[c] *= s;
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
  for (l = 0; l < 2 * pv; ++l) { /* Bernstein coefficients, up to the factor pu pv */
    for (k = 0; k < nu; ++k) {
      const double s = 1.0 / (raycasting_binom(nu - 1, k) * raycasting_binom(2 * pv - 1, l));
      for (c = 0; c < 6; ++c) w[6 * (l * nu + k) + c] *= s;
    }
  }
  { /* cone of the coefficients: mean direction, and the largest angle to it (without the lines of collapsed edges) */
    float* const cone = net + RAYCASTING_POINT * n;
    double a[6] = {0, 0, 0, 0, 0, 0}, qmax = 0, amag = 0, cmin = 1, sine = 2;
    int valid = 1, mask = 15;
    for (q = 1; q <= LIBXS_MAX(pu, pv); ++q) { /* edges whose control points are one (bits as the kernel's) */
      for (c = 0; c < RAYCASTING_POINT; ++c) {
        if (q <= pv && net[RAYCASTING_POINT * (q * (pu + 1)) + c] != net[c]) mask &= ~1;
        if (q <= pv && net[RAYCASTING_POINT * (q * (pu + 1) + pu) + c] != net[RAYCASTING_POINT * pu + c]) mask &= ~2;
        if (q <= pu && net[RAYCASTING_POINT * q + c] != net[c]) mask &= ~4;
        if (q <= pu && net[RAYCASTING_POINT * (pv * (pu + 1) + q) + c] != net[RAYCASTING_POINT * pv * (pu + 1) + c]) {
          mask &= ~8;
        }
      }
    }
#define RAYCASTING_SKIP(K) ((0 != (mask & 1) && 0 == (K) % nu) || (0 != (mask & 2) && nu - 1 == (K) % nu) \
                         || (0 != (mask & 4) && 0 == (K) / nu) || (0 != (mask & 8) && 2 * pv - 1 == (K) / nu))
    for (k = 0; k < 4 * pu * pv; ++k) {
      double qq = 0;
      for (c = 0; c < 6; ++c) qq += w[6 * k + c] * w[6 * k + c];
      qmax = LIBXS_MAX(qmax, qq);
    }
    for (k = 0; k < 4 * pu * pv && 0 != valid; ++k) {
      double qq = 0;
      for (c = 0; c < 6; ++c) qq += w[6 * k + c] * w[6 * k + c];
      if (RAYCASTING_SKIP(k)) {} /* zero: the factor of the collapsed edge */
      else if (1E-12 * qmax < qq) {
        for (c = 0; c < 6; ++c) a[c] += w[6 * k + c] / sqrt(qq);
      }
      else valid = 0; /* a vanishing coefficient has no direction */
    }
    for (c = 0; c < 6; ++c) amag += a[c] * a[c];
    if (0 != valid && 0 < amag) {
      for (c = 0; c < 6; ++c) a[c] /= sqrt(amag);
      for (k = 0; k < 4 * pu * pv; ++k) {
        double qq = 0, qa = 0;
        for (c = 0; c < 6; ++c) {
          qq += w[6 * k + c] * w[6 * k + c];
          qa += w[6 * k + c] * a[c];
        }
        if (!RAYCASTING_SKIP(k)) cmin = LIBXS_MIN(cmin, qa / sqrt(qq));
      }
#undef RAYCASTING_SKIP
      if (1E-3 < cmin) sine = sqrt(LIBXS_MAX(1 - cmin * cmin, 0)) + 1E-4; /* margin: rounding of l.a and |l| */
    }
    for (c = 0; c < 6; ++c) cone[c] = (float)a[c];
    cone[6] = (float)LIBXS_MIN(sine, 2);
    cone[7] = 0;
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


/**
 * Trimming of candidate k of patch p (scale: factors of its net): the maps of its net and its patch
 * to the knots, and the trim pieces that a ray towards +u can cross from within its box (knots).
 * Without a piece within the box, the loops keep all of it (no pieces listed) or nothing; nothing
 * is kept as well if no piece can be crossed from within the box (keep: 0, dropped).
 */
static int raycasting_trimmed(raycasting_bins_t* bins, const raycasting_scene_t* scene, int p, int k,
  const double scale[2], int* keep);
static int raycasting_trimmed(raycasting_bins_t* bins, const raycasting_scene_t* scene, int p, int k,
  const double scale[2], int* keep)
{
  const double* const m = scene->tmaps + 8 * p;
  const float* const domain = bins->domain + RAYCASTING_DOMAIN * k;
  const int first = scene->trims[2 * p], count = scene->trims[2 * p + 1];
  float* const tmap = bins->tmap + RAYCASTING_TMAP * k;
  int* const trim = bins->trim + RAYCASTING_TRIM * k;
  double box[4];
  int result = EXIT_SUCCESS, within = 0, r, i, a;
  for (a = 0; a < 2; ++a) { /* net: s = (d1 c - d0) x + d0 over (c - 1) x + 1, then the patch's map of s */
    const double d0 = domain[2 * a], d1 = domain[2 * a + 1], c = scale[a];
    const double* const q = m + 4 * a;
    double n[4];
    n[0] = d1 * c - d0;
    n[1] = d0;
    n[2] = c - 1;
    n[3] = 1;
    tmap[4 * a + 0] = (float)(q[0] * n[0] + q[1] * n[2]);
    tmap[4 * a + 1] = (float)(q[0] * n[1] + q[1] * n[3]);
    tmap[4 * a + 2] = (float)(q[2] * n[0] + q[3] * n[2]);
    tmap[4 * a + 3] = (float)(q[2] * n[1] + q[3] * n[3]);
    for (i = 0; i < 4; ++i) tmap[8 + 4 * a + i] = (float)q[i];
    box[2 * a + 0] = (q[0] * d0 + q[1]) / (q[2] * d0 + q[3]);
    box[2 * a + 1] = (q[0] * d1 + q[1]) / (q[2] * d1 + q[3]);
  }
  trim[0] = bins->ntitems;
  trim[1] = 0;
  trim[2] = first;
  trim[3] = count;
  for (r = first; r < first + count && EXIT_SUCCESS == result; ++r) {
    const float* const c = scene->curves + scene->tcurve[r];
    const int n = (int)c[0];
    double vmin = c[RAYCASTING_CURVE + 1] / c[RAYCASTING_CURVE + 2], vmax = vmin;
    for (i = 1; i <= n; ++i) {
      const double v = c[RAYCASTING_CURVE + 3 * i + 1] / c[RAYCASTING_CURVE + 3 * i + 2];
      vmin = LIBXS_MIN(vmin, v);
      vmax = LIBXS_MAX(vmax, v);
    }
    if (c[1] <= box[1] && box[0] <= c[2] && vmin <= box[3] && box[2] <= vmax) within = 1;
    if (vmin < vmax && vmin <= box[3] && box[2] <= vmax && box[0] <= c[2]) { /* crossable from within the box */
      result = raycasting_grow((void**)&bins->titems, &bins->maxtitems, bins->ntitems, 1, sizeof(int));
      if (EXIT_SUCCESS == result) bins->titems[bins->ntitems++] = r;
    }
  }
  trim[1] = bins->ntitems - trim[0];
  if (0 == within) { /* all of the box or nothing */
    bins->ntitems = trim[0];
    trim[1] = 0;
    *keep = raycasting_inside(scene, first, count, 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3]));
  }
  else if (0 == trim[1]) *keep = 0; /* no crossing from within the box: nothing kept */
  return result;
}


/**
 * Box of every candidate (its control points: positive weights), and a tree of bounding volumes per version: the
 * candidates' centers split at the middle of their largest extent (libxs_kdtree_partition) down to leaves of at most
 * leaf candidates. Nodes are in preorder with the node after their subtree for each octant of ray directions, where
 * the child nearer along the split axis comes first, i.e., traversed near first and without a stack.
 */
static int raycasting_bvh(raycasting_bins_t* bins, int leaf);
static int raycasting_bvh(raycasting_bins_t* bins, int leaf)
{
  const int n = bins->ncandidates, n1 = LIBXS_MAX(n, 1), nmax = 2 * n1;
  double* const pts = (double*)malloc(sizeof(double) * 3 * n1);
  int* const work = (int*)malloc(sizeof(int) * (4 * (size_t)n1 + 1));
  libxs_kdtree_node_t* const nodes = (libxs_kdtree_node_t*)malloc(sizeof(libxs_kdtree_node_t) * nmax);
  int *const idx = work, *const assign = work + n1, *const local = work + 2 * n1, *const start = work + 3 * n1;
  int result = EXIT_SUCCESS, nnodes = 0, nitems = 0, c, v, i, j;
  bins->box = (float*)malloc(sizeof(float) * RAYCASTING_BOX * n1);
  bins->bvhbox = (float*)malloc(sizeof(float) * RAYCASTING_BOX * nmax);
  bins->bvhnode = (int*)malloc(sizeof(int) * RAYCASTING_NODE * nmax);
  bins->bvhitems = (int*)malloc(sizeof(int) * n1);
  if (NULL == pts || NULL == work || NULL == nodes || NULL == bins->box || NULL == bins->bvhbox
      || NULL == bins->bvhnode || NULL == bins->bvhitems)
  {
    result = EXIT_FAILURE;
  }
  for (c = 0; c < n && EXIT_SUCCESS == result; ++c) {
    const int* const patch = bins->patches + RAYCASTING_PATCH * bins->patch[c];
    const float* const net = bins->nets + bins->first[c];
    const int m = (patch[1] + 1) * (patch[2] + 1);
    double lo[3] = {1E30, 1E30, 1E30}, hi[3] = {-1E30, -1E30, -1E30}, pad = 0;
    for (i = 0; i < m; ++i) {
      for (j = 0; j < 3; ++j) {
        const double x = net[RAYCASTING_POINT * i + j] / net[RAYCASTING_POINT * i + 3];
        lo[j] = LIBXS_MIN(lo[j], x);
        hi[j] = LIBXS_MAX(hi[j], x);
        pad = LIBXS_MAX(pad, fabs(x));
      }
    }
    pad = 1E-5 * (1 + pad); /* the device's rounding */
    for (j = 0; j < 3; ++j) {
      bins->box[RAYCASTING_BOX * c + j] = (float)(lo[j] - pad);
      bins->box[RAYCASTING_BOX * c + 3 + j] = (float)(hi[j] + pad);
    }
  }
  for (v = 0; v < bins->nversions && EXIT_SUCCESS == result; ++v) {
    int m = 0;
    for (c = 0; c < n; ++c) {
      if (v == bins->version[c]) {
        const float* const box = bins->box + RAYCASTING_BOX * c;
        for (j = 0; j < 3; ++j) pts[3 * m + j] = 0.5 * ((double)box[j] + box[3 + j]);
        idx[m] = m;
        local[m++] = c;
      }
    }
    bins->bvhroot[v] = -1;
    if (0 < m) {
      libxs_kdtree_config_t config;
      int nleaves, nn;
      memset(&config, 0, sizeof(config));
      config.split = libxs_kdtree_split_middle;
      config.nodes = nodes;
      config.min_leaf = leaf;
      nleaves = libxs_kdtree_partition(pts, idx, m, 3, 3, assign, &config);
      nn = 2 * nleaves - 1;
      memset(start, 0, sizeof(int) * (nleaves + 1)); /* candidates grouped by leaf */
      for (i = 0; i < m; ++i) ++start[assign[i] + 1];
      for (i = 0; i < nleaves; ++i) start[i + 1] += start[i];
      for (i = 0; i < m; ++i) bins->bvhitems[nitems + start[assign[i]]++] = local[i];
      for (i = nleaves; 0 < i; --i) start[i] = start[i - 1]; /* filling advanced each start to the next leaf's */
      start[0] = 0;
      for (j = 0; j < 8; ++j) bins->bvhnode[RAYCASTING_NODE * nnodes + j] = -1; /* root: nothing after it */
      for (i = 0; i < nn; ++i) { /* preorder: the nodes after a node's subtree are known before its children's */
        int* const node = bins->bvhnode + RAYCASTING_NODE * (nnodes + i);
        if (0 <= nodes[i].dim) { /* left child next, the right one at next */
          const int left = nnodes + i + 1, right = nnodes + nodes[i].next;
          for (j = 0; j < 8; ++j) { /* a ray of negative direction along the axis enters the right child first */
            const int near = ((j >> nodes[i].dim) & 1) ? right : left, far = (left + right) - near;
            bins->bvhnode[RAYCASTING_NODE * near + j] = far;
            bins->bvhnode[RAYCASTING_NODE * far + j] = node[j];
          }
          node[8] = node[9] = 0;
          node[10] = nodes[i].dim;
          node[11] = right;
        }
        else {
          node[8] = nitems + start[nodes[i].next];
          node[9] = start[nodes[i].next + 1] - start[nodes[i].next];
          node[10] = node[11] = -1;
        }
      }
      for (i = nn - 1; 0 <= i; --i) { /* boxes bottom-up: children follow their parent */
        float* const box = bins->bvhbox + RAYCASTING_BOX * (nnodes + i);
        const int* const node = bins->bvhnode + RAYCASTING_NODE * (nnodes + i);
        if (0 <= nodes[i].dim) {
          const float *const a = box + RAYCASTING_BOX, *const b = bins->bvhbox + RAYCASTING_BOX * (nnodes + nodes[i].next);
          for (j = 0; j < 3; ++j) {
            box[j] = LIBXS_MIN(a[j], b[j]);
            box[3 + j] = LIBXS_MAX(a[3 + j], b[3 + j]);
          }
        }
        else {
          int k;
          for (j = 0; j < 3; ++j) {
            box[j] = 1E30f;
            box[3 + j] = -1E30f;
          }
          for (k = node[8]; k < node[8] + node[9]; ++k) {
            const float* const a = bins->box + RAYCASTING_BOX * bins->bvhitems[k];
            for (j = 0; j < 3; ++j) {
              box[j] = LIBXS_MIN(box[j], a[j]);
              box[3 + j] = LIBXS_MAX(box[3 + j], a[3 + j]);
            }
          }
        }
      }
      bins->bvhroot[v] = nnodes;
      nnodes += nn;
      nitems += m;
    }
  }
  bins->nnodes = nnodes;
  free(pts);
  free(work);
  free(nodes);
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
    bins->spare.depth = (float*)malloc(sizeof(float) * LIBXS_MAX(ncandidates, 1));
    bins->spare.bounds = (int*)malloc(sizeof(int) * 4 * LIBXS_MAX(ncandidates, 1));
    bins->spare.offset = (int*)malloc(sizeof(int) * (bins->ntiles_x * bins->ntiles_y * bins->nversions + 1));
    bins->trim = (int*)calloc(RAYCASTING_TRIM * (size_t)LIBXS_MAX(ncandidates, 1), sizeof(int));
    bins->tmap = (float*)calloc(RAYCASTING_TMAP * (size_t)LIBXS_MAX(ncandidates, 1), sizeof(float));
    if (NULL == bins->domain || NULL == bins->patch || NULL == bins->nets || NULL == bins->first || NULL == bins->depth
        || NULL == bins->version || NULL == bins->bounds || NULL == bins->offset || NULL == bins->trim
        || NULL == bins->tmap || NULL == bins->spare.depth || NULL == bins->spare.bounds || NULL == bins->spare.offset)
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
    for (j = 0; j < nsub && EXIT_SUCCESS == result; ++j) {
      for (i = 0; i < nsub && EXIT_SUCCESS == result; ++i) {
        float* const domain = bins->domain + RAYCASTING_DOMAIN * k;
        double scale[2];
        int keep = 1;
        domain[0] = (float)i / nsub;
        domain[1] = (float)(i + 1) / nsub;
        domain[2] = (float)j / nsub;
        domain[3] = (float)(j + 1) / nsub;
        bins->patch[k] = p;
        bins->version[k] = version;
        if (0 == k) bins->first[0] = 0;
        bins->first[k + 1] = bins->first[k] + size;
        raycasting_net(
          bins->nets + bins->first[k], scene->points + RAYCASTING_POINT * patch[0], patch[1], patch[2], domain, scale);
        if (0 < scene->trims[2 * p + 1]) result = raycasting_trimmed(bins, scene, p, k, scale, &keep);
        else memset(bins->trim + RAYCASTING_TRIM * k, 0, sizeof(int) * RAYCASTING_TRIM);
        if (0 != keep) ++k; /* else trimmed away: dropped */
      }
    }
  }
  if (EXIT_SUCCESS == result) {
    bins->ncandidates = k;
    bins->first[0] = 0; /* also without candidates */
    result = raycasting_bvh(bins, RAYCASTING_LEAF);
  }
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


int raycasting_bins_update(raycasting_bins_t* bins, const float frame[], int width, int height)
{
  const int nversions = bins->nversions, nbins = bins->ntiles_x * bins->ntiles_y * nversions;
  const size_t ncand = (size_t)LIBXS_MAX(bins->ncandidates, 1);
  raycasting_onscreen_t* const visible = (raycasting_onscreen_t*)malloc(
    (sizeof(raycasting_onscreen_t) + sizeof(double) + sizeof(int)) * ncand);
  double* const keys = (double*)(NULL != visible ? (visible + ncand) : NULL); /* depth of the visible candidates */
  int* const order = (int*)(NULL != keys ? (keys + ncand) : NULL); /* visible candidates front to back */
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
      keys[nvisible] = v->depth;
      order[nvisible] = nvisible;
      ++nvisible;
    }
  }
  if (EXIT_SUCCESS == result) { /* tiles are filled front to back (stable: ties by candidate), a version after another */
    libxs_sort(order, nvisible, sizeof(int), libxs_cmp_f64_idx, keys);
    memset(offset, 0, sizeof(int) * (nbins + 1));
    for (k = 0; k < nvisible; ++k) {
      const int* const bounds = visible[order[k]].bounds;
      const int version = bins->version[visible[order[k]].k];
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
      const raycasting_onscreen_t* const v = visible + order[k];
      const int* const bounds = v->bounds;
      const int version = bins->version[v->k];
      for (y = bounds[2] / bins->tile; y <= bounds[3] / bins->tile; ++y) {
        for (x = bounds[0] / bins->tile; x <= bounds[1] / bins->tile; ++x) {
          bins->items[offset[(y * bins->ntiles_x + x) * nversions + version]++] = v->k;
        }
      }
    }
    for (t = nbins; 0 < t; --t) offset[t] = offset[t - 1]; /* filling advanced each offset to the next bin's */
    offset[0] = 0;
  }
  free(visible);
  return result;
}


void raycasting_bins_swap(raycasting_bins_t* bins)
{
  float* const depth = bins->depth;
  int *const bounds = bins->bounds, *const offset = bins->offset, *const items = bins->items;
  const int nitems = bins->nitems, maxitems = bins->maxitems;
  bins->depth = bins->spare.depth;
  bins->bounds = bins->spare.bounds;
  bins->offset = bins->spare.offset;
  bins->items = bins->spare.items;
  bins->nitems = bins->spare.nitems;
  bins->maxitems = bins->spare.maxitems;
  bins->spare.depth = depth;
  bins->spare.bounds = bounds;
  bins->spare.offset = offset;
  bins->spare.items = items;
  bins->spare.nitems = nitems;
  bins->spare.maxitems = maxitems;
}


void raycasting_bins_release(raycasting_bins_t* bins)
{
  if (NULL != bins) {
    free(bins->box);
    free(bins->bvhbox);
    free(bins->bvhnode);
    free(bins->bvhitems);
    free(bins->spare.depth);
    free(bins->spare.bounds);
    free(bins->spare.offset);
    free(bins->spare.items);
    free(bins->domain);
    free(bins->patch);
    free(bins->nets);
    free(bins->first);
    free(bins->depth);
    free(bins->version);
    free(bins->bounds);
    free(bins->offset);
    free(bins->items);
    free(bins->trim);
    free(bins->tmap);
    free(bins->titems);
    memset(bins, 0, sizeof(*bins));
  }
}
