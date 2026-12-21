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
#include <libxs/libxs_hash.h>
#include <libxs/libxs_reg.h>
#include <string.h>
#include <ctype.h>

#define RAYCASTING_TOKEN 256
/* field of view (vertical) and elevation of the camera (raycasting_camera), in degrees */
#define RAYCASTING_FOV 40.0
#define RAYCASTING_ELEVATION 20.0
/* least distance of the camera to the scene: its bounding sphere times this, at the edge of the view */
#define RAYCASTING_ORBIT 1.05
/* levels of quarters a triangle count tries (raycasting_scene_triangles); more change no count of the test scenes */
#define RAYCASTING_TRIDEPTH 4
/* pixels across a candidate at most (raycasting_split): a patch smaller on the screen stays one candidate */
#define RAYCASTING_SPLITPX 64
#define RAYCASTING_DEPTH 64
/* triangle of a mesh is degenerate if its area is below this (relative to its longest edge squared) */
#define RAYCASTING_SLIVER 1E-12
/* quad of two triangles of a strip is planar if its fourth point is this close to the others' plane (relative) */
#define RAYCASTING_PLANAR 1E-9
/* knots closer than this (relative to the parameter range) are merged */
#define RAYCASTING_KNOTTOL 1E-9
/* sqrt(1/2), and sqrt(2) / 4 (exact shapes) */
#define RAYCASTING_C 0.70710678118654752440
#define RAYCASTING_A 0.35355339059327376220
/* largest number of control points of a candidate (sub-patch) */
#define RAYCASTING_HULL ((RAYCASTING_DEGLIMIT + 1) * (RAYCASTING_DEGLIMIT + 1))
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
#define RAYCASTING_NSHAPES 9
/* units of Open Inventor (raycasting_units) */
#define RAYCASTING_NUNITS 14
/* bindings of materials and normals (raycasting_bindings): OVERALL (0) to PER_VERTEX_INDEXED (6), DEFAULT (7) */
#define RAYCASTING_NBINDINGS 8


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
  raycasting_node_xform, /* Rotation, RotationXYZ, Translation, Scale, Transform, or MatrixTransform */
  raycasting_node_switch, /* Switch: the child whichChild (or all, or none) */
  raycasting_node_lod, /* LOD or LevelOfDetail: the first child (finest) */
  raycasting_node_array, /* Array: copies of the children, translated */
  raycasting_node_mcopy, /* MultipleCopy: copies of the children, transformed */
  raycasting_node_file, /* File: children read from another file */
  raycasting_node_reset, /* ResetTransform */
  raycasting_node_units, /* Units */
  raycasting_node_basecolor, /* BaseColor: diffuse color of the material */
  raycasting_node_vprop, /* VertexProperty: its vertices are the coordinates */
  raycasting_node_mesh, /* FaceSet, IndexedFaceSet, TriangleStripSet, IndexedTriangleStripSet, or QuadMesh */
  raycasting_node_normal, /* Normal */
  raycasting_node_mbinding, /* MaterialBinding */
  raycasting_node_nbinding /* NormalBinding */
} raycasting_node_t;

typedef struct raycasting_lexer_t {
  const char* text;
  size_t size, pos, start; /* start: of the token */
  char token[RAYCASTING_TOKEN];
  int kind, pending, source; /* kind: 0 (end), '{', '}', '[', ']', 'w' (word), or 's' (string) */
} raycasting_lexer_t;

/* Text read: the file, or one a File node names. */
typedef struct raycasting_source_t {
  char *text, *path;
  size_t size;
} raycasting_source_t;

/* Place in a text: where a DEF'd node starts, or where to continue (USE, File). */
typedef struct raycasting_mark_t {
  size_t pos;
  int source, depth, file; /* depth: of the USE (continues once back at it), file: continues at the end of a text */
} raycasting_mark_t;

/* Fields of a transform node (Inventor defaults until read): what the node is, then its fields. */
typedef struct raycasting_xfields_t {
  double translation[3], rotation[4], scale[3], orientation[4], center[3], matrix[16], angle;
  int kind, axis; /* kind: 'R' (Rotation), 'A' (RotationXYZ), 'T', 'S', 'F' (Transform), 'M' (MatrixTransform) */
} raycasting_xfields_t;

typedef struct raycasting_frame_t {
  double xform[12]; /* transform (restored at the end of a Separator) */
  double units, sep[9]; /* sep: separations of an Array */
  size_t rewind; /* Array, MultipleCopy: where the children start */
  raycasting_node_t kind;
  int coord_start, coord_count, material, switchval;
  int pc_start, pc_count, nprof, pfirst, nprofiles; /* profile state (restored at the end of a Separator) */
  int which, nchild; /* Switch: whichChild; children seen */
  int count[3], origin, copy, mstart, nmatrix; /* Array: elements, origin; copy; MultipleCopy: matrices */
  int nmat, nrm_start, nrm_count, mbind, nbind; /* appearance (restored at the end of a Separator) */
} raycasting_frame_t;

typedef struct raycasting_array_t {
  double* data;
  int size, capacity;
} raycasting_array_t;

typedef struct raycasting_parser_t {
  raycasting_lexer_t lex;
  raycasting_frame_t stack[RAYCASTING_DEPTH];
  raycasting_mark_t marks[RAYCASTING_DEPTH]; /* where to continue (USE, File) */
  raycasting_source_t* sources;
  libxs_registry_t *names, *known; /* names: of DEF (where the node starts), known: materials by their place */
  raycasting_array_t values, pool, uknots, vknots, matrices, mindex, work;
  double xform[12]; /* affine transform of the points: rows of (A | t), applied as A x + t w */
  double units, newunits; /* meters per unit (newunits: of a Units node) */
  raycasting_xfields_t xfields;
  char filename[RAYCASTING_TOKEN]; /* of a File node */
  int depth, nmarks, nsources, maxsources, nuse, ninclude, binary, coord_start, coord_count, material, switchval, nu, nv;
  int indexed, mesh, mstart, mrows, mcols, reset, nfacets, ndegenerate, ninvalid; /* meshes (and IndexedNurbsSurface) */
  int *facet, maxfacet; /* ear clipping of a polygon: its vertices, and their neighbors */
  int *run, maxrun, nrun; /* vertices of a polygon or strip: coordinates, normals, and materials (bound per vertex) */
  raycasting_array_t normals, nindex, cindex; /* of Normal or VertexProperty; normalIndex, materialIndex */
  int nmat, mreplay; /* materials of the current node (consecutive), and whether it is read again (no change) */
  int nrm_start, nrm_count, mbind, nbind; /* normals, and bindings of materials and normals (raycasting_bindings) */
  int mbe, nbe, face, part; /* bindings in effect for the mesh (normals: -1 if none), its current face and part */
  int *corner, maxcorner, ncorner; /* corner attributes of every patch (scene->attribs), or -1 */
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


static const char* const raycasting_shapes[RAYCASTING_NSHAPES] = {"AsciiText", "Image", "IndexedLineSet",
  "IndexedNurbsCurve", "LineSet", "NurbsCurve", "PointSet", "Text2", "Text3"};

static const char* const raycasting_unitnames[RAYCASTING_NUNITS] = {"METERS", "CENTIMETERS", "MILLIMETERS",
  "MICROMETERS", "MICRONS", "NANOMETERS", "ANGSTROMS", "KILOMETERS", "FEET", "INCHES", "POINTS", "YARDS", "MILES",
  "NAUTICAL_MILES"};
static const double raycasting_unitsize[RAYCASTING_NUNITS] = {1, 1E-2, 1E-3, 1E-6, 1E-6, 1E-9, 1E-10, 1E3, 0.3048,
  0.0254, 0.0254 / 72, 0.9144, 1609.344, 1852};

static const char* const raycasting_bindings[RAYCASTING_NBINDINGS] = {"OVERALL", "PER_PART", "PER_PART_INDEXED",
  "PER_FACE", "PER_FACE_INDEXED", "PER_VERTEX", "PER_VERTEX_INDEXED", "DEFAULT"};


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
    lex->start = i;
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
    m[10] = m[11] = m[12] = m[13] = 0.0f; /* emissive color, transparency */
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
    /* net of (RAYCASTING_DEGLIMIT + 1)^2 points (row by row): the patch, then raised in u (rows) and in v (columns) */
    double net[RAYCASTING_POINT * (RAYCASTING_DEGLIMIT + 1) * (RAYCASTING_DEGLIMIT + 1)];
    double column[RAYCASTING_POINT * (RAYCASTING_DEGLIMIT + 1)];
    int* const patch = scene->patches + RAYCASTING_PATCH * scene->npatches;
    float* const dst = scene->points + RAYCASTING_POINT * scene->npoints;
    int d, k;
#define RAYCASTING_NET(I, J) (net + RAYCASTING_POINT * ((J) * (RAYCASTING_DEGLIMIT + 1) + (I)))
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


/* Transform of a matrix of Open Inventor (row vectors: x M, translation in the last row). */
static void raycasting_xform_matrix(double m[12], const double matrix[16]);
static void raycasting_xform_matrix(double m[12], const double matrix[16])
{
  int i;
  for (i = 0; i < 3; ++i) {
    m[4 * i + 0] = matrix[0 + i];
    m[4 * i + 1] = matrix[4 + i];
    m[4 * i + 2] = matrix[8 + i];
    m[4 * i + 3] = matrix[12 + i];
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
  else if ('M' == f->kind) raycasting_xform_matrix(m, f->matrix);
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


/* Ends a shape or mesh whose patches start at first: one more surface (its place in the file), or none (ledger). */
static int raycasting_surface(raycasting_parser_t* parser, raycasting_scene_t* scene, int first);
static int raycasting_surface(raycasting_parser_t* parser, raycasting_scene_t* scene, int first)
{
  int result = EXIT_SUCCESS, i;
  if (0 != parser->lowered) ++parser->nlower;
  if (first == scene->npatches) ++scene->nempty;
  else {
    result = raycasting_grow((void**)&parser->surface, &parser->maxsurface, first, scene->npatches - first, sizeof(int));
    for (i = first; i < scene->npatches && EXIT_SUCCESS == result; ++i) parser->surface[i] = scene->nfile - 1;
    ++parser->nsurfaces;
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
  if (EXIT_SUCCESS == result) result = raycasting_surface(parser, scene, first);
  return result;
}


/* Point k of the coordinates (homogeneous), and in space (divided by its weight). */
static void raycasting_vertex(const raycasting_parser_t* parser, int k, double p[RAYCASTING_POINT], double x[3]);
static void raycasting_vertex(const raycasting_parser_t* parser, int k, double p[RAYCASTING_POINT], double x[3])
{
  const double* const src = parser->pool.data + RAYCASTING_POINT * ((size_t)parser->coord_start + k);
  int c;
  for (c = 0; c < RAYCASTING_POINT; ++c) p[c] = src[c];
  for (c = 0; c < 3; ++c) x[c] = src[c] / src[3];
}


/* Corner attributes of the patches so far: -1 (none) up to n patches. */
static int raycasting_fill(raycasting_parser_t* parser, int n);
static int raycasting_fill(raycasting_parser_t* parser, int n)
{
  int result = EXIT_SUCCESS;
  if (parser->ncorner < n) {
    result = raycasting_grow((void**)&parser->corner, &parser->maxcorner, parser->ncorner, n - parser->ncorner, sizeof(int));
    for (; parser->ncorner < n && EXIT_SUCCESS == result; ++parser->ncorner) parser->corner[parser->ncorner] = -1;
  }
  return result;
}


/* Corner attributes (RAYCASTING_CORNERS floats) of a patch. */
static int raycasting_corners(raycasting_parser_t* parser, raycasting_scene_t* scene, int patch, const float attribs[]);
static int raycasting_corners(raycasting_parser_t* parser, raycasting_scene_t* scene, int patch, const float attribs[])
{
  int result = raycasting_grow(
    (void**)&scene->attribs, &scene->maxattribs, scene->nattribs, RAYCASTING_CORNERS, sizeof(float));
  if (EXIT_SUCCESS == result) result = raycasting_fill(parser, patch + 1);
  if (EXIT_SUCCESS == result) {
    memcpy(scene->attribs + scene->nattribs, attribs, sizeof(float) * RAYCASTING_CORNERS);
    parser->corner[patch] = scene->nattribs;
    scene->nattribs += RAYCASTING_CORNERS;
  }
  return result;
}


/**
 * Index of the value bound (raycasting_bindings) at a vertex of the mesh: j in its index array, the pos-th vertex
 * (indexed meshes), or coordinate k; or of the current face or part. own: indices of the binding (or none given).
 */
static int raycasting_bound(const raycasting_parser_t* parser, int binding, const raycasting_array_t* own, int j, int pos,
  int k);
static int raycasting_bound(const raycasting_parser_t* parser, int binding, const raycasting_array_t* own, int j, int pos,
  int k)
{
  const int indexed = ('I' == parser->mesh || 'S' == parser->mesh);
  const int given = (0 < own->size && !(1 == own->size && 0 > own->data[0])); /* [-1]: as the coordinates */
  int result = -1;
  if (0 == binding) result = 0;
  else if (1 <= binding && 4 >= binding) {
    const int at = (3 > binding ? parser->part : parser->face);
    result = ((2 == binding || 4 == binding) && 0 != given) ? (at < own->size ? (int)own->data[at] : -1) : at;
  }
  else if (5 == binding) result = (0 != indexed ? pos : k);
  else if (6 == binding) {
    if (0 == indexed) result = k;
    else if (0 != given) result = (j < own->size ? (int)own->data[j] : -1);
    else result = (j < parser->mindex.size ? (int)parser->mindex.data[j] : -1);
  }
  return result;
}


/* Normal at of the normals, transformed as the points are (inverse transpose, orientation kept): zero if none. */
static int raycasting_normal(const raycasting_parser_t* parser, int at, double normal[3]);
static int raycasting_normal(const raycasting_parser_t* parser, int at, double normal[3])
{
  const double* const m = parser->xform;
  const double* const n = parser->normals.data + 3 * ((size_t)parser->nrm_start + at);
  double cof[9], det, len = 0;
  int r;
  for (r = 0; r < 3; ++r) { /* cofactors: cross product of the other two rows of A */
    const double* const a = m + 4 * ((r + 1) % 3);
    const double* const b = m + 4 * ((r + 2) % 3);
    cof[3 * r + 0] = a[1] * b[2] - a[2] * b[1];
    cof[3 * r + 1] = a[2] * b[0] - a[0] * b[2];
    cof[3 * r + 2] = a[0] * b[1] - a[1] * b[0];
  }
  det = m[0] * cof[0] + m[1] * cof[1] + m[2] * cof[2];
  for (r = 0; r < 3; ++r) {
    normal[r] = (0 > det ? -1.0 : 1.0) * (cof[3 * r + 0] * n[0] + cof[3 * r + 1] * n[1] + cof[3 * r + 2] * n[2]);
    len += normal[r] * normal[r];
  }
  len = sqrt(len);
  for (r = 0; r < 3 && 0 < len; ++r) normal[r] /= len;
  return (0 < len);
}


/**
 * Patch of degrees 1 and 1 (net) whose corners are vertices of the run (positions, net order): its material
 * and the attributes of its corners (normals, and colors bound per vertex) as bound.
 */
static int raycasting_emit(raycasting_parser_t* parser, raycasting_scene_t* scene, double net[], const int corner[4]);
static int raycasting_emit(raycasting_parser_t* parser, raycasting_scene_t* scene, double net[], const int corner[4])
{
  const int* const vn = parser->run + parser->nrun;
  const int* const vm = vn + parser->nrun;
  const int material = parser->material, first = scene->npatches, mb = parser->mbe, nb = parser->nbe;
  int result, k = -1, i, c;
  if (1 <= mb && 4 >= mb) k = raycasting_bound(parser, mb, &parser->cindex, 0, 0, 0);
  else if (5 <= mb) k = vm[corner[0]];
  if (0 <= k) parser->material = material + LIBXS_MIN(k, parser->nmat - 1);
  result = raycasting_place(parser, scene, net, 1, 1);
  parser->material = material;
  if (EXIT_SUCCESS == result && first < scene->npatches && (0 <= nb || 5 <= mb)) {
    float attribs[RAYCASTING_CORNERS];
    int normals = (0 <= nb);
    memset(attribs, 0, sizeof(attribs));
    for (i = 0; i < 4; ++i) {
      if (0 != normals) {
        const int at = (5 <= nb ? vn[corner[i]] : raycasting_bound(parser, nb, &parser->nindex, 0, 0, 0));
        double normal[3];
        normals = (0 <= at && at < parser->nrm_count && 0 != raycasting_normal(parser, at, normal));
        for (c = 0; c < 3 && 0 != normals; ++c) attribs[2 + 3 * i + c] = (float)normal[c];
      }
      if (5 <= mb) {
        const int m = material + LIBXS_CLMP(vm[corner[i]], 0, parser->nmat - 1);
        for (c = 0; c < 3; ++c) attribs[14 + 3 * i + c] = scene->materials[RAYCASTING_MATERIAL * m + 3 + c];
      }
    }
    attribs[0] = (float)normals;
    attribs[1] = (5 <= mb ? 1.0f : 0.0f);
    if (0 != normals || 5 <= mb) result = raycasting_corners(parser, scene, first, attribs);
  }
  return result;
}


/**
 * Patch of a triangle (degrees 1 and 1, the edge v = 1 collapsed to c) of vertices of the run (positions),
 * unless its area is negligible (noted unless strip).
 */
static int raycasting_triangle(raycasting_parser_t* parser, raycasting_scene_t* scene, int a, int b, int c, int strip);
static int raycasting_triangle(raycasting_parser_t* parser, raycasting_scene_t* scene, int a, int b, int c, int strip)
{
  double net[4 * RAYCASTING_POINT], x[3][3], e[2][3], n[3], area, edge = 0;
  int result = EXIT_SUCCESS, corner[4], i, k;
  corner[0] = a;
  corner[1] = b;
  corner[2] = corner[3] = c;
  raycasting_vertex(parser, parser->run[a], net + 0 * RAYCASTING_POINT, x[0]);
  raycasting_vertex(parser, parser->run[b], net + 1 * RAYCASTING_POINT, x[1]);
  raycasting_vertex(parser, parser->run[c], net + 2 * RAYCASTING_POINT, x[2]);
  memcpy(net + 3 * RAYCASTING_POINT, net + 2 * RAYCASTING_POINT, sizeof(double) * RAYCASTING_POINT);
  for (i = 0; i < 2; ++i) {
    for (k = 0; k < 3; ++k) e[i][k] = x[i + 1][k] - x[0][k];
  }
  n[0] = e[0][1] * e[1][2] - e[0][2] * e[1][1];
  n[1] = e[0][2] * e[1][0] - e[0][0] * e[1][2];
  n[2] = e[0][0] * e[1][1] - e[0][1] * e[1][0];
  area = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
  for (i = 0; i < 3; ++i) { /* longest edge (squared) */
    double d = 0;
    for (k = 0; k < 3; ++k) d += (x[(i + 1) % 3][k] - x[i][k]) * (x[(i + 1) % 3][k] - x[i][k]);
    edge = LIBXS_MAX(edge, d);
  }
  if (RAYCASTING_SLIVER * edge < area && 0 < net[3] && 0 < net[RAYCASTING_POINT + 3] && 0 < net[2 * RAYCASTING_POINT + 3]) {
    result = raycasting_emit(parser, scene, net, corner);
  }
  else if (0 == strip) ++parser->ndegenerate; /* strips join by repeated vertices */
  return result;
}


/* Normal of a polygon (Newell) of n points in space, and the axis it has most of. */
static int raycasting_newell(const double x[], int n, double normal[3]);
static int raycasting_newell(const double x[], int n, double normal[3])
{
  int i, axis;
  normal[0] = normal[1] = normal[2] = 0;
  for (i = 0; i < n; ++i) {
    const double* const p = x + 3 * i;
    const double* const q = x + 3 * ((i + 1) % n);
    normal[0] += (p[1] - q[1]) * (p[2] + q[2]);
    normal[1] += (p[2] - q[2]) * (p[0] + q[0]);
    normal[2] += (p[0] - q[0]) * (p[1] + q[1]);
  }
  axis = (fabs(normal[0]) > fabs(normal[1]) ? 0 : 1);
  if (fabs(normal[2]) > fabs(normal[axis])) axis = 2;
  return axis;
}


/* Turn at point i from h to j (points x in space, seen along the axis): positive if it turns as the polygon does. */
static double raycasting_turn(const double x[], int h, int i, int j, int axis, double sign);
static double raycasting_turn(const double x[], int h, int i, int j, int axis, double sign)
{
  const int a = (axis + 1) % 3, b = (axis + 2) % 3;
  const double* const p = x + 3 * h;
  const double* const q = x + 3 * i;
  const double* const r = x + 3 * j;
  return sign * ((q[a] - p[a]) * (r[b] - q[b]) - (q[b] - p[b]) * (r[a] - q[a]));
}


/* Whether a quad (points x in space, in order) is convex: every turn has the sign of its normal. */
static int raycasting_convex(const double x[12]);
static int raycasting_convex(const double x[12])
{
  double normal[3];
  const int axis = raycasting_newell(x, 4, normal);
  const double sign = (0 > normal[axis] ? -1.0 : 1.0);
  int result = (0 != normal[axis]), i;
  for (i = 0; i < 4 && 0 != result; ++i) result = (0 < raycasting_turn(x, i, (i + 1) % 4, (i + 2) % 4, axis, sign));
  return result;
}


/* Patch of a convex quad a, b, c, d (degrees 1 and 1) of vertices of the run (positions): corners in order. */
static int raycasting_quad(raycasting_parser_t* parser, raycasting_scene_t* scene, int a, int b, int c, int d);
static int raycasting_quad(raycasting_parser_t* parser, raycasting_scene_t* scene, int a, int b, int c, int d)
{
  double net[4 * RAYCASTING_POINT], x[3];
  int result = EXIT_SUCCESS, corner[4], i;
  corner[0] = a;
  corner[1] = b;
  corner[2] = d;
  corner[3] = c;
  for (i = 0; i < 4; ++i) raycasting_vertex(parser, parser->run[corner[i]], net + i * RAYCASTING_POINT, x);
  if (0 < net[3] && 0 < net[RAYCASTING_POINT + 3] && 0 < net[2 * RAYCASTING_POINT + 3] && 0 < net[3 * RAYCASTING_POINT + 3]) {
    result = raycasting_emit(parser, scene, net, corner);
  }
  else ++parser->ndegenerate;
  return result;
}


/**
 * Patches of a polygon (the n vertices of the run), one face: repeated points dropped, a convex quad as is,
 * otherwise triangles by ear clipping in the plane of its normal (a fan if no ear remains).
 */
static int raycasting_facet(raycasting_parser_t* parser, raycasting_scene_t* scene, int n);
static int raycasting_facet(raycasting_parser_t* parser, raycasting_scene_t* scene, int n)
{
  double p[RAYCASTING_POINT], *x = NULL;
  int result = raycasting_grow((void**)&parser->work.data, &parser->work.capacity, 0, 3 * n, sizeof(double));
  int *w = NULL, *next = NULL, *prev = NULL, m = 0, i;
  if (EXIT_SUCCESS == result) {
    result = raycasting_grow((void**)&parser->facet, &parser->maxfacet, 0, 3 * n, sizeof(int));
  }
  if (EXIT_SUCCESS == result) {
    x = parser->work.data;
    w = parser->facet;
    next = w + n;
    prev = next + n;
    for (i = 0; i < n; ++i) { /* points in space, consecutive repetitions dropped */
      raycasting_vertex(parser, parser->run[i], p, x + 3 * m);
      if (0 == m || 0 != memcmp(x + 3 * m, x + 3 * (m - 1), sizeof(double) * 3)) w[m++] = i;
    }
    while (1 < m && 0 == memcmp(x + 3 * (m - 1), x, sizeof(double) * 3)) --m;
    ++parser->nfacets;
  }
  if (EXIT_SUCCESS != result || 3 > m) {
    if (EXIT_SUCCESS == result) ++parser->ndegenerate;
  }
  else if (3 == m) result = raycasting_triangle(parser, scene, w[0], w[1], w[2], 0);
  else if (4 == m && 0 != raycasting_convex(x)) result = raycasting_quad(parser, scene, w[0], w[1], w[2], w[3]);
  else { /* ear clipping */
    double normal[3];
    const int axis = raycasting_newell(x, m, normal);
    const double sign = (0 > normal[axis] ? -1.0 : 1.0);
    int left = m, at = 0, tries = 0;
    for (i = 0; i < m; ++i) {
      next[i] = (i + 1) % m;
      prev[i] = (i + m - 1) % m;
    }
    while (3 < left && tries < left && EXIT_SUCCESS == result) {
      const int h = prev[at], j = next[at];
      int ear = (0 < raycasting_turn(x, h, at, j, axis, sign)), r;
      for (r = next[j]; r != h && 0 != ear; r = next[r]) { /* no other point within the triangle */
        ear = !(0 < raycasting_turn(x, h, at, r, axis, sign) && 0 < raycasting_turn(x, at, j, r, axis, sign)
                && 0 < raycasting_turn(x, j, h, r, axis, sign));
      }
      if (0 != ear) {
        result = raycasting_triangle(parser, scene, w[h], w[at], w[j], 0);
        next[h] = j;
        prev[j] = h;
        --left;
        at = j;
        tries = 0;
      }
      else {
        at = next[at];
        ++tries;
      }
    }
    for (i = next[at]; i != prev[at] && EXIT_SUCCESS == result; i = next[i]) { /* the last triangle, or a fan */
      result = raycasting_triangle(parser, scene, w[at], w[i], w[next[i]], 0);
    }
  }
  ++parser->face;
  return result;
}


/**
 * Patches of a triangle strip (the n vertices of the run), a face per triangle: two triangles as one quad if
 * planar and convex (and not bound per face), otherwise triangles.
 */
static int raycasting_strip(raycasting_parser_t* parser, raycasting_scene_t* scene, int n);
static int raycasting_strip(raycasting_parser_t* parser, raycasting_scene_t* scene, int n)
{
  const int face = parser->face, perface = (3 == parser->mbe || 4 == parser->mbe || 3 == parser->nbe || 4 == parser->nbe);
  int result = EXIT_SUCCESS, i = 0;
  while (i + 2 < n && EXIT_SUCCESS == result) {
    int quad = 0;
    parser->face = face + i;
    if (i + 3 < n && 0 == perface) { /* a, b, d, c of the strip a, b, c, d */
      const int order[4] = {0, 1, 3, 2};
      double p[RAYCASTING_POINT], x[12], e[3][3], normal[3], len = 0, dist = 0, diag = 0;
      int k, c;
      for (k = 0; k < 4; ++k) raycasting_vertex(parser, parser->run[i + order[k]], p, x + 3 * k);
      for (k = 0; k < 3; ++k) {
        for (c = 0; c < 3; ++c) e[k][c] = x[3 * (k + 1) + c] - x[c];
      }
      normal[0] = e[0][1] * e[2][2] - e[0][2] * e[2][1];
      normal[1] = e[0][2] * e[2][0] - e[0][0] * e[2][2];
      normal[2] = e[0][0] * e[2][1] - e[0][1] * e[2][0];
      for (c = 0; c < 3; ++c) {
        len += normal[c] * normal[c];
        dist += normal[c] * e[1][c];
        diag += e[1][c] * e[1][c];
      }
      quad = (0 < len && fabs(dist) <= RAYCASTING_PLANAR * sqrt(len * diag) && 0 != raycasting_convex(x));
    }
    if (0 != quad) {
      result = raycasting_quad(parser, scene, i, i + 1, i + 3, i + 2);
      i += 2;
    }
    else {
      result = raycasting_triangle(parser, scene, i, i + 1, i + 2, 1);
      ++i;
    }
  }
  parser->face = face + LIBXS_MAX(n - 2, 0);
  return result;
}


/**
 * Polygon or strip of n vertices: the indices given (index, at j of the index array, pos vertices before it),
 * or consecutive ones from start. The run keeps their coordinates, and their normals and materials as bound.
 */
static int raycasting_run(raycasting_parser_t* parser, raycasting_scene_t* scene, const double index[], int start, int n,
  int strip, int j, int pos);
static int raycasting_run(raycasting_parser_t* parser, raycasting_scene_t* scene, const double index[], int start, int n,
  int strip, int j, int pos)
{
  int result = raycasting_grow((void**)&parser->run, &parser->maxrun, 0, 3 * LIBXS_MAX(n, 1), sizeof(int));
  int valid = (0 < n), i;
  for (i = 0; i < n && 0 != valid && EXIT_SUCCESS == result; ++i) {
    int* const v = parser->run + i;
    v[0] = (NULL != index ? (int)index[i] : start + i);
    valid = (0 <= v[0] && v[0] < parser->coord_count);
    v[n] = raycasting_bound(parser, parser->nbe, &parser->nindex, j + i, pos + i, v[0]);
    v[2 * n] = raycasting_bound(parser, parser->mbe, &parser->cindex, j + i, pos + i, v[0]);
  }
  if (EXIT_SUCCESS == result && 0 != valid) {
    parser->nrun = n;
    result = (0 != strip ? raycasting_strip(parser, scene, n) : raycasting_facet(parser, scene, n));
  }
  else if (EXIT_SUCCESS == result && 0 < n) {
    parser->face += (0 != strip ? LIBXS_MAX(n - 2, 0) : 1);
    ++parser->ninvalid;
  }
  return result;
}


/* Patches of a mesh (degrees 1 and 1), one surface: FaceSet, IndexedFaceSet, (Indexed)TriangleStripSet, or QuadMesh. */
static int raycasting_mesh(raycasting_parser_t* parser, raycasting_scene_t* scene);
static int raycasting_mesh(raycasting_parser_t* parser, raycasting_scene_t* scene)
{
  const double* const index = parser->mindex.data;
  const int first = scene->npatches, nindex = parser->mindex.size, indexed = ('I' == parser->mesh || 'S' == parser->mesh);
  int result = EXIT_SUCCESS, i, j;
  parser->lowered = 0;
  parser->mbe = ((7 == parser->mbind || 1 >= parser->nmat) ? 0 : parser->mbind); /* DEFAULT: OVERALL */
  parser->nbe = (0 >= parser->nrm_count ? -1 : (7 == parser->nbind ? (0 != indexed ? 6 : 5) : parser->nbind));
  if (0 != indexed) { /* runs of indices, each ended by -1 */
    int pos = 0;
    for (i = 0; i < nindex && EXIT_SUCCESS == result; i = j + 1) {
      for (j = i; j < nindex && 0 <= index[j]; ++j);
      result = raycasting_run(parser, scene, index + i, 0, j - i, 'S' == parser->mesh, i, pos);
      pos += j - i;
      ++parser->part;
    }
  }
  else if ('F' == parser->mesh || 'T' == parser->mesh) { /* numVertices of each run (-1: the rest) from startIndex */
    int start = parser->mstart;
    for (i = 0; i < LIBXS_MAX(nindex, 1) && EXIT_SUCCESS == result; ++i) {
      const int n = ((0 < nindex && 0 <= index[i]) ? (int)index[i] : parser->coord_count - start);
      result = raycasting_run(parser, scene, NULL, start, n, 'T' == parser->mesh, 0, 0);
      start += n;
      ++parser->part;
    }
  }
  else { /* QuadMesh: verticesPerColumn rows of verticesPerRow vertices from startIndex, a part per row */
    const int s = parser->mstart, nr = parser->mrows, nc = parser->mcols;
    if (0 <= s && s + nr * nc <= parser->coord_count) {
      for (j = 0; j + 1 < nr && EXIT_SUCCESS == result; ++j) {
        parser->part = j;
        for (i = 0; i + 1 < nc && EXIT_SUCCESS == result; ++i) {
          double v[4];
          v[0] = s + j * nc + i;
          v[1] = v[0] + 1;
          v[2] = v[0] + nc + 1;
          v[3] = v[0] + nc;
          result = raycasting_run(parser, scene, v, 0, 4, 0, 0, 0);
        }
      }
    }
    else ++parser->ninvalid;
  }
  if (EXIT_SUCCESS == result) result = raycasting_surface(parser, scene, first);
  return result;
}


/* IndexedNurbsSurface: its control points gathered by coordIndex, then read as a NurbsSurface. */
static int raycasting_inurbs(raycasting_parser_t* parser, raycasting_scene_t* scene);
static int raycasting_inurbs(raycasting_parser_t* parser, raycasting_scene_t* scene)
{
  const int n = parser->nu * parser->nv, start = parser->coord_start, count = parser->coord_count;
  const int size = parser->pool.size;
  int result = EXIT_SUCCESS, valid = (0 < parser->nu && 0 < parser->nv && n <= parser->mindex.size), i, c;
  for (i = 0; i < n && 0 != valid; ++i) {
    const double k = parser->mindex.data[i];
    valid = (0 <= k && k < count);
  }
  for (i = 0; i < n && 0 != valid && EXIT_SUCCESS == result; ++i) {
    const size_t k = RAYCASTING_POINT * ((size_t)start + (size_t)parser->mindex.data[i]);
    for (c = 0; c < RAYCASTING_POINT && EXIT_SUCCESS == result; ++c) {
      result = raycasting_array_push(&parser->pool, parser->pool.data[k + c]);
    }
  }
  if (EXIT_SUCCESS == result && 0 != valid) {
    parser->coord_start = size / RAYCASTING_POINT;
    parser->coord_count = n;
    result = raycasting_nurbs(parser, scene, parser->reparam);
    parser->coord_start = start;
    parser->coord_count = count;
  }
  else if (EXIT_SUCCESS == result) ++parser->nskip;
  parser->pool.size = size;
  return result;
}


/* Key of a name: the name, or its start and hash if it is long. */
static void raycasting_key(char key[LIBXS_REGKEY_MAXSIZE], const char name[]);
static void raycasting_key(char key[LIBXS_REGKEY_MAXSIZE], const char name[])
{
  const size_t n = strlen(name);
  memset(key, 0, LIBXS_REGKEY_MAXSIZE);
  if (LIBXS_REGKEY_MAXSIZE > n) memcpy(key, name, n);
  else {
    const unsigned int hash = libxs_hash(name, n, 0);
    memcpy(key, name, LIBXS_REGKEY_MAXSIZE - sizeof(hash));
    memcpy(key + LIBXS_REGKEY_MAXSIZE - sizeof(hash), &hash, sizeof(hash));
  }
}


/* Remembers where the node a DEF names starts (the latest definition counts). */
static int raycasting_def(raycasting_parser_t* parser, const char name[]);
static int raycasting_def(raycasting_parser_t* parser, const char name[])
{
  char key[LIBXS_REGKEY_MAXSIZE];
  raycasting_mark_t mark;
  memset(&mark, 0, sizeof(mark));
  mark.pos = parser->lex.pos;
  mark.source = parser->lex.source;
  raycasting_key(key, name);
  return (NULL != libxs_registry_set(parser->names, key, LIBXS_REGKEY_MAXSIZE, &mark, sizeof(mark), NULL)
            ? EXIT_SUCCESS
            : EXIT_FAILURE);
}


/* Continues reading at a place of a text. */
static void raycasting_goto(raycasting_parser_t* parser, int source, size_t pos);
static void raycasting_goto(raycasting_parser_t* parser, int source, size_t pos)
{
  raycasting_lexer_t* const lex = &parser->lex;
  lex->text = parser->sources[source].text;
  lex->size = parser->sources[source].size;
  lex->source = source;
  lex->pos = pos;
  lex->pending = 0;
}


/* Reads the node a USE names again (where it was defined), then continues after the USE (raycasting_resume). */
static int raycasting_use(raycasting_parser_t* parser, const char name[]);
static int raycasting_use(raycasting_parser_t* parser, const char name[])
{
  char key[LIBXS_REGKEY_MAXSIZE];
  const raycasting_mark_t* def;
  int result = EXIT_SUCCESS;
  raycasting_key(key, name);
  def = (const raycasting_mark_t*)libxs_registry_get(parser->names, key, LIBXS_REGKEY_MAXSIZE, NULL);
  if (NULL == def) ++parser->nuse;
  else if (RAYCASTING_DEPTH > parser->nmarks) {
    raycasting_mark_t* const mark = parser->marks + parser->nmarks++;
    mark->pos = parser->lex.pos;
    mark->source = parser->lex.source;
    mark->depth = parser->depth;
    mark->file = 0;
    raycasting_goto(parser, def->source, def->pos);
  }
  else result = EXIT_FAILURE; /* nested too deeply, or a node that uses itself */
  return result;
}


/* Continues after a USE once the node it names is read (depth back at the USE's). */
static void raycasting_resume(raycasting_parser_t* parser);
static void raycasting_resume(raycasting_parser_t* parser)
{
  while (0 < parser->nmarks && 0 == parser->marks[parser->nmarks - 1].file
         && parser->marks[parser->nmarks - 1].depth == parser->depth)
  {
    const raycasting_mark_t* const mark = parser->marks + --parser->nmarks;
    raycasting_goto(parser, mark->source, mark->pos);
  }
}


/* At the end of a text: continues after the File node that read it (non-zero), or the end of all (zero). */
static int raycasting_back(raycasting_parser_t* parser);
static int raycasting_back(raycasting_parser_t* parser)
{
  int result = 0;
  if (0 < parser->nmarks && 0 != parser->marks[parser->nmarks - 1].file
      && parser->marks[parser->nmarks - 1].depth == parser->depth)
  {
    const raycasting_mark_t* const mark = parser->marks + --parser->nmarks;
    raycasting_goto(parser, mark->source, mark->pos);
    raycasting_resume(parser);
    result = 1;
  }
  return result;
}


/* Non-zero if the header (first line) says "binary". */
static int raycasting_binary(const char text[], long size);
static int raycasting_binary(const char text[], long size)
{
  long i = 0;
  int result = 0;
  for (; i + 6 <= size && '\n' != text[i] && 0 == result; ++i) result = (0 == strncmp(text + i, "binary", 6));
  return result;
}


/* Reads a text into the sources (its index), or -1 if it cannot be read or is binary Open Inventor (noted). */
static int raycasting_read(raycasting_parser_t* parser, const char path[]);
static int raycasting_read(raycasting_parser_t* parser, const char path[])
{
  FILE* const file = fopen(path, "rb");
  char *text = NULL, *copy = NULL;
  long size = -1;
  int result = -1;
  if (NULL != file && 0 == fseek(file, 0, SEEK_END)) size = ftell(file);
  if (0 < size && 0 == fseek(file, 0, SEEK_SET)) text = (char*)malloc(size);
  if (NULL != text && (size_t)size == fread(text, 1, size, file)) {
    parser->binary = raycasting_binary(text, size);
    if (0 == parser->binary) copy = (char*)malloc(strlen(path) + 1);
  }
  if (NULL != copy && EXIT_SUCCESS == raycasting_grow((void**)&parser->sources, &parser->maxsources, parser->nsources, 1,
                                        sizeof(raycasting_source_t)))
  {
    raycasting_source_t* const source = parser->sources + parser->nsources;
    strcpy(copy, path);
    source->text = text;
    source->size = (size_t)size;
    source->path = copy;
    result = parser->nsources++;
    text = copy = NULL;
  }
  if (NULL != file) fclose(file);
  free(text);
  free(copy);
  return result;
}


/* Reads the file a File node names (relative to the text being read), and continues in it (raycasting_back). */
static int raycasting_include(raycasting_parser_t* parser);
static int raycasting_include(raycasting_parser_t* parser)
{
  const char* const from = parser->sources[parser->lex.source].path;
  const char *const slash = strrchr(from, '/'), *const backslash = strrchr(from, '\\');
  const char* const end = (NULL != slash && (NULL == backslash || slash > backslash) ? slash : backslash);
  const size_t dir = (('/' == parser->filename[0] || '\\' == parser->filename[0] || NULL == end) ? 0
                                                                                                 : (size_t)(end - from + 1));
  char* const path = (char*)malloc(dir + strlen(parser->filename) + 1);
  int result = (NULL != path ? EXIT_SUCCESS : EXIT_FAILURE), s = 0;
  if (EXIT_SUCCESS == result) {
    memcpy(path, from, dir);
    strcpy(path + dir, parser->filename);
    while (s < parser->nsources && 0 != strcmp(parser->sources[s].path, path)) ++s;
    if (s == parser->nsources) s = raycasting_read(parser, path);
    if (0 > s || '\0' == parser->filename[0]) ++parser->ninclude;
    else if (RAYCASTING_DEPTH > parser->nmarks) {
      raycasting_mark_t* const mark = parser->marks + parser->nmarks++;
      mark->pos = parser->lex.pos;
      mark->source = parser->lex.source;
      mark->depth = parser->depth;
      mark->file = 1;
      raycasting_goto(parser, s, 0);
    }
    else result = EXIT_FAILURE; /* nested too deeply, or a file that reads itself */
  }
  free(path);
  return result;
}


/* Material of a Material or BaseColor node: the one made when it was read before (USE, copies), or a new one. */
static int raycasting_known(raycasting_parser_t* parser, raycasting_scene_t* scene, int* known);
static int raycasting_known(raycasting_parser_t* parser, raycasting_scene_t* scene, int* known)
{
  struct {
    size_t pos;
    int source, material;
  } key;
  const int* found;
  int result;
  memset(&key, 0, sizeof(key));
  key.pos = parser->lex.pos;
  key.source = parser->lex.source;
  key.material = parser->material; /* BaseColor: on top of the current material */
  found = (const int*)libxs_registry_get(parser->known, &key, sizeof(key), NULL);
  *known = (NULL != found);
  if (NULL == found) {
    result = raycasting_material(scene);
    if (0 <= result && NULL == libxs_registry_set(parser->known, &key, sizeof(key), &result, sizeof(result), NULL)) {
      result = -1;
    }
  }
  else result = *found;
  return result;
}


/* State a Separator restores. */
static void raycasting_save(const raycasting_parser_t* parser, raycasting_frame_t* frame);
static void raycasting_save(const raycasting_parser_t* parser, raycasting_frame_t* frame)
{
  memcpy(frame->xform, parser->xform, sizeof(frame->xform));
  frame->units = parser->units;
  frame->coord_start = parser->coord_start;
  frame->coord_count = parser->coord_count;
  frame->material = parser->material;
  frame->switchval = parser->switchval;
  frame->pc_start = parser->pc_start;
  frame->pc_count = parser->pc_count;
  frame->nprof = parser->nprof;
  frame->pfirst = parser->pfirst;
  frame->nprofiles = parser->profiles.size;
  frame->nmat = parser->nmat;
  frame->nrm_start = parser->nrm_start;
  frame->nrm_count = parser->nrm_count;
  frame->mbind = parser->mbind;
  frame->nbind = parser->nbind;
}


static void raycasting_restore(raycasting_parser_t* parser, const raycasting_frame_t* frame);
static void raycasting_restore(raycasting_parser_t* parser, const raycasting_frame_t* frame)
{
  memcpy(parser->xform, frame->xform, sizeof(parser->xform));
  parser->units = frame->units;
  parser->coord_start = frame->coord_start;
  parser->coord_count = frame->coord_count;
  parser->material = frame->material;
  parser->switchval = frame->switchval;
  parser->pc_start = frame->pc_start;
  parser->pc_count = frame->pc_count;
  parser->nprof = frame->nprof; /* profiles of the Separator are gone */
  parser->pfirst = frame->pfirst;
  parser->profiles.size = frame->nprofiles;
  parser->nmat = frame->nmat;
  parser->nrm_start = frame->nrm_start;
  parser->nrm_count = frame->nrm_count;
  parser->mbind = frame->mbind;
  parser->nbind = frame->nbind;
}


/* Number of copies of an Array or MultipleCopy. */
static int raycasting_copies(const raycasting_frame_t* frame);
static int raycasting_copies(const raycasting_frame_t* frame)
{
  return (raycasting_node_array == frame->kind ? frame->count[0] * frame->count[1] * frame->count[2] : frame->nmatrix);
}


/* Transform of the current copy of an Array or MultipleCopy (applies first), and its index (Switch, inherited). */
static void raycasting_copy(raycasting_parser_t* parser, const raycasting_frame_t* frame);
static void raycasting_copy(raycasting_parser_t* parser, const raycasting_frame_t* frame)
{
  double m[12];
  int i, c;
  if (raycasting_node_array == frame->kind) { /* FIRST, CENTER, or LAST copy at the origin */
    double t[3] = {0, 0, 0};
    int k[3];
    k[0] = frame->copy % frame->count[0];
    k[1] = (frame->copy / frame->count[0]) % frame->count[1];
    k[2] = frame->copy / (frame->count[0] * frame->count[1]);
    for (i = 0; i < 3; ++i) {
      const double o = 0.5 * frame->origin * (frame->count[i] - 1);
      for (c = 0; c < 3; ++c) t[c] += (k[i] - o) * frame->sep[3 * i + c];
    }
    raycasting_xform_affine(m, NULL, t);
  }
  else raycasting_xform_matrix(m, parser->matrices.data + frame->mstart + 16 * (size_t)frame->copy);
  raycasting_xform_mul(parser->xform, frame->xform, m);
  parser->switchval = frame->copy;
}


/**
 * Whether the next child of the current node is read: Switch (whichChild), LOD (the first), Array or
 * MultipleCopy (if any copies). The first child of the first copy marks where the copies start (at).
 */
static int raycasting_child(raycasting_parser_t* parser, size_t at);
static int raycasting_child(raycasting_parser_t* parser, size_t at)
{
  int result = 1;
  if (0 < parser->depth) {
    raycasting_frame_t* const frame = parser->stack + parser->depth - 1;
    const int k = frame->nchild++;
    if (raycasting_node_switch == frame->kind) { /* -1: none, -2: inherited, -3: all */
      const int which = (-2 == frame->which ? parser->switchval : frame->which);
      result = (-3 == which || k == which);
    }
    else if (raycasting_node_lod == frame->kind) result = (0 == k);
    else if (raycasting_node_array == frame->kind || raycasting_node_mcopy == frame->kind) {
      result = (0 < raycasting_copies(frame));
      if (0 != result && 0 == k) {
        frame->rewind = at;
        raycasting_copy(parser, frame);
      }
    }
  }
  return result;
}


/* Skips a node not read (after its '{'), but keeps the names it defines (USE). */
static int raycasting_skip(raycasting_parser_t* parser);
static int raycasting_skip(raycasting_parser_t* parser)
{
  raycasting_lexer_t* const lex = &parser->lex;
  int result = EXIT_SUCCESS, level = 1, kind;
  while (0 < level && EXIT_SUCCESS == result) {
    kind = raycasting_lex(lex);
    if (0 == kind) result = EXIT_FAILURE;
    else if ('{' == kind) ++level;
    else if ('}' == kind) --level;
    else if ('w' == kind && 0 == strcmp("DEF", lex->token)) {
      if ('w' == raycasting_lex(lex)) result = raycasting_def(parser, lex->token);
      else lex->pending = 1;
    }
  }
  return result;
}


/* Bit mask of a field: a word, or several in parentheses joined by "|", e.g., (SIDES | TOP). */
static int raycasting_bits(raycasting_parser_t* parser, const char* const words[], const int bits[], int n, int* mask);
static int raycasting_bits(raycasting_parser_t* parser, const char* const words[], const int bits[], int n, int* mask)
{
  const char* const token = parser->lex.token;
  int next = raycasting_lex(&parser->lex), list = ('w' == next && '(' == token[0]), result = EXIT_SUCCESS, i;
  *mask = 0;
  while ('w' == next) {
    for (i = 0; i < n; ++i) {
      if (NULL != strstr(token, words[i])) *mask |= bits[i];
    }
    next = ((0 != list && NULL == strchr(token, ')')) ? raycasting_lex(&parser->lex) : 0);
  }
  if (0 != list && 0 != next) result = EXIT_FAILURE;
  return result;
}


/**
 * Values of a field of the current material node (width floats each, at slot of its records): more values make
 * more materials (consecutive, copies of the last), fewer repeat their last. Read again (USE): only counted.
 */
static int raycasting_mvalues(raycasting_parser_t* parser, raycasting_scene_t* scene, int slot, int width);
static int raycasting_mvalues(raycasting_parser_t* parser, raycasting_scene_t* scene, int slot, int width)
{
  int result = raycasting_values(parser, width, NULL), i, c;
  const int n = parser->values.size / width;
  if (EXIT_SUCCESS == result && 0 < n) {
    if (0 == parser->mreplay) {
      while (parser->nmat < n && parser->material + parser->nmat == scene->nmaterials && EXIT_SUCCESS == result) {
        const int material = raycasting_material(scene);
        if (0 < material) {
          memcpy(scene->materials + RAYCASTING_MATERIAL * material,
            scene->materials + RAYCASTING_MATERIAL * (material - 1), sizeof(float) * RAYCASTING_MATERIAL);
          ++parser->nmat;
        }
        else result = EXIT_FAILURE;
      }
      for (i = 0; i < parser->nmat && EXIT_SUCCESS == result; ++i) {
        float* const m = scene->materials + RAYCASTING_MATERIAL * (parser->material + i);
        const double* const v = parser->values.data + (size_t)width * LIBXS_MIN(i, n - 1);
        for (c = 0; c < width; ++c) m[slot + c] = (float)v[c];
      }
    }
    else parser->nmat = LIBXS_MAX(parser->nmat, n);
  }
  return result;
}


/* Colors of a VertexProperty (orderedRGBA, 0xRRGGBBAA): materials as the current one, diffuse and transparency. */
static int raycasting_rgba(raycasting_parser_t* parser, raycasting_scene_t* scene);
static int raycasting_rgba(raycasting_parser_t* parser, raycasting_scene_t* scene)
{
  int result = raycasting_values(parser, 1, NULL);
  const int n = parser->values.size;
  if (EXIT_SUCCESS == result && 0 < n) {
    const int current = parser->material;
    int known = 0, i, c;
    const int base = raycasting_known(parser, scene, &known);
    for (i = 0; i < n && 0 <= base && 0 == known && EXIT_SUCCESS == result; ++i) { /* consecutive */
      const int material = (0 == i ? base : raycasting_material(scene));
      if (0 <= material) {
        const unsigned long rgba = (unsigned long)parser->values.data[i];
        float* const m = scene->materials + RAYCASTING_MATERIAL * material;
        memcpy(m, scene->materials + RAYCASTING_MATERIAL * current, sizeof(float) * RAYCASTING_MATERIAL);
        for (c = 0; c < 3; ++c) m[3 + c] = (float)((rgba >> (24 - 8 * c)) & 0xFF) / 255.0f;
        m[13] = 1.0f - (float)(rgba & 0xFF) / 255.0f;
      }
      else result = EXIT_FAILURE;
    }
    if (0 <= base) {
      parser->material = base;
      parser->nmat = n;
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


/* Normals of a Normal node or VertexProperty. */
static int raycasting_normals(raycasting_parser_t* parser);
static int raycasting_normals(raycasting_parser_t* parser)
{
  int result = raycasting_values(parser, 3, NULL), i;
  if (EXIT_SUCCESS == result) {
    parser->nrm_start = parser->normals.size / 3;
    parser->nrm_count = parser->values.size / 3;
    for (i = 0; i < 3 * parser->nrm_count && EXIT_SUCCESS == result; ++i) {
      result = raycasting_array_push(&parser->normals, parser->values.data[i]);
    }
  }
  return result;
}


/* Binding named by the next word (raycasting_bindings), DEFAULT if not known. */
static int raycasting_binding(raycasting_parser_t* parser, int* binding);
static int raycasting_binding(raycasting_parser_t* parser, int* binding)
{
  int result = EXIT_SUCCESS, i;
  if ('w' == raycasting_lex(&parser->lex)) {
    *binding = RAYCASTING_NBINDINGS - 1;
    for (i = 0; i < RAYCASTING_NBINDINGS; ++i) {
      if (0 == strcmp(raycasting_bindings[i], parser->lex.token)) *binding = i;
    }
    if (0 == strcmp("NONE", parser->lex.token)) *binding = 0; /* Open Inventor 1 */
  }
  else result = EXIT_FAILURE;
  return result;
}


/* Reads a field of the node being read (frame). */
static int raycasting_field(raycasting_parser_t* parser, raycasting_scene_t* scene, raycasting_frame_t* frame,
  const char name[]);
static int raycasting_field(raycasting_parser_t* parser, raycasting_scene_t* scene, raycasting_frame_t* frame,
  const char name[])
{
  const raycasting_node_t kind = frame->kind;
  int result = EXIT_SUCCESS, i, c;
  if (((raycasting_node_coord3 == kind || raycasting_node_coord4 == kind) && 0 == strcmp("point", name))
      || (raycasting_node_vprop == kind && 0 == strcmp("vertex", name)))
  {
    const int dim = (raycasting_node_coord4 == kind ? 4 : 3);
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
      const char* const words[] = {"SIDES", "TOP", "BOTTOM", "ALL"};
      const int bits[] = {1, 2, 4, 7};
      result = raycasting_bits(parser, words, bits, 4, &parser->parts);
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
    const char* const fields[] = {"ambientColor", "diffuseColor", "specularColor", "shininess", "emissiveColor",
      "transparency"};
    const int slot[] = {0, 3, 6, 9, 10, 13};
    for (i = 0; i < 6; ++i) {
      if (0 == strcmp(fields[i], name)) result = raycasting_mvalues(parser, scene, slot[i], (3 == i || 5 == i) ? 1 : 3);
    }
  }
  else if (raycasting_node_basecolor == kind && 0 == strcmp("rgb", name)) result = raycasting_mvalues(parser, scene, 3, 3);
  else if ((raycasting_node_normal == kind && 0 == strcmp("vector", name))
           || (raycasting_node_vprop == kind && 0 == strcmp("normal", name)))
  {
    result = raycasting_normals(parser);
  }
  else if ((raycasting_node_mbinding == kind || raycasting_node_nbinding == kind) && 0 == strcmp("value", name)) {
    result = raycasting_binding(parser, raycasting_node_mbinding == kind ? &parser->mbind : &parser->nbind);
  }
  else if (raycasting_node_vprop == kind && 0 == strcmp("materialBinding", name)) {
    result = raycasting_binding(parser, &parser->mbind);
  }
  else if (raycasting_node_vprop == kind && 0 == strcmp("normalBinding", name)) {
    result = raycasting_binding(parser, &parser->nbind);
  }
  else if (raycasting_node_vprop == kind && 0 == strcmp("orderedRGBA", name)) result = raycasting_rgba(parser, scene);
  else if (raycasting_node_mesh == kind && (0 == strcmp("normalIndex", name) || 0 == strcmp("materialIndex", name))) {
    raycasting_array_t* const dst = ('n' == name[0] ? &parser->nindex : &parser->cindex);
    result = raycasting_values(parser, 1, NULL);
    dst->size = 0;
    for (i = 0; i < parser->values.size && EXIT_SUCCESS == result; ++i) {
      result = raycasting_array_push(dst, parser->values.data[i]);
    }
  }
  else if (raycasting_node_switch == kind && 0 == strcmp("whichChild", name)) {
    result = raycasting_values(parser, 1, NULL);
    if (EXIT_SUCCESS == result) frame->which = (int)parser->values.data[0];
  }
  else if (raycasting_node_array == kind) {
    const size_t n = strlen(name);
    const int k = (0 < n ? name[n - 1] - '1' : -1);
    if (0 <= k && 3 > k && 12 == n && 0 == strncmp("numElements", name, 11)) {
      result = raycasting_values(parser, 1, NULL);
      if (EXIT_SUCCESS == result) frame->count[k] = LIBXS_MAX((int)parser->values.data[0], 0);
    }
    else if (0 <= k && 3 > k && 11 == n && 0 == strncmp("separation", name, 10)) {
      result = raycasting_values(parser, 3, NULL);
      for (c = 0; c < 3 && EXIT_SUCCESS == result; ++c) frame->sep[3 * k + c] = parser->values.data[c];
    }
    else if (0 == strcmp("origin", name)) { /* FIRST, CENTER, or LAST */
      if ('w' == raycasting_lex(&parser->lex)) {
        frame->origin = ('C' == parser->lex.token[0] ? 1 : ('L' == parser->lex.token[0] ? 2 : 0));
      }
      else result = EXIT_FAILURE;
    }
  }
  else if (raycasting_node_mcopy == kind && 0 == strcmp("matrix", name)) {
    result = raycasting_values(parser, 16, NULL);
    parser->matrices.size = frame->mstart;
    for (i = 0; i < parser->values.size - parser->values.size % 16 && EXIT_SUCCESS == result; ++i) {
      result = raycasting_array_push(&parser->matrices, parser->values.data[i]);
    }
    if (EXIT_SUCCESS == result) frame->nmatrix = parser->values.size / 16;
  }
  else if (raycasting_node_file == kind && 0 == strcmp("name", name)) {
    const int next = raycasting_lex(&parser->lex);
    if ('s' == next || 'w' == next) strcpy(parser->filename, parser->lex.token);
    else result = EXIT_FAILURE;
  }
  else if (raycasting_node_reset == kind && 0 == strcmp("whatToReset", name)) {
    const char* const words[] = {"TRANSFORM", "BBOX"};
    const int bits[] = {1, 2};
    result = raycasting_bits(parser, words, bits, 2, &parser->reset);
  }
  else if (raycasting_node_units == kind && 0 == strcmp("units", name)) {
    if ('w' == raycasting_lex(&parser->lex)) {
      for (i = 0; i < RAYCASTING_NUNITS; ++i) {
        if (0 == strcmp(raycasting_unitnames[i], parser->lex.token)) parser->newunits = raycasting_unitsize[i];
      }
    }
    else result = EXIT_FAILURE;
  }
  else if (((raycasting_node_mesh == kind || raycasting_node_nurbs == kind) && 0 == strcmp("coordIndex", name))
           || (raycasting_node_mesh == kind && 0 == strcmp("numVertices", name)))
  {
    result = raycasting_values(parser, 1, NULL);
    parser->mindex.size = 0;
    for (i = 0; i < parser->values.size && EXIT_SUCCESS == result; ++i) {
      result = raycasting_array_push(&parser->mindex, parser->values.data[i]);
    }
  }
  else if (raycasting_node_mesh == kind
           && (0 == strcmp("startIndex", name) || 0 == strcmp("verticesPerRow", name)
               || 0 == strcmp("verticesPerColumn", name)))
  {
    result = raycasting_values(parser, 1, NULL);
    if (EXIT_SUCCESS == result) {
      const int value = (int)parser->values.data[0];
      if ('s' == name[0]) parser->mstart = value;
      else if ('R' == name[11]) parser->mcols = value;
      else parser->mrows = value;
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


static int raycasting_node(raycasting_parser_t* parser, raycasting_scene_t* scene, const char name[]);
static int raycasting_node(raycasting_parser_t* parser, raycasting_scene_t* scene, const char name[])
{
  const size_t n = strlen(name);
  int result = (RAYCASTING_DEPTH > parser->depth ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS == result) {
    raycasting_frame_t* const frame = parser->stack + parser->depth++;
    frame->kind = raycasting_node_other;
    frame->nchild = frame->copy = 0;
    raycasting_save(parser, frame);
    if (0 == strcmp("Separator", name) || 0 == strcmp("Selection", name) || 0 == strcmp("Annotation", name)
        || 0 == strcmp("LocateHighlight", name) || 0 == strcmp("WWWAnchor", name)
        || (3 < n && 0 == strcmp("Kit", name + n - 3) && 0 != strcmp("AppearanceKit", name)))
    {
      frame->kind = raycasting_node_separator;
    }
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
    else if (0 == strcmp("Switch", name)) {
      frame->kind = raycasting_node_switch;
      frame->which = -1;
    }
    else if (0 == strcmp("LOD", name) || 0 == strcmp("LevelOfDetail", name)) frame->kind = raycasting_node_lod;
    else if (0 == strcmp("Array", name)) {
      int i;
      frame->kind = raycasting_node_array;
      frame->count[0] = frame->count[1] = frame->count[2] = 1;
      for (i = 0; i < 9; ++i) frame->sep[i] = (0 == i % 4 ? 1 : 0);
      frame->origin = 0;
    }
    else if (0 == strcmp("MultipleCopy", name)) {
      frame->kind = raycasting_node_mcopy;
      frame->mstart = parser->matrices.size;
      frame->nmatrix = 0;
    }
    else if (0 == strcmp("File", name)) {
      frame->kind = raycasting_node_file;
      parser->filename[0] = '\0';
    }
    else if (0 == strcmp("ResetTransform", name)) {
      frame->kind = raycasting_node_reset;
      parser->reset = 1;
    }
    else if (0 == strcmp("Units", name)) {
      frame->kind = raycasting_node_units;
      parser->newunits = 1;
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
    else if (0 == strcmp("FaceSet", name) || 0 == strcmp("IndexedFaceSet", name) || 0 == strcmp("TriangleStripSet", name)
             || 0 == strcmp("IndexedTriangleStripSet", name) || 0 == strcmp("QuadMesh", name))
    {
      frame->kind = raycasting_node_mesh;
      parser->mesh = ('F' == name[0] ? 'F' : ('Q' == name[0] ? 'Q' : ('T' == name[0] ? 'T' : ('F' == name[7] ? 'I' : 'S'))));
      parser->mindex.size = parser->mstart = parser->nindex.size = parser->cindex.size = 0;
      parser->mrows = parser->mcols = 1;
      parser->face = parser->part = 0;
      ++scene->nfile;
    }
    else if (0 == strcmp("Coordinate3", name)) frame->kind = raycasting_node_coord3;
    else if (0 == strcmp("Coordinate4", name)) frame->kind = raycasting_node_coord4;
    else if (0 == strcmp("VertexProperty", name)) frame->kind = raycasting_node_vprop;
    else if (0 == strcmp("Normal", name)) frame->kind = raycasting_node_normal;
    else if (0 == strcmp("MaterialBinding", name) || 0 == strcmp("NormalBinding", name)) {
      frame->kind = ('M' == name[0] ? raycasting_node_mbinding : raycasting_node_nbinding);
      if ('M' == name[0]) parser->mbind = RAYCASTING_NBINDINGS - 1; /* DEFAULT */
      else parser->nbind = RAYCASTING_NBINDINGS - 1;
    }
    else if (0 == strcmp("NurbsSurface", name) || 0 == strcmp("IndexedNurbsSurface", name)) {
      frame->kind = raycasting_node_nurbs;
      parser->nu = parser->nv = parser->uknots.size = parser->vknots.size = parser->mindex.size = 0;
      parser->uniform[0] = parser->uniform[1] = parser->repaired = 0;
      parser->indexed = ('I' == name[0]);
      ++scene->nfile;
    }
    else if (0 == strcmp("Material", name) || 0 == strcmp("BaseColor", name)) {
      const int current = parser->material;
      int known = 0;
      const int material = raycasting_known(parser, scene, &known);
      frame->kind = ('M' == name[0] ? raycasting_node_material : raycasting_node_basecolor);
      if (0 <= material) {
        if ('B' == name[0] && 0 == known) { /* on top of the current material */
          memcpy(scene->materials + material * RAYCASTING_MATERIAL, scene->materials + current * RAYCASTING_MATERIAL,
            sizeof(float) * RAYCASTING_MATERIAL);
        }
        parser->material = material;
        parser->nmat = 1;
        parser->mreplay = known; /* known materials keep their values */
      }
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


/* End of a node: the next copy of an Array or MultipleCopy, or the node done (surfaces, state). */
static int raycasting_close(raycasting_parser_t* parser, raycasting_scene_t* scene);
static int raycasting_close(raycasting_parser_t* parser, raycasting_scene_t* scene)
{
  int result = (0 < parser->depth ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS == result) {
    raycasting_frame_t* const top = parser->stack + parser->depth - 1;
    if ((raycasting_node_array == top->kind || raycasting_node_mcopy == top->kind) && 0 < top->nchild
        && top->copy + 1 < raycasting_copies(top))
    { /* every copy starts from the state before the node */
      raycasting_restore(parser, top);
      ++top->copy;
      raycasting_copy(parser, top);
      parser->lex.pos = top->rewind;
      parser->lex.pending = 0;
    }
    else {
      const raycasting_frame_t* const frame = parser->stack + --parser->depth;
      if (raycasting_node_nurbs == frame->kind) {
        result = (0 != parser->indexed ? raycasting_inurbs(parser, scene) : raycasting_nurbs(parser, scene, parser->reparam));
      }
      else if (raycasting_node_shape == frame->kind) result = raycasting_shape(parser, scene);
      else if (raycasting_node_mesh == frame->kind) {
        result = raycasting_mesh(parser, scene);
        parser->coord_start = frame->coord_start; /* coordinates, normals, and colors of its VertexProperty are gone */
        parser->coord_count = frame->coord_count;
        parser->material = frame->material;
        parser->nmat = frame->nmat;
        parser->nrm_start = frame->nrm_start;
        parser->nrm_count = frame->nrm_count;
        parser->mbind = frame->mbind;
        parser->nbind = frame->nbind;
      }
      else if (raycasting_node_profile == frame->kind) result = raycasting_profile(parser);
      else if (raycasting_node_xform == frame->kind) raycasting_xform_node(parser);
      else if (raycasting_node_xseparator == frame->kind) memcpy(parser->xform, frame->xform, sizeof(parser->xform));
      else if (raycasting_node_reset == frame->kind && 0 != (1 & parser->reset)) {
        raycasting_xform_affine(parser->xform, NULL, NULL);
      }
      else if (raycasting_node_units == frame->kind && 0 < parser->newunits) { /* scaled relative to the units before */
        const double factor = parser->newunits / parser->units;
        double m[12], scale[3];
        scale[0] = scale[1] = scale[2] = factor;
        raycasting_xform_affine(m, scale, NULL);
        raycasting_xform_mul(parser->xform, parser->xform, m);
        parser->units = parser->newunits;
      }
      if (raycasting_node_separator == frame->kind || raycasting_node_array == frame->kind
          || raycasting_node_mcopy == frame->kind)
      {
        raycasting_restore(parser, frame);
        if (raycasting_node_mcopy == frame->kind) parser->matrices.size = frame->mstart;
      }
      if (raycasting_node_file == frame->kind && EXIT_SUCCESS == result) result = raycasting_include(parser);
      raycasting_resume(parser);
    }
  }
  return result;
}


/**
 * Reads the nodes of the text, and of the texts File nodes name. A DEF remembers where its node starts:
 * a USE reads it again. A child of a Switch, LOD, or Array (no copies) not chosen is skipped.
 */
static int raycasting_parse(raycasting_parser_t* parser, raycasting_scene_t* scene);
static int raycasting_parse(raycasting_parser_t* parser, raycasting_scene_t* scene)
{
  raycasting_lexer_t* const lex = &parser->lex;
  int result = EXIT_SUCCESS, named = 0, kind = 0;
  size_t start = 0;
  char word[RAYCASTING_TOKEN];
  do {
    kind = raycasting_lex(lex);
    if (0 == kind && 0 != raycasting_back(parser)) kind = '?'; /* end of a text a File node named */
    else if ('w' == kind) {
      const size_t at = (0 != named ? start : lex->start); /* where the node starts (DEF included) */
      strcpy(word, lex->token);
      kind = raycasting_lex(lex);
      if (0 == strcmp("DEF", word) && 'w' == kind) {
        result = raycasting_def(parser, lex->token);
        start = at;
        named = 1;
      }
      else if (0 == strcmp("USE", word) && 'w' == kind) {
        named = 0;
        if (0 != raycasting_child(parser, at)) result = raycasting_use(parser, lex->token);
      }
      else if ('{' == kind) {
        named = 0;
        result = (0 != raycasting_child(parser, at) ? raycasting_node(parser, scene, word) : raycasting_skip(parser));
      }
      else {
        lex->pending = 1;
        named = 0;
        if (0 < parser->depth) result = raycasting_field(parser, scene, parser->stack + parser->depth - 1, word);
      }
      kind = '?';
    }
    else if ('}' == kind) result = raycasting_close(parser, scene);
    else if ('[' == kind) { /* value of a field that is not read */
      while (0 != kind && ']' != kind) kind = raycasting_lex(lex);
    }
  } while (0 != kind && EXIT_SUCCESS == result);
  if (EXIT_SUCCESS == result && (0 != parser->depth || 0 != parser->nmarks)) result = EXIT_FAILURE;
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
  for (p = 0; p < scene->npatches && 0 != black; ++p) { /* ambient, diffuse, specular, and emissive color */
    const float* const m = scene->materials + RAYCASTING_MATERIAL * scene->patches[RAYCASTING_PATCH * p + 3];
    for (k = 0; k < 13; ++k) {
      if (9 != k && 0.02f < m[k]) black = 0;
    }
  }
  for (p = 0; p < scene->nattribs && 0 != black; p += RAYCASTING_CORNERS) { /* colors per vertex */
    if (0 != scene->attribs[p + 1]) black = 0;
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
    for (p = 0; p < scene->nattribs; p += RAYCASTING_CORNERS) scene->attribs[p + 1] = 0; /* colors replaced */
    if (EXIT_SUCCESS == result && 1 != palette) {
      fprintf(stderr, "WARN: materials of \"%s\" are black, gray instead (RAYCASTING_PALETTE=0: as given)\n", filename);
    }
  }
  return result;
}


int raycasting_scene_load(raycasting_scene_t* scene, const char filename[], const double reparam[2], int normalize,
  int repair, int trim, int palette, int elevate, int maxdeg, double tolerance)
{
  raycasting_parser_t* const parser = (raycasting_parser_t*)calloc(1, sizeof(raycasting_parser_t));
  int result = ((NULL != parser && NULL != scene && NULL != reparam && 0 < reparam[0] && 0 < reparam[1] && 1 <= maxdeg
                  && RAYCASTING_DEGLIMIT >= maxdeg && 0 < tolerance) ? EXIT_SUCCESS : EXIT_FAILURE), i;
  if (NULL != scene) memset(scene, 0, sizeof(*scene));
  if (EXIT_SUCCESS == result) {
    parser->names = libxs_registry_create();
    parser->known = libxs_registry_create();
    if (NULL == parser->names || NULL == parser->known || 0 != raycasting_read(parser, filename)) {
      if (0 != parser->binary) {
        fprintf(stderr, "ERROR: binary Open Inventor is not supported (convert it, e.g., ivcat -o ascii.iv \"%s\")\n",
          filename);
      }
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) {
    raycasting_goto(parser, 0, 0);
    parser->reparam = reparam;
    parser->normalize = normalize;
    scene->normalized = normalize;
    parser->elevate = elevate;
    parser->maxdeg = maxdeg;
    parser->tolerance = tolerance;
    parser->repair = repair;
    parser->trim = trim;
    parser->material = raycasting_material(scene);
    parser->nmat = 1;
    parser->mbind = parser->nbind = RAYCASTING_NBINDINGS - 1; /* DEFAULT */
    parser->units = 1;
    parser->switchval = -1;
    raycasting_xform_affine(parser->xform, NULL, NULL);
    scene->up = raycasting_up(parser->sources[0].text, parser->sources[0].size);
    if (0 <= parser->material) result = raycasting_parse(parser, scene);
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && 0 != parser->nuse) {
    fprintf(stderr, "WARN: %i USE of names not defined in \"%s\"\n", parser->nuse, filename);
  }
  if (EXIT_SUCCESS == result && 0 != parser->ninclude) {
    fprintf(stderr, "WARN: %i File nodes not read in \"%s\" (missing, or binary Open Inventor)\n", parser->ninclude,
      filename);
  }
  if (EXIT_SUCCESS == result && (0 != parser->ndegenerate || 0 != parser->ninvalid)) {
    fprintf(stderr, "WARN: %i of %i mesh polygons dropped in \"%s\" (%i without area, %i with invalid indices)\n",
      parser->ndegenerate + parser->ninvalid, parser->nfacets + parser->ninvalid, filename, parser->ndegenerate,
      parser->ninvalid);
  }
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
  if (EXIT_SUCCESS == result) result = raycasting_fill(parser, scene->npatches); /* corner attributes of every patch */
  if (EXIT_SUCCESS == result) {
    scene->corner = parser->corner;
    parser->corner = NULL;
    result = raycasting_palette(scene, parser->surface, palette, filename);
  }
  for (i = 0; i < scene->npatches && EXIT_SUCCESS == result && 0 == scene->transparent; ++i) {
    scene->transparent = (0 < scene->materials[RAYCASTING_MATERIAL * scene->patches[RAYCASTING_PATCH * i + 3] + 13]);
  }
  if (EXIT_SUCCESS == result) { /* ledger: every surface of the file read, skipped, or without patches */
    int n = 0;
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
    fprintf(stderr, "ERROR: cannot read surfaces from \"%s\"\n", filename);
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
    free(parser->matrices.data);
    free(parser->mindex.data);
    free(parser->work.data);
    free(parser->facet);
    free(parser->run);
    free(parser->normals.data);
    free(parser->nindex.data);
    free(parser->cindex.data);
    free(parser->corner);
    for (i = 0; i < parser->nsources; ++i) {
      free(parser->sources[i].text);
      free(parser->sources[i].path);
    }
    free(parser->sources);
    if (NULL != parser->names) libxs_registry_destroy(parser->names);
    if (NULL != parser->known) libxs_registry_destroy(parser->known);
    free(parser);
  }
  return result;
}


void raycasting_scene_release(raycasting_scene_t* scene)
{
  if (NULL != scene) {
    free(scene->points);
    free(scene->patches);
    free(scene->materials);
    free(scene->corner);
    free(scene->attribs);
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
  const double fov = RAYCASTING_FOV * M_PI / 180.0, elevation = RAYCASTING_ELEVATION * M_PI / 180.0;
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
  len = RAYCASTING_ORBIT * ext / sin(0.5 * fov);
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
  frame[16] = (float)width;
  frame[17] = (float)height;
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


void raycasting_net(float net[], const float points[], int pu, int pv, const float domain[], int normalize, double scale[2])
{
  const int n = (pu + 1) * (pv + 1), nu = 2 * pu;
  double x[RAYCASTING_POINT * RAYCASTING_HULL], w[24 * RAYCASTING_DEGLIMIT * RAYCASTING_DEGLIMIT];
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
  if (0 < pu && 0 != normalize) cu = exp(lu / ((pv + 1) * (double)pu));
  if (0 < pv && 0 != normalize) cv = exp(lv / ((pu + 1) * (double)pv));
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


int raycasting_scene_stats(const raycasting_scene_t* scene, int stats[5])
{
  char* const mark = (char*)calloc((size_t)LIBXS_MAX(scene->nfile, 1), 1); /* bit 1: collapsed, 2: in space only */
  const double extent = LIBXS_MAX(LIBXS_MAX(scene->hi[0] - scene->lo[0], scene->hi[1] - scene->lo[1]),
    scene->hi[2] - scene->lo[2]);
  int result = (NULL != mark ? EXIT_SUCCESS : EXIT_FAILURE), p, k;
  for (k = 0; k < 5; ++k) stats[k] = 0;
  for (p = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) {
    const int* const patch = scene->patches + RAYCASTING_PATCH * p;
    const int pu = patch[1], pv = patch[2], s = (NULL != scene->surface ? scene->surface[p] : -1);
    const float* const q = scene->points + RAYCASTING_POINT * patch[0];
    int rational = 0, kind = 0, e;
    for (k = 1; k < (pu + 1) * (pv + 1); ++k) {
      if (q[RAYCASTING_POINT * k + 3] != q[3]) rational = 1;
    }
    for (e = 0; e < 4; ++e) { /* edges u = 0, u = 1, v = 0, v = 1: the first point against the others */
      const int n = (2 > e ? pv : pu), first = (0 == e ? 0 : (1 == e ? pu : (2 == e ? 0 : pv * (pu + 1))));
      const int step = (2 > e ? pu + 1 : 1);
      int same = 1, near = 1, i, c;
      for (i = 1; i <= n; ++i) {
        const float* const a = q + RAYCASTING_POINT * first;
        const float* const b = q + RAYCASTING_POINT * (first + i * step);
        for (c = 0; c < RAYCASTING_POINT; ++c) if (a[c] != b[c]) same = 0;
        for (c = 0; c < 3; ++c) { /* in space: x / w */
          if (1E-6 * extent < fabs((double)a[c] / a[3] - (double)b[c] / b[3])) near = 0;
        }
      }
      if (0 != same) kind |= 1;
      else if (0 != near) kind |= 2;
    }
    stats[0] += rational;
    if (0 != (kind & 1)) ++stats[1];
    if (0 != (kind & 2)) ++stats[3];
    if (0 <= s && s < scene->nfile) mark[s] = (char)(mark[s] | kind);
  }
  for (k = 0; k < scene->nfile && EXIT_SUCCESS == result; ++k) {
    if (0 != (mark[k] & 1)) ++stats[2];
    if (0 != (mark[k] & 2)) ++stats[4];
  }
  free(mark);
  return result;
}


/**
 * Least nu x nv (product) such that (muu / nu^2 + 2 muv / (nu nv) + mvv / nv^2) / 8 <= eps; returns nu * nv. For a
 * given nu, the least nv follows from the quadratic in 1 / nv; nu grows until no nv can make the product smaller.
 */
static double raycasting_grid(double muu, double muv, double mvv, double eps, double* nu, double* nv);
static double raycasting_grid(double muu, double muv, double mvv, double eps, double* nu, double* nv)
{
  const double nvmin = LIBXS_MAX(ceil(sqrt(mvv / (8 * eps))), 1);
  double best = -1, u = LIBXS_MAX(ceil(sqrt(muu / (8 * eps))), 1);
  const double ulimit = u + 65536; /* steps at most: a strongly rational patch's bound can ask for millions */
  *nu = *nv = 1;
  for (; (best < 0 || u * nvmin < best) && u < ulimit; ++u) {
    const double c = eps - muu / (8 * u * u); /* left for the other terms */
    if (0 < c) {
      const double a = mvv / 8, b = muv / (4 * u), d = b + sqrt(b * b + 4 * a * c);
      const double v = (0 < d ? LIBXS_MAX(ceil(d / (2 * c) * (1 - 1E-12)), 1) : 1); /* 1 / x of the root x */
      if (best < 0 || u * v < best) {
        best = u * v;
        *nu = u;
        *nv = v;
      }
    }
  }
  return best;
}


/**
 * Bounds of the second derivatives of a patch (m: uu, uv, vv) in space, rational or not, and the box of its control
 * points (lo, hi); x = X / w with X = w (x - c): x_u = (X_u - w_u (x - c)) / w, and x_uu, x_uv likewise, where
 * |x - c| <= r (hull) and w >= wmin. Fails for weights not all positive.
 */
static int raycasting_curvature(const float q[], int pu, int pv, double lo[3], double hi[3], double m[3]);
static int raycasting_curvature(const float q[], int pu, int pv, double lo[3], double hi[3], double m[3])
{
  const int n = (pu + 1) * (pv + 1);
  double mid[3], r = 0, wmin = 1E300, su, sv;
  double du[2] = {0, 0}, dv[2] = {0, 0}, duu[2] = {0, 0}, dvv[2] = {0, 0}, duv[2] = {0, 0}; /* of X - c w, and w */
  int result = EXIT_SUCCESS, i, j, k;
  for (i = 0; i < 3; ++i) {
    lo[i] = 1E300;
    hi[i] = -1E300;
  }
  for (k = 0; k < n && EXIT_SUCCESS == result; ++k) {
    const double w = q[RAYCASTING_POINT * k + 3];
    if (0 < w) {
      for (i = 0; i < 3; ++i) {
        const double x = q[RAYCASTING_POINT * k + i] / w;
        lo[i] = LIBXS_MIN(lo[i], x);
        hi[i] = LIBXS_MAX(hi[i], x);
      }
      wmin = LIBXS_MIN(wmin, w);
    }
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    for (i = 0; i < 3; ++i) mid[i] = 0.5 * (lo[i] + hi[i]);
    for (k = 0; k < n; ++k) {
      const double w = q[RAYCASTING_POINT * k + 3];
      double d2 = 0;
      for (i = 0; i < 3; ++i) d2 += (q[RAYCASTING_POINT * k + i] / w - mid[i]) * (q[RAYCASTING_POINT * k + i] / w - mid[i]);
      r = LIBXS_MAX(r, sqrt(d2));
    }
    for (j = 0; j <= pv; ++j) { /* largest differences of the net of (X - c w, w) */
      for (k = 0; k <= pu; ++k) {
        /* points (k, j), (k + 1, j), (k + 2, j), (k, j + 1), (k, j + 2), (k + 1, j + 1); differences du, duu, dv, dvv, duv */
        static const double cf[5][4] = {{-1, 1, 0, 0}, {1, -2, 1, 0}, {-1, 1, 0, 0}, {1, -2, 1, 0}, {1, -1, -1, 1}};
        static const int at[5][4] = {{0, 1, 0, 0}, {0, 1, 2, 0}, {0, 3, 0, 0}, {0, 3, 4, 0}, {0, 1, 3, 5}};
        int o[6], ok[5], t, c;
        double* dst[5];
        o[0] = k + (pu + 1) * j;
        o[1] = o[0] + 1;
        o[2] = o[0] + 2;
        o[3] = o[0] + pu + 1;
        o[4] = o[0] + 2 * (pu + 1);
        o[5] = o[3] + 1;
        ok[0] = (k + 1 <= pu);
        ok[1] = (k + 2 <= pu);
        ok[2] = (j + 1 <= pv);
        ok[3] = (j + 2 <= pv);
        ok[4] = (0 != ok[0] && 0 != ok[2]);
        dst[0] = du;
        dst[1] = duu;
        dst[2] = dv;
        dst[3] = dvv;
        dst[4] = duv;
        for (t = 0; t < 5; ++t) {
          if (0 != ok[t]) {
            double y[4] = {0, 0, 0, 0};
            for (c = 0; c < 4; ++c) {
              if (0 != cf[t][c]) {
                const float* const x = q + RAYCASTING_POINT * o[at[t][c]];
                for (i = 0; i < 3; ++i) y[i] += cf[t][c] * (x[i] - mid[i] * x[3]);
                y[3] += cf[t][c] * x[3];
              }
            }
            dst[t][0] = LIBXS_MAX(dst[t][0], sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]));
            dst[t][1] = LIBXS_MAX(dst[t][1], fabs(y[3]));
          }
        }
      }
    }
    for (i = 0; i < 2; ++i) { /* Bernstein: a derivative is within the degree(s) times the differences */
      du[i] *= pu;
      dv[i] *= pv;
      duu[i] *= pu * (pu - 1);
      dvv[i] *= pv * (pv - 1);
      duv[i] *= pu * pv;
    }
    su = (du[0] + du[1] * r) / wmin;
    sv = (dv[0] + dv[1] * r) / wmin;
    m[0] = (duu[0] + 2 * du[1] * su + duu[1] * r) / wmin;
    m[1] = (duv[0] + du[1] * sv + dv[1] * su + duv[1] * r) / wmin;
    m[2] = (dvv[0] + 2 * dv[1] * sv + dvv[1] * r) / wmin;
  }
  return result;
}


/**
 * Triangles and vertices (counts[2]) of a piece (domain) of a patch within the tolerance eps, or with pixel > 0, of eps
 * pixels of that height per distance at the piece's least distance to the orbit (height ha along axis a, radius, about
 * center): the least uniform grid of the piece, or of its quarters (depth more levels) if they take fewer triangles.
 * Fails for weights not all positive or a piece on the orbit.
 */
static int raycasting_piece(const float points[], int pu, int pv, const float domain[], double eps, double pixel,
  const double center[3], double ha, double radius, int a, int depth, double counts[2]);
static int raycasting_piece(const float points[], int pu, int pv, const float domain[], double eps, double pixel,
  const double center[3], double ha, double radius, int a, int depth, double counts[2])
{
  float net[RAYCASTING_NETSIZE(RAYCASTING_DEGLIMIT, RAYCASTING_DEGLIMIT)];
  const int b = (a + 1) % 3, c = (a + 2) % 3;
  double lo[3], hi[3], m[3], tol = eps, nu, nv;
  int result;
  raycasting_net(net, points, pu, pv, domain, 1, NULL);
  result = raycasting_curvature(net, pu, pv, lo, hi, m);
  if (EXIT_SUCCESS == result && 0 < pixel) { /* least distance of the box to the orbit: along the up axis, radially */
    const double h = LIBXS_MAX(LIBXS_MAX(lo[a] - ha, ha - hi[a]), 0);
    const double x0 = lo[b] - center[b], x1 = hi[b] - center[b], y0 = lo[c] - center[c], y1 = hi[c] - center[c];
    const double nx = (0 < x0 ? x0 : (0 > x1 ? x1 : 0)), ny = (0 < y0 ? y0 : (0 > y1 ? y1 : 0));
    const double fx = LIBXS_MAX(fabs(x0), fabs(x1)), fy = LIBXS_MAX(fabs(y0), fabs(y1));
    const double rmin = sqrt(nx * nx + ny * ny), rmax = sqrt(fx * fx + fy * fy);
    const double dr = (radius < rmin ? rmin - radius : (rmax < radius ? radius - rmax : 0));
    tol = eps * pixel * sqrt(h * h + dr * dr);
    if (0 >= tol) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    raycasting_grid(m[0], m[1], m[2], tol, &nu, &nv);
    counts[0] = 2 * nu * nv;
    counts[1] = (nu + 1) * (nv + 1);
    if (0 < depth && 1 < nu * nv) { /* quarters */
      const float um = 0.5f * (domain[0] + domain[1]), vm = 0.5f * (domain[2] + domain[3]);
      double sum[2] = {0, 0}, part[2];
      int q;
      for (q = 0; q < 4 && EXIT_SUCCESS == result; ++q) {
        float sub[RAYCASTING_DOMAIN];
        sub[0] = (0 == (q & 1) ? domain[0] : um);
        sub[1] = (0 == (q & 1) ? um : domain[1]);
        sub[2] = (0 == (q & 2) ? domain[2] : vm);
        sub[3] = (0 == (q & 2) ? vm : domain[3]);
        result = raycasting_piece(points, pu, pv, sub, eps, pixel, center, ha, radius, a, depth - 1, part);
        sum[0] += part[0];
        sum[1] += part[1];
      }
      if (EXIT_SUCCESS == result && sum[0] < counts[0]) {
        counts[0] = sum[0];
        counts[1] = sum[1];
      }
      result = EXIT_SUCCESS; /* the piece's own grid stands */
    }
  }
  return result;
}


int raycasting_scene_grid(const raycasting_scene_t* scene, int p, double eps, int grid[2])
{
  const int* const patch = scene->patches + RAYCASTING_PATCH * p;
  double lo[3], hi[3], m[3], nu = 1, nv = 1;
  const int result = raycasting_curvature(scene->points + RAYCASTING_POINT * patch[0], patch[1], patch[2], lo, hi, m);
  if (EXIT_SUCCESS == result) raycasting_grid(m[0], m[1], m[2], eps, &nu, &nv);
  grid[0] = (int)LIBXS_MIN(nu, RAYCASTING_GRIDMAX); /* before the conversion: a bound may exceed any int */
  grid[1] = (int)LIBXS_MIN(nv, RAYCASTING_GRIDMAX);
  return result;
}


int raycasting_scene_triangles(const raycasting_scene_t* scene, double eps, int up, int height, double counts[3])
{
  const double fov = RAYCASTING_FOV * M_PI / 180.0, elevation = RAYCASTING_ELEVATION * M_PI / 180.0;
  const int a = (up % 3 + 3) % 3;
  double center[3], ext = 0, len, ha, radius, pixel;
  int result = (0 < eps ? EXIT_SUCCESS : EXIT_FAILURE), p, i;
  counts[0] = counts[1] = counts[2] = 0;
  for (i = 0; i < 3; ++i) { /* orbit of the eye (raycasting_camera): height ha along the up axis, radius */
    const double d = scene->hi[i] - scene->lo[i];
    center[i] = 0.5 * (scene->hi[i] + scene->lo[i]);
    ext += d * d;
  }
  ext = 0.5 * sqrt(ext);
  len = RAYCASTING_ORBIT * ext / sin(0.5 * fov);
  ha = center[a] + len * sin(elevation);
  radius = len * cos(elevation);
  pixel = (0 < height ? 2 * tan(0.5 * fov) / height : 0); /* a pixel's height per distance */
  for (p = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) {
    const int* const patch = scene->patches + RAYCASTING_PATCH * p;
    const float domain[RAYCASTING_DOMAIN] = {0, 1, 0, 1};
    double part[2];
    if (EXIT_SUCCESS == raycasting_piece(scene->points + RAYCASTING_POINT * patch[0], patch[1], patch[2], domain, eps,
                          pixel, center, ha, radius, a, RAYCASTING_TRIDEPTH, part))
    {
      counts[0] += part[0];
      counts[1] += part[1];
    }
    else ++counts[2]; /* weights not all positive, or on the orbit */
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
 * Box of every candidate (its control points: positive weights), and a tree of bounding volumes per version
 * (libxs_kdtree_bvh) with leaves of at most leaf candidates, walked near first and without a stack.
 */
static int raycasting_bvh(raycasting_bins_t* bins, int leaf);
static int raycasting_bvh(raycasting_bins_t* bins, int leaf)
{
  const int n = bins->ncandidates, n1 = LIBXS_MAX(n, 1), nmax = 2 * n1;
  float* const vbox = (float*)malloc(sizeof(float) * RAYCASTING_BOX * n1);
  int* const local = (int*)malloc(sizeof(int) * n1);
  float* const nodebox = (float*)malloc(sizeof(float) * RAYCASTING_BOX * nmax);
  int* const node = (int*)malloc(sizeof(int) * RAYCASTING_NODE * nmax);
  int result = EXIT_SUCCESS, nnodes = 0, nitems = 0, c, v, i, j;
  bins->box = (float*)malloc(sizeof(float) * RAYCASTING_BOX * n1);
  bins->bvhitems = (int*)malloc(sizeof(int) * n1);
  if (NULL == vbox || NULL == local || NULL == bins->box || NULL == nodebox || NULL == node || NULL == bins->bvhitems) {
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
    int m = 0, nn = 0;
    for (c = 0; c < n; ++c) {
      if (v == bins->version[c]) {
        memcpy(vbox + RAYCASTING_BOX * m, bins->box + RAYCASTING_BOX * c, sizeof(float) * RAYCASTING_BOX);
        local[m++] = c;
      }
    }
    bins->bvhroot[v] = -1;
    if (0 < m) {
      result = libxs_kdtree_bvh(node + RAYCASTING_NODE * nnodes, nodebox + RAYCASTING_BOX * nnodes, bins->bvhitems + nitems, &nn,
        vbox, m, leaf);
      for (i = nnodes; i < nnodes + nn && EXIT_SUCCESS == result; ++i) { /* after the other versions' trees */
        int* const x = node + RAYCASTING_NODE * i;
        for (j = 0; j < 8; ++j) x[j] += (0 <= x[j] ? nnodes : 0);
        if (0 < x[9]) x[8] += nitems;
        else x[11] += nnodes;
      }
      for (i = nitems; i < nitems + m && EXIT_SUCCESS == result; ++i) bins->bvhitems[i] = local[bins->bvhitems[i]];
      bins->bvhroot[v] = nnodes;
      nnodes += nn;
      nitems += m;
    }
  }
  bins->nnodes = nnodes;
  if (EXIT_SUCCESS == result && 0 < nnodes) {
    result = raycasting_tree_pack(&bins->bvhtree, &bins->bvhqbox, &bins->bvhwords, node, nodebox, nnodes, n);
  }
  free(nodebox);
  free(node);
  free(vbox);
  free(local);
  return result;
}


/**
 * Candidates per direction of every patch (split[npatches]): as many as keep each within RAYCASTING_SPLITPX pixels of
 * an image of the given height at the patch's least distance to the camera (raycasting_camera), at most nsub, and one
 * if its degrees are 1 and 1. Returns the number of candidates.
 */
static int raycasting_split(const raycasting_scene_t* scene, int nsub, int height, int split[]);
static int raycasting_split(const raycasting_scene_t* scene, int nsub, int height, int split[])
{
  const double fov = RAYCASTING_FOV * M_PI / 180.0;
  double center[3], ext = 0, len, pixel;
  int result = 0, p, i, k;
  for (i = 0; i < 3; ++i) {
    const double d = scene->hi[i] - scene->lo[i];
    center[i] = 0.5 * (scene->hi[i] + scene->lo[i]);
    ext += d * d;
  }
  ext = 0.5 * sqrt(ext);
  len = RAYCASTING_ORBIT * ext / sin(0.5 * fov); /* distance of the eye to the center */
  pixel = 2 * tan(0.5 * fov) / LIBXS_MAX(height, 1); /* a pixel's height per distance */
  for (p = 0; p < scene->npatches; ++p) {
    const int* const patch = scene->patches + RAYCASTING_PATCH * p;
    const float* const q = scene->points + RAYCASTING_POINT * patch[0];
    double lo[3] = {1E300, 1E300, 1E300}, hi[3] = {-1E300, -1E300, -1E300}, far = 0, size = 0, near;
    int ns = 1;
    if (1 != patch[1] || 1 != patch[2]) {
      for (k = 0; k < (patch[1] + 1) * (patch[2] + 1); ++k) { /* box and farthest point from the center (hull) */
        double d2 = 0;
        for (i = 0; i < 3; ++i) {
          const double x = q[RAYCASTING_POINT * k + i] / q[RAYCASTING_POINT * k + 3];
          lo[i] = LIBXS_MIN(lo[i], x);
          hi[i] = LIBXS_MAX(hi[i], x);
          d2 += (x - center[i]) * (x - center[i]);
        }
        far = LIBXS_MAX(far, sqrt(d2));
      }
      for (i = 0; i < 3; ++i) size += (hi[i] - lo[i]) * (hi[i] - lo[i]);
      near = LIBXS_MAX(len - far, 1E-3 * len); /* least distance to the eye on its orbit */
      size = sqrt(size) / (near * pixel); /* pixels across */
      ns = (int)LIBXS_MIN(ceil(size / RAYCASTING_SPLITPX), (double)nsub);
      ns = LIBXS_MAX(ns, 1);
    }
    split[p] = ns;
    result += ns * ns;
  }
  return result;
}


int raycasting_bins_init(raycasting_bins_t* bins, const raycasting_scene_t* scene, int nsub, int width, int height,
  int tile, int maxversions)
{
  int* const split = (int*)malloc(sizeof(int) * LIBXS_MAX(scene->npatches, 1));
  const int ncandidates = (NULL != split ? raycasting_split(scene, nsub, height, split) : 0);
  int result = ((NULL != bins && 0 < nsub && 0 < tile && NULL != split) ? EXIT_SUCCESS : EXIT_FAILURE), p, i, j, k;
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
      nfloats += (size_t)split[p] * split[p] * RAYCASTING_NETSIZE(scene->patches[RAYCASTING_PATCH * p + 1],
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
    bins->shared = (int*)malloc(sizeof(int) * LIBXS_MAX(scene->npatches, 1));
    if (NULL == bins->shared) result = EXIT_FAILURE;
    if (NULL == bins->domain || NULL == bins->patch || NULL == bins->nets || NULL == bins->first || NULL == bins->depth
        || NULL == bins->version || NULL == bins->bounds || NULL == bins->offset || NULL == bins->trim
        || NULL == bins->tmap || NULL == bins->spare.depth || NULL == bins->spare.bounds || NULL == bins->spare.offset)
    {
      result = EXIT_FAILURE;
    }
  }
  for (p = 0, k = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) {
    const int* const patch = scene->patches + RAYCASTING_PATCH * p;
    const int size = RAYCASTING_NETSIZE(patch[1], patch[2]), ns = split[p];
    int version = bins->nversions - 1; /* any degrees, unless a version has the patch's */
    for (i = 0; i < bins->nversions; ++i) {
      if (patch[1] == bins->versions[2 * i] && patch[2] == bins->versions[2 * i + 1]) version = i;
    }
    for (j = 0; j < ns && EXIT_SUCCESS == result; ++j) {
      for (i = 0; i < ns && EXIT_SUCCESS == result; ++i) {
        float* const domain = bins->domain + RAYCASTING_DOMAIN * k;
        double scale[2];
        int keep = 1;
        domain[0] = (float)i / ns;
        domain[1] = (float)(i + 1) / ns;
        domain[2] = (float)j / ns;
        domain[3] = (float)(j + 1) / ns;
        bins->patch[k] = p;
        bins->version[k] = version;
        if (0 == k) bins->first[0] = 0;
        bins->first[k + 1] = bins->first[k] + size;
        /* a patch of one candidate in a normalized scene: its net is its control points (stored once) */
        raycasting_net(bins->nets + bins->first[k], scene->points + RAYCASTING_POINT * patch[0], patch[1], patch[2], domain,
          1 != ns || 0 == scene->normalized, scale);
        if (0 < scene->trims[2 * p + 1]) result = raycasting_trimmed(bins, scene, p, k, scale, &keep);
        else memset(bins->trim + RAYCASTING_TRIM * k, 0, sizeof(int) * RAYCASTING_TRIM);
        bins->shared[p] = ((1 == ns && 0 != scene->normalized && 0 != keep) ? k : -1);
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
  free(split);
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
    bounds[0] = (int)floor((x0 + 1) * 0.5 * frame[16] - 0.5); /* image asked for */
    bounds[1] = (int)ceil((x1 + 1) * 0.5 * frame[16] - 0.5);
    bounds[2] = (int)floor((1 - y1) * 0.5 * frame[17] - 0.5);
    bounds[3] = (int)ceil((1 - y0) * 0.5 * frame[17] - 0.5);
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
    free(bins->bvhtree);
    free(bins->bvhqbox);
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
    free(bins->shared);
    memset(bins, 0, sizeof(*bins));
  }
}


int raycasting_tree_pack(unsigned int** tree, unsigned short** qbox, size_t* nwords, const int node[], const float nodebox[],
  int nnodes, int nitems)
{
  const size_t n = libxs_kdtree_bvh_pack(NULL, NULL, node, nodebox, nnodes, nitems);
  int result = ((0 < n && n - LIBXS_KDTREE_PACK <= ((size_t)1 << 27)) ? EXIT_SUCCESS : EXIT_FAILURE); /* bits: 32-bit */
  free(*tree);
  free(*qbox);
  *tree = NULL;
  *qbox = NULL;
  *nwords = 0;
  if (EXIT_SUCCESS == result) {
    *tree = (unsigned int*)malloc(sizeof(unsigned int) * n);
    *qbox = (unsigned short*)malloc(sizeof(unsigned short) * RAYCASTING_BOX * nnodes);
    if (NULL != *tree && NULL != *qbox && n == libxs_kdtree_bvh_pack(*tree, *qbox, node, nodebox, nnodes, nitems)) *nwords = n;
    else result = EXIT_FAILURE;
  }
  return result;
}
