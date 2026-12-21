/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Triangles of a tessellation within a tolerance: one uniform grid per patch (the bound of the triangle count),
 * whose edges agree with the neighbouring patches' (a registry of edges keyed by their control points), so that
 * no ray passes between two patches that share an edge. Rays meet the triangles by a tree of bounding volumes. */
#include "raycasting.h"
#include <libxstream/libxstream_opencl.h>
#include <libxs/libxs_math.h>
#include <libxs/libxs_reg.h>
#include <string.h>
#include <float.h>
#if defined(_OPENMP)
# include <omp.h>
#endif

#include <libxstream/opencl/libxstream_cpu_begin.h>
#include <libxstream/opencl/libxstream_tree.h>
#include <libxstream/opencl/libxstream_cpu_end.h>

/* steps per unit of the scene's diagonal of the coordinates that identify an edge */
#define RAYCASTING_MESH_QUANTUM 1048576.0
/* points of the edge of a patch at most */
#define RAYCASTING_MESH_EDGE (RAYCASTING_DEGLIMIT + 1)


/* Key of an edge: its degree, end points, and a hash of all its points (quantized, in the canonical direction). */
typedef struct raycasting_edge_key_t {
  int degree, first[4], last[4];
  unsigned int hash[2];
} raycasting_edge_key_t;

/* An edge: segments (the most any patch with it wants), first vertex inside it (-1: none yet), its points. */
typedef struct raycasting_edge_t {
  int segments, first, quantized[4 * RAYCASTING_MESH_EDGE];
  double points[RAYCASTING_POINT * RAYCASTING_MESH_EDGE];
} raycasting_edge_t;

/* A point of a patch as the triangles of the patch see it: vertex and parameters. */
typedef struct raycasting_mesh_point_t {
  int vertex;
  float u, v;
} raycasting_mesh_point_t;


/* Appends a vertex; returns its index or -1. */
static int raycasting_mesh_vertex(raycasting_mesh_t* mesh, const double x[3]);
static int raycasting_mesh_vertex(raycasting_mesh_t* mesh, const double x[3])
{
  int result = -1;
  if (mesh->nvertices == mesh->maxvertices) {
    const int n = LIBXS_MAX(2 * mesh->maxvertices, 1024);
    float* const vertex = (float*)realloc(mesh->vertex, sizeof(float) * 3 * n);
    if (NULL != vertex) {
      mesh->vertex = vertex;
      mesh->maxvertices = n;
    }
  }
  if (mesh->nvertices < mesh->maxvertices) {
    float* const dst = mesh->vertex + 3 * mesh->nvertices;
    dst[0] = (float)x[0];
    dst[1] = (float)x[1];
    dst[2] = (float)x[2];
    result = mesh->nvertices++;
  }
  return result;
}


/* Appends a triangle of patch p (points a, b, c); fails where memory runs out. */
static int raycasting_mesh_triangle(raycasting_mesh_t* mesh, int p, const raycasting_mesh_point_t* a,
  const raycasting_mesh_point_t* b, const raycasting_mesh_point_t* c);
static int raycasting_mesh_triangle(raycasting_mesh_t* mesh, int p, const raycasting_mesh_point_t* a,
  const raycasting_mesh_point_t* b, const raycasting_mesh_point_t* c)
{
  int result = EXIT_SUCCESS;
  if (mesh->ntriangles == mesh->maxtriangles) {
    const int n = LIBXS_MAX(2 * mesh->maxtriangles, 1024);
    int* const triangle = (int*)realloc(mesh->triangle, sizeof(int) * RAYCASTING_TRIANGLE * n);
    float* const uv = (float*)realloc(mesh->uv, sizeof(float) * 6 * n);
    if (NULL != triangle) mesh->triangle = triangle;
    if (NULL != uv) mesh->uv = uv;
    if (NULL != triangle && NULL != uv) mesh->maxtriangles = n;
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    int* const t = mesh->triangle + RAYCASTING_TRIANGLE * mesh->ntriangles;
    float* const w = mesh->uv + 6 * mesh->ntriangles;
    t[0] = a->vertex;
    t[1] = b->vertex;
    t[2] = c->vertex;
    t[3] = p;
    w[0] = a->u;
    w[1] = a->v;
    w[2] = b->u;
    w[3] = b->v;
    w[4] = c->u;
    w[5] = c->v;
    ++mesh->ntriangles;
  }
  return result;
}


/* Point of patch p at (u, v) in space (x / w). */
static void raycasting_mesh_eval(double x[3], const raycasting_scene_t* scene, int p, double u, double v);
static void raycasting_mesh_eval(double x[3], const raycasting_scene_t* scene, int p, double u, double v)
{
  const int* const patch = scene->patches + RAYCASTING_PATCH * p;
  const float* const q = scene->points + RAYCASTING_POINT * patch[0];
  const int pu = patch[1], pv = patch[2];
  double row[RAYCASTING_POINT * RAYCASTING_MESH_EDGE], net[RAYCASTING_POINT * RAYCASTING_MESH_EDGE];
  double value[RAYCASTING_POINT];
  int i, j;
  for (j = 0; j <= pv; ++j) { /* every row at u, then the column of rows at v */
    for (i = 0; i < RAYCASTING_POINT * (pu + 1); ++i) net[i] = q[RAYCASTING_POINT * (pu + 1) * j + i];
    libxs_bezier_eval(value, NULL, net, pu, RAYCASTING_POINT, u);
    for (i = 0; i < RAYCASTING_POINT; ++i) row[RAYCASTING_POINT * j + i] = value[i];
  }
  libxs_bezier_eval(value, NULL, row, pv, RAYCASTING_POINT, v);
  for (i = 0; i < 3; ++i) x[i] = value[i] / value[3];
}


/**
 * Edge e of patch p (0: v = 0, 1: v = 1, along u; 2: u = 0, 3: u = 1, along v): its key and points in the canonical
 * direction (the quantized points read the lesser way), and whether that runs against the patch's parameter.
 */
static void raycasting_mesh_edge(raycasting_edge_key_t* key, raycasting_edge_t* edge, int* reversed,
  const raycasting_scene_t* scene, int p, int e);
static void raycasting_mesh_edge(raycasting_edge_key_t* key, raycasting_edge_t* edge, int* reversed,
  const raycasting_scene_t* scene, int p, int e)
{
  const int* const patch = scene->patches + RAYCASTING_PATCH * p;
  const float* const q = scene->points + RAYCASTING_POINT * patch[0];
  const int pu = patch[1], pv = patch[2], n = (2 > e ? pu : pv);
  double scale = 0, pts[RAYCASTING_POINT * RAYCASTING_MESH_EDGE];
  int quant[4 * RAYCASTING_MESH_EDGE], k, i, order = 0;
  unsigned int h0 = 2166136261u, h1 = 5381u;
  for (i = 0; i < 3; ++i) scale += (double)(scene->hi[i] - scene->lo[i]) * (scene->hi[i] - scene->lo[i]);
  scale = RAYCASTING_MESH_QUANTUM / LIBXS_MAX(sqrt(scale), 1E-30);
  for (k = 0; k <= n; ++k) { /* the edge's control points in the patch's direction */
    const int at = (0 == e ? k : (1 == e ? (pv * (pu + 1) + k) : (2 == e ? (k * (pu + 1)) : (k * (pu + 1) + pu))));
    for (i = 0; i < RAYCASTING_POINT; ++i) pts[RAYCASTING_POINT * k + i] = q[RAYCASTING_POINT * at + i];
    for (i = 0; i < 3; ++i) {
      quant[4 * k + i] = (int)floor((pts[RAYCASTING_POINT * k + i] / pts[RAYCASTING_POINT * k + 3] - scene->lo[i]) * scale + 0.5);
    }
  }
  for (k = 0; k <= n && 0 == order; ++k) { /* the lesser of both directions */
    for (i = 0; i < 3 && 0 == order; ++i) {
      if (quant[4 * k + i] != quant[4 * (n - k) + i]) order = (quant[4 * k + i] < quant[4 * (n - k) + i] ? -1 : 1);
    }
  }
  *reversed = (0 < order ? 1 : 0);
  memset(key, 0, sizeof(*key));
  memset(edge, 0, sizeof(*edge));
  key->degree = n;
  for (k = 0; k <= n; ++k) {
    const int from = (0 != *reversed ? (n - k) : k);
    for (i = 0; i < RAYCASTING_POINT; ++i) edge->points[RAYCASTING_POINT * k + i] = pts[RAYCASTING_POINT * from + i];
    for (i = 0; i < 3; ++i) edge->quantized[4 * k + i] = quant[4 * from + i];
    /* weights relative to the first one: a common factor of the homogeneous points is the same curve */
    edge->quantized[4 * k + 3] = (int)floor(pts[RAYCASTING_POINT * from + 3] / edge->points[3] * RAYCASTING_MESH_QUANTUM + 0.5);
    for (i = 0; i < 4; ++i) {
      h0 = (h0 ^ (unsigned int)edge->quantized[4 * k + i]) * 16777619u;
      h1 = h1 * 33u + (unsigned int)edge->quantized[4 * k + i];
    }
  }
  for (i = 0; i < 4; ++i) {
    key->first[i] = edge->quantized[i];
    key->last[i] = edge->quantized[4 * n + i];
  }
  key->hash[0] = h0;
  key->hash[1] = h1;
  edge->first = -1;
}


/* Registers the edges of patch p with the segments its grid wants (the most of all patches with that edge). */
static int raycasting_mesh_register(libxs_registry_t* edges, const raycasting_scene_t* scene, int p, const int grid[2]);
static int raycasting_mesh_register(libxs_registry_t* edges, const raycasting_scene_t* scene, int p, const int grid[2])
{
  int result = EXIT_SUCCESS, e;
  for (e = 0; e < 4 && EXIT_SUCCESS == result; ++e) {
    raycasting_edge_key_t key;
    raycasting_edge_t edge;
    raycasting_edge_t* known;
    int reversed;
    raycasting_mesh_edge(&key, &edge, &reversed, scene, p, e);
    known = (raycasting_edge_t*)libxs_registry_get(edges, &key, sizeof(key), NULL);
    if (NULL == known) {
      edge.segments = grid[2 > e ? 0 : 1];
      if (NULL == libxs_registry_set(edges, &key, sizeof(key), &edge, sizeof(edge), NULL)) result = EXIT_FAILURE;
    }
    else if (0 == memcmp(known->quantized, edge.quantized, sizeof(int) * 4 * (key.degree + 1))) {
      known->segments = LIBXS_MAX(known->segments, grid[2 > e ? 0 : 1]);
    } /* else: another edge of the same key (no sharing) */
  }
  return result;
}


/* Corner vertex of a point in space (one per position, shared by all patches with it); -1 where memory runs out. */
static int raycasting_mesh_corner(raycasting_mesh_t* mesh, libxs_registry_t* corners, const raycasting_scene_t* scene,
  const double x[3]);
static int raycasting_mesh_corner(raycasting_mesh_t* mesh, libxs_registry_t* corners, const raycasting_scene_t* scene,
  const double x[3])
{
  int key[3], result, i;
  const int* known;
  double scale = 0;
  for (i = 0; i < 3; ++i) scale += (double)(scene->hi[i] - scene->lo[i]) * (scene->hi[i] - scene->lo[i]);
  scale = RAYCASTING_MESH_QUANTUM / LIBXS_MAX(sqrt(scale), 1E-30);
  for (i = 0; i < 3; ++i) key[i] = (int)floor((x[i] - scene->lo[i]) * scale + 0.5);
  known = (const int*)libxs_registry_get(corners, key, sizeof(key), NULL);
  if (NULL != known) result = *known;
  else {
    result = raycasting_mesh_vertex(mesh, x);
    if (0 <= result && NULL == libxs_registry_set(corners, key, sizeof(key), &result, sizeof(result), NULL)) result = -1;
  }
  return result;
}


/**
 * Points of edge e of patch p in the patch's direction (segments + 1, corners included): the vertices inside the
 * edge are made once from the edge's own points, so that every patch with it has the same ones.
 */
static int raycasting_mesh_side(raycasting_mesh_point_t side[], int* segments, raycasting_mesh_t* mesh,
  libxs_registry_t* edges, libxs_registry_t* corners, const raycasting_scene_t* scene, int p, int e);
static int raycasting_mesh_side(raycasting_mesh_point_t side[], int* segments, raycasting_mesh_t* mesh,
  libxs_registry_t* edges, libxs_registry_t* corners, const raycasting_scene_t* scene, int p, int e)
{
  raycasting_edge_key_t key;
  raycasting_edge_t own;
  raycasting_edge_t* edge;
  int result = EXIT_SUCCESS, reversed, n, k;
  raycasting_mesh_edge(&key, &own, &reversed, scene, p, e);
  edge = (raycasting_edge_t*)libxs_registry_get(edges, &key, sizeof(key), NULL);
  if (NULL == edge || 0 != memcmp(edge->quantized, own.quantized, sizeof(int) * 4 * (key.degree + 1))) {
    edge = NULL; /* a different edge of the same key: its own vertices */
  }
  n = (NULL != edge ? edge->segments : 1);
  if (NULL != edge && 0 > edge->first && 1 < n) { /* the vertices inside the edge, in the canonical direction */
    double value[RAYCASTING_POINT], x[3];
    int i;
    for (k = 1; k < n && EXIT_SUCCESS == result; ++k) {
      int vertex;
      libxs_bezier_eval(value, NULL, edge->points, key.degree, RAYCASTING_POINT, (double)k / n);
      for (i = 0; i < 3; ++i) x[i] = value[i] / value[3];
      vertex = raycasting_mesh_vertex(mesh, x);
      if (1 == k) edge->first = vertex;
      if (0 > vertex) result = EXIT_FAILURE;
    }
  }
  for (k = 0; k <= n && EXIT_SUCCESS == result; ++k) {
    const double s = (double)k / n;
    raycasting_mesh_point_t* const pt = side + k;
    pt->u = (float)(2 > e ? s : (2 == e ? 0 : 1));
    pt->v = (float)(2 > e ? (0 == e ? 0 : 1) : s);
    if (0 == k || n == k) { /* a corner: the patch's control point */
      double x[3];
      raycasting_mesh_eval(x, scene, p, pt->u, pt->v);
      pt->vertex = raycasting_mesh_corner(mesh, corners, scene, x);
    }
    else pt->vertex = edge->first + (0 != reversed ? (n - k) : k) - 1;
    if (0 > pt->vertex) result = EXIT_FAILURE;
  }
  *segments = n;
  return result;
}


/**
 * Triangles between a side (outer points, m + 1, corners included) and a row of the inner grid (k points), both
 * running the same way (parameter s along the side): the next triangle takes the point that comes first.
 */
static int raycasting_mesh_zip(raycasting_mesh_t* mesh, int p, const raycasting_mesh_point_t outer[], int m,
  const raycasting_mesh_point_t inner[], int k, int along_v);
static int raycasting_mesh_zip(raycasting_mesh_t* mesh, int p, const raycasting_mesh_point_t outer[], int m,
  const raycasting_mesh_point_t inner[], int k, int along_v)
{
  int result = EXIT_SUCCESS, a = 0, b = 0;
  while ((a < m || b < k - 1) && EXIT_SUCCESS == result) {
    const float sa = (a < m ? (0 != along_v ? outer[a + 1].v : outer[a + 1].u) : 2.0f);
    const float sb = (b < k - 1 ? (0 != along_v ? inner[b + 1].v : inner[b + 1].u) : 2.0f);
    if (sa <= sb) {
      result = raycasting_mesh_triangle(mesh, p, outer + a, outer + a + 1, inner + b);
      ++a;
    }
    else {
      result = raycasting_mesh_triangle(mesh, p, outer + a, inner + b, inner + b + 1);
      ++b;
    }
  }
  return result;
}


/* Triangles of patch p: an inner grid of nu x nv cells (at least 2 x 2 unless the patch is two triangles) whose
 * border is joined to the four sides as their edges are shared. */
static int raycasting_mesh_patch(raycasting_mesh_t* mesh, libxs_registry_t* edges, libxs_registry_t* corners,
  const raycasting_scene_t* scene, int p, const int grid[2]);
static int raycasting_mesh_patch(raycasting_mesh_t* mesh, libxs_registry_t* edges, libxs_registry_t* corners,
  const raycasting_scene_t* scene, int p, const int grid[2])
{
  raycasting_mesh_point_t* side[4];
  raycasting_mesh_point_t* inner = NULL;
  int result = EXIT_SUCCESS, n[4], e, i, j, nu, nv;
  for (e = 0; e < 4; ++e) side[e] = NULL;
  for (e = 0; e < 4 && EXIT_SUCCESS == result; ++e) {
    int segments = 0;
    raycasting_edge_key_t key;
    raycasting_edge_t own;
    const raycasting_edge_t* edge;
    int reversed;
    raycasting_mesh_edge(&key, &own, &reversed, scene, p, e);
    edge = (const raycasting_edge_t*)libxs_registry_get(edges, &key, sizeof(key), NULL);
    segments = (NULL != edge ? edge->segments : 1);
    side[e] = (raycasting_mesh_point_t*)malloc(sizeof(raycasting_mesh_point_t) * (LIBXS_MAX(segments, 1) + 1));
    if (NULL != side[e]) result = raycasting_mesh_side(side[e], n + e, mesh, edges, corners, scene, p, e);
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && 1 == grid[0] && 1 == grid[1] && 1 == n[0] && 1 == n[1] && 1 == n[2] && 1 == n[3]) {
    result = raycasting_mesh_triangle(mesh, p, side[0] + 0, side[0] + 1, side[1] + 1); /* corners: two triangles */
    if (EXIT_SUCCESS == result) result = raycasting_mesh_triangle(mesh, p, side[0] + 0, side[1] + 1, side[1] + 0);
  }
  else if (EXIT_SUCCESS == result) {
    nu = LIBXS_MAX(grid[0], 2);
    nv = LIBXS_MAX(grid[1], 2);
    inner = (raycasting_mesh_point_t*)malloc(sizeof(raycasting_mesh_point_t) * (nu - 1) * (nv - 1));
    if (NULL == inner) result = EXIT_FAILURE;
    for (j = 1; j < nv && EXIT_SUCCESS == result; ++j) { /* inner grid: (i / nu, j / nv) */
      for (i = 1; i < nu && EXIT_SUCCESS == result; ++i) {
        raycasting_mesh_point_t* const pt = inner + (j - 1) * (nu - 1) + (i - 1);
        double x[3];
        pt->u = (float)((double)i / nu);
        pt->v = (float)((double)j / nv);
        raycasting_mesh_eval(x, scene, p, pt->u, pt->v);
        pt->vertex = raycasting_mesh_vertex(mesh, x);
        if (0 > pt->vertex) result = EXIT_FAILURE;
      }
    }
    for (j = 0; j < nv - 2 && EXIT_SUCCESS == result; ++j) { /* cells of the inner grid */
      for (i = 0; i < nu - 2 && EXIT_SUCCESS == result; ++i) {
        const raycasting_mesh_point_t* const c = inner + j * (nu - 1) + i;
        result = raycasting_mesh_triangle(mesh, p, c, c + 1, c + nu);
        if (EXIT_SUCCESS == result) result = raycasting_mesh_triangle(mesh, p, c, c + nu, c + nu - 1);
      }
    }
    if (EXIT_SUCCESS == result) { /* border of the inner grid to the sides: rows along u, columns along v */
      raycasting_mesh_point_t* const column = (raycasting_mesh_point_t*)malloc(sizeof(raycasting_mesh_point_t) * (nv - 1));
      if (NULL != column) {
        result = raycasting_mesh_zip(mesh, p, side[0], n[0], inner, nu - 1, 0);
        if (EXIT_SUCCESS == result) result = raycasting_mesh_zip(mesh, p, side[1], n[1], inner + (nv - 2) * (nu - 1), nu - 1, 0);
        for (j = 0; j < nv - 1; ++j) column[j] = inner[j * (nu - 1)];
        if (EXIT_SUCCESS == result) result = raycasting_mesh_zip(mesh, p, side[2], n[2], column, nv - 1, 1);
        for (j = 0; j < nv - 1; ++j) column[j] = inner[j * (nu - 1) + nu - 2];
        if (EXIT_SUCCESS == result) result = raycasting_mesh_zip(mesh, p, side[3], n[3], column, nv - 1, 1);
        free(column);
      }
      else result = EXIT_FAILURE;
    }
  }
  for (e = 0; e < 4; ++e) free(side[e]);
  free(inner);
  return result;
}


void raycasting_mesh_release(raycasting_mesh_t* mesh)
{
  if (NULL != mesh) {
    free(mesh->vertex);
    free(mesh->uv);
    free(mesh->triangle);
    free(mesh->tree);
    free(mesh->qbox);
    free(mesh->items);
    memset(mesh, 0, sizeof(*mesh));
  }
}


double raycasting_mesh_bytes(const raycasting_mesh_t* mesh)
{
  return 24.0 * mesh->nvertices + 12.0 * mesh->ntriangles; /* positions and normals, indices (raycasting_triangles) */
}


/* Grids of all patches at tolerance eps (failed: 0 x 0, i.e., skipped); returns the estimated bytes. */
static double raycasting_mesh_grids(int grid[], const raycasting_scene_t* scene, double eps);
static double raycasting_mesh_grids(int grid[], const raycasting_scene_t* scene, double eps)
{
  double result = 0;
  int p;
  for (p = 0; p < scene->npatches; ++p) {
    if (EXIT_SUCCESS == raycasting_scene_grid(scene, p, eps, grid + 2 * p)) {
      const double nu = LIBXS_MAX(grid[2 * p], 2), nv = LIBXS_MAX(grid[2 * p + 1], 2);
      result += 24.0 * (nu + 1) * (nv + 1) + 12.0 * 2 * nu * nv;
    }
    else grid[2 * p] = grid[2 * p + 1] = 0;
  }
  return result;
}


int raycasting_mesh_build(raycasting_mesh_t* mesh, const raycasting_scene_t* scene, double eps)
{
  libxs_registry_t* const edges = libxs_registry_create();
  libxs_registry_t* const corners = libxs_registry_create();
  int* const grid = (int*)malloc(sizeof(int) * 2 * LIBXS_MAX(scene->npatches, 1));
  int result = ((NULL != edges && NULL != corners && NULL != grid && 0 < eps) ? EXIT_SUCCESS : EXIT_FAILURE), p;
  raycasting_mesh_release(mesh);
  if (EXIT_SUCCESS == result) raycasting_mesh_grids(grid, scene, eps);
  for (p = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) { /* edges: the segments all their patches want */
    if (0 < grid[2 * p]) result = raycasting_mesh_register(edges, scene, p, grid + 2 * p);
  }
  for (p = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) {
    if (0 < grid[2 * p]) result = raycasting_mesh_patch(mesh, edges, corners, scene, p, grid + 2 * p);
  }
  if (EXIT_SUCCESS == result) mesh->eps = eps;
  free(grid);
  if (NULL != edges) libxs_registry_destroy(edges);
  if (NULL != corners) libxs_registry_destroy(corners);
  return result;
}


int raycasting_mesh_fit(raycasting_mesh_t* mesh, const raycasting_scene_t* scene, double nbytes)
{
  int* const grid = (int*)malloc(sizeof(int) * 2 * LIBXS_MAX(scene->npatches, 1));
  double diag = 0, lo, hi, best = 0;
  int result = ((NULL != grid && 0 < nbytes) ? EXIT_SUCCESS : EXIT_FAILURE), i;
  for (i = 0; i < 3; ++i) diag += (double)(scene->hi[i] - scene->lo[i]) * (scene->hi[i] - scene->lo[i]);
  diag = sqrt(diag);
  lo = 1E-8 * diag;
  hi = diag;
  raycasting_mesh_release(mesh);
  if (EXIT_SUCCESS == result && raycasting_mesh_grids(grid, scene, hi) > nbytes) hi = 0; /* none fits */
  for (i = 0; i < 48 && EXIT_SUCCESS == result && 0 < hi; ++i) { /* least tolerance whose estimate fits */
    const double mid = sqrt(lo * hi);
    if (raycasting_mesh_grids(grid, scene, mid) <= nbytes) hi = mid;
    else lo = mid;
  }
  free(grid);
  lo = hi / 16; /* the mesh shares vertices: it fits at a lesser tolerance than the estimate */
  for (i = 0; i < 16 && EXIT_SUCCESS == result && 0 < hi; ++i) {
    const double mid = sqrt(lo * hi);
    result = raycasting_mesh_build(mesh, scene, mid);
    if (EXIT_SUCCESS == result && raycasting_mesh_bytes(mesh) <= nbytes) best = hi = mid;
    else lo = mid;
  }
  if (EXIT_SUCCESS == result && 0 < hi) result = raycasting_mesh_build(mesh, scene, 0 < best ? best : hi);
  return result;
}


int raycasting_mesh_tree(raycasting_mesh_t* mesh, double pad)
{
  const int n = LIBXS_MAX(mesh->ntriangles, 1);
  float* const box = (float*)malloc(sizeof(float) * 6 * n);
  float* const nodebox = (float*)malloc(sizeof(float) * 6 * 2 * n);
  int* const node = (int*)malloc(sizeof(int) * LIBXS_KDTREE_BVH * 2 * n);
  int result, t, i, k;
  free(mesh->items);
  mesh->items = (int*)malloc(sizeof(int) * n);
  mesh->nnodes = 0;
  result = ((NULL != box && NULL != node && NULL != nodebox && NULL != mesh->items) ? EXIT_SUCCESS : EXIT_FAILURE);
  for (t = 0; t < mesh->ntriangles && EXIT_SUCCESS == result; ++t) {
    const int* const tri = mesh->triangle + RAYCASTING_TRIANGLE * t;
    for (i = 0; i < 3; ++i) {
      box[6 * t + i] = box[6 * t + 3 + i] = mesh->vertex[3 * tri[0] + i];
      for (k = 1; k < 3; ++k) {
        box[6 * t + i] = LIBXS_MIN(box[6 * t + i], mesh->vertex[3 * tri[k] + i]);
        box[6 * t + 3 + i] = LIBXS_MAX(box[6 * t + 3 + i], mesh->vertex[3 * tri[k] + i]);
      }
    }
  }
  if (EXIT_SUCCESS == result && 0 < mesh->ntriangles) {
    result = libxs_kdtree_bvh(node, nodebox, mesh->items, &mesh->nnodes, box, mesh->ntriangles, RAYCASTING_LEAF);
  }
  for (t = 0; t < mesh->nnodes && EXIT_SUCCESS == result; ++t) {
    for (i = 0; i < 3; ++i) {
      nodebox[6 * t + i] -= (float)pad;
      nodebox[6 * t + 3 + i] += (float)pad;
    }
  }
  if (EXIT_SUCCESS == result && 0 < mesh->nnodes) {
    result = raycasting_tree_pack(&mesh->tree, &mesh->qbox, &mesh->nwords, node, nodebox, mesh->nnodes, mesh->ntriangles);
  }
  free(nodebox);
  free(node);
  free(box);
  return result;
}


/* Nearest triangle a ray meets beyond tmin (negative: none), kept by its patch's trimming if trimmed; its patch in p. */
static double raycasting_mesh_ray(int* p, const raycasting_mesh_t* mesh, const raycasting_scene_t* scene,
  const float eye[3], const float dir[3], double tmin, int trimmed);
static double raycasting_mesh_ray(int* p, const raycasting_mesh_t* mesh, const raycasting_scene_t* scene,
  const float eye[3], const float dir[3], double tmin, int trimmed)
{
  tree_walk_t walk;
  float inv[3];
  double best = -1;
  int c, i;
  *p = -1;
  for (i = 0; i < 3; ++i) inv[i] = 1.0f / dir[i];
  tree_begin(&walk, 0 < mesh->nnodes ? 0 : -1, 0, 0, dir);
  while (0 <= (c = tree_pnext(&walk, mesh->tree, mesh->qbox, mesh->items, eye, inv, 0 > best ? FLT_MAX : (float)best))) {
    const int* const tri = mesh->triangle + RAYCASTING_TRIANGLE * c;
    const float *const a = mesh->vertex + 3 * tri[0], *const b = mesh->vertex + 3 * tri[1], *const d = mesh->vertex + 3 * tri[2];
    double e1[3], e2[3], s[3], q[3], h[3], det;
    for (i = 0; i < 3; ++i) { /* Moeller-Trumbore, edges included */
      e1[i] = (double)b[i] - a[i];
      e2[i] = (double)d[i] - a[i];
      s[i] = (double)eye[i] - a[i];
    }
    h[0] = dir[1] * e2[2] - dir[2] * e2[1];
    h[1] = dir[2] * e2[0] - dir[0] * e2[2];
    h[2] = dir[0] * e2[1] - dir[1] * e2[0];
    det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
    if (0 != det) {
      const double b1 = (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]) / det;
      q[0] = s[1] * e1[2] - s[2] * e1[1];
      q[1] = s[2] * e1[0] - s[0] * e1[2];
      q[2] = s[0] * e1[1] - s[1] * e1[0];
      if (0 <= b1 && b1 <= 1) {
        const double b2 = (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]) / det;
        const double t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det;
        if (0 <= b2 && b1 + b2 <= 1 && tmin < t && (0 > best || t < best)) {
          const float* const w = mesh->uv + 6 * c;
          const double b0 = 1 - b1 - b2;
          const double u = b0 * w[0] + b1 * w[2] + b2 * w[4], v = b0 * w[1] + b1 * w[3] + b2 * w[5];
          if (0 == trimmed || 0 != raycasting_scene_kept(scene, tri[3], u, v)) {
            best = t;
            *p = tri[3];
          }
        }
      }
    }
  }
  return best;
}


int raycasting_mesh_render(float info[], const raycasting_mesh_t* mesh, const raycasting_scene_t* scene,
  const float frame[], int width, int height, int trimmed)
{
  const int npixels = width * height;
  int i;
#if defined(_OPENMP)
# pragma omp parallel for schedule(dynamic, 16)
#endif
  for (i = 0; i < npixels; ++i) {
    float eye[3], dir[3];
    int p;
    double t;
    raycasting_cpu_ray(eye, dir, frame, i % width, i / width); /* the kernel's ray */
    t = raycasting_mesh_ray(&p, mesh, scene, eye, dir, frame[13], trimmed);
    info[RAYCASTING_INFO * i + 0] = (float)t;
    info[RAYCASTING_INFO * i + 1] = 0;
    info[RAYCASTING_INFO * i + 2] = (float)p;
  }
  return EXIT_SUCCESS;
}


int raycasting_mesh_write(const raycasting_mesh_t* mesh, const char filename[], double eps, double nbytes)
{
  FILE* const file = fopen(filename, "wb");
  const size_t nfloats = (size_t)3 * mesh->nvertices;
  int result = (NULL != file ? EXIT_SUCCESS : EXIT_FAILURE), count[2], t;
  double values[2];
  count[0] = mesh->nvertices;
  count[1] = mesh->ntriangles;
  values[0] = eps;
  values[1] = nbytes;
  if (EXIT_SUCCESS == result && (1 != fwrite("RCMESH01", 8, 1, file) || 2 != fwrite(count, sizeof(int), 2, file)
                                  || 2 != fwrite(values, sizeof(double), 2, file)
                                  || nfloats != fwrite(mesh->vertex, sizeof(float), nfloats, file)))
  {
    result = EXIT_FAILURE;
  }
  for (t = 0; t < mesh->ntriangles && EXIT_SUCCESS == result; ++t) { /* vertices of every triangle, without its patch */
    if (3 != fwrite(mesh->triangle + RAYCASTING_TRIANGLE * t, sizeof(int), 3, file)) result = EXIT_FAILURE;
  }
  if (NULL != file && 0 != fclose(file)) result = EXIT_FAILURE;
  return result;
}


/* Appends the shells of candidate c under the (u, v) box r of a triangle (patch parameters): its dyadic pieces. */
static int raycasting_shells_add(raycasting_shells_t* shells, int* maxshells, const raycasting_bins_t* bins, int c,
  const float r[4]);
static int raycasting_shells_add(raycasting_shells_t* shells, int* maxshells, const raycasting_bins_t* bins, int c,
  const float r[4])
{
  const float* const dom = bins->domain + RAYCASTING_DOMAIN * c;
  int result = EXIT_SUCCESS, lo[2], hi[2], n[2], i, j;
  for (i = 0; i < 2; ++i) { /* the triangle's part of the candidate (local), then the halvings that still cover it */
    const double d0 = dom[2 * i], d1 = dom[2 * i + 1], extent = LIBXS_MAX(d1 - d0, 1E-30);
    const double a = LIBXS_CLMP((r[2 * i] - d0) / extent, 0.0, 1.0), b = LIBXS_CLMP((r[2 * i + 1] - d0) / extent, 0.0, 1.0);
    n[i] = 0;
    while (n[i] < RAYCASTING_SHELLDEPTH && (b - a) * (2 << n[i]) <= 1) ++n[i];
    lo[i] = LIBXS_MIN((int)(a * (1 << n[i])), (1 << n[i]) - 1);
    hi[i] = LIBXS_MIN((int)(b * (1 << n[i])), (1 << n[i]) - 1);
  }
  for (j = lo[1]; j <= hi[1] && EXIT_SUCCESS == result; ++j) {
    for (i = lo[0]; i <= hi[0] && EXIT_SUCCESS == result; ++i) {
      if (shells->nshells == *maxshells) {
        const int size = LIBXS_MAX(2 * *maxshells, 1024);
        int* const shell = (int*)realloc(shells->shell, sizeof(int) * 2 * size);
        if (NULL != shell) {
          shells->shell = shell;
          *maxshells = size;
        }
        else result = EXIT_FAILURE;
      }
      if (EXIT_SUCCESS == result) {
        shells->shell[2 * shells->nshells + 0] = c;
        shells->shell[2 * shells->nshells + 1] = i | (j << 8) | (n[0] << 16) | (n[1] << 24);
        ++shells->nshells;
      }
    }
  }
  return result;
}


int raycasting_shells_init(raycasting_shells_t* shells, const raycasting_scene_t* scene, const raycasting_bins_t* bins,
  double nbytes)
{
  int* const pfirst = (int*)calloc((size_t)scene->npatches + 1, sizeof(int));
  int result = (NULL != pfirst ? EXIT_SUCCESS : EXIT_FAILURE), maxshells = 0, t, c, k;
  double diagonal = 0;
  memset(shells, 0, sizeof(*shells));
  for (k = 0; k < 3; ++k) diagonal += (double)(scene->hi[k] - scene->lo[k]) * (scene->hi[k] - scene->lo[k]);
  if (EXIT_SUCCESS == result) result = raycasting_mesh_fit(&shells->mesh, scene, nbytes);
  if (EXIT_SUCCESS == result) shells->eps = shells->mesh.eps * (1 + 1E-3) + 1E-6 * sqrt(diagonal); /* boxes and test in float */
  if (EXIT_SUCCESS == result && 0 < shells->mesh.ntriangles) result = raycasting_mesh_tree(&shells->mesh, shells->eps);
  if (EXIT_SUCCESS == result) {
    shells->tri = (int*)malloc(sizeof(int) * 4 * ((size_t)shells->mesh.ntriangles + 1));
    if (NULL == shells->tri) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) { /* candidates of a patch follow each other (raycasting_bins_init) */
    for (c = 0; c < bins->ncandidates; ++c) ++pfirst[bins->patch[c] + 1];
    for (k = 0; k < scene->npatches; ++k) pfirst[k + 1] += pfirst[k];
  }
  for (t = 0; t < shells->mesh.ntriangles && EXIT_SUCCESS == result; ++t) {
    const int* const tri = shells->mesh.triangle + RAYCASTING_TRIANGLE * t;
    const float* const w = shells->mesh.uv + 6 * t;
    float r[4];
    r[0] = LIBXS_MIN(LIBXS_MIN(w[0], w[2]), w[4]);
    r[1] = LIBXS_MAX(LIBXS_MAX(w[0], w[2]), w[4]);
    r[2] = LIBXS_MIN(LIBXS_MIN(w[1], w[3]), w[5]);
    r[3] = LIBXS_MAX(LIBXS_MAX(w[1], w[3]), w[5]);
    shells->tri[4 * t + 0] = tri[0];
    shells->tri[4 * t + 1] = tri[1];
    shells->tri[4 * t + 2] = tri[2];
    shells->tri[4 * t + 3] = shells->nshells;
    for (c = pfirst[tri[3]]; c < pfirst[tri[3] + 1] && EXIT_SUCCESS == result; ++c) { /* kept candidates of its patch */
      const float* const dom = bins->domain + RAYCASTING_DOMAIN * c;
      if (r[0] <= dom[1] && dom[0] <= r[1] && r[2] <= dom[3] && dom[2] <= r[3]) {
        result = raycasting_shells_add(shells, &maxshells, bins, c, r);
      }
    }
  }
  if (EXIT_SUCCESS == result) { /* one more entry ends the last triangle's shells */
    memset(shells->tri + 4 * shells->mesh.ntriangles, 0, sizeof(int) * 4);
    shells->tri[4 * shells->mesh.ntriangles + 3] = shells->nshells;
  }
  else raycasting_shells_release(shells);
  free(pfirst);
  return result;
}


double raycasting_shells_bytes(const raycasting_shells_t* shells)
{
  return 12.0 * shells->mesh.nvertices + 16.0 * (shells->mesh.ntriangles + 1) + 8.0 * shells->nshells
       + 4.0 * shells->mesh.nwords + 12.0 * shells->mesh.nnodes + 4.0 * shells->mesh.ntriangles;
}


void raycasting_shells_release(raycasting_shells_t* shells)
{
  if (NULL != shells) {
    raycasting_mesh_release(&shells->mesh);
    free(shells->tri);
    free(shells->shell);
    memset(shells, 0, sizeof(*shells));
  }
}
