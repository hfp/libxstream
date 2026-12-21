/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef RAYCASTING_H
#define RAYCASTING_H

#include <libxs/libxs_macros.h>
#include <libxs/libxs_perm.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

/* highest degree of a Bezier patch in either direction (the environment's RAYCASTING_MAXDEG is at most this) */
#if !defined(RAYCASTING_DEGLIMIT)
# define RAYCASTING_DEGLIMIT 15
#endif
/* highest degree of a surface read (above the chosen maximum, it is lowered) */
#define RAYCASTING_MAXLOWER 63
/* most halvings of a patch to lower it within the tolerance */
#define RAYCASTING_LOWERDEPTH 8
/* floats per control point: homogeneous (wx, wy, wz, w), w = 1 unless rational */
#define RAYCASTING_POINT 4
/* ints per patch: offset of the control points, degree in u, degree in v, material */
#define RAYCASTING_PATCH 4
/* floats per material: ambient, diffuse, and specular color, shininess, emissive color, transparency */
#define RAYCASTING_MATERIAL 14
/* floats of a patch's corner attributes (meshes): whether normals, whether colors, normals, diffuse colors */
#define RAYCASTING_CORNERS 26
/**
 * Floats per frame: eye, right, up, forward (they span the image), tolerance, t_min, roots, opacity (0: material),
 * columns and rows of the image asked for (a padded image extends it to the right and bottom).
 */
#define RAYCASTING_FRAME 18
/* work-group of the main kernel (x by y) and of the queue (their product): the image is padded to twice these */
#define RAYCASTING_WGX 8
#define RAYCASTING_WGY 8
/* most roots per pixel in order (RAYCASTING_ROOTS), and floats per root: t, (u, v) within the candidate, candidate */
#define RAYCASTING_MAXROOTS 8
#define RAYCASTING_LAYER 4
/* roots closer than this (relative to t) are one intersection (kernel and reference) */
#define RAYCASTING_MERGE 1E-4
/* floats per candidate: u0, u1, v0, v1 */
#define RAYCASTING_DOMAIN 4
/* floats per cone of wedges: axis (six components), sine of the half-angle (with a margin), padding */
#define RAYCASTING_CONE 8
/* floats per candidate net (raycasting_net): its control points, and the cone of the wedges of its derivatives */
#define RAYCASTING_NETSIZE(PU, PV) (RAYCASTING_POINT * ((PU) + 1) * ((PV) + 1) + RAYCASTING_CONE)
/* floats per pixel: t of the nearest intersection (negative: none), the work spent, and the patch (negative: none) */
#define RAYCASTING_INFO 3
/**
 * Counters of the certificate in the host's reference (raycasting_cpu_tally): candidates solved, of which det J's
 * sign the cone of the wedges decided, its coefficients, or none (mixed), pieces at the depth limit without a
 * certificate, signs within their errors (RAYCASTING_RIGOROUS), then pieces per level of halving.
 */
#define RAYCASTING_TALLY_CAND 0
#define RAYCASTING_TALLY_CONE 1
#define RAYCASTING_TALLY_COEF 2
#define RAYCASTING_TALLY_MIXED 3
#define RAYCASTING_TALLY_LIMIT 4
#define RAYCASTING_TALLY_SIGN 5
#define RAYCASTING_TALLY_DEPTH 6
#define RAYCASTING_TALLY_NDEPTH 24
#define RAYCASTING_NTALLY (RAYCASTING_TALLY_DEPTH + RAYCASTING_TALLY_NDEPTH)
/* most versions of the kernel (degrees of the candidates) per frame */
#define RAYCASTING_MAXVERSIONS 16
/* floats per trim piece before its control points (U, V, W): degree, least and largest u, v at both ends */
#define RAYCASTING_CURVE 5
/* ints per candidate (trimming): first and count of its pieces (items), first and count of its surface's pieces */
#define RAYCASTING_TRIM 4
/* floats per candidate (trimming): map of (u, v) of its net, then of its patch, to knots: (a x + b) / (c x + d) each */
#define RAYCASTING_TMAP 16
/* floats per box: least x, y, z, then largest x, y, z */
#define RAYCASTING_BOX 6
/* ints per node of a tree of bounding volumes (libxs_kdtree_bvh) */
#define RAYCASTING_NODE LIBXS_KDTREE_BVH
/* characters of the names and counts of the shape nodes a scene ignores (ledger) */
#define RAYCASTING_IGNORED 256
/* candidates per leaf of a tree (at most, unless they coincide) */
#define RAYCASTING_LEAF 4
/* ints per triangle of a mesh: vertices, and the patch it belongs to */
#define RAYCASTING_TRIANGLE 4
/* cells per direction of a patch's grid at most (raycasting_scene_grid): bounds of strongly rational patches */
#define RAYCASTING_GRIDMAX 1024
/* halvings along u and along v of a shell's piece at most (solver 3) */
#define RAYCASTING_SHELLDEPTH 4


/* Bezier patches: control points stored row by row (u varies fastest), RAYCASTING_POINT each. */
typedef struct raycasting_scene_t {
  float* points;
  int* patches;
  float* materials;
  int* corner; /* per patch: first float of its corner attributes in attribs, or -1 (none) */
  float* attribs;
  float* curves; /* trim pieces, monotone in v: RAYCASTING_CURVE floats, then (U, V, W) per control point */
  int* tcurve; /* first float of every trim piece in curves, ncurves + 1 entries */
  int* trims; /* per patch: first trim piece of its surface, and their count (zero: not trimmed) */
  double* tmaps; /* per patch: map of its (u, v) to the knots of its surface, (a, b, c, d) per direction */
  int npoints, npatches, nmaterials, ncurves, ncurvefloats, ntrimmed, ngaps, nattribs, maxattribs;
  int transparent; /* a patch's material lets light through */
  int up; /* axis that points up as the file suggests: 1 (y, Open Inventor), or 2 (z, converted from IGES) */
  int normalized; /* patches normalized when read (raycasting_scene_load) */
  int maxpoints, maxpatches, maxmaterials, maxcurves, maxtcurve, maxtrims, maxtmaps;
  float lo[3], hi[3];
  /* ledger: surface of every patch (NurbsSurface or shape, in the order of the file), surfaces in the file, read
   * (with patches), skipped, without patches (weights or parts), lowered, and shape nodes ignored (names, counts) */
  int* surface;
  int nfile, nread, nskipped, nempty, nlowered, nignored;
  char ignored[RAYCASTING_IGNORED];
} raycasting_scene_t;

/* Candidates (sub-patches) and their assignment to screen tiles (CSR), front to back within a tile. */
typedef struct raycasting_bins_t {
  float* domain;
  int* patch;
  const int* patches; /* of the scene (borrowed): degrees of the candidates */
  float* nets; /* net of every candidate (raycasting_net) */
  int* first; /* first float of each candidate in nets, ncandidates + 1 entries */
  float* depth; /* least view depth of each candidate (this frame), a bound of t (view direction of unit dot) */
  int* bounds; /* pixels each candidate may cover (this frame): x0, x1, y0, y1, inclusive */
  int* version; /* version of each candidate */
  int* offset; /* first item of each tile and version (tile * nversions + version), ntiles * nversions + 1 entries */
  int* items;
  int* trim; /* RAYCASTING_TRIM per candidate */
  float* tmap; /* RAYCASTING_TMAP per candidate */
  int* titems; /* trim pieces of the candidates */
  float* box; /* RAYCASTING_BOX per candidate */
  unsigned int* bvhtree; /* trees of all versions packed as one (raycasting_tree_pack) */
  unsigned short* bvhqbox; /* box per node of the trees (16 bits on the tree's grid) */
  int* bvhitems; /* candidates of the leaves */
  size_t bvhwords; /* of the packed trees */
  int bvhroot[RAYCASTING_MAXVERSIONS]; /* a tree per version (-1: none) */
  int nnodes, bvh; /* bvh: candidates by the trees instead of the tiles */
  int* shared; /* per patch: its only candidate if that one's net is the patch's control points, else -1 */
  struct {
    float* depth;
    int *bounds, *offset, *items, nitems, maxitems;
  } spare; /* arrays of the other frame (raycasting_bins_swap) */
  int versions[2 * RAYCASTING_MAXVERSIONS]; /* degrees of each version (zero: any, up to the scene's) */
  int ncandidates, nitems, maxitems, ntiles_x, ntiles_y, tile, nversions, ntitems, maxtitems;
} raycasting_bins_t;

/* Failing pixel (RAYCASTING_CHECK=2) as a case to replay: the ray, and the patch of the expected result. */
typedef struct raycasting_case_t {
  float eye[3], dir[3], tol, tmin, tref, tdev; /* tref: reference t, tdev: device t (negative: none) */
  int kind, frame, x, y, patch, devpatch, ncand, cand; /* candidates: ncand domains from cand on */
} raycasting_case_t;

/* Cases being harvested into a file, or read from one (the patches they refer to, and the cases). */
typedef struct raycasting_cases_t {
  FILE* file;
  char* written; /* patches of the scene written so far */
  int* seen; /* last pixel a patch was written for (all pixels) */
  raycasting_scene_t scene; /* patches read */
  raycasting_case_t* cases;
  float* domain;
  int* map; /* patch index in the file to patch index read */
  int ncases, maxcases, ndomain, maxdomain, nmap, all;
} raycasting_cases_t;

/* Triangles of a tessellation (raycasting_mesh_build): vertices, triangles with the (u, v) of their corners, and a tree. */
typedef struct raycasting_mesh_t {
  float *vertex, *uv;
  int *triangle, *items;
  unsigned int* tree; /* packed (raycasting_tree_pack) */
  unsigned short* qbox;
  size_t nwords; /* of the tree */
  int nvertices, ntriangles, nnodes, maxvertices, maxtriangles;
  double eps;
} raycasting_mesh_t;

/**
 * Shells (solver 3): a mesh whose tree's boxes are widened by eps (beyond the mesh's tolerance), per triangle its
 * corners and its first shell (one more entry ends the last), and per shell a candidate under the triangle and the
 * dyadic piece of it to start from (iu | iv << 8 | nu << 16 | nv << 24).
 */
typedef struct raycasting_shells_t {
  raycasting_mesh_t mesh;
  int *tri, *shell;
  int nshells;
  double eps;
} raycasting_shells_t;


/**
 * Reads the surfaces of an Open Inventor (ASCII) file as Bezier patches: NURBS surfaces (also indexed),
 * shapes (Sphere, Cube, Cylinder, Cone), and meshes (degrees 1 and 1: a convex quad as is, otherwise
 * triangles, an edge collapsed), with the transforms (Rotation, RotationXYZ, Translation, Scale, Transform,
 * MatrixTransform, ResetTransform, Units) applied to their points. A USE reads the node its DEF names
 * again, a File node reads another file (relative), Switch and LOD read one child, and Array and
 * MultipleCopy read their children for every copy. Materials and normals of meshes are bound as given
 * (MaterialBinding, NormalBinding, materialIndex, normalIndex, VertexProperty): a material per face or part,
 * or the colors and normals of a patch's corners (corner, attribs).
 * Every patch is reparametrized by weights times reparam[0]^i reparam[1]^j (same surface),
 * or normalized instead: weights times cu^i cv^j such that the end weights agree on average.
 * With repair, a knot vector without numbers becomes clamped uniform, and a descending one
 * is mirrored; otherwise, such a surface is skipped. With trim, the profiles (NurbsProfile,
 * LinearProfile) of a surface trim it: a point is kept if it lies within an odd number of
 * loops (orientation is ignored); with repair, a gap within or at the end of a loop is closed
 * by a line, otherwise, such a surface is not trimmed. Palette: colors per surface (1), the
 * materials as given (0), or one gray if all of them are black (otherwise). The axis that points
 * up is z if an Info node says the file was converted from IGES, otherwise y (Open Inventor). Elevate:
 * the degrees of a patch are raised to 1, 3, 7, or 15 up to maxdeg (the same surface; few versions of the kernel).
 * A patch above maxdeg (at most RAYCASTING_DEGLIMIT) is lowered to it, halved until within the tolerance, which
 * is relative to the extent of its surface.
 */
int raycasting_scene_load(raycasting_scene_t* scene, const char filename[], const double reparam[2], int normalize,
  int repair, int trim, int palette, int elevate, int maxdeg, double tolerance);
void raycasting_scene_release(raycasting_scene_t* scene);

/* Whether patch p keeps (u, v) of the patch: odd winding number of its trim loops (1 if not trimmed). */
int raycasting_scene_kept(const raycasting_scene_t* scene, int p, double u, double v);

/* Camera orbiting the scene: the angle (radians) turns about the up axis (0, 1, 2). */
void raycasting_camera(float frame[], const raycasting_scene_t* scene, double angle, int up, int width, int height);

/**
 * Net of the candidate domain[RAYCASTING_DOMAIN] of a patch (RAYCASTING_NETSIZE floats): its control
 * points (homogeneous), normalized like a patch unless normalize is zero (weights times cu^i cv^j such that the end
 * weights agree on average), then a cone (RAYCASTING_CONE) around the wedges of its derivatives P_u ^ P_v
 * (six components, Bernstein coefficients of degree 2 pu - 1 by 2 pv - 1): det J = l.(P_u ^ P_v) of
 * a ray (Pluecker coordinates l) has the sign of l.a over the candidate where |l.a| > |l| sin. The factors (cu, cv) go into scale unless it is NULL.
 */
void raycasting_net(float net[], const float points[], int pu, int pv, const float domain[], int normalize, double scale[2]);
/* Highest degree of the patches in either direction. */
int raycasting_scene_maxdeg(const raycasting_scene_t* scene);
/**
 * Statistics of the patches (stats[5]): rational ones (weights not all equal), ones with an edge collapsed to a point
 * (homogeneous control points equal), the surfaces these belong to, ones with an edge collapsed in space only
 * (unequal weights), and their surfaces.
 */
int raycasting_scene_stats(const raycasting_scene_t* scene, int stats[5]);
/**
 * Triangles a tessellation within a tolerance needs: per patch the least uniform grid of nu x nv quads (two triangles
 * each) that the bound of Filip et al. keeps within eps, (Muu / nu^2 + 2 Muv / (nu nv) + Mvv / nv^2) / 8, with
 * bounds of the second derivatives from the patch's net (rational or not), or such grids of its quarters, and so on
 * (RAYCASTING_TRIDEPTH levels), where these take fewer triangles. The tolerance is eps in the scene's units,
 * or with height > 0, eps pixels of an image of that height at the patch's least distance to the camera's orbit
 * (raycasting_camera). Counts (counts[3]): triangles, vertices (shared within a patch), and patches not counted
 * (weights not all positive).
 */
int raycasting_scene_triangles(const raycasting_scene_t* scene, double eps, int up, int height, double counts[3]);
/* Grid of patch p within eps in the scene's units (raycasting_scene_triangles, no quarters): nu, nv (RAYCASTING_GRIDMAX). */
int raycasting_scene_grid(const raycasting_scene_t* scene, int p, double eps, int grid[2]);

/**
 * Splits every patch into up to nsub x nsub candidates, as many as keep each within a number of pixels of an image of
 * the given height at the patch's least distance to the camera (one if its degrees are 1 and 1); tiles are tile x tile
 * pixels. A candidate that its
 * surface's trim loops cut is given the trim pieces that can matter within it, and one that they
 * trim away entirely is dropped. Candidates fall
 * into at most maxversions versions: one per pair of degrees (most candidates first), and one for
 * any degrees if pairs remain.
 */
int raycasting_bins_init(raycasting_bins_t* bins, const raycasting_scene_t* scene, int nsub, int width, int height,
  int tile, int maxversions);
/* Assigns the candidates to the tiles their projected control points cover, nearest first. */
int raycasting_bins_update(raycasting_bins_t* bins, const float frame[], int width, int height);
/* Exchanges the arrays of this frame (depth, bounds, offset, items) and the spare ones: the next update does not touch the former. */
void raycasting_bins_swap(raycasting_bins_t* bins);
void raycasting_bins_release(raycasting_bins_t* bins);
/**
 * Packs a tree (or several in one array) of libxs_kdtree_bvh over nitems items (libxs_kdtree_bvh_pack) into tree and
 * qbox (allocated; free both), e.g., for tree_pnext on the device; fails beyond what the walk can index.
 */
int raycasting_tree_pack(unsigned int** tree, unsigned short** qbox, size_t* nwords, const int node[], const float nodebox[],
  int nnodes, int nitems);

/**
 * Renders a frame on the host with the device kernel (reference): solver 0 (Newton), 1 (certified), 2
 * (both), or 3 (certified from shells, NULL unless solver 3), with continuation (coarse pixels first, their roots start Newton of the others) or not. Roots in
 * order per pixel as asked by frame[14] (certified, at most RAYCASTING_MAXROOTS).
 */
int raycasting_cpu_render(unsigned char image[], float info[], const raycasting_scene_t* scene,
  const raycasting_bins_t* bins, const raycasting_shells_t* shells, const float frame[], int width, int height, int solver,
  int continuation);
/* Adds the counters of the certificate of a solver state (NULL: none), the kernel's RAYCASTING_TALLY on the host. */
void raycasting_cpu_add(const void* st);
/* Sums of the counters of the certificate (RAYCASTING_NTALLY) over the reference's frames since the last reset. */
void raycasting_cpu_tally(double tally[], int reset);
/* The kernel's ray of a pixel (host). */
void raycasting_cpu_ray(float eye[3], float dir[3], const float frame[], int x, int y);
/**
 * A solver of the kernel on one patch from the centers of ncand candidates: Newton (solver 0) or
 * Branin's method (solver 1, steps of length h, along the plane of e, or of the start if NULL).
 * The nearest t (negative: none), and the evaluations.
 */
float raycasting_cpu_solve(int solver, float h, const float e[2], const float eye[3], const float dir[3], float tol,
  float tmin, const float points[], int pu, int pv, const float domain[], int ncand, int* nevals);

/**
 * The kernel's certified solver on one patch over ncand candidates (raycasting_net, one after
 * another): the nearest t below tnear (negative: none; tnear negative: no bound), the
 * evaluations, the pieces visited, and the pieces at the depth limit (not certified).
 */
float raycasting_cpu_certified(const float eye[3], const float dir[3], float tmin, const float nets[], int pu, int pv,
  int ncand, float tnear, int* nevals, int* nodes, int* unresolved);

/* Nearest intersections by subdivision of every patch (RAYCASTING_INFO per pixel; work: nodes visited). */
int raycasting_ref_render(float info[], const raycasting_scene_t* scene, const float frame[], int width, int height);
/**
 * The first nroots intersections in order by subdivision of every patch (RAYCASTING_LAYER per root and pixel,
 * root k of all pixels after root k - 1; t negative: none, the patch in place of the candidate). Leaves
 * closer than RAYCASTING_MERGE are one intersection.
 */
int raycasting_ref_layers(float layers[], const raycasting_scene_t* scene, const float frame[], int width, int height,
  int nroots);
/* Nearest intersection of a ray and one patch by subdivision (negative: none), its parameters, and the nodes visited. */
double raycasting_ref_intersect(const float eye[3], const float dir[3], double tol, double tmin, const float points[],
  int pu, int pv, double uv[2], int* nodes);

/**
 * Triangles of a tessellation within eps in the scene's units: one grid per patch (raycasting_scene_grid), whose edges
 * agree with the neighbouring patches' (watertight where patches share an edge). Patches whose weights are not all
 * positive are left out.
 */
int raycasting_mesh_build(raycasting_mesh_t* mesh, const raycasting_scene_t* scene, double eps);
/**
 * Mesh of the least tolerance (mesh->eps) whose memory (raycasting_mesh_bytes) is within nbytes; none (no triangles) if
 * even the scene's diagonal as the tolerance takes more, e.g., bounds of strongly rational patches (RAYCASTING_GRIDMAX).
 */
int raycasting_mesh_fit(raycasting_mesh_t* mesh, const raycasting_scene_t* scene, double nbytes);
/* Memory of a mesh without its tree: positions and normals of the vertices, and three indices per triangle. */
double raycasting_mesh_bytes(const raycasting_mesh_t* mesh);
/* Tree of bounding volumes over the triangles (raycasting_mesh_render), its boxes widened by pad. */
int raycasting_mesh_tree(raycasting_mesh_t* mesh, double pad);
/**
 * Nearest triangle of every pixel, kept by its patch's trimming unless trimmed is zero: info as the reference's (t, 0,
 * patch; t negative: none).
 */
int raycasting_mesh_render(float info[], const raycasting_mesh_t* mesh, const raycasting_scene_t* scene,
  const float frame[], int width, int height, int trimmed);
/**
 * Writes a mesh for another renderer: "RCMESH01", vertices and triangles (32-bit ints), eps and nbytes (doubles, e.g.,
 * the tolerance relative to the diagonal and the patches' memory), positions (3 floats each), and vertices of every
 * triangle (3 ints each).
 */
int raycasting_mesh_write(const raycasting_mesh_t* mesh, const char filename[], double eps, double nbytes);
/* Releases a mesh. */
void raycasting_mesh_release(raycasting_mesh_t* mesh);
/**
 * Shells of the candidates (bins) under a mesh within nbytes (raycasting_mesh_fit): a ray that meets a patch passes
 * within eps of a triangle above the root, and the pieces under that triangle hold it. A piece is at most
 * RAYCASTING_SHELLDEPTH halvings deep along u and v, and covers the triangle's part of the candidate (up to four).
 */
int raycasting_shells_init(raycasting_shells_t* shells, const raycasting_scene_t* scene, const raycasting_bins_t* bins,
  double nbytes);
/* Memory of the shells on the device: positions, triangles, tree, and shells. */
double raycasting_shells_bytes(const raycasting_shells_t* shells);
void raycasting_shells_release(raycasting_shells_t* shells);

/* Kind of a result t against the reference: 0 (missed), 1 (false), 2 (other), or negative (agrees). */
int raycasting_cases_kind(double t, double tref);
/* Starts a file of cases (overwritten); all: every pixel instead of the failing ones. */
int raycasting_cases_open(raycasting_cases_t* cases, const char filename[], const char scene[], const double reparam[2],
  int all);
/* Appends the failing pixels of a frame (or all, a case per patch of the tile): device and reference info. */
int raycasting_cases_harvest(raycasting_cases_t* cases, const raycasting_scene_t* scene, const raycasting_bins_t* bins,
  const float frame[], int f, int width, int height, const float info[], const float ref[]);
/* Reads the cases of a file. */
int raycasting_cases_read(raycasting_cases_t* cases, const char filename[]);
/* Closes the file, and releases what was read. */
void raycasting_cases_release(raycasting_cases_t* cases);

#endif /*RAYCASTING_H*/
