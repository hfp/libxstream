/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxstream/libxstream_opencl.h>
#include <libxs/libxs_reg.h>
#include <libxs/libxs_pack.h>
#include <offload/offload_library.h>
#include <grid/gpu/grid_gpu_task_list.h>
#include <grid/cpu/grid_cpu_task_list.h>
#include <grid/common/grid_sphere_cache.h>
#include <grid_kernels.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#  include <omp.h>
#endif
#include "grid_opencl.h"
#if defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include <grid/common/grid_prepare_pab.h>
#include <grid/common/grid_process_vab.h>
#if defined(__GNUC__)
#  pragma GCC diagnostic pop
#endif

#if !defined(OPENCL_KERNELS_SOURCE_COLLOCATE) || !defined(OPENCL_KERNELS_SOURCE_INTEGRATE)
#  error "OpenCL kernel source code not found!"
#endif
/* Kinds of call (collocate functions, integrate flags) whose coefficient layout a task list keeps */
#if !defined(GRID_OPENCL_NCINFO)
#  define GRID_OPENCL_NCINFO 16
#endif
/* Work-items per task building the Gaussian tables */
#if !defined(GRID_OPENCL_GAUSS_WG)
#  define GRID_OPENCL_GAUSS_WG 32
#endif


/* Key of a code version (memset-initialized: compared bytewise) */
typedef struct {
  int kind; /* function of collocate, or -1 minus the flags of integrate */
  int ortho, lmax, tile[3];
  int engine, rows; /* integrate only */
  int fp32, centred, window, sg;
  int prune; /* collocate (orthorhombic) only */
} grid_opencl_key_t;

typedef struct {
  cl_kernel first, second, third; /* collocate: coefficients, tiles; integrate: coefficients, tasks, blocks */
  cl_kernel fourth; /* integrate: forces per atom and the virial (collocate: none) */
  cl_kernel gauss; /* Gaussian of each task along the axes of its box (both programs carry it) */
  int engine; /* integrate: lanes of an engine, narrower than GRID_ENGINE if local memory is short */
} grid_opencl_kernels_t;

/* Tunables resolved once, and the code versions built so far */
typedef struct {
  libxs_registry_t* registry;
  int tile[3]; /* GRID_TILE: points of a tile owned by a work-group, TY x TZ rows of TX points */
  int engine; /* GRID_ENGINE: lanes of an engine taking tasks from the queue (power of two) */
  int rows; /* GRID_ROWS: rows per lane before a task gets more lanes */
  int slots; /* GRID_SLOTS: engines per compute unit */
  int fp32; /* GRID_FP32: margin in bits below the truncation for single precision in the tails (<0: off) */
  int centred; /* GRID_CENTRED: points within radius + h of rp (default), 0: CP2K's rules (as the CPU backend) */
  int window; /* GRID_WINDOW: smooth window over the margin of the centred model (implies GRID_CENTRED) */
  int prune; /* GRID_PRUNE: bits below a task's eps under which collocate skips a (tile, task) pair (<0: off) */
  int sg; /* GRID_SG: sub-group size the main kernels require (0: the compiler's choice) */
  int nunits; /* compute units */
  size_t localmem; /* local memory per work-group */
} grid_opencl_config_t;

typedef struct {
  int npts[3], ntiles[3], tile_base; /* local grid (distributed grids: halo included) */
  int per[4], sh[4]; /* period (npts_global) and index of the local point 0 in it (kernel arguments int4) */
  double dhi[16]; /* inverse of dh (kernel argument double16) */
  int unit_base, nunits, red_base, nred; /* collocate: chunks of the tile lists, tiles of several chunks */
  double dh[16]; /* plain doubles: cl_double16 is over-aligned for calloc'ed memory (aligned moves fault) */
} grid_opencl_level_t;

typedef struct {
  grid_cpu_task_list* cpu; /* border tasks (CPU backend), NULL otherwise */
  int tile[3];
  libxstream_stream_t *stream, *copy; /* kernels, and the transfers overlapping them */
  libxstream_event_t** event; /* per level: grid computed or uploaded; the last one: pab uploaded or hab computed */
  grid_opencl_level_t* levels;
  int ntasks, nlevels, natoms, ortho, lmax, delegate, nsegs;
  int *lab, *cinfo; /* host: la_max and lb_max per task, coefficient offset and lp per task */
  int *level_start, *seg_atoms; /* host: tasks per level, atoms (and whether the same) per segment */
  double* fv; /* host: forces per atom and the virial (from the device) */
  int *tint_dev, *box_dev;
  int* cinfo_dev[GRID_OPENCL_NCINFO]; /* coefficient offset and lp per task, per kind of call */
  int cinfo_kind[GRID_OPENCL_NCINFO], ncinfo;
  size_t cinfo_ncoef[GRID_OPENCL_NCINFO];
  uint64_t* tile_pack_dev; /* tile lists: gaps of 2 * task + tail per tile (libxs_vpack, level 1) */
  int tile_nhead; /* header words of tile_pack_dev */
  int *unit_tile_dev, *unit_start_dev, *unit_slot_dev, *red_tile_dev, *red_slot_dev, *red_n_dev;
  uint64_t* unit_pos_dev; /* per unit: bit position of the group of its first entry */
  int* unit_prev_dev; /* per unit: the entry (2 * task + tail) before its first one in its tile, else 0 */
  double* partial_dev; /* partial tiles of the chunks */
  int *level_task_dev, *seg_start_dev, *seg_task_dev, *queue_dev, *hoff_dev, *gofs_dev;
  double* gauss_dev; /* Gaussian per task along each axis of its box (orthorhombic), computed on first use */
  double* ldh_dev; /* dh per level, 16 doubles each (change of variables of general cells) */
  int gauss_ready;
  double *tdbl_dev, *geo_dev, *sphi_dev, *coef_dev, *fv_dev;
  int *atom_start_dev, *atom_seg_dev, *seg_atoms_dev; /* segments of each atom (ascending), atoms of each segment */
  double* fvat_dev; /* forces per atom and the virial (3 natoms + 9) */
  double *hab_task_dev, *fv_task_dev; /* integrate: primitive hab, forces and virial per task (allocated on use) */
  size_t ncoef, nhab;
} grid_opencl_task_list_t;


static grid_opencl_config_t grid_opencl_config;


static inline void cab_add(cab_store* cab, const orbital a, const orbital b, const double value)
{
  cab->data[idx(b) * cab->n1 + idx(a)] += value;
}


static inline double cab_get(const cab_store* cab, const orbital a, const orbital b)
{
  return cab->data[idx(b) * cab->n1 + idx(a)];
}


/* segment order: block, iset, jset, then task */
static int grid_opencl_cmp(const void* a, const void* b)
{
  const int *const x = (const int*)a, *const y = (const int*)b;
  int i = 0;
  while (i < 3 && x[i] == y[i]) ++i;
  return (x[i] < y[i] ? -1 : (x[i] > y[i] ? 1 : 0));
}


/* Entry of a tile list as packed: 2 * task + tail (the tail is held as the complement of the task) */
static unsigned int grid_opencl_entry(const int task)
{
  return 2u * (unsigned int)(0 <= task ? task : ~task) + (0 > task ? 1u : 0u);
}


static int grid_opencl_pmod(const int a, const int n)
{
  const int r = a % n;
  return (0 > r ? (r + n) : r);
}


/**
 * Squared distance to the nearest covered point of each tile (-1: not covered), h = 0 if unknown. The local grid
 * holds n points from the index o of the periodic grid (period p): points elsewhere belong to no tile.
 */
static void grid_opencl_reach(const int lo, const int hi, const double s, const int cell, const int c, const double h,
  const int n, const int p, const int o, const int size, const int ntiles, double* d2)
{
  int u, t, g = grid_opencl_pmod(lo - o, p);
  for (t = 0; t < ntiles; ++t) d2[t] = -1.0;
  for (u = lo; u <= hi; ++u) { /* distance to rp, or to the cell [c, c + 1] holding rp (cell model) */
    if (g < n) {
      const double d = (0 == cell ? (u - s) : (double)LIBXS_MAX(0, LIBXS_MAX(c - u, u - c - 1))) * h, dd = d * d;
      t = g / size;
      if (0 > d2[t] || dd < d2[t]) d2[t] = dd;
    }
    if (++g == p) g = 0;
  }
}


/**
 * Value of CP2K's radius criterion at the radius of a task (exp_radius_very_extended in ao_util.F, unit
 * coefficients): the bound of the sum of the polynomial's terms about rp times the Gaussian. The radius is the
 * upper end of CP2K's bisection, hence the value does not exceed CP2K's eps (EPS_RHO_RSPACE), which the
 * task-list API does not pass.
 */
static double grid_opencl_eps(const int la_max, const int lb_max, const double ra[3], const double rb[3],
  const double rp[3], const double zetp, const double prefactor, const double radius)
{
  double polycoef[21] = {0}, coef[21], sum = 0.0, rn = 1.0;
  const double rad_a = sqrt((ra[0] - rp[0]) * (ra[0] - rp[0]) + (ra[1] - rp[1]) * (ra[1] - rp[1]) +
                            (ra[2] - rp[2]) * (ra[2] - rp[2]));
  const double rad_b = sqrt((rb[0] - rp[0]) * (rb[0] - rp[0]) + (rb[1] - rp[1]) * (rb[1] - rp[1]) +
                            (rb[2] - rp[2]) * (rb[2] - rp[2]));
  int lxa, lxb, i, j;
  assert(la_max + lb_max <= 20); /* as CP2K */
  for (lxa = 0; lxa <= la_max; ++lxa) {
    for (lxb = 0; lxb <= lb_max; ++lxb) {
      double bini = 1.0, s1 = 1.0;
      for (i = 0; i <= la_max + lb_max; ++i) coef[i] = 0.0;
      for (i = 0; i <= lxa; ++i) {
        double binj = 1.0, s2 = 1.0;
        for (j = 0; j <= lxb; ++j) {
          coef[lxa + lxb - i - j] += bini * binj * s1 * s2;
          binj = (binj * (lxb - j)) / (j + 1);
          s2 *= rad_b;
        }
        bini = (bini * (lxa - i)) / (i + 1);
        s1 *= rad_a;
      }
      for (i = 0; i <= lxa + lxb; ++i) polycoef[i] = fmax(polycoef[i], coef[i]);
    }
  }
  for (i = 0; i <= la_max + lb_max; ++i) {
    sum += polycoef[i] * rn;
    rn *= radius;
  }
  return prefactor * sum * exp(-zetp * radius * radius);
}


/* The interface of CP2K's GRID backends has no error codes: failures abort (as CP2K's offload layer does) */
static void grid_opencl_check(const int result, const char* what)
{
  if (EXIT_SUCCESS != result) {
    fprintf(stderr, "ERROR GRID/OpenCL: %s failed\n", what);
    abort();
  }
}


/* Device memory, pooled by LIBXSTREAM where the device offers USM: task lists are rebuilt every step */
static void* grid_opencl_malloc(size_t size)
{
  void* result = NULL;
  grid_opencl_check(libxstream_mem_allocate(&result, 0 < size ? size : 1), "allocation");
  return result;
}


static void grid_opencl_free(void* memory)
{
  grid_opencl_check(libxstream_mem_deallocate(memory), "deallocation");
}


/* Host memory of transfers (pinned or pooled by LIBXSTREAM), optionally zeroed */
static void* grid_opencl_host_malloc(size_t size, int zero)
{
  void* result = NULL;
  grid_opencl_check(libxstream_mem_host_allocate(&result, 0 < size ? size : 1, NULL /*stream*/), "host allocation");
  if (0 != zero) memset(result, 0, 0 < size ? size : 1);
  return result;
}


static void grid_opencl_host_free(void* memory)
{
  grid_opencl_check(libxstream_mem_host_deallocate(memory, NULL /*stream*/), "host deallocation");
}


/* Temporary host memory (LIBXS), optionally zeroed */
static void* grid_opencl_scratch(size_t size, int zero)
{
  void* const result = libxs_malloc(NULL /*default pool*/, 0 < size ? size : 1, LIBXS_MALLOC_AUTO);
  if (NULL == result) grid_opencl_check(EXIT_FAILURE, "scratch allocation");
  else if (0 != zero) memset(result, 0, 0 < size ? size : 1);
  return result;
}


/* Asynchronous: the host buffer must outlive the copy (the stream is synchronized at the end of the creation) */
static void* grid_opencl_upload(libxstream_stream_t* stream, const void* host, size_t size)
{
  void* const result = grid_opencl_malloc(size);
  if (0 < size) grid_opencl_check(libxstream_mem_copy_h2d(host, result, size, stream), "upload");
  return result;
}


static int grid_opencl_arg(cl_kernel kernel, cl_uint index, const void* ptr, int* offset)
{
  libxstream_opencl_info_memptr_t info;
  size_t ioffset = 0;
  int result = libxstream_opencl_info_devptr_lock(&info, NULL /*lock*/, ptr, sizeof(double), NULL /*amount*/, &ioffset);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, index, info.memory);
  if (NULL != offset) *offset = (int)ioffset;
  else if (0 != ioffset) result = EXIT_FAILURE;
  return result;
}


static void grid_opencl_init(void)
{
  LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_main);
  if (NULL == grid_opencl_config.registry) {
    const char* const env = getenv("GRID_TILE");
    int* const tile = grid_opencl_config.tile;
    if (NULL == env || 3 != sscanf(env, "%i,%i,%i", tile, tile + 1, tile + 2) || 0 >= tile[0] || 0 >= tile[1] ||
        0 >= tile[2])
    {
      tile[0] = 8;
      tile[1] = 4;
      tile[2] = 4;
    }
    { /* the preferred sub-group size fills one hardware thread */
      const char* const env_engine = getenv("GRID_ENGINE");
      const int sg = (int)libxstream_opencl_config.device.wgsize[2];
      int engine = (NULL != env_engine ? atoi(env_engine) : sg);
      if (0 >= engine || 64 < engine || 0 != (engine & (engine - 1))) engine = 16;
      grid_opencl_config.engine = engine;
    }
    {
      const char* const env_rows = getenv("GRID_ROWS");
      const char* const env_slots = getenv("GRID_SLOTS");
      const int rows = (NULL != env_rows ? atoi(env_rows) : 0), slots = (NULL != env_slots ? atoi(env_slots) : 0);
      const cl_device_id device = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
      cl_uint nunits = 0;
      cl_ulong localmem = 0;
      if (EXIT_SUCCESS != clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &localmem, NULL)) {
        localmem = 0;
      }
      grid_opencl_config.localmem = (size_t)localmem;
      grid_opencl_config.rows = (0 < rows ? rows : 8);
      grid_opencl_config.slots = (0 < slots ? slots : 8);
      { const char* const env_centred = getenv("GRID_CENTRED"), *const env_window = getenv("GRID_WINDOW");
        grid_opencl_config.window = (NULL != env_window && 0 != atoi(env_window) ? 1 : 0);
        grid_opencl_config.centred = (NULL == env_centred || 0 != atoi(env_centred) || 0 != grid_opencl_config.window);
      }
      { const char* const env_fp32 = getenv("GRID_FP32");
        grid_opencl_config.fp32 = (NULL != env_fp32 ? LIBXS_MIN(atoi(env_fp32), 24) : -1);
      }
      { const char* const env_prune = getenv("GRID_PRUNE");
        grid_opencl_config.prune = (NULL != env_prune ? LIBXS_MIN(atoi(env_prune), 1000) : -1);
      }
      { /* 16 lanes where the device offers them: measured faster than the compiler's choice (SIMD32) */
        const char* const env_sg = getenv("GRID_SG");
        size_t sizes[16], nbytes = 0, i;
        int sg = 0;
        if (0 != libxstream_opencl_config.device.intel &&
            EXIT_SUCCESS ==
              clGetDeviceInfo(device, 0x4108 /*CL_DEVICE_SUB_GROUP_SIZES_INTEL*/, sizeof(sizes), sizes, &nbytes))
        {
          for (i = 0; i * sizeof(size_t) < nbytes; ++i) {
            if (16 == sizes[i]) sg = 16;
          }
        }
        grid_opencl_config.sg = (NULL != env_sg ? LIBXS_MAX(atoi(env_sg), 0) : sg);
      }
      if (EXIT_SUCCESS != clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cl_uint), &nunits, NULL)) {
        nunits = 0;
      }
      grid_opencl_config.nunits = (0 < (int)nunits ? (int)nunits : 1);
    }
    grid_opencl_config.registry = libxs_registry_create();
  }
  LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_main);
}


/* Code versions are built once per key and kept: CP2K recreates task lists every step. */
static const grid_opencl_kernels_t* grid_opencl_kernels(const int kind, const int ortho, const int lmax, const int tile[3])
{
  libxs_registry_t* const registry = grid_opencl_config.registry;
  static int warned = 0;
  const grid_opencl_kernels_t* result;
  grid_opencl_key_t key;
  memset(&key, 0, sizeof(key));
  key.kind = kind;
  key.ortho = ortho;
  key.lmax = lmax;
  memcpy(key.tile, tile, sizeof(key.tile));
  key.fp32 = (0 <= kind && 0 <= grid_opencl_config.fp32 ? 1 : 0); /* integrate: measured slower (registers) */
  key.centred = grid_opencl_config.centred;
  key.window = grid_opencl_config.window;
  key.sg = grid_opencl_config.sg;
  key.prune = (0 <= kind && 0 != ortho && 0 <= grid_opencl_config.prune ? 1 : 0);
  if (0 > kind) {
    key.engine = grid_opencl_config.engine;
    key.rows = grid_opencl_config.rows;
  }
  result = (const grid_opencl_kernels_t*)libxs_registry_get(registry, &key, sizeof(key), libxs_registry_lock(registry));
  if (NULL == result) {
    const char* const source = (0 <= kind ? OPENCL_KERNELS_SOURCE_COLLOCATE : OPENCL_KERNELS_SOURCE_INTEGRATE);
    const char* const name1 = (0 <= kind ? "grid_collocate_coef" : "grid_integrate_coef");
    const char* const name2 = (0 <= kind ? "grid_collocate_tile" : "grid_integrate_task");
    const char* const name3 = (0 <= kind ? "grid_collocate_reduce" : "grid_integrate_hab");
    grid_opencl_kernels_t kernels = {NULL, NULL, NULL, NULL, NULL, 0};
    cl_program program = NULL;
    char params[512];
    int ok;
    if (0 <= kind) {
      const prepare_ldiffs ld = prepare_get_ldiffs((enum grid_func)kind);
      const int l1 = lmax + imax(ld.la_max_diff, ld.lb_max_diff);
      snprintf(params, sizeof(params),
        "-DGRID_FUNC=%i -DGRID_ORTHO=%i -DNPAB=%i -DNCAB=%i -DLMAX1=%i -DLP1=%i -DTX=%i -DTY=%i -DTZ=%i -DFP32=%i "
        "-DCENTRED=%i -DWINDOW=%i -DPRUNE=%i -DINTEL=%i -DSG=%i",
        kind, ortho, ncoset(lmax), ncoset(l1), l1 + 1, 2 * l1 + 1, tile[0], tile[1], tile[2], key.fp32, key.centred,
        key.window, key.prune, (int)(0 != libxstream_opencl_config.device.intel), key.sg);
    }
    else {
      const int flags = -1 - kind;
      const process_ldiffs ld = process_get_ldiffs(0 != (1 & flags), 0 != (2 & flags), 0 != (4 & flags));
      const int la = lmax + ld.la_max_diff, lb = lmax + ld.lb_max_diff, lp1 = la + lb + 1;
      const size_t ncoef = (size_t)lp1 * (lp1 + 1) * (lp1 + 2) / 6; /* window: single-precision moments of w' too */
      const size_t width = sizeof(double) + (0 != key.window && 0 != (3 & flags) ? sizeof(float) : 0);
      int engine = key.engine;
      while (1 < engine && grid_opencl_config.localmem < width * ncoef * engine + 1024) engine >>= 1;
      kernels.engine = engine;
      snprintf(params, sizeof(params),
        "-DGRID_ORTHO=%i -DFORCES=%i -DVIRIAL=%i -DTAU=%i -DNPAB=%i -DNCA=%i -DNCB=%i -DLMAX1A=%i -DLMAX1B=%i "
        "-DLP1=%i -DENGINE=%i -DROWS=%i -DCENTRED=%i -DWINDOW=%i -DINTEL=%i -DSG=%i",
        ortho, 1 & flags, (2 & flags) >> 1, (4 & flags) >> 2, ncoset(lmax), ncoset(la), ncoset(lb), la + 1, lb + 1,
        lp1, engine, key.rows, key.centred, key.window, (int)(0 != libxstream_opencl_config.device.intel), key.sg);
    }
    ok = libxstream_opencl_program(0 /*source*/, source, 0 <= kind ? "grid_collocate" : "grid_integrate", params,
      NULL /*options*/, NULL /*try*/, NULL /*try_ok*/, NULL /*exts*/, 0, &program); /* built once for all kernels */
    if (EXIT_SUCCESS == ok) ok = libxstream_opencl_kernel_query(program, name1, &kernels.first);
    if (EXIT_SUCCESS == ok) ok = libxstream_opencl_kernel_query(program, name2, &kernels.second);
    if (EXIT_SUCCESS == ok) ok = libxstream_opencl_kernel_query(program, name3, &kernels.third);
    if (EXIT_SUCCESS == ok && 0 > kind) {
      ok = libxstream_opencl_kernel_query(program, "grid_integrate_atoms", &kernels.fourth);
    }
    if (EXIT_SUCCESS == ok) ok = libxstream_opencl_kernel_query(program, "grid_gauss", &kernels.gauss);
    if (NULL != program) clReleaseProgram(program); /* the kernels keep it */
    if (EXIT_SUCCESS != ok) {
      if (NULL != kernels.first) clReleaseKernel(kernels.first);
      if (NULL != kernels.second) clReleaseKernel(kernels.second);
      if (NULL != kernels.third) clReleaseKernel(kernels.third);
      if (NULL != kernels.fourth) clReleaseKernel(kernels.fourth);
      if (NULL != kernels.gauss) clReleaseKernel(kernels.gauss);
      kernels.first = kernels.second = kernels.third = kernels.fourth = kernels.gauss = NULL; /* no second attempt */
      if (0 == warned) {
        fprintf(stderr, "WARNING GRID/OpenCL: kernels failed to build, the host takes over\n");
        warned = 1;
      }
    }
    result = (const grid_opencl_kernels_t*)libxs_registry_set(
      registry, &key, sizeof(key), &kernels, sizeof(kernels), libxs_registry_lock(registry));
  }
  return (NULL != result && NULL != result->first) ? result : NULL;
}


/* Gaussian tables of the tasks, once per task list (orthorhombic) */
static int grid_opencl_gauss(grid_opencl_task_list_t* tl, const grid_opencl_kernels_t* kernels)
{
  int result = EXIT_SUCCESS;
  if (0 == tl->gauss_ready && 0 != tl->ortho && 0 < tl->ntasks) {
    const cl_int ntasks = tl->ntasks;
    const size_t local = GRID_OPENCL_GAUSS_WG, global = local * ntasks;
    result |= clSetKernelArg(kernels->gauss, 0, sizeof(cl_int), &ntasks);
    result |= grid_opencl_arg(kernels->gauss, 1, tl->geo_dev, NULL);
    result |= grid_opencl_arg(kernels->gauss, 2, tl->box_dev, NULL);
    result |= grid_opencl_arg(kernels->gauss, 3, tl->tdbl_dev, NULL);
    result |= grid_opencl_arg(kernels->gauss, 4, tl->gofs_dev, NULL);
    result |= grid_opencl_arg(kernels->gauss, 5, tl->gauss_dev, NULL);
    result |= libxstream_opencl_launch_work(
      (libxstream_stream_t*)tl->stream, kernels->gauss, 1, NULL, &global, &local, 0, NULL, NULL, 0, 0);
  }
  tl->gauss_ready = 1;
  return result;
}


/**
 * Coefficient layout (offset and lp per task) of a kind of call, kept per task list: lp is the task's la_max plus
 * lb_max plus the call's raise dl, and a task takes nsets sets of coefficients and extra values per degree
 * (pruning bounds). Computed and uploaded at the first
 * call of a kind (asynchronous: the host copy is reused only after the call synchronizes).
 */
static int* grid_opencl_cinfo(grid_opencl_task_list_t* tl, const int kind, const int dl, const int nsets,
  const int extra, size_t* ncoef)
{
  int* result = NULL;
  int i;
  for (i = 0; i < tl->ncinfo && NULL == result; ++i) {
    if (kind == tl->cinfo_kind[i]) {
      result = tl->cinfo_dev[i];
      *ncoef = tl->cinfo_ncoef[i];
    }
  }
  if (NULL == result) { /* a new kind, or the last slot is taken over once all are in use */
    const int slot = (tl->ncinfo < GRID_OPENCL_NCINFO ? tl->ncinfo++ : (GRID_OPENCL_NCINFO - 1));
    size_t n = 0;
    for (i = 0; i < tl->ntasks; ++i) {
      const int lp = tl->lab[2 * i] + tl->lab[2 * i + 1] + dl;
      tl->cinfo[2 * i + 0] = (int)n;
      tl->cinfo[2 * i + 1] = lp;
      n += (size_t)nsets * ncoset(lp) + (size_t)extra * (lp + 1);
    }
    if (NULL != tl->cinfo_dev[slot]) {
      grid_opencl_check(libxstream_stream_sync(tl->stream), "synchronization");
      grid_opencl_free(tl->cinfo_dev[slot]);
    }
    tl->cinfo_dev[slot] = (int*)grid_opencl_upload(tl->stream, tl->cinfo, sizeof(int) * 2 * tl->ntasks);
    tl->cinfo_kind[slot] = kind;
    tl->cinfo_ncoef[slot] = n;
    *ncoef = n;
    result = tl->cinfo_dev[slot];
  }
  return result;
}


void grid_gpu_create_task_list(const bool ortho, const int ntasks, const int nlevels, const int natoms, const int nkinds,
  const int nblocks, const int* block_offsets, const double* atom_positions, const int* atom_kinds,
  const grid_basis_set** basis_sets, const int* level_list, const int* iatom_list, const int* jatom_list,
  const int* iset_list, const int* jset_list, const int* ipgf_list, const int* jpgf_list, const int* border_mask_list,
  const int* block_num_list, const double* radius_list, const double* rab_list, const int* npts_global,
  const int* npts_local, const int* shift_local, const int* border_width, const double* dh, const double* dh_inv,
  grid_gpu_task_list** ptr)
{
  grid_opencl_task_list_t* const tl = (grid_opencl_task_list_t*)calloc(1, sizeof(grid_opencl_task_list_t));
  int *tint = NULL, *box = NULL, *tile_start = NULL, *tile_task = NULL, *sphi_offset = NULL;
  uint64_t* tile_packed = NULL; /* host copy of the packed tile lists: the units read its widths */
  int *level_task = NULL, *seg_key = NULL, *seg_start = NULL, *hoff = NULL, *gofs = NULL;
  double *tdbl = NULL, *geo = NULL, *sphi = NULL, *d2 = NULL, *ldh = NULL;
  int i, k, level, ntiles = 0, maxtiles = 0, nsphi = 0;
  assert(NULL != ptr && NULL != tl);
  if (NULL != *ptr) grid_gpu_free_task_list(*ptr);
  grid_opencl_check(libxstream_init(), "initialization");
  offload_activate_chosen_device();
  grid_opencl_init();
  memcpy(tl->tile, grid_opencl_config.tile, sizeof(tl->tile));
  tl->ntasks = ntasks;
  tl->nlevels = nlevels;
  tl->natoms = natoms;
  tl->ortho = (ortho ? 1 : 0);
  tl->levels = (grid_opencl_level_t*)calloc(0 < nlevels ? nlevels : 1, sizeof(grid_opencl_level_t));
  assert(NULL != tl->levels);
  for (level = 0; level < nlevels; ++level) {
    grid_opencl_level_t* const lv = &tl->levels[level];
    for (k = 0; k < 3; ++k) { /* distributed grid: local point l is the point l + shift_local of the global grid */
      lv->per[k] = npts_global[3 * level + k];
      lv->sh[k] = grid_opencl_pmod(shift_local[3 * level + k], lv->per[k]);
      lv->npts[k] = npts_local[3 * level + k];
      assert(lv->npts[k] <= lv->per[k]);
      lv->ntiles[k] = (lv->npts[k] + tl->tile[k] - 1) / tl->tile[k];
      maxtiles = imax(maxtiles, lv->ntiles[k]);
    }
    for (k = 0; k < 9; ++k) {
      lv->dh[k] = dh[9 * level + k];
      lv->dhi[k] = dh_inv[9 * level + k];
    }
    lv->tile_base = ntiles;
    ntiles += lv->ntiles[0] * lv->ntiles[1] * lv->ntiles[2];
  }
  for (i = 0; i < ntasks; ++i) {
    if (0 != border_mask_list[i]) tl->delegate = 1;
  }
  if (0 != tl->delegate) { /* the CPU backend's task list only for what the device does not handle */
    if (0 != grid_opencl_config.window) { /* the CPU backend has no window: energy and forces would not match */
      fprintf(stderr, "ERROR GRID/OpenCL: GRID_WINDOW needs tasks without border masks\n");
      abort();
    }
    grid_cpu_create_task_list(ortho, ntasks, nlevels, natoms, nkinds, nblocks, block_offsets,
      (const double(*)[3])atom_positions, atom_kinds, basis_sets, level_list, iatom_list, jatom_list, iset_list,
      jset_list, ipgf_list, jpgf_list, border_mask_list, block_num_list, radius_list, (const double(*)[3])rab_list,
      (const int(*)[3])npts_global, (const int(*)[3])npts_local, (const int(*)[3])shift_local,
      (const int(*)[3])border_width, (const double(*)[3][3])dh, (const double(*)[3][3])dh_inv, &tl->cpu);
  }
  tl->stream = NULL;
  if (0 == tl->delegate) {
    tl->lab = (int*)malloc(sizeof(int) * 2 * (0 < ntasks ? ntasks : 1));
    tl->cinfo = (int*)grid_opencl_host_malloc(sizeof(int) * 2 * (0 < ntasks ? ntasks : 1), 0);
    tint = (int*)grid_opencl_host_malloc(sizeof(int) * GRID_OPENCL_NI * (0 < ntasks ? ntasks : 1), 0);
    box = (int*)grid_opencl_host_malloc(sizeof(int) * GRID_OPENCL_NB * (0 < ntasks ? ntasks : 1), 0);
    tdbl = (double*)grid_opencl_host_malloc(sizeof(double) * GRID_OPENCL_ND * (0 < ntasks ? ntasks : 1), 0);
    geo = (double*)grid_opencl_host_malloc(sizeof(double) * GRID_OPENCL_NG * (0 < ntasks ? ntasks : 1), 0);
    tile_start = (int*)grid_opencl_scratch(sizeof(int) * (ntiles + 1), 1 /*zero*/);
    sphi_offset = (int*)grid_opencl_scratch(sizeof(int) * (0 < nkinds ? nkinds : 1), 0);
    d2 = (double*)grid_opencl_scratch(sizeof(double) * 3 * (0 < maxtiles ? maxtiles : 1), 0);
    assert(NULL != tl->lab);
    for (k = 0; k < nkinds; ++k) {
      sphi_offset[k] = nsphi;
      nsphi += basis_sets[k]->nsgf * basis_sets[k]->maxco;
    }
    sphi = (double*)grid_opencl_host_malloc(sizeof(double) * (0 < nsphi ? nsphi : 1), 0);
    for (k = 0; k < nkinds; ++k) {
      memcpy(sphi + sphi_offset[k], basis_sets[k]->sphi, sizeof(double) * basis_sets[k]->nsgf * basis_sets[k]->maxco);
    }
#if defined(_OPENMP)
#  pragma omp parallel for private(k)
#endif
    for (i = 0; i < ntasks; ++i) { /* records of the tasks (independent) */
      const int iatom = iatom_list[i] - 1, jatom = jatom_list[i] - 1;
      const int iset = iset_list[i] - 1, jset = jset_list[i] - 1;
      const int ipgf = ipgf_list[i] - 1, jpgf = jpgf_list[i] - 1;
      const int ikind = atom_kinds[iatom] - 1, jkind = atom_kinds[jatom] - 1;
      const grid_basis_set *const ib = basis_sets[ikind], *const jb = basis_sets[jkind];
      const int la_max = ib->lmax[iset], lb_max = jb->lmax[jset];
      const int sgfa = ib->first_sgf[iset] - 1, sgfb = jb->first_sgf[jset] - 1;
      const int block_offset = block_offsets[block_num_list[i] - 1];
      const double zeta = ib->zet[iset * ib->maxpgf + ipgf], zetb = jb->zet[jset * jb->maxpgf + jpgf];
      const double zetp = zeta + zetb, f = zetb / zetp;
      const double *const ra = atom_positions + 3 * iatom, *const rab = rab_list + 3 * i;
      const double rab2 = rab[0] * rab[0] + rab[1] * rab[1] + rab[2] * rab[2];
      const double* const di = dh_inv + 9 * (level_list[i] - 1);
      const double* const dl0 = dh + 9 * (level_list[i] - 1);
      const int cell = (0 != ortho && 0 == grid_opencl_config.centred);
      /* radius of the covered points: radius + h about rp (centred), else CP2K's rules (as the CPU backend) */
      const double rmax = (0 != grid_opencl_config.centred ? (radius_list[i] + grid_sphere_spacing(dl0))
                           : (0 != cell ? grid_sphere_radius(grid_sphere_index(radius_list[i],
                                            fmin(dl0[0], fmin(dl0[4], dl0[8]))), fmin(dl0[0], fmin(dl0[4], dl0[8])))
                                        : grid_sphere_cutoff(radius_list[i], grid_sphere_spacing(dl0))));
      int* const ti = tint + GRID_OPENCL_NI * i;
      double* const td = tdbl + GRID_OPENCL_ND * i;
      double* const gt = geo + GRID_OPENCL_NG * i;
      double dh_max = 0.0;
      tl->lab[2 * i + 0] = la_max;
      tl->lab[2 * i + 1] = lb_max;
      ti[0] = la_max;
      ti[1] = ib->lmin[iset];
      ti[2] = lb_max;
      ti[3] = jb->lmin[jset];
      if (iatom <= jatom) { /* transposed block */
        ti[4] = block_offset + sgfb * ib->nsgf + sgfa;
        ti[5] = 1;
        ti[6] = ib->nsgf;
      }
      else {
        ti[4] = block_offset + sgfa * jb->nsgf + sgfb;
        ti[5] = jb->nsgf;
        ti[6] = 1;
      }
      ti[7] = ib->nsgf_set[iset];
      ti[8] = jb->nsgf_set[jset];
      ti[9] = sphi_offset[ikind] + sgfa * ib->maxco + ipgf * ncoset(la_max);
      ti[10] = ib->maxco;
      ti[11] = sphi_offset[jkind] + sgfb * jb->maxco + jpgf * ncoset(lb_max);
      ti[12] = jb->maxco;
      ti[13] = (iatom == jatom ? 1 : 0);
      ti[14] = level_list[i] - 1;
      for (k = 0; k < 3; ++k) {
        td[k] = ra[k];
        td[3 + k] = ra[k] + rab[k];
        td[6 + k] = ra[k] + f * rab[k];
        td[12 + k] = rab[k];
        td[15 + k] = dh[9 * (level_list[i] - 1) + 4 * k]; /* spacing along the axis (orthorhombic) */
      }
      td[9] = zeta;
      td[10] = zetb;
      td[11] = (iatom == jatom ? 1.0 : 2.0) * exp(-zeta * f * rab2);
      for (k = 0; k < 3; ++k) {
        const double s = td[6] * di[k] + td[7] * di[3 + k] + td[8] * di[6 + k];
        int* const bt = box + GRID_OPENCL_NB * i;
        gt[k] = s;
        if (0 != cell) { /* the cell holding rp (cubecenter), REF's cube bounds */
          const int c = (int)floor(s), kstart = (int)ceil(-1e-8 - rmax * di[4 * k]);
          bt[k] = c + kstart;
          bt[3 + k] = c + 1 - kstart;
          bt[6 + k] = c;
        }
        else {
          const double e = rmax * sqrt(di[k] * di[k] + di[3 + k] * di[3 + k] + di[6 + k] * di[6 + k]);
          bt[k] = (int)ceil(s - e);
          bt[3 + k] = (int)floor(s + e);
          bt[6 + k] = (0 != ortho ? (int)floor(s) : 0); /* orthorhombic: the cell of rp, for the distances */
        }
      }
      gt[3] = zetp;
      gt[4] = rmax * rmax;
      gt[6] = rmax;
      /* window: 1 within the radius, 0 at rmax (the margin of the centred model holds values below eps) */
      gt[7] = (0 != grid_opencl_config.window ? 1.0 / (rmax * rmax - radius_list[i] * radius_list[i]) : 0.0);
      for (k = 0; k < 3; ++k) { /* orthorhombic: offset of rp from its cell, distances are (u - c) h - offset (as REF) */
        const int* const bt = box + GRID_OPENCL_NB * i;
        gt[8 + k] = (0 != ortho ? (td[6 + k] - (double)bt[6 + k] * td[15 + k]) : 0.0);
      }
      /* Gaussian at most 2^(24-m) of its value at the radius: single precision errs below the truncation */
      gt[5] = LIBXS_MAX(radius_list[i] * radius_list[i] - (24 - grid_opencl_config.fp32) * log(2.0) / zetp, 0.0);

      /* pruning threshold: 2^-m of the eps that CP2K's radius implies (unit coefficients, see grid_opencl_eps) */
      gt[11] = (0 != ortho && 0 <= grid_opencl_config.prune
                  ? ldexp(grid_opencl_eps(la_max, lb_max, ra, td + 3, td + 6, zetp, exp(-zeta * f * rab2),
                            radius_list[i]), -grid_opencl_config.prune)
                  : 0.0);
      for (k = 0; k < 9; ++k) dh_max = fmax(dh_max, fabs(dh[9 * (level_list[i] - 1) + k]));
      if (2.0 * radius_list[i] < dh_max) gt[4] = 0.0; /* as CPU: skip a task narrower than the grid */
    }
    for (i = 0; i < ntasks; ++i) tl->lmax = imax(tl->lmax, imax(tl->lab[2 * i], tl->lab[2 * i + 1]));
    { /* tile lists in task order (deterministic sum): chunks of consecutive tasks count per tile, then fill at
       * offsets ordered by tile and chunk, i.e., by task (independent of the number of threads) */
#if defined(_OPENMP)
      const int nchunks = LIBXS_MAX(1, LIBXS_MIN(4 * omp_get_max_threads(), ntasks));
#else
      const int nchunks = 1;
#endif
      int* const cnt = (int*)grid_opencl_scratch(sizeof(int) * ((size_t)nchunks * ntiles + 1), 1 /*zero*/);
      double* const d2c = (double*)grid_opencl_scratch(
        sizeof(double) * 3 * (0 < maxtiles ? maxtiles : 1) * nchunks, 0);
      int pass;
      for (pass = 0; pass < 2; ++pass) {
        int ch;
        if (0 != pass) {
          int n = 0, t;
          for (t = 0; t < ntiles; ++t) {
            tile_start[t] = n;
            for (ch = 0; ch < nchunks; ++ch) {
              const int c = cnt[(size_t)ch * ntiles + t];
              cnt[(size_t)ch * ntiles + t] = n;
              n += c;
            }
          }
          tile_start[ntiles] = n;
          tile_task = (int*)grid_opencl_scratch(sizeof(int) * (0 < n ? n : 1), 0);
        }
#if defined(_OPENMP)
#  pragma omp parallel for schedule(dynamic)
#endif
        for (ch = 0; ch < nchunks; ++ch) {
          int* const pos = cnt + (size_t)ch * ntiles;
          double* const dc = d2c + (size_t)3 * (0 < maxtiles ? maxtiles : 1) * ch;
          const int i1 = (int)(((int64_t)ntasks * (ch + 1)) / nchunks);
          int ii;
          for (ii = (int)(((int64_t)ntasks * ch) / nchunks); ii < i1; ++ii) {
            const grid_opencl_level_t* const lv = &tl->levels[level_list[ii] - 1];
            const double* const dl = dh + 9 * (level_list[ii] - 1);
            const double* const gt = geo + GRID_OPENCL_NG * ii;
            const int* const bt = box + GRID_OPENCL_NB * ii;
            int j;
            if (0 < gt[4]) {
              const int cell = (0 != tl->ortho && 0 == grid_opencl_config.centred);
              const double lim = gt[6] + 1E-6 * fmin(fabs(dl[0]), fmin(fabs(dl[4]), fabs(dl[8]))); /* superset */
              const double lim2 = lim * lim;
              int t0, t1, t2;
              for (j = 0; j < 3; ++j) {
                grid_opencl_reach(bt[j], bt[3 + j], gt[j], cell, bt[6 + j], 0 != tl->ortho ? fabs(dl[4 * j]) : 0.0,
                  lv->npts[j], lv->per[j], lv->sh[j], tl->tile[j], lv->ntiles[j], dc + j * maxtiles);
              }
              for (t2 = 0; t2 < lv->ntiles[2]; ++t2) {
                const double z2 = dc[2 * maxtiles + t2];
                for (t1 = 0; t1 < lv->ntiles[1] && 0 <= z2 && z2 <= lim2; ++t1) {
                  const double y2 = dc[maxtiles + t1];
                  for (t0 = 0; t0 < lv->ntiles[0] && 0 <= y2 && z2 + y2 <= lim2; ++t0) {
                    const double x2 = dc[t0];
                    if (0 <= x2 && z2 + y2 + x2 <= lim2) {
                      const int t = lv->tile_base + (t2 * lv->ntiles[1] + t1) * lv->ntiles[0] + t0;
                      if (0 == pass) ++pos[t];
                      else { /* complement: all points of the tile are in the tail (single precision) */
                        const int tail = (0 <= grid_opencl_config.fp32 && 0 != tl->ortho && gt[5] <= z2 + y2 + x2);
                        tile_task[pos[t]++] = (0 == tail ? ii : ~ii);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      libxs_free(d2c);
      libxs_free(cnt);
    }
    level_task = (int*)grid_opencl_host_malloc(sizeof(int) * (0 < ntasks ? ntasks : 1), 0);
    seg_key = (int*)grid_opencl_host_malloc(sizeof(int) * 4 * (0 < ntasks ? ntasks : 1), 0);
    seg_start = (int*)grid_opencl_host_malloc(sizeof(int) * (ntasks + 1), 0);
    tl->level_start = (int*)calloc(nlevels + 1, sizeof(int));
    assert(NULL != tl->level_start);
    for (i = 0; i < ntasks; ++i) ++tl->level_start[level_list[i]];
    for (level = 0; level < nlevels; ++level) tl->level_start[level + 1] += tl->level_start[level];
    for (level = 0, k = 0; level < nlevels; ++level) {
      for (i = 0; i < ntasks; ++i) {
        if (level_list[i] - 1 == level) level_task[k++] = i;
      }
    }
    for (i = 0; i < ntasks; ++i) {
      seg_key[4 * i + 0] = block_num_list[i];
      seg_key[4 * i + 1] = iset_list[i];
      seg_key[4 * i + 2] = jset_list[i];
      seg_key[4 * i + 3] = i;
    }
    qsort(seg_key, ntasks, 4 * sizeof(int), grid_opencl_cmp);
    for (i = 0; i < ntasks; ++i) {
      if (0 == i || 0 != memcmp(seg_key + 4 * i, seg_key + 4 * (i - 1), 3 * sizeof(int))) seg_start[tl->nsegs++] = i;
    }
    for (i = 0; i < ntasks; ++i) seg_key[i] = seg_key[4 * i + 3]; /* tasks in segment order */
    seg_start[tl->nsegs] = ntasks;
    tl->seg_atoms = (int*)grid_opencl_host_malloc(sizeof(int) * 3 * (0 < tl->nsegs ? tl->nsegs : 1), 0);
    /* forces per atom and the virial */
    tl->fv = (double*)grid_opencl_host_malloc(sizeof(double) * (3 * (size_t)natoms + 9), 0);
    for (i = 0; i < tl->nsegs; ++i) {
      const int t = seg_key[seg_start[i]];
      tl->seg_atoms[3 * i + 0] = iatom_list[t] - 1;
      tl->seg_atoms[3 * i + 1] = jatom_list[t] - 1;
      tl->seg_atoms[3 * i + 2] = (iatom_list[t] == jatom_list[t] ? 1 : 0);
    }
    grid_opencl_check(libxstream_stream_create(&tl->stream, "GRID", LIBXSTREAM_STREAM_DEFAULT), "stream");
    grid_opencl_check(libxstream_stream_create(&tl->copy, "GRID", LIBXSTREAM_STREAM_DEFAULT), "stream");
    tl->event = (libxstream_event_t**)malloc(sizeof(libxstream_event_t*) * (nlevels + 1));
    assert(NULL != tl->event);
    for (level = 0; level <= nlevels; ++level) grid_opencl_check(libxstream_event_create(&tl->event[level]), "event");
    tl->level_task_dev = (int*)grid_opencl_upload(tl->stream, level_task, sizeof(int) * ntasks);
    tl->seg_start_dev = (int*)grid_opencl_upload(tl->stream, seg_start, sizeof(int) * (tl->nsegs + 1));
    tl->seg_task_dev = (int*)grid_opencl_upload(tl->stream, seg_key, sizeof(int) * ntasks);
    tl->fv_dev = grid_opencl_malloc(sizeof(double) * 24 * (0 < tl->nsegs ? tl->nsegs : 1));
    { /* segments of each atom in ascending order, as the host summed them */
      int* const atom_start = (int*)grid_opencl_host_malloc(sizeof(int) * (natoms + 1), 1 /*zero*/);
      int *atom_seg = NULL, a;
      for (i = 0; i < tl->nsegs; ++i) {
        ++atom_start[tl->seg_atoms[3 * i + 0] + 1];
        if (0 == tl->seg_atoms[3 * i + 2]) ++atom_start[tl->seg_atoms[3 * i + 1] + 1];
      }
      for (a = 0; a < natoms; ++a) atom_start[a + 1] += atom_start[a];
      atom_seg = (int*)grid_opencl_host_malloc(sizeof(int) * atom_start[natoms], 0);
      { int* const pos = (int*)grid_opencl_scratch(sizeof(int) * (0 < natoms ? natoms : 1), 0);
        memcpy(pos, atom_start, sizeof(int) * natoms);
        for (i = 0; i < tl->nsegs; ++i) {
          atom_seg[pos[tl->seg_atoms[3 * i + 0]]++] = i;
          if (0 == tl->seg_atoms[3 * i + 2]) atom_seg[pos[tl->seg_atoms[3 * i + 1]]++] = i;
        }
        libxs_free(pos);
      }
      tl->atom_start_dev = (int*)grid_opencl_upload(tl->stream, atom_start, sizeof(int) * (natoms + 1));
      tl->atom_seg_dev = (int*)grid_opencl_upload(tl->stream, atom_seg, sizeof(int) * atom_start[natoms]);
      tl->seg_atoms_dev = (int*)grid_opencl_upload(tl->stream, tl->seg_atoms, sizeof(int) * 3 * tl->nsegs);
      tl->fvat_dev = (double*)grid_opencl_malloc(sizeof(double) * (3 * (size_t)natoms + 9));
      /* the host lists are freed right away */
      grid_opencl_check(libxstream_stream_sync(tl->stream), "synchronization");
      grid_opencl_host_free(atom_seg);
      grid_opencl_host_free(atom_start);
    }
    tl->queue_dev = grid_opencl_malloc(sizeof(int));
    /* dh per level for the per-task kernels */
    ldh = (double*)grid_opencl_host_malloc(sizeof(double) * 16 * (0 < nlevels ? nlevels : 1), 0);
    hoff = (int*)grid_opencl_host_malloc(sizeof(int) * (0 < ntasks ? ntasks : 1), 0);
    gofs = (int*)grid_opencl_host_malloc(sizeof(int) * (0 < ntasks ? ntasks : 1), 0);
    for (level = 0; level < nlevels; ++level) memcpy(ldh + 16 * level, tl->levels[level].dh, sizeof(double) * 16);
    tl->ldh_dev = (double*)grid_opencl_upload(tl->stream, ldh, sizeof(double) * 16 * nlevels);
    for (i = 0; i < ntasks; ++i) { /* offsets of the primitive hab per task */
      hoff[i] = (int)tl->nhab;
      tl->nhab += (size_t)ncoset(tl->lab[2 * i]) * ncoset(tl->lab[2 * i + 1]);
    }
    tl->hoff_dev = (int*)grid_opencl_upload(tl->stream, hoff, sizeof(int) * ntasks);
    { /* offsets of the Gaussian tables */
      size_t ngauss = 0;
      for (i = 0; i < ntasks; ++i) {
        const int* const bt = box + GRID_OPENCL_NB * i;
        gofs[i] = (int)ngauss;
        if (0 != tl->ortho) ngauss += (size_t)(bt[3] - bt[0] + 1) + (bt[4] - bt[1] + 1) + (bt[5] - bt[2] + 1);
      }
      tl->gofs_dev = (int*)grid_opencl_upload(tl->stream, gofs, sizeof(int) * ntasks);
      tl->gauss_dev = grid_opencl_malloc(sizeof(double) * (0 < ngauss ? ngauss : 1));
    }
    tl->tint_dev = (int*)grid_opencl_upload(tl->stream, tint, sizeof(int) * GRID_OPENCL_NI * ntasks);
    tl->tdbl_dev = (double*)grid_opencl_upload(tl->stream, tdbl, sizeof(double) * GRID_OPENCL_ND * ntasks);
    tl->geo_dev = (double*)grid_opencl_upload(tl->stream, geo, sizeof(double) * GRID_OPENCL_NG * ntasks);
    tl->box_dev = (int*)grid_opencl_upload(tl->stream, box, sizeof(int) * GRID_OPENCL_NB * ntasks);
    tl->sphi_dev = (double*)grid_opencl_upload(tl->stream, sphi, sizeof(double) * nsphi);
    { /* tile lists packed: per tile the gaps of the entries (ascending), the first as is */
      const int npairs = tile_start[ntiles];
      unsigned int* const gaps = (unsigned int*)grid_opencl_scratch(sizeof(unsigned int) * npairs, 0);
      size_t nwords = 0;
      int maxbits = 1, t;
      while (0 != ((2u * (unsigned int)ntasks + 1u) >> maxbits)) ++maxbits;
#if defined(_OPENMP)
#     pragma omp parallel for private(k) schedule(dynamic, 64)
#endif
      for (t = 0; t < ntiles; ++t) {
        unsigned int prev = 0;
        for (k = tile_start[t]; k < tile_start[t + 1]; ++k) {
          const unsigned int v = grid_opencl_entry(tile_task[k]);
          gaps[k] = v - prev;
          prev = v;
        }
      }
      if (0 < npairs) {
        tile_packed = (uint64_t*)grid_opencl_host_malloc(
          sizeof(uint64_t) * libxs_vpack_bound((size_t)npairs, maxbits), 0);
        nwords = libxs_vpack(tile_packed, gaps, LIBXS_DATATYPE_U32, (size_t)npairs, maxbits, 1 /*level*/);
        assert(0 < nwords && 8 == ((const unsigned char*)tile_packed)[0]);
      }
      tl->tile_nhead = (1 + (npairs + 7) / 8 + 7) / 8; /* header words: a byte of the group size, a width per group */
      tl->tile_pack_dev = (uint64_t*)grid_opencl_upload(tl->stream, tile_packed, sizeof(uint64_t) * nwords);
      if (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity) {
        fprintf(stderr, "INFO GRID/OpenCL: tile lists of %i entries packed into %.1f MB (%.1f MB as 32-bit)\n", npairs,
          8.0 * nwords / 1E6, 4.0 * npairs / 1E6);
      }
      libxs_free(gaps);
    }
    { /* units: chunks of the tile lists such that each level fills the device (coarse levels have few tiles) */
      const int target = 4 * grid_opencl_config.slots * grid_opencl_config.nunits;
      int *unit_tile = NULL, *unit_start = NULL, *unit_slot = NULL, *red_tile = NULL, *red_slot = NULL, *red_n = NULL;
      int *unit_prev = NULL, nunit = 0, nred = 0, nslot = 0, pass, t;
      uint64_t* unit_pos = NULL;
      for (pass = 0; pass < 2; ++pass) {
        size_t group = 0; /* groups passed (positions: units start in ascending order) */
        uint64_t bitpos = 0;
        nunit = nred = nslot = 0;
        for (level = 0; level < nlevels; ++level) {
          grid_opencl_level_t* const lv = &tl->levels[level];
          const int nt = lv->ntiles[0] * lv->ntiles[1] * lv->ntiles[2];
          const int npairs = tile_start[lv->tile_base + nt] - tile_start[lv->tile_base];
          const int chunk = imax(32, (npairs + target - 1) / target);
          if (0 != pass) {
            lv->unit_base = nunit;
            lv->red_base = nred;
          }
          for (t = 0; t < nt; ++t) {
            const int b = tile_start[lv->tile_base + t], n = tile_start[lv->tile_base + t + 1] - b;
            const int nch = imax(1, (n + chunk - 1) / chunk);
            int c;
            if (1 < nch && 0 != pass) {
              red_tile[nred] = t;
              red_slot[nred] = nslot;
              red_n[nred] = nch;
            }
            for (c = 0; c < nch; ++c, ++nunit) {
              if (0 != pass) {
                const int s = b + (int)(((int64_t)n * c) / nch);
                for (; group < (size_t)s / 8; ++group) bitpos += ((const unsigned char*)tile_packed)[1 + group];
                unit_tile[nunit] = t;
                unit_start[nunit] = s;
                unit_slot[nunit] = (1 < nch ? (nslot + c) : -1);
                unit_pos[nunit] = bitpos;
                unit_prev[nunit] = (b < s ? (int)grid_opencl_entry(tile_task[s - 1]) : 0);
              }
            }
            if (1 < nch) {
              ++nred;
              nslot += nch;
            }
          }
          if (0 != pass) {
            lv->nunits = nunit - lv->unit_base;
            lv->nred = nred - lv->red_base;
          }
        }
        if (0 == pass) {
          unit_tile = (int*)grid_opencl_host_malloc(sizeof(int) * (nunit + 1), 0);
          unit_start = (int*)grid_opencl_host_malloc(sizeof(int) * (nunit + 1), 0);
          unit_slot = (int*)grid_opencl_host_malloc(sizeof(int) * (nunit + 1), 0);
          unit_pos = (uint64_t*)grid_opencl_host_malloc(sizeof(uint64_t) * (nunit + 1), 0);
          unit_prev = (int*)grid_opencl_host_malloc(sizeof(int) * (nunit + 1), 0);
          red_tile = (int*)grid_opencl_host_malloc(sizeof(int) * (nred + 1), 0);
          red_slot = (int*)grid_opencl_host_malloc(sizeof(int) * (nred + 1), 0);
          red_n = (int*)grid_opencl_host_malloc(sizeof(int) * (nred + 1), 0);
        }
      }
      unit_start[nunit] = tile_start[ntiles];
      tl->unit_tile_dev = (int*)grid_opencl_upload(tl->stream, unit_tile, sizeof(int) * nunit);
      tl->unit_start_dev = (int*)grid_opencl_upload(tl->stream, unit_start, sizeof(int) * (nunit + 1));
      tl->unit_slot_dev = (int*)grid_opencl_upload(tl->stream, unit_slot, sizeof(int) * nunit);
      tl->unit_pos_dev = (uint64_t*)grid_opencl_upload(tl->stream, unit_pos, sizeof(uint64_t) * nunit);
      tl->unit_prev_dev = (int*)grid_opencl_upload(tl->stream, unit_prev, sizeof(int) * nunit);
      tl->red_tile_dev = (int*)grid_opencl_upload(tl->stream, red_tile, sizeof(int) * nred);
      tl->red_slot_dev = (int*)grid_opencl_upload(tl->stream, red_slot, sizeof(int) * nred);
      tl->red_n_dev = (int*)grid_opencl_upload(tl->stream, red_n, sizeof(int) * nred);
      tl->partial_dev = (double*)grid_opencl_malloc(
        sizeof(double) * tl->tile[0] * tl->tile[1] * tl->tile[2] * (0 < nslot ? (size_t)nslot : 1));
      /* all uploads are done before the host arrays are freed */
      grid_opencl_check(libxstream_stream_sync(tl->stream), "synchronization");
      grid_opencl_host_free(unit_tile);
      grid_opencl_host_free(unit_start);
      grid_opencl_host_free(unit_slot);
      grid_opencl_host_free(unit_pos);
      grid_opencl_host_free(unit_prev);
      grid_opencl_host_free(red_tile);
      grid_opencl_host_free(red_slot);
      grid_opencl_host_free(red_n);
    }
  }
  grid_opencl_host_free(tint);
  grid_opencl_host_free(box);
  grid_opencl_host_free(tdbl);
  grid_opencl_host_free(geo);
  grid_opencl_host_free(sphi);
  libxs_free(sphi_offset);
  libxs_free(tile_start);
  libxs_free(tile_task);
  grid_opencl_host_free(tile_packed);
  libxs_free(d2);
  grid_opencl_host_free(level_task);
  grid_opencl_host_free(seg_key);
  grid_opencl_host_free(seg_start);
  grid_opencl_host_free(hoff);
  grid_opencl_host_free(gofs);
  grid_opencl_host_free(ldh);
  *ptr = (grid_gpu_task_list*)tl;
}


void grid_gpu_free_task_list(grid_gpu_task_list* ptr)
{
  grid_opencl_task_list_t* const tl = (grid_opencl_task_list_t*)ptr;
  if (NULL != tl) {
    grid_cpu_free_task_list(tl->cpu);
    if (NULL != tl->stream) {
      int level;
      grid_opencl_check(libxstream_stream_sync(tl->stream), "synchronization");
      grid_opencl_free(tl->tint_dev);
      grid_opencl_free(tl->tdbl_dev);
      grid_opencl_free(tl->geo_dev);
      grid_opencl_free(tl->box_dev);
      grid_opencl_free(tl->sphi_dev);
      grid_opencl_free(tl->tile_pack_dev);
      grid_opencl_free(tl->unit_pos_dev);
      grid_opencl_free(tl->unit_prev_dev);
      grid_opencl_free(tl->unit_tile_dev);
      grid_opencl_free(tl->unit_start_dev);
      grid_opencl_free(tl->unit_slot_dev);
      grid_opencl_free(tl->red_tile_dev);
      grid_opencl_free(tl->red_slot_dev);
      grid_opencl_free(tl->red_n_dev);
      grid_opencl_free(tl->partial_dev);
      { int i;
        for (i = 0; i < tl->ncinfo; ++i) grid_opencl_free(tl->cinfo_dev[i]);
      }
      grid_opencl_free(tl->level_task_dev);
      grid_opencl_free(tl->seg_start_dev);
      grid_opencl_free(tl->seg_task_dev);
      grid_opencl_free(tl->fv_dev);
      grid_opencl_free(tl->atom_start_dev);
      grid_opencl_free(tl->atom_seg_dev);
      grid_opencl_free(tl->seg_atoms_dev);
      grid_opencl_free(tl->fvat_dev);
      grid_opencl_free(tl->queue_dev);
      grid_opencl_free(tl->hoff_dev);
      grid_opencl_free(tl->gofs_dev);
      grid_opencl_free(tl->gauss_dev);
      grid_opencl_free(tl->ldh_dev);
      grid_opencl_free(tl->hab_task_dev);
      grid_opencl_free(tl->fv_task_dev);
      grid_opencl_free(tl->coef_dev);
      grid_opencl_check(libxstream_stream_sync(tl->copy), "synchronization");
      for (level = 0; level <= tl->nlevels; ++level) {
        grid_opencl_check(libxstream_event_destroy(tl->event[level]), "event");
      }
      free(tl->event);
      grid_opencl_check(libxstream_stream_destroy(tl->copy), "stream");
      grid_opencl_check(libxstream_stream_destroy(tl->stream), "stream");
    }
    free(tl->lab);
    grid_opencl_host_free(tl->cinfo);
    free(tl->level_start);
    grid_opencl_host_free(tl->seg_atoms);
    grid_opencl_host_free(tl->fv);
    free(tl->levels);
    free(tl);
  }
}


void grid_gpu_collocate_task_list(const grid_gpu_task_list* ptr, const enum grid_func func, const int nlevels,
  const offload_buffer* pab_blocks, offload_buffer** grids)
{
  grid_opencl_task_list_t* const tl = (grid_opencl_task_list_t*)ptr;
  const grid_opencl_kernels_t* const kernels = (0 == tl->delegate ? grid_opencl_kernels(func, tl->ortho, tl->lmax, tl->tile)
                                                                   : NULL);
  assert(NULL != tl && tl->nlevels == nlevels);
  if (NULL != kernels && NULL != pab_blocks->device_buffer) {
    const prepare_ldiffs ld = prepare_get_ldiffs(func);
    libxstream_stream_t* const stream = tl->stream;
    const size_t local[3] = {1, (size_t)tl->tile[1], (size_t)tl->tile[2]};
    const cl_int ntasks = tl->ntasks;
    size_t ncoef = 0, global[3];
    cl_int pab_offset = 0, grid_offset = 0, n[3];
    int result = EXIT_SUCCESS, i, level;
    int* cinfo_dev;
    offload_activate_chosen_device();
    /* pruning: per degree the sum of |C_xyz| and its product with the peak of r^n exp(-zetp r^2) */
    const int extra = (0 != tl->ortho && 0 <= grid_opencl_config.prune ? 2 : 0);
    cinfo_dev = grid_opencl_cinfo(tl, (int)func, ld.la_max_diff + ld.lb_max_diff, 1, extra, &ncoef);
    if (tl->ncoef < ncoef || NULL == tl->coef_dev) {
      if (NULL != tl->coef_dev) {
        result |= libxstream_stream_sync(tl->stream);
        grid_opencl_free(tl->coef_dev);
      }
      tl->coef_dev = grid_opencl_malloc(sizeof(double) * (0 < ncoef ? ncoef : 1));
      tl->ncoef = ncoef;
    }
    if (pab_blocks->host_buffer != pab_blocks->device_buffer) {
      result |= libxstream_mem_copy_h2d(
        pab_blocks->host_buffer, pab_blocks->device_buffer, pab_blocks->size, tl->stream);
    }
    result |= grid_opencl_gauss(tl, kernels);
    if (0 < ntasks) {
      result |= clSetKernelArg(kernels->first, 0, sizeof(cl_int), &ntasks);
      result |= grid_opencl_arg(kernels->first, 1, pab_blocks->device_buffer, &pab_offset);
      result |= clSetKernelArg(kernels->first, 2, sizeof(cl_int), &pab_offset);
      result |= grid_opencl_arg(kernels->first, 3, tl->sphi_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 4, tl->tint_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 5, tl->tdbl_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 6, cinfo_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 7, tl->coef_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 8, tl->ldh_dev, NULL);
      global[0] = (size_t)ntasks;
      result |= libxstream_opencl_launch_work(stream, kernels->first, 1, NULL, global, NULL, 0, NULL, NULL, 0, 0);
    }
    for (level = 0; level < nlevels; ++level) { /* fine (large) levels first: the last download is the smallest */
      const grid_opencl_level_t* const lv = &tl->levels[level];
      for (i = 0; i < 3; ++i) n[i] = lv->npts[i];
      global[0] = (size_t)lv->nunits; /* a work-group per unit (chunk of a tile), a work-item per row */
      global[1] = local[1];
      global[2] = local[2];
      result |= clSetKernelArg(kernels->second, 0, sizeof(cl_int), &n[0]);
      result |= clSetKernelArg(kernels->second, 1, sizeof(cl_int), &n[1]);
      result |= clSetKernelArg(kernels->second, 2, sizeof(cl_int), &n[2]);
      result |= clSetKernelArg(kernels->second, 3, sizeof(cl_double16), lv->dh);
      result |= clSetKernelArg(kernels->second, 4, sizeof(cl_double16), lv->dhi);
      result |= clSetKernelArg(kernels->second, 5, sizeof(cl_int), &lv->unit_base);
      result |= grid_opencl_arg(kernels->second, 6, tl->unit_tile_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 7, tl->unit_start_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 8, tl->unit_slot_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 9, tl->tile_pack_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 10, tl->geo_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 11, tl->box_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 12, cinfo_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 13, tl->coef_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 14, grids[level]->device_buffer, &grid_offset);
      result |= clSetKernelArg(kernels->second, 15, sizeof(cl_int), &grid_offset);
      result |= grid_opencl_arg(kernels->second, 16, tl->gauss_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 17, tl->gofs_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 18, tl->partial_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 19, tl->unit_pos_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 20, tl->unit_prev_dev, NULL);
      result |= clSetKernelArg(kernels->second, 21, sizeof(cl_int), &tl->tile_nhead);
      result |= clSetKernelArg(kernels->second, 22, sizeof(cl_int4), lv->per);
      result |= clSetKernelArg(kernels->second, 23, sizeof(cl_int4), lv->sh);
      if (0 < global[0]) {
        result |= libxstream_opencl_launch_work(stream, kernels->second, 3, NULL, global, local, 0, NULL, NULL, 0, 0);
      }
      if (0 < lv->nred) { /* tiles of several chunks: partial tiles summed in chunk order */
        global[0] = (size_t)lv->nred;
        result |= clSetKernelArg(kernels->third, 0, sizeof(cl_int), &n[0]);
        result |= clSetKernelArg(kernels->third, 1, sizeof(cl_int), &n[1]);
        result |= clSetKernelArg(kernels->third, 2, sizeof(cl_int), &n[2]);
        result |= clSetKernelArg(kernels->third, 3, sizeof(cl_int), &lv->red_base);
        result |= grid_opencl_arg(kernels->third, 4, tl->red_tile_dev, NULL);
        result |= grid_opencl_arg(kernels->third, 5, tl->red_slot_dev, NULL);
        result |= grid_opencl_arg(kernels->third, 6, tl->red_n_dev, NULL);
        result |= grid_opencl_arg(kernels->third, 7, tl->partial_dev, NULL);
        result |= grid_opencl_arg(kernels->third, 8, grids[level]->device_buffer, &grid_offset);
        result |= clSetKernelArg(kernels->third, 9, sizeof(cl_int), &grid_offset);
        result |= libxstream_opencl_launch_work(stream, kernels->third, 3, NULL, global, local, 0, NULL, NULL, 0, 0);
      }
      if (grids[level]->host_buffer != grids[level]->device_buffer) { /* goes back while the next level computes */
        result |= libxstream_event_record(tl->event[level], tl->stream);
        result |= libxstream_stream_wait_event(tl->copy, tl->event[level]);
        result |= libxstream_mem_copy_d2h(grids[level]->device_buffer, grids[level]->host_buffer,
          sizeof(double) * (size_t)n[0] * n[1] * n[2], tl->copy);
      }
    }
    result |= libxstream_stream_sync(tl->stream);
    result |= libxstream_stream_sync(tl->copy);
    if (EXIT_SUCCESS != result) {
      fprintf(stderr, "ERROR GRID/OpenCL: collocation failed\n");
      abort();
    }
  }
  else if (NULL != tl->cpu) {
    grid_cpu_collocate_task_list(tl->cpu, func, nlevels, pab_blocks, grids);
  }
  else {
    fprintf(stderr, "ERROR GRID/OpenCL: no kernels or device buffers for collocation\n");
    abort();
  }
}


void grid_gpu_integrate_task_list(const grid_gpu_task_list* ptr, const bool compute_tau, const int nlevels,
  const offload_buffer* pab_blocks, const offload_buffer** grids, offload_buffer* hab_blocks, double* forces,
  double* virial)
{
  grid_opencl_task_list_t* const tl = (grid_opencl_task_list_t*)ptr;
  const int flags = (NULL != forces ? 1 : 0) | (NULL != virial ? 2 : 0) | (compute_tau ? 4 : 0);
  const grid_opencl_kernels_t* const kernels = (0 == tl->delegate ? grid_opencl_kernels(-1 - flags, tl->ortho, tl->lmax, tl->tile)
                                                                   : NULL);
  assert(NULL != tl && tl->nlevels == nlevels && NULL != hab_blocks);
  if (NULL != kernels && NULL != hab_blocks->device_buffer && (NULL == pab_blocks || NULL != pab_blocks->device_buffer)) {
    const process_ldiffs ld = process_get_ldiffs(NULL != forces, NULL != virial, compute_tau);
    libxstream_stream_t* const stream = tl->stream;
    const size_t local = (size_t)kernels->engine;
    const cl_int ntasks = tl->ntasks, nsegs = tl->nsegs;
    const void* const pab = (NULL != pab_blocks ? (const void*)pab_blocks->device_buffer : (const void*)tl->sphi_dev);
    const int nsets = (0 != grid_opencl_config.window && 0 != flags % 4 ? 2 : 1); /* window: moments of w' too */
    const int pab_copy = (NULL != pab_blocks && 0 != flags % 4 && pab_blocks->host_buffer != pab_blocks->device_buffer);
    size_t ncoef = 0, global;
    cl_int pab_offset = 0, hab_offset = 0, grid_offset = 0, n[3];
    int result = EXIT_SUCCESS, i, level;
    int* cinfo_dev;
    offload_activate_chosen_device();
    cinfo_dev = grid_opencl_cinfo(tl, -1 - flags, ld.la_max_diff + ld.lb_max_diff, nsets, 0, &ncoef);
    if (tl->ncoef < ncoef || NULL == tl->coef_dev) {
      if (NULL != tl->coef_dev) {
        result |= libxstream_stream_sync(tl->stream);
        grid_opencl_free(tl->coef_dev);
      }
      tl->coef_dev = grid_opencl_malloc(sizeof(double) * (0 < ncoef ? ncoef : 1));
      tl->ncoef = ncoef;
    }
    for (level = nlevels - 1; 0 <= level; --level) { /* coarse (small) levels first: their engines start early */
      const grid_opencl_level_t* const lv = &tl->levels[level];
      if (grids[level]->host_buffer != grids[level]->device_buffer) {
        result |= libxstream_mem_copy_h2d(grids[level]->host_buffer, grids[level]->device_buffer,
          sizeof(double) * (size_t)lv->npts[0] * lv->npts[1] * lv->npts[2], tl->copy);
        result |= libxstream_event_record(tl->event[level], tl->copy);
      }
    }
    if (0 != pab_copy) { /* needed by the task kernel only (after the engines) */
      result |= libxstream_mem_copy_h2d(pab_blocks->host_buffer, pab_blocks->device_buffer, pab_blocks->size, tl->copy);
      result |= libxstream_event_record(tl->event[nlevels], tl->copy);
    }
    result |= grid_opencl_gauss(tl, kernels);
    for (level = nlevels - 1; 0 <= level; --level) { /* the order of uploads: the engines of a level wait for its grid */
      const grid_opencl_level_t* const lv = &tl->levels[level];
      const cl_int task_base = tl->level_start[level], nlevel = tl->level_start[level + 1] - task_base;
      const int nengines = imin(grid_opencl_config.slots * grid_opencl_config.nunits, nlevel);
      for (i = 0; i < 3; ++i) n[i] = lv->npts[i];
      result |= clSetKernelArg(kernels->first, 0, sizeof(cl_int), &n[0]);
      result |= clSetKernelArg(kernels->first, 1, sizeof(cl_int), &n[1]);
      result |= clSetKernelArg(kernels->first, 2, sizeof(cl_int), &n[2]);
      result |= clSetKernelArg(kernels->first, 3, sizeof(cl_double16), lv->dh);
      result |= clSetKernelArg(kernels->first, 4, sizeof(cl_double16), lv->dhi);
      result |= clSetKernelArg(kernels->first, 5, sizeof(cl_int), &task_base);
      result |= clSetKernelArg(kernels->first, 6, sizeof(cl_int), &nlevel);
      result |= grid_opencl_arg(kernels->first, 7, tl->level_task_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 8, tl->geo_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 9, tl->box_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 10, cinfo_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 11, grids[level]->device_buffer, &grid_offset);
      result |= clSetKernelArg(kernels->first, 12, sizeof(cl_int), &grid_offset);
      result |= grid_opencl_arg(kernels->first, 13, tl->coef_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 14, tl->queue_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 15, tl->gauss_dev, NULL);
      result |= grid_opencl_arg(kernels->first, 16, tl->gofs_dev, NULL);
      result |= clSetKernelArg(kernels->first, 17, sizeof(cl_int4), lv->per);
      result |= clSetKernelArg(kernels->first, 18, sizeof(cl_int4), lv->sh);
      global = (size_t)nengines * local; /* persistent engines: the queue distributes the tasks */
      if (grids[level]->host_buffer != grids[level]->device_buffer) {
        result |= libxstream_stream_wait_event(tl->stream, tl->event[level]);
      }
      if (0 < global) {
        result |= libxstream_mem_zero(tl->queue_dev, 0, sizeof(int), tl->stream);
        result |= libxstream_opencl_launch_work(stream, kernels->first, 1, NULL, &global, &local, 0, NULL, NULL, 0, 0);
      }
    }
    if (NULL == tl->hab_task_dev) tl->hab_task_dev = grid_opencl_malloc(sizeof(double) * (0 < tl->nhab ? tl->nhab : 1));
    if (NULL == tl->fv_task_dev && 0 != flags % 4) {
      tl->fv_task_dev = grid_opencl_malloc(sizeof(double) * 24 * (0 < ntasks ? ntasks : 1));
    }
    if (0 < hab_blocks->size) result |= libxstream_mem_zero(hab_blocks->device_buffer, 0, hab_blocks->size, tl->stream);
    if (0 < ntasks) {
      const void* const fv_task = (NULL != tl->fv_task_dev ? (const void*)tl->fv_task_dev : (const void*)tl->hab_task_dev);
      result |= clSetKernelArg(kernels->second, 0, sizeof(cl_int), &ntasks);
      result |= grid_opencl_arg(kernels->second, 1, pab, &pab_offset);
      result |= clSetKernelArg(kernels->second, 2, sizeof(cl_int), &pab_offset);
      result |= grid_opencl_arg(kernels->second, 3, tl->sphi_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 4, tl->tint_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 5, tl->tdbl_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 6, cinfo_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 7, tl->coef_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 8, tl->hoff_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 9, tl->hab_task_dev, NULL);
      result |= grid_opencl_arg(kernels->second, 10, fv_task, NULL);
      result |= grid_opencl_arg(kernels->second, 11, tl->ldh_dev, NULL);
      global = (size_t)ntasks;
      if (0 != pab_copy) result |= libxstream_stream_wait_event(tl->stream, tl->event[nlevels]);
      result |= libxstream_opencl_launch_work(stream, kernels->second, 1, NULL, &global, NULL, 0, NULL, NULL, 0, 0);
      result |= clSetKernelArg(kernels->third, 0, sizeof(cl_int), &nsegs);
      result |= grid_opencl_arg(kernels->third, 1, tl->seg_start_dev, NULL);
      result |= grid_opencl_arg(kernels->third, 2, tl->seg_task_dev, NULL);
      result |= grid_opencl_arg(kernels->third, 3, tl->sphi_dev, NULL);
      result |= grid_opencl_arg(kernels->third, 4, tl->tint_dev, NULL);
      result |= grid_opencl_arg(kernels->third, 5, tl->hoff_dev, NULL);
      result |= grid_opencl_arg(kernels->third, 6, tl->hab_task_dev, NULL);
      result |= grid_opencl_arg(kernels->third, 7, fv_task, NULL);
      result |= grid_opencl_arg(kernels->third, 8, hab_blocks->device_buffer, &hab_offset);
      result |= clSetKernelArg(kernels->third, 9, sizeof(cl_int), &hab_offset);
      result |= grid_opencl_arg(kernels->third, 10, tl->fv_dev, NULL);
      global = (size_t)nsegs;
      result |= libxstream_opencl_launch_work(stream, kernels->third, 1, NULL, &global, NULL, 0, NULL, NULL, 0, 0);
    }
    if (0 < hab_blocks->size && hab_blocks->host_buffer != hab_blocks->device_buffer) { /* while forces are summed */
      result |= libxstream_event_record(tl->event[nlevels], tl->stream);
      result |= libxstream_stream_wait_event(tl->copy, tl->event[nlevels]);
      result |= libxstream_mem_copy_d2h(hab_blocks->device_buffer, hab_blocks->host_buffer, hab_blocks->size, tl->copy);
    }
    if (0 < ntasks && 0 != flags % 4) { /* forces per atom and the virial on the device: 3 natoms + 9 values come back */
      const cl_int natoms = tl->natoms;
      result |= clSetKernelArg(kernels->fourth, 0, sizeof(cl_int), &natoms);
      result |= clSetKernelArg(kernels->fourth, 1, sizeof(cl_int), &nsegs);
      result |= grid_opencl_arg(kernels->fourth, 2, tl->atom_start_dev, NULL);
      result |= grid_opencl_arg(kernels->fourth, 3, tl->atom_seg_dev, NULL);
      result |= grid_opencl_arg(kernels->fourth, 4, tl->seg_atoms_dev, NULL);
      result |= grid_opencl_arg(kernels->fourth, 5, tl->fv_dev, NULL);
      result |= grid_opencl_arg(kernels->fourth, 6, tl->fvat_dev, NULL);
      global = (size_t)natoms + 9;
      result |= libxstream_opencl_launch_work(stream, kernels->fourth, 1, NULL, &global, NULL, 0, NULL, NULL, 0, 0);
      result |= libxstream_mem_copy_d2h(
        tl->fvat_dev, tl->fv, sizeof(double) * (3 * (size_t)tl->natoms + 9), tl->stream);
    }
    result |= libxstream_stream_sync(tl->stream);
    result |= libxstream_stream_sync(tl->copy);
    if (EXIT_SUCCESS != result) {
      fprintf(stderr, "ERROR GRID/OpenCL: integration failed\n");
      abort();
    }
    if (NULL != forces) memcpy(forces, tl->fv, sizeof(double) * 3 * tl->natoms); /* summed in segment order */
    if (NULL != virial) memcpy(virial, tl->fv + 3 * tl->natoms, sizeof(double) * 9);
  }
  else if (NULL != tl->cpu) {
    grid_cpu_integrate_task_list(tl->cpu, compute_tau, tl->natoms, nlevels, pab_blocks, grids, hab_blocks,
      (double(*)[3])forces, (double(*)[3])virial);
  }
  else {
    fprintf(stderr, "ERROR GRID/OpenCL: no kernels or device buffers for integration\n");
    abort();
  }
}
