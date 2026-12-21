/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Ray casting of NURBS surfaces (Bezier patches): one work-item per pixel finds its
 * nearest intersection by Newton iteration, starting from candidates (sub-patches)
 * binned into screen tiles by their projected control points. */
#include "raycasting.h"
#include <raycasting_kernels.h>
#include <libxs/libxs_timer.h>
#include <libxs/libxs_mhd.h>
#include <libxs/libxs_reg.h>
#include <libxs/libxs_str.h>
#include <libxstream/libxstream_opencl.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
# include <unistd.h>
# define RAYCASTING_ISATTY(FILE) isatty(fileno(FILE))
#else
# define RAYCASTING_ISATTY(FILE) 0
#endif

#if !defined(OPENCL_KERNELS_SOURCE_RAYCASTING)
# error "OpenCL kernel code not found (raycasting_kernels.h)!"
#endif
/* pixels per side of a screen tile (binning) */
#if !defined(RAYCASTING_TILE)
# define RAYCASTING_TILE 16
#endif
/* channels per pixel (RGBA) */
#define RAYCASTING_RGBA 4
/* meshes at once (RAYCASTING_MESH): multiples of the patches' memory */
#define RAYCASTING_NMESHES 8
/* versions of the kernel per frame (RAYCASTING_VERSIONS) */
#if !defined(RAYCASTING_NVERSIONS)
# define RAYCASTING_NVERSIONS 16
#endif


typedef struct raycasting_device_t {
  void *points, *patches, *materials, *domain, *patch, *nets, *first, *depth, *bounds, *offset, *items, *frame, *image;
  void *info, *versions;
  void *hit, *cand; /* state of a pixel between versions: (u, v) of its root and their kind, and its candidate */
  void *curves, *tcurve, *titems, *trim, *tmap; /* trimming */
  void *box, *bvhtree, *bvhqbox, *bvhitems; /* trees of bounding volumes (packed) */
  void *tasks, *results, *counters, *tbits, *winner; /* queued certification (capacity tasks) */
  void* layers; /* roots in order per pixel (RAYCASTING_ROOTS) */
  void *corner, *attribs; /* corner attributes of the patches (normals, colors) */
  void *mvertex, *mtri, *mtree, *mqbox, *mitems, *shells; /* shells (solver 3) */
  float eps; /* shells: distance of a triangle to the ray, at most */
  int mroot; /* shells: root of the mesh's tree (negative: none) */
  size_t maxitems;
  size_t nbytes; /* scene and candidates as uploaded (raycasting_put) */
  int capacity;
} raycasting_device_t;

/* A version of the kernel: solver (negative: shading only), and degrees (zero: any up to maxdeg). */
typedef struct raycasting_key_t {
  int solver, pu, pv, maxdeg, trimmed, nroots;
} raycasting_key_t;

typedef struct raycasting_kernels_t {
  cl_kernel solve, shade, certify, settle, resolve; /* certify, settle, resolve: queued certification */
} raycasting_kernels_t;


/**
 * Kernels of a version, built once per key (registry): degrees pu and pv fixed, or any up to maxdeg (zero).
 * A negative solver builds the shading kernel only (any degrees up to maxdeg).
 */
static const raycasting_kernels_t* raycasting_kernels(
  libxs_registry_t* registry, int solver, int pu, int pv, int maxdeg, int trimmed, int nroots, const char defines[]);
static const raycasting_kernels_t* raycasting_kernels(
  libxs_registry_t* registry, int solver, int pu, int pv, int maxdeg, int trimmed, int nroots, const char defines[])
{
  const raycasting_kernels_t* result;
  raycasting_key_t key;
  memset(&key, 0, sizeof(key));
  key.solver = solver;
  key.pu = pu;
  key.pv = pv;
  key.maxdeg = (0 < pu ? LIBXS_MAX(pu, pv) : maxdeg);
  key.trimmed = trimmed;
  key.nroots = nroots;
  result = (const raycasting_kernels_t*)libxs_registry_get(registry, &key, sizeof(key), NULL);
  if (NULL == result) {
    raycasting_kernels_t kernels = {NULL, NULL, NULL, NULL, NULL};
    char flags[LIBXSTREAM_BUFFERSIZE], degrees[64] = "", name[64];
    cl_program program = NULL;
    int nchars = (0 < pu ? LIBXS_SNPRINTF(degrees, sizeof(degrees), "-DRAYCASTING_PU=%i -DRAYCASTING_PV=%i", pu, pv) : 0);
    int ok = ((0 <= nchars && (int)sizeof(degrees) > nchars) ? EXIT_SUCCESS : EXIT_FAILURE);
    if (EXIT_SUCCESS == ok) { /* name of the version, e.g., of the files LIBXSTREAM_DUMP writes */
      nchars = (0 > solver ? LIBXS_SNPRINTF(name, sizeof(name), "raycasting_shade_m%i", key.maxdeg)
             : (0 < pu ? LIBXS_SNPRINTF(name, sizeof(name), "raycasting_s%i_%ix%i_t%i_r%i", solver, pu, pv, trimmed, nroots)
                       : LIBXS_SNPRINTF(name, sizeof(name), "raycasting_s%i_m%i_t%i_r%i", solver, key.maxdeg, trimmed, nroots)));
      if (0 >= nchars || (int)sizeof(name) <= nchars) ok = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == ok) {
      nchars = LIBXS_SNPRINTF(flags, sizeof(flags),
        "-DRAYCASTING_SOLVER=%i -DBEZIER_MAXDEG=%i -DRAYCASTING_TRIMMED=%i -DRAYCASTING_ROOTS=%i"
        " -DRAYCASTING_WGX=%i -DRAYCASTING_WGY=%i %s %s %s",
        LIBXS_MAX(solver, 0), key.maxdeg, trimmed, nroots, RAYCASTING_WGX, RAYCASTING_WGY, degrees,
        0 > solver ? "-DRAYCASTING_SHADING" : "",
        NULL != defines ? defines : "");
      if (0 >= nchars || (int)sizeof(flags) <= nchars) ok = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == ok) { /* Intel GPU: 128 registers per thread (twice the threads), unless LIBXSTREAM_BIGGRF */
      const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
      const int grf = (0 != devinfo->intel && CL_DEVICE_TYPE_GPU == devinfo->type && 0 == devinfo->biggrf)
                    ? libxs_getenv_int("RAYCASTING_GRF", 128) : 0;
      ok = libxstream_opencl_program(0 /*source_kind*/, OPENCL_KERNELS_SOURCE_RAYCASTING, name, flags,
        128 == grf ? "-cl-intel-128-GRF-per-thread" : NULL, NULL /*try*/, NULL /*try_ok*/, NULL /*exts*/, 0 /*nexts*/,
        &program);
    }
    if (EXIT_SUCCESS == ok) ok = libxstream_opencl_kernel_query(program, "raycasting_shade", &kernels.shade);
    if (EXIT_SUCCESS == ok && 0 <= solver) { /* the solver's kernels */
      ok = libxstream_opencl_kernel_query(program, "raycasting", &kernels.solve);
      if (EXIT_SUCCESS == ok) ok = libxstream_opencl_kernel_query(program, "raycasting_certify", &kernels.certify);
      if (EXIT_SUCCESS == ok) ok = libxstream_opencl_kernel_query(program, "raycasting_settle", &kernels.settle);
      if (EXIT_SUCCESS == ok) ok = libxstream_opencl_kernel_query(program, "raycasting_resolve", &kernels.resolve);
      if (EXIT_SUCCESS == ok) { /* the work-groups the image is padded to (RAYCASTING_DEFINES may differ) */
        const cl_device_id id = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
        size_t wg[3] = {0, 0, 0}, wq[3] = {0, 0, 0};
        if (CL_SUCCESS != clGetKernelWorkGroupInfo(kernels.solve, id, CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof(wg), wg, NULL)
          || CL_SUCCESS != clGetKernelWorkGroupInfo(kernels.certify, id, CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof(wq), wq, NULL)
          || RAYCASTING_WGX != wg[0] || RAYCASTING_WGY != wg[1] || RAYCASTING_WGX * RAYCASTING_WGY != wq[0])
        {
          fprintf(stderr, "ERROR: work-groups %ux%u and %u, not %ix%i and %i\n", (unsigned int)wg[0], (unsigned int)wg[1],
            (unsigned int)wq[0], RAYCASTING_WGX, RAYCASTING_WGY, RAYCASTING_WGX * RAYCASTING_WGY);
          ok = EXIT_FAILURE;
        }
      }
    }
    if (NULL != program) clReleaseProgram(program); /* the kernels keep what they need */
    if (EXIT_SUCCESS == ok) {
      result = (const raycasting_kernels_t*)libxs_registry_set(registry, &key, sizeof(key), &kernels, sizeof(kernels), NULL);
    }
    if (NULL == result) {
      if (NULL != kernels.solve) clReleaseKernel(kernels.solve);
      if (NULL != kernels.shade) clReleaseKernel(kernels.shade);
      if (NULL != kernels.certify) clReleaseKernel(kernels.certify);
      if (NULL != kernels.settle) clReleaseKernel(kernels.settle);
      if (NULL != kernels.resolve) clReleaseKernel(kernels.resolve);
    }
  }
  return result;
}


/* Releases the kernels of every version, and the registry. */
static void raycasting_kernels_release(libxs_registry_t* registry);
static void raycasting_kernels_release(libxs_registry_t* registry)
{
  if (NULL != registry) {
    const void* key = NULL;
    size_t cursor = 0;
    raycasting_kernels_t* kernels = (raycasting_kernels_t*)libxs_registry_begin(registry, &key, &cursor);
    for (; NULL != kernels; kernels = (raycasting_kernels_t*)libxs_registry_next(registry, &key, &cursor)) {
      if (NULL != kernels->solve) clReleaseKernel(kernels->solve);
      if (NULL != kernels->shade) clReleaseKernel(kernels->shade);
      if (NULL != kernels->certify) clReleaseKernel(kernels->certify);
      if (NULL != kernels->settle) clReleaseKernel(kernels->settle);
      if (NULL != kernels->resolve) clReleaseKernel(kernels->resolve);
    }
    libxs_registry_destroy(registry);
  }
}


/* Allocates device memory and copies size bytes of host into it; adds the size to nbytes. */
static int raycasting_put(void** dev, const void* host, size_t size, size_t* nbytes, libxstream_stream_t* stream);
static int raycasting_put(void** dev, const void* host, size_t size, size_t* nbytes, libxstream_stream_t* stream)
{
  int result = libxstream_mem_allocate(dev, size);
  if (EXIT_SUCCESS == result) result = libxstream_mem_copy_h2d(host, *dev, size, stream);
  if (EXIT_SUCCESS == result) *nbytes += size;
  return result;
}


/* Copies the scene and the candidates, which stay the same over all frames. */
static int raycasting_upload(raycasting_device_t* device, const raycasting_scene_t* scene,
  const raycasting_bins_t* bins, int npixels, int capacity, int nroots, libxstream_stream_t* stream);
static int raycasting_upload(raycasting_device_t* device, const raycasting_scene_t* scene,
  const raycasting_bins_t* bins, int npixels, int capacity, int nroots, libxstream_stream_t* stream)
{
  const size_t ntiles = (size_t)bins->ntiles_x * bins->ntiles_y, nnets = (size_t)bins->first[bins->ncandidates];
  int* const patches = (int*)malloc(sizeof(int) * RAYCASTING_PATCH * LIBXS_MAX(scene->npatches, 1));
  size_t nfloats = nnets;
  float* nets = NULL;
  int result = (NULL != patches ? EXIT_SUCCESS : EXIT_FAILURE), p;
  /**
   * One buffer of the nets, then of the control points of the patches whose net is not theirs (several candidates,
   * or a scene not normalized): the patches point into it, and the kernels take it as points and as nets.
   */
  for (p = 0; p < scene->npatches && EXIT_SUCCESS == result; ++p) {
    const int* const patch = scene->patches + RAYCASTING_PATCH * p;
    if (0 > bins->shared[p]) nfloats += (size_t)RAYCASTING_POINT * (patch[1] + 1) * (patch[2] + 1);
  }
  if (EXIT_SUCCESS == result) {
    nets = (float*)malloc(sizeof(float) * LIBXS_MAX(nfloats, 1));
    if (NULL == nets) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    assert(0 == nnets % RAYCASTING_POINT);
    if (0 < nnets) memcpy(nets, bins->nets, sizeof(float) * nnets);
    for (p = 0, nfloats = nnets; p < scene->npatches; ++p) {
      const int* const patch = scene->patches + RAYCASTING_PATCH * p;
      int* const dst = patches + RAYCASTING_PATCH * p;
      memcpy(dst, patch, sizeof(int) * RAYCASTING_PATCH);
      if (0 > bins->shared[p]) {
        const size_t n = (size_t)RAYCASTING_POINT * (patch[1] + 1) * (patch[2] + 1);
        memcpy(nets + nfloats, scene->points + RAYCASTING_POINT * patch[0], sizeof(float) * n);
        dst[0] = (int)(nfloats / RAYCASTING_POINT);
        nfloats += n;
      }
      else dst[0] = bins->first[bins->shared[p]] / RAYCASTING_POINT;
    }
    result = raycasting_put(&device->nets, nets, sizeof(float) * LIBXS_MAX(nfloats, 1), &device->nbytes, stream);
    device->points = device->nets;
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(
      &device->patches, patches, sizeof(int) * RAYCASTING_PATCH * LIBXS_MAX(scene->npatches, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream); /* the copies are done before the host frees */
  free(patches);
  free(nets);
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(
      &device->materials, scene->materials, sizeof(float) * RAYCASTING_MATERIAL * scene->nmaterials, &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(&device->corner, scene->corner, sizeof(int) * scene->npatches, &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    const float none = 0;
    result = raycasting_put(&device->attribs, 0 < scene->nattribs ? scene->attribs : &none,
      sizeof(float) * LIBXS_MAX(scene->nattribs, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(
      &device->domain, bins->domain, sizeof(float) * RAYCASTING_DOMAIN * bins->ncandidates, &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(&device->patch, bins->patch, sizeof(int) * bins->ncandidates, &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(&device->first, bins->first, sizeof(int) * (bins->ncandidates + 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(&device->versions, bins->version,
      sizeof(int) * LIBXS_MAX(bins->ncandidates, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) { /* trimming: buffers also without trim curves (the kernel needs them) */
    const float none = 0;
    result = raycasting_put(&device->curves, 0 < scene->ncurves ? scene->curves : &none,
      sizeof(float) * LIBXS_MAX(scene->ncurvefloats, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    const int none = 0;
    result = raycasting_put(&device->tcurve, 0 < scene->ncurves ? scene->tcurve : &none,
      sizeof(int) * (0 < scene->ncurves ? scene->ncurves + 1 : 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    const int none = 0;
    result = raycasting_put(&device->titems, 0 < bins->ntitems ? bins->titems : &none,
      sizeof(int) * LIBXS_MAX(bins->ntitems, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(
      &device->trim, bins->trim, sizeof(int) * RAYCASTING_TRIM * LIBXS_MAX(bins->ncandidates, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(
      &device->tmap, bins->tmap, sizeof(float) * RAYCASTING_TMAP * LIBXS_MAX(bins->ncandidates, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(&device->box, bins->box,
      sizeof(float) * RAYCASTING_BOX * LIBXS_MAX(bins->ncandidates, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) { /* without a tree, a word in its place */
    const unsigned int none = 0;
    result = raycasting_put(&device->bvhtree, 0 < bins->bvhwords ? bins->bvhtree : &none,
      0 < bins->bvhwords ? sizeof(unsigned int) * bins->bvhwords : sizeof(none), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    const unsigned short none = 0;
    result = raycasting_put(&device->bvhqbox, 0 < bins->bvhwords ? bins->bvhqbox : &none,
      0 < bins->bvhwords ? sizeof(unsigned short) * RAYCASTING_BOX * bins->nnodes : sizeof(none), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(&device->bvhitems, bins->bvhitems,
      sizeof(int) * LIBXS_MAX(bins->ncandidates, 1), &device->nbytes, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_allocate(&device->depth, sizeof(float) * LIBXS_MAX(bins->ncandidates, 1));
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_allocate(&device->bounds, sizeof(int) * 4 * LIBXS_MAX(bins->ncandidates, 1));
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_allocate(&device->offset, sizeof(int) * (ntiles * bins->nversions + 1));
  }
  if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->frame, sizeof(float) * RAYCASTING_FRAME);
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_allocate(&device->image, (size_t)RAYCASTING_RGBA * npixels);
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_allocate(&device->info, sizeof(float) * RAYCASTING_INFO * npixels);
  }
  if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->hit, sizeof(float) * 3 * npixels);
  if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->cand, sizeof(int) * npixels);
  if (EXIT_SUCCESS == result) { /* roots in order: only if more than the nearest one */
    const size_t nlayers = (1 < nroots ? (size_t)nroots * npixels : 1);
    result = libxstream_mem_allocate(&device->layers, sizeof(float) * RAYCASTING_LAYER * nlayers);
  }
  if (EXIT_SUCCESS == result) { /* queue: tasks and their roots, counters (zero), and per pixel the bound and winner */
    const size_t ntasks = (size_t)LIBXS_MAX(capacity, 1);
    result = libxstream_mem_allocate(&device->tasks, sizeof(int) * 2 * ntasks);
    if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->results, sizeof(float) * 3 * ntasks);
    if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->counters, sizeof(int) * 3);
    if (EXIT_SUCCESS == result) result = libxstream_mem_zero(device->counters, 0, sizeof(int) * 3, stream);
    if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->tbits, sizeof(int) * npixels);
    if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->winner, sizeof(int) * npixels);
    if (EXIT_SUCCESS == result) device->capacity = capacity;
  }
  return result;
}


static void raycasting_release(raycasting_device_t* device);
static void raycasting_release(raycasting_device_t* device)
{
  if (NULL != device->mvertex) libxstream_mem_deallocate(device->mvertex);
  if (NULL != device->mtri) libxstream_mem_deallocate(device->mtri);
  if (NULL != device->mtree) libxstream_mem_deallocate(device->mtree);
  if (NULL != device->mqbox) libxstream_mem_deallocate(device->mqbox);
  if (NULL != device->mitems) libxstream_mem_deallocate(device->mitems);
  if (NULL != device->shells) libxstream_mem_deallocate(device->shells);
  if (NULL != device->points && device->points != device->nets) libxstream_mem_deallocate(device->points);
  if (NULL != device->patches) libxstream_mem_deallocate(device->patches);
  if (NULL != device->materials) libxstream_mem_deallocate(device->materials);
  if (NULL != device->corner) libxstream_mem_deallocate(device->corner);
  if (NULL != device->attribs) libxstream_mem_deallocate(device->attribs);
  if (NULL != device->domain) libxstream_mem_deallocate(device->domain);
  if (NULL != device->patch) libxstream_mem_deallocate(device->patch);
  if (NULL != device->nets) libxstream_mem_deallocate(device->nets);
  if (NULL != device->first) libxstream_mem_deallocate(device->first);
  if (NULL != device->depth) libxstream_mem_deallocate(device->depth);
  if (NULL != device->bounds) libxstream_mem_deallocate(device->bounds);
  if (NULL != device->versions) libxstream_mem_deallocate(device->versions);
  if (NULL != device->offset) libxstream_mem_deallocate(device->offset);
  if (NULL != device->items) libxstream_mem_deallocate(device->items);
  if (NULL != device->frame) libxstream_mem_deallocate(device->frame);
  if (NULL != device->image) libxstream_mem_deallocate(device->image);
  if (NULL != device->info) libxstream_mem_deallocate(device->info);
  if (NULL != device->hit) libxstream_mem_deallocate(device->hit);
  if (NULL != device->cand) libxstream_mem_deallocate(device->cand);
  if (NULL != device->curves) libxstream_mem_deallocate(device->curves);
  if (NULL != device->tcurve) libxstream_mem_deallocate(device->tcurve);
  if (NULL != device->titems) libxstream_mem_deallocate(device->titems);
  if (NULL != device->trim) libxstream_mem_deallocate(device->trim);
  if (NULL != device->tmap) libxstream_mem_deallocate(device->tmap);
  if (NULL != device->box) libxstream_mem_deallocate(device->box);
  if (NULL != device->bvhtree) libxstream_mem_deallocate(device->bvhtree);
  if (NULL != device->bvhqbox) libxstream_mem_deallocate(device->bvhqbox);
  if (NULL != device->bvhitems) libxstream_mem_deallocate(device->bvhitems);
  if (NULL != device->tasks) libxstream_mem_deallocate(device->tasks);
  if (NULL != device->results) libxstream_mem_deallocate(device->results);
  if (NULL != device->counters) libxstream_mem_deallocate(device->counters);
  if (NULL != device->tbits) libxstream_mem_deallocate(device->tbits);
  if (NULL != device->winner) libxstream_mem_deallocate(device->winner);
  if (NULL != device->layers) libxstream_mem_deallocate(device->layers);
  memset(device, 0, sizeof(*device));
}


/* Queued certification of a version: tasks solved by persistent work-items, then the winner per pixel. */
static int raycasting_queue(libxstream_stream_t* stream, const raycasting_kernels_t* kernels,
  const raycasting_device_t* device, const float frame[], int width, int height);
static int raycasting_queue(libxstream_stream_t* stream, const raycasting_kernels_t* kernels,
  const raycasting_device_t* device, const float frame[], int width, int height)
{
  const int npixels = width * height, capacity = device->capacity;
  const size_t persist = LIBXS_UP((size_t)LIBXS_MAX(libxs_getenv_int("RAYCASTING_PERSIST", 32768), 1),
    (size_t)RAYCASTING_WGX * RAYCASTING_WGY); /* whole work-groups */
  const size_t ntasks = (size_t)capacity, nall = (size_t)npixels, local = (size_t)RAYCASTING_WGX * RAYCASTING_WGY;
  cl_kernel kernel = kernels->certify;
  int result = libxstream_opencl_set_kernel_ptr(kernel, 0, device->results);
  LIBXS_UNUSED(frame);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 1, device->tasks);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 2, device->counters);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 3, device->tbits);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 4, device->patches);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 5, device->patch);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 6, device->nets);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 7, device->first);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 8, device->frame);
  if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 9, sizeof(int), &width);
  if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 10, sizeof(int), &height);
  if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 11, sizeof(int), &capacity);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 12, device->curves);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 13, device->tcurve);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 14, device->titems);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 15, device->trim);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 16, device->tmap);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_launch(stream, kernel, 1, NULL, &persist, &local, 0, NULL, NULL);
  if (EXIT_SUCCESS == result) {
    kernel = kernels->settle;
    result = libxstream_opencl_set_kernel_ptr(kernel, 0, device->winner);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 1, device->results);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 2, device->tasks);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 3, device->counters);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 4, device->tbits);
    if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 5, sizeof(int), &capacity);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_launch(stream, kernel, 1, NULL, &ntasks, NULL, 0, NULL, NULL);
  }
  if (EXIT_SUCCESS == result) {
    kernel = kernels->resolve;
    result = libxstream_opencl_set_kernel_ptr(kernel, 0, device->info);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 1, device->hit);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 2, device->cand);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 3, device->counters);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 4, device->winner);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 5, device->results);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 6, device->tasks);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 7, device->patch);
    if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 8, sizeof(int), &npixels);
    if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 9, sizeof(int), &capacity);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_launch(stream, kernel, 1, NULL, &nall, NULL, 0, NULL, NULL);
  }
  return result;
}


/* Copies what changes with the camera, and renders one frame into the device image: a launch per version, then shading. */
static int raycasting_render(libxstream_stream_t* stream, const raycasting_kernels_t* const kernels[],
  const raycasting_kernels_t* shading, raycasting_device_t* device, const raycasting_bins_t* bins, const float frame[],
  int width, int height, int solver, int continuation);
static int raycasting_render(libxstream_stream_t* stream, const raycasting_kernels_t* const kernels[],
  const raycasting_kernels_t* shading, raycasting_device_t* device, const raycasting_bins_t* bins, const float frame[],
  int width, int height, int solver, int continuation)
{
  const size_t nbins = (size_t)bins->ntiles_x * bins->ntiles_y * bins->nversions, nitems = LIBXS_MAX(bins->nitems, 1);
  size_t global[2];
  const int pass0 = (0 != continuation ? 1 : 0), pass1 = (0 != continuation ? 2 : 0);
  int result = EXIT_SUCCESS, pass, v;
  if (2 == solver && 0 < device->capacity) { /* most tasks a version asks for in this frame */
    result = libxstream_mem_zero(device->counters, sizeof(int) * 2, sizeof(int), stream);
  }
  if (EXIT_SUCCESS == result && device->maxitems < nitems) { /* grows with the number of items, never shrinks (frames in flight finish first) */
    if (NULL != device->items) result = libxstream_stream_sync(stream);
    if (EXIT_SUCCESS == result && NULL != device->items) result = libxstream_mem_deallocate(device->items);
    device->items = NULL;
    device->maxitems = 0;
    if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->items, sizeof(int) * nitems);
    if (EXIT_SUCCESS == result) device->maxitems = nitems;
  }
  if (EXIT_SUCCESS == result && 0 < bins->ncandidates && 0 == bins->bvh) { /* tiles: what the binning wrote */
    result = libxstream_mem_copy_h2d(bins->depth, device->depth, sizeof(float) * bins->ncandidates, stream);
    if (EXIT_SUCCESS == result) {
      result = libxstream_mem_copy_h2d(bins->bounds, device->bounds, sizeof(int) * 4 * bins->ncandidates, stream);
    }
  }
  if (EXIT_SUCCESS == result && 0 == bins->bvh) {
    result = libxstream_mem_copy_h2d(bins->offset, device->offset, sizeof(int) * (nbins + 1), stream);
  }
  if (EXIT_SUCCESS == result && 0 < bins->nitems && 0 == bins->bvh) {
    result = libxstream_mem_copy_h2d(bins->items, device->items, sizeof(int) * bins->nitems, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_copy_h2d(frame, device->frame, sizeof(float) * RAYCASTING_FRAME, stream);
  }
  global[0] = (size_t)width;
  global[1] = (size_t)height;
  for (pass = pass0; pass <= pass1 && EXIT_SUCCESS == result; ++pass) { /* continuation: coarse pixels first */
    for (v = 0; v < bins->nversions && EXIT_SUCCESS == result; ++v) {
      const cl_kernel kernel = kernels[v]->solve;
      size_t grid[2]; /* work-items of the pass (raycasting) */
      grid[0] = (1 == pass ? ((size_t)width + 1) / 2 : (2 == pass ? (size_t)width + width / 2 : (size_t)width));
      grid[1] = (0 == pass ? (size_t)height : ((size_t)height + 1) / 2);
      result = libxstream_opencl_set_kernel_ptr(kernel, 0, device->info);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 1, device->hit);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 2, device->cand);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 3, device->points);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 4, device->patches);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 5, device->domain);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 6, device->patch);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 7, device->nets);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 8, device->first);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 9, device->depth);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 10, device->bounds);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 11, device->offset);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 12, device->items);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 13, device->versions);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 14, device->frame);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 15, sizeof(int), &width);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 16, sizeof(int), &height);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 17, sizeof(int), &bins->tile);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 18, sizeof(int), &bins->ntiles_x);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 19, sizeof(int), &bins->nversions);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 20, sizeof(int), &v);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 21, sizeof(int), &solver);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 22, sizeof(int), &pass);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 23, device->curves);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 24, device->tcurve);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 25, device->titems);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 26, device->trim);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 27, device->tmap);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 28, device->box);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 29, device->bvhtree);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 30, device->bvhqbox);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 31, device->bvhitems);
      if (EXIT_SUCCESS == result) {
        const int root = (0 != bins->bvh ? bins->bvhroot[v] : -1);
        result = clSetKernelArg(kernel, 32, sizeof(int), &root);
      }
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 33, device->tasks);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 34, device->counters);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 35, device->tbits);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 36, device->winner);
      if (EXIT_SUCCESS == result) {
        const int capacity = (2 == solver ? device->capacity : 0);
        result = clSetKernelArg(kernel, 37, sizeof(int), &capacity);
      }
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 38, device->layers);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 39, device->mvertex);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 40, device->mtri);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 41, device->mtree);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 42, device->mqbox);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 43, device->mitems);
      if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 44, device->shells);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 45, sizeof(int), &device->mroot);
      if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 46, sizeof(float), &device->eps);
      if (EXIT_SUCCESS == result) { /* required work-group size: a launch must name it */
        const size_t local[2] = {RAYCASTING_WGX, RAYCASTING_WGY};
        result = libxstream_opencl_launch(stream, kernel, 2, NULL, grid, local, 0, NULL, NULL);
      }
      if (EXIT_SUCCESS == result && 2 == solver && 0 < device->capacity) { /* the queue: certify, settle, resolve */
        result = raycasting_queue(stream, kernels[v], device, frame, width, height);
      }
    }
  }
  if (EXIT_SUCCESS == result) {
    const cl_kernel kernel = shading->shade;
    result = libxstream_opencl_set_kernel_ptr(kernel, 0, device->image);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 1, device->hit);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 2, device->cand);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 3, device->points);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 4, device->patches);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 5, device->materials);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 6, device->patch);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 7, device->nets);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 8, device->first);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 9, device->frame);
    if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 10, sizeof(int), &width);
    if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 11, sizeof(int), &height);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 12, device->layers);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 13, device->corner);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 14, device->attribs);
    if (EXIT_SUCCESS == result) result = libxstream_opencl_launch(stream, kernel, 2, NULL, global, NULL, 0, NULL, NULL);
  }
  return result;
}


/**
 * Renders a frame again once the queue was too small for it (asked: the most tasks of a version): the
 * queue grows by half again what was asked, and the frame renders synchronously (exact like any frame).
 */
static int raycasting_redo(libxstream_stream_t* stream, const raycasting_kernels_t* const kernels[],
  const raycasting_kernels_t* shading, raycasting_device_t* device, raycasting_bins_t* bins, const float frame[],
  unsigned char image[], int asked[3], int width, int height, int solver, int continuation);
static int raycasting_redo(libxstream_stream_t* stream, const raycasting_kernels_t* const kernels[],
  const raycasting_kernels_t* shading, raycasting_device_t* device, raycasting_bins_t* bins, const float frame[],
  unsigned char image[], int asked[3], int width, int height, int solver, int continuation)
{
  int result = libxstream_stream_sync(stream), again = 1; /* frames in flight finish first */
  while (EXIT_SUCCESS == result && 0 != again) {
    if (device->capacity < asked[2]) {
      const int capacity = asked[2] + asked[2] / 2;
      result = libxstream_mem_deallocate(device->tasks);
      if (EXIT_SUCCESS == result) result = libxstream_mem_deallocate(device->results);
      device->tasks = device->results = NULL;
      if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->tasks, sizeof(int) * 2 * capacity);
      if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->results, sizeof(float) * 3 * capacity);
      if (EXIT_SUCCESS == result) device->capacity = capacity;
    }
    if (EXIT_SUCCESS == result && 0 == bins->bvh) result = raycasting_bins_update(bins, frame, width, height);
    if (EXIT_SUCCESS == result) {
      result = raycasting_render(stream, kernels, shading, device, bins, frame, width, height, solver, continuation);
    }
    if (EXIT_SUCCESS == result) {
      result = libxstream_mem_copy_d2h(device->image, image, (size_t)RAYCASTING_RGBA * width * height, stream);
    }
    if (EXIT_SUCCESS == result) result = libxstream_mem_copy_d2h(device->counters, asked, sizeof(int) * 3, stream);
    if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
    again = (device->capacity < asked[2] ? 1 : 0);
  }
  return result;
}


static int raycasting_diff(const unsigned char a[], const unsigned char b[], int npixels);
static int raycasting_diff(const unsigned char a[], const unsigned char b[], int npixels)
{
  int result = 0, i, c;
  for (i = 0; i < npixels; ++i) {
    int differs = 0;
    for (c = 0; c < 3; ++c) {
      const int d = (int)a[RAYCASTING_RGBA * i + c] - (int)b[RAYCASTING_RGBA * i + c];
      if (8 < d || -8 > d) differs = 1;
    }
    result += differs;
  }
  return result;
}


/**
 * Files of a mesh for another renderer (prefix, then x<factor>): the mesh (raycasting_mesh_write, ".mesh"), and the depth
 * of its frame 0 untrimmed ("RCDEPTH1", width and height as ints, a float per pixel, negative: none; ".depth"). With
 * nframes > 0, also the cameras of the frames as the sample orbits ("RCFRAME1", frames and floats per frame as ints,
 * then the floats; prefix, then "frames").
 */
static int raycasting_meshdump(const char prefix[], const raycasting_mesh_t* mesh, double factor,
  const raycasting_scene_t* scene, double eps, double nbytes, int nframes, int up, int width, int height);
static int raycasting_meshdump(const char prefix[], const raycasting_mesh_t* mesh, double factor,
  const raycasting_scene_t* scene, double eps, double nbytes, int nframes, int up, int width, int height)
{
  const size_t npixels = (size_t)width * height;
  float* const info = (float*)malloc(sizeof(float) * RAYCASTING_INFO * npixels);
  float frame[RAYCASTING_FRAME];
  char filename[1024];
  FILE* file;
  int result = (NULL != info ? EXIT_SUCCESS : EXIT_FAILURE), size[2], f;
  size_t i;
  LIBXS_SNPRINTF(filename, sizeof(filename), "%sx%g.mesh", prefix, factor);
  if (EXIT_SUCCESS == result) result = raycasting_mesh_write(mesh, filename, eps, nbytes);
  raycasting_camera(frame, scene, 0.6, up, width, height); /* frame 0 */
  if (EXIT_SUCCESS == result) result = raycasting_mesh_render(info, mesh, scene, frame, width, height, 0);
  for (i = 0; i < npixels && EXIT_SUCCESS == result; ++i) info[i] = info[RAYCASTING_INFO * i]; /* depth only */
  LIBXS_SNPRINTF(filename, sizeof(filename), "%sx%g.depth", prefix, factor);
  file = (EXIT_SUCCESS == result ? fopen(filename, "wb") : NULL);
  size[0] = width;
  size[1] = height;
  if (NULL == file || 1 != fwrite("RCDEPTH1", 8, 1, file) || 2 != fwrite(size, sizeof(int), 2, file)
      || npixels != fwrite(info, sizeof(float), npixels, file))
  {
    result = EXIT_FAILURE;
  }
  if (NULL != file && 0 != fclose(file)) result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result && 0 < nframes) {
    LIBXS_SNPRINTF(filename, sizeof(filename), "%sframes", prefix);
    file = fopen(filename, "wb");
    size[0] = nframes;
    size[1] = RAYCASTING_FRAME;
    if (NULL == file || 1 != fwrite("RCFRAME1", 8, 1, file) || 2 != fwrite(size, sizeof(int), 2, file)) result = EXIT_FAILURE;
    for (f = 0; f < nframes && EXIT_SUCCESS == result; ++f) { /* as the frames orbit the scene */
      raycasting_camera(frame, scene, 0.6 + 2.0 * M_PI * f / nframes, up, width, height);
      if (RAYCASTING_FRAME != fwrite(frame, sizeof(float), RAYCASTING_FRAME, file)) result = EXIT_FAILURE;
    }
    if (NULL != file && 0 != fclose(file)) result = EXIT_FAILURE;
  }
  free(info);
  return result;
}


/**
 * Classifies every pixel against the reference: missed (red), false (blue), or another
 * intersection than the nearest (yellow) are counted and marked, the rest is dimmed.
 * The last count is the number of pixels showing a surface (reference).
 */
static void raycasting_compare(int counts[4], unsigned char image[], const float info[], const float ref[], int npixels);
static void raycasting_compare(int counts[4], unsigned char image[], const float info[], const float ref[], int npixels)
{
  static const unsigned char marks[3][3] = {{255, 0, 0}, {0, 96, 255}, {255, 255, 0}};
  int i, c;
  for (i = 0; i < npixels; ++i) {
    const float tref = ref[RAYCASTING_INFO * i];
    const int kind = raycasting_cases_kind(info[RAYCASTING_INFO * i], tref);
    unsigned char* const pixel = image + RAYCASTING_RGBA * i;
    if (0 <= tref) ++counts[3];
    if (0 <= kind) {
      for (c = 0; c < 3; ++c) pixel[c] = marks[kind][c];
      ++counts[kind];
    }
    else {
      for (c = 0; c < 3; ++c) pixel[c] = (unsigned char)(pixel[c] / 2);
    }
  }
}


/**
 * Work per pixel at the outline and inside: a pixel the reference hits is at the outline if one of its four
 * neighbours shows no surface. Accumulates the pixels and the work (info[1]) of both: outline, then inside.
 */
static void raycasting_outline(double sums[4], const float info[], const float ref[], int width, int height);
static void raycasting_outline(double sums[4], const float info[], const float ref[], int width, int height)
{
  int x, y;
  for (y = 0; y < height; ++y) {
    for (x = 0; x < width; ++x) {
      const int i = y * width + x;
      if (0 <= (int)ref[RAYCASTING_INFO * i + 2]) {
        const int edge = ((0 < x && 0 > (int)ref[RAYCASTING_INFO * (i - 1) + 2])
                          || (x + 1 < width && 0 > (int)ref[RAYCASTING_INFO * (i + 1) + 2])
                          || (0 < y && 0 > (int)ref[RAYCASTING_INFO * (i - width) + 2])
                          || (y + 1 < height && 0 > (int)ref[RAYCASTING_INFO * (i + width) + 2]));
        const int k = (0 != edge ? 0 : 2);
        sums[k] += 1;
        sums[k + 1] += info[RAYCASTING_INFO * i + 1];
      }
    }
  }
}


/**
 * Pixels whose roots in order (nroots) differ from the reference (raycasting_cases_kind of any root), and the
 * pixels where the reference has as many roots as wanted (accumulated).
 */
static void raycasting_layers(int counts[2], const float layers[], const float ref[], int nroots, int npixels);
static void raycasting_layers(int counts[2], const float layers[], const float ref[], int nroots, int npixels)
{
  int i, k;
  for (i = 0; i < npixels; ++i) {
    int differ = 0;
    for (k = 0; k < nroots; ++k) {
      const size_t r = (size_t)RAYCASTING_LAYER * ((size_t)k * npixels + i);
      if (0 <= raycasting_cases_kind(layers[r], ref[r])) differ = 1;
    }
    counts[0] += differ;
    if (0 <= ref[(size_t)RAYCASTING_LAYER * ((size_t)(nroots - 1) * npixels + i)]) ++counts[1];
  }
}


/* Shows a frame: preview on the terminal (overdrawing the previous one), and the image as PNG. */
static int raycasting_show(const unsigned char image[], const size_t size[2], const size_t pitch[2], int f, int nframes,
  int preview, const char* png, FILE* video, int* nrows);
static int raycasting_show(const unsigned char image[], const size_t size[2], const size_t pitch[2], int f, int nframes,
  int preview, const char* png, FILE* video, int* nrows)
{
  int result = EXIT_SUCCESS;
  if (NULL != video) { /* raw RGBA frames of the image asked for, e.g., for a player reading a pipe */
    const size_t nbytes = (size_t)RAYCASTING_RGBA * size[0];
    size_t y;
    for (y = 0; y < size[1] && EXIT_SUCCESS == result; ++y) {
      if (nbytes != fwrite(image + (size_t)RAYCASTING_RGBA * pitch[0] * y, 1, nbytes, video)) result = EXIT_FAILURE;
    }
    if (0 != fflush(video)) result = EXIT_FAILURE;
  }
  if (0 < preview) {
    libxs_term_info_t term;
    memset(&term, 0, sizeof(term));
    term.columns = preview;
    term.rewind = *nrows;
    term.mode = LIBXS_TERM_AUTO; /* Sixel where the terminal reports it */
    *nrows = libxs_term_write(stdout, size, pitch, RAYCASTING_RGBA, LIBXS_DATATYPE_U8, image, &term);
    if (0 > *nrows) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && '\0' != *png && (NULL != strchr(png, '%') || nframes == f + 1)) {
    libxs_mhd_write_info_t pnginfo;
    char name[1024];
    memset(&pnginfo, 0, sizeof(pnginfo));
    pnginfo.range[1] = 255; /* identity, i.e., no rescaling */
    if (0 < LIBXS_SNPRINTF(name, sizeof(name), png, f)) {
      result = libxs_png_write(name, size, pitch, RAYCASTING_RGBA, LIBXS_DATATYPE_U8, image, &pnginfo);
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


/**
 * Triangles a tessellation of the scene needs per tolerance of a list (raycasting_scene_triangles): in the scene's
 * units, in percent of its diagonal (suffix %), or in pixels of an image of the given height (suffix px).
 */
static int raycasting_triangles(FILE* text, const raycasting_scene_t* scene, const char list[], int up, int height);
static int raycasting_triangles(FILE* text, const raycasting_scene_t* scene, const char list[], int up, int height)
{
  char buffer[256], *token;
  double diagonal = 0;
  int result = (NULL != list && sizeof(buffer) > strlen(list) ? EXIT_SUCCESS : EXIT_FAILURE), i;
  for (i = 0; i < 3; ++i) diagonal += (double)(scene->hi[i] - scene->lo[i]) * (scene->hi[i] - scene->lo[i]);
  diagonal = sqrt(diagonal);
  if (EXIT_SUCCESS == result) {
    strcpy(buffer, list);
    token = strtok(buffer, " ,;");
  }
  else token = NULL;
  for (; NULL != token && EXIT_SUCCESS == result; token = strtok(NULL, " ,;")) {
    char* end = NULL;
    const double value = strtod(token, &end);
    const int px = (0 == strcmp(end, "px")), percent = (0 == strcmp(end, "%"));
    double counts[3];
    if (end != token && (0 != px || 0 != percent || '\0' == *end)) {
      result = raycasting_scene_triangles(scene, 0 != percent ? (value * 0.01 * diagonal) : value, up,
        0 != px ? height : 0, counts);
    }
    else result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result) {
      fprintf(text, "triangles at %s (%g of a diagonal of %g): %.0f, %.0f vertices, %.2f MB (positions, normals, indices)",
        token, 0 != px ? 0 : ((0 != percent ? value * 0.01 * diagonal : value) / diagonal), diagonal, counts[0], counts[1],
        (24 * counts[1] + 12 * counts[0]) / 1048576.0);
      if (0 < counts[2]) fprintf(text, ", %.0f patches not counted", counts[2]);
      fprintf(text, "\n");
    }
    else fprintf(stderr, "ERROR: RAYCASTING_TRIANGLES=\"%s\" has no tolerance \"%s\"\n", list, token);
  }
  return result;
}


int main(int argc, char* argv[])
{
  /* arguments and their defaults: scene, image width and height, frames (orbit), sub-patches per side */
  const char* const filename = (1 < argc ? argv[1] : "data/utah_teapot.iv");
  const int reqw = LIBXS_MAX(2 < argc ? atoi(argv[2]) : 320, 1);
  const int reqh = LIBXS_MAX(3 < argc ? atoi(argv[3]) : (reqw * 3 / 4), 1);
  /* rendered: at least the image asked for, in whole work-groups of every pass (continuation halves the grid) */
  const int width = LIBXS_UP(reqw, 2 * RAYCASTING_WGX), height = LIBXS_UP(reqh, 2 * RAYCASTING_WGY);
  const int nframes = LIBXS_MAX(4 < argc ? atoi(argv[4]) : 1, 1);
  const int nsub = LIBXS_MAX(5 < argc ? atoi(argv[5]) : 3, 1);
  const char *const env_png = getenv("RAYCASTING_PNG"), *const env_reparam = getenv("RAYCASTING_REPARAM");
  const char *const env_harvest = getenv("RAYCASTING_HARVEST");
  const char* const env_defines = getenv("RAYCASTING_DEFINES"); /* extra -D flags of the kernel */
  const char* const env_video = getenv("RAYCASTING_VIDEO"); /* raw RGBA frames: file, pipe, or "-" (stdout) */
  const int vstdout = ((NULL != env_video && 0 == strcmp("-", env_video)) ? 1 : 0);
  FILE* const video = (0 != vstdout ? stdout : ((NULL != env_video && '\0' != *env_video) ? fopen(env_video, "wb") : NULL));
  FILE* const text = (0 != vstdout ? stderr : stdout); /* text does not go into the frames */
  const int nroots = LIBXS_CLMP(libxs_getenv_int("RAYCASTING_ROOTS", 1), 1, RAYCASTING_MAXROOTS); /* in order */
  const char* const env_alpha = getenv("RAYCASTING_ALPHA"); /* opacity of every root (default: of its material) */
  const float alpha = (float)LIBXS_CLMP(NULL != env_alpha ? atof(env_alpha) : 0, 0, 1);
  const char* const env_up = getenv("RAYCASTING_UP"); /* default: as the file suggests (scene) */
  const char* const env_tolerance = getenv("RAYCASTING_TOLERANCE"); /* of lowering a patch (relative) */
  const int maxdeg = libxs_getenv_int("RAYCASTING_MAXDEG", 3); /* above, patches are lowered */
  const int solving = libxs_getenv_int("RAYCASTING_SOLVER", 2);
  const int solver = (1 < nroots && 3 != solving ? 1 : solving); /* roots in order: certified */
  const int continuation = ((0 == solver || 2 == solver) ? libxs_getenv_int("RAYCASTING_CONTINUE", 0) : 0); /* Newton */
  const int harvest = ((NULL != env_harvest && '\0' != *env_harvest) ? 1 : 0);
  const int check = LIBXS_MAX(libxs_getenv_int("RAYCASTING_CHECK", 0), 2 * harvest); /* harvesting compares */
  const int preview = (0 == vstdout ? libxs_getenv_int("RAYCASTING_PREVIEW",
    0 != RAYCASTING_ISATTY(stdout) ? libxs_getenv_int("COLUMNS", 80) : 0) : 0);
  const char* const png = (NULL != env_png ? env_png : "raycasting.png");
  const int npixels = width * height;
  unsigned char *images[2] = {NULL, NULL}, *ref = NULL; /* a frame is shown while the next one renders */
  float *info = NULL, *aux = NULL; /* RAYCASTING_INFO per pixel: device, and host or reference */
  float *dlayers = NULL, *rlayers = NULL; /* roots in order: device and reference */
  libxstream_stream_t* stream = NULL;
  libxstream_event_t* events[2] = {NULL, NULL};
  raycasting_device_t device;
  raycasting_scene_t scene;
  raycasting_bins_t bins;
  raycasting_shells_t shells; /* solver 3 */
  raycasting_cases_t cases;
  const raycasting_kernels_t *kernels[RAYCASTING_MAXVERSIONS], *shading = NULL;
  libxs_registry_t* registry = NULL;
  double duration = 0, binning = 0, nsteps = 0, nlanes = 0, reparam[2]; /* nlanes: work of the busiest of 16 pixels */
  double tolerance = 1E-4; /* of lowering a patch, relative to the extent of its surface */
  double outline[4] = {0, 0, 0, 0}; /* pixels and work at the outline, then inside */
  float frames[2][RAYCASTING_FRAME]; /* camera of the two frames in flight */
  int asked[2][3] = {{0, 0, 0}, {0, 0, 0}}, ran[2] = {0, 0}, nredo = 0; /* queue: tasks asked for, and capacity */
  libxs_timer_tick_t start = 0;
  size_t size[2], pitch[2];
  const int pipelined = (0 == check && 2 < nframes ? libxs_getenv_int("RAYCASTING_PIPELINE", 1) : 0); /* checks: no */
  int result = libxstream_init(), f, nrows = 0, ndiff = 0, ntimed = 0, up = 1;
  int counts[4] = {0, 0, 0, 0}, nlayers[2] = {0, 0}; /* nlayers: pixels whose roots differ, and those with all roots */
  int *dsurf = NULL, *rsurf = NULL; /* census (RAYCASTING_CHECK=3): pixels of every surface, device and reference */
  /* triangles at multiples of the patches' memory against the reference (RAYCASTING_MESH): factors, pixels missed, false,
   * other, and with the reference's surface, and relative depth deviation where both hit (sum, pixels) */
  raycasting_mesh_t mesh[RAYCASTING_NMESHES];
  double mfactor[RAYCASTING_NMESHES], mdepth[RAYCASTING_NMESHES][2];
  int mcounts[RAYCASTING_NMESHES][4], nmeshes = 0, ndumped = 0, m;
  char* end = NULL;
  memset(&device, 0, sizeof(device));
  memset(&shells, 0, sizeof(shells));
  memset(&cases, 0, sizeof(cases));
  memset(mesh, 0, sizeof(mesh));
  memset(mdepth, 0, sizeof(mdepth));
  memset(mcounts, 0, sizeof(mcounts));
  if (NULL != getenv("RAYCASTING_MESH")) { /* factors, e.g., "1 16" */
    const char* token = getenv("RAYCASTING_MESH");
    while (nmeshes < RAYCASTING_NMESHES && NULL != token && '\0' != *token) {
      const double factor = strtod(token, &end);
      if (end == token) token = NULL; /* not a number: done */
      else {
        if (0 < factor) mfactor[nmeshes++] = factor;
        token = end;
      }
    }
  }
  size[0] = (size_t)reqw; /* shown and written: the image asked for */
  size[1] = (size_t)reqh;
  pitch[0] = (size_t)width;
  pitch[1] = (size_t)height;
  reparam[0] = reparam[1] = 1;
  if (NULL == video && NULL != env_video && '\0' != *env_video) {
    fprintf(stderr, "ERROR: RAYCASTING_VIDEO=\"%s\" cannot be written\n", env_video);
    result = EXIT_FAILURE;
  }
  if (NULL != env_reparam && '\0' != *env_reparam) { /* "rho[,sigma]", sigma = rho by default */
    reparam[0] = reparam[1] = strtod(env_reparam, &end);
    if (',' == *end) reparam[1] = strtod(end + 1, &end);
    if ('\0' != *end || 0 >= reparam[0] || 0 >= reparam[1]) {
      fprintf(stderr, "ERROR: RAYCASTING_REPARAM=\"%s\" is not rho[,sigma] (positive)\n", env_reparam);
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result && (1 > maxdeg || RAYCASTING_DEGLIMIT < maxdeg)) {
    fprintf(stderr, "ERROR: RAYCASTING_MAXDEG=%i is not within 1 and %i\n", maxdeg, RAYCASTING_DEGLIMIT);
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && NULL != env_tolerance && '\0' != *env_tolerance) {
    tolerance = strtod(env_tolerance, &end);
    if ('\0' != *end || !(0 < tolerance)) {
      fprintf(stderr, "ERROR: RAYCASTING_TOLERANCE=\"%s\" is not positive\n", env_tolerance);
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_scene_load(&scene, filename, reparam, libxs_getenv_int("RAYCASTING_NORMALIZE", 1),
      libxs_getenv_int("RAYCASTING_REPAIR", 1), libxs_getenv_int("RAYCASTING_TRIM", 1),
      libxs_getenv_int("RAYCASTING_PALETTE", -1), libxs_getenv_int("RAYCASTING_ELEVATE", 1), maxdeg, tolerance);
  }
  else memset(&scene, 0, sizeof(scene));
  if (EXIT_SUCCESS == result) {
    up = libxs_getenv_int("RAYCASTING_UP", scene.up);
    if ((NULL == env_up || '\0' == *env_up) && 2 == up) {
      fprintf(stderr, "WARN: \"%s\" was converted from IGES, z points up (RAYCASTING_UP=1: y)\n", filename);
    }
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_bins_init(&bins, &scene, nsub, width, height, RAYCASTING_TILE,
      libxs_getenv_int("RAYCASTING_VERSIONS", RAYCASTING_NVERSIONS));
  }
  else memset(&bins, 0, sizeof(bins));
  bins.bvh = (0 == harvest ? libxs_getenv_int("RAYCASTING_BVH", 1) : 0); /* harvesting: the tiles' candidates */
  if (EXIT_SUCCESS == result && 0 != check) {
    ref = (unsigned char*)malloc((size_t)RAYCASTING_RGBA * npixels);
    info = (float*)malloc(sizeof(float) * RAYCASTING_INFO * npixels);
    aux = (float*)malloc(sizeof(float) * RAYCASTING_INFO * npixels);
    if (NULL == ref || NULL == info || NULL == aux) result = EXIT_FAILURE;
    if (EXIT_SUCCESS == result && 1 < nroots) {
      dlayers = (float*)malloc(sizeof(float) * RAYCASTING_LAYER * nroots * npixels);
      rlayers = (float*)malloc(sizeof(float) * RAYCASTING_LAYER * nroots * npixels);
      if (NULL == dlayers || NULL == rlayers) result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result && 0 != harvest) {
    result = raycasting_cases_open(&cases, env_harvest, filename, reparam, libxs_getenv_int("RAYCASTING_HARVEST_ALL", 0));
  }
  if (EXIT_SUCCESS == result) result = libxstream_stream_create(&stream, "raycasting", LIBXSTREAM_STREAM_DEFAULT);
  if (EXIT_SUCCESS == result) result = libxstream_mem_host_allocate((void**)&images[0], (size_t)RAYCASTING_RGBA * npixels, stream);
  if (EXIT_SUCCESS == result && 0 != pipelined) {
    result = libxstream_mem_host_allocate((void**)&images[1], (size_t)RAYCASTING_RGBA * npixels, stream);
    if (EXIT_SUCCESS == result) result = libxstream_event_create(&events[0]);
    if (EXIT_SUCCESS == result) result = libxstream_event_create(&events[1]);
  }
  if (EXIT_SUCCESS == result) {
    registry = libxs_registry_create();
    if (NULL == registry) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) { /* a version per pair of degrees, and shading (any degrees, the same for every scene) */
    const int scenedeg = raycasting_scene_maxdeg(&scene);
    int v;
    for (v = 0; v < bins.nversions && EXIT_SUCCESS == result; ++v) {
      kernels[v] = raycasting_kernels(registry, solver, bins.versions[2 * v], bins.versions[2 * v + 1], scenedeg,
        0 < scene.ncurves ? 1 : 0, nroots, env_defines);
      if (NULL == kernels[v]) result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      shading = raycasting_kernels(registry, -1, 0, 0, maxdeg, 0, nroots, env_defines);
      if (NULL == shading) result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) { /* queued certification (solver 2): tasks per pixel, a queue too small grows */
    const int perpixel = (2 == solver ? LIBXS_MAX(libxs_getenv_int("RAYCASTING_QUEUE", 2), 1) : 0);
    result = raycasting_upload(&device, &scene, &bins, npixels, perpixel * npixels, nroots, stream);
  }
  device.mroot = -1;
  if (EXIT_SUCCESS == result && 3 == solver) { /* shells: a mesh of RAYCASTING_SHELLS times the patches' memory */
    const double factor = (NULL != getenv("RAYCASTING_SHELLS") ? atof(getenv("RAYCASTING_SHELLS")) : 4.0);
    size_t nbytes = 0;
    result = raycasting_shells_init(&shells, &scene, &bins, LIBXS_MAX(factor, 0.0) * device.nbytes);
    if (EXIT_SUCCESS == result && 0 == shells.mesh.ntriangles) {
      fprintf(stderr, "ERROR: no shells within %g times the patches' memory (RAYCASTING_SHELLS)\n", factor);
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      result = raycasting_put(&device.mvertex, shells.mesh.vertex, sizeof(float) * 3 * shells.mesh.nvertices, &nbytes, stream);
    }
    if (EXIT_SUCCESS == result) {
      result = raycasting_put(&device.mtri, shells.tri, sizeof(int) * 4 * ((size_t)shells.mesh.ntriangles + 1), &nbytes,
        stream);
    }
    if (EXIT_SUCCESS == result) {
      result = raycasting_put(&device.mtree, shells.mesh.tree, sizeof(unsigned int) * shells.mesh.nwords, &nbytes, stream);
    }
    if (EXIT_SUCCESS == result) {
      result = raycasting_put(&device.mqbox, shells.mesh.qbox, sizeof(unsigned short) * RAYCASTING_BOX * shells.mesh.nnodes,
        &nbytes, stream);
    }
    if (EXIT_SUCCESS == result) {
      result = raycasting_put(&device.mitems, shells.mesh.items, sizeof(int) * shells.mesh.ntriangles, &nbytes, stream);
    }
    if (EXIT_SUCCESS == result) {
      result = raycasting_put(&device.shells, shells.shell, sizeof(int) * 2 * LIBXS_MAX(shells.nshells, 1), &nbytes, stream);
    }
    if (EXIT_SUCCESS == result) {
      double diagonal = 0;
      int i;
      for (i = 0; i < 3; ++i) diagonal += (double)(scene.hi[i] - scene.lo[i]) * (scene.hi[i] - scene.lo[i]);
      device.eps = (float)shells.eps;
      device.mroot = (0 < shells.mesh.nnodes ? 0 : -1);
      fprintf(text, "shells: eps=%.3g of the diagonal, %i triangles, %i shells, %.2f MB (patches: %.2f MB)\n",
        shells.eps / LIBXS_MAX(sqrt(diagonal), 1E-30), shells.mesh.ntriangles, shells.nshells, nbytes / 1048576.0,
        device.nbytes / 1048576.0);
    }
  }
  if (EXIT_SUCCESS == result) {
    int v;
    fprintf(text, "%s %s %i %i %i %i: %i patches, %i candidates, versions", argv[0], filename, reqw, reqh, nframes, nsub,
      scene.npatches, bins.ncandidates);
    for (v = 0; v < bins.nversions; ++v) {
      if (0 < bins.versions[2 * v]) fprintf(text, " %ix%i", bins.versions[2 * v], bins.versions[2 * v + 1]);
      else fprintf(text, " any");
    }
    if (0 < scene.ntrimmed) fprintf(text, ", %i trimmed surfaces (%i pieces)", scene.ntrimmed, scene.ncurves);
    if (0 != bins.bvh) fprintf(text, ", trees of %i nodes", bins.nnodes);
    if (1 < nroots) fprintf(text, ", %i roots per pixel (certified)", nroots);
    fprintf(text, "\n");
    fprintf(text, "ledger: %i surfaces in the file, %i read (%i lowered), %i skipped, %i without patches", scene.nfile,
      scene.nread, scene.nlowered, scene.nskipped, scene.nempty);
    if (scene.nread + scene.nskipped + scene.nempty != scene.nfile) {
      fprintf(text, ", %i unaccounted", scene.nfile - scene.nread - scene.nskipped - scene.nempty);
    }
    fprintf(text, "; shape nodes ignored: %s\n", 0 != scene.nignored ? scene.ignored : "none");
    { /* patches: rational, and collapsed edges (equal homogeneous points, or in space only) */
      int stats[5];
      if (EXIT_SUCCESS == raycasting_scene_stats(&scene, stats)) {
        fprintf(text, "patches: %i (%i rational, degrees up to %i), an edge collapsed: %i (%i surfaces), in space only:"
          " %i (%i surfaces)\n", scene.npatches, stats[0], raycasting_scene_maxdeg(&scene), stats[1], stats[2], stats[3],
          stats[4]);
      }
    }
    fprintf(text, "stored: %.2f MB on the device (nets and cones of the candidates: %.2f MB)\n", device.nbytes / 1048576.0,
      sizeof(float) * bins.first[bins.ncandidates] / 1048576.0);
    if (NULL != getenv("RAYCASTING_TRIANGLES")) {
      result = raycasting_triangles(text, &scene, getenv("RAYCASTING_TRIANGLES"), up, reqh);
    }
    if (0 != scene.transparent && 1 == nroots) {
      fprintf(stderr, "WARN: \"%s\" has transparent materials (seen through with RAYCASTING_ROOTS=4)\n", filename);
    }
  }
  for (m = 0; m < nmeshes && EXIT_SUCCESS == result; ++m) { /* triangles within a multiple of the patches' memory */
    double diagonal = 0;
    int i;
    for (i = 0; i < 3; ++i) diagonal += (double)(scene.hi[i] - scene.lo[i]) * (scene.hi[i] - scene.lo[i]);
    result = raycasting_mesh_fit(mesh + m, &scene, mfactor[m] * device.nbytes);
    if (EXIT_SUCCESS == result && 0 == mesh[m].ntriangles) { /* left out of the comparisons */
      fprintf(text, "mesh x%g: none within %.2f MB (bounds of the patches too large)\n", mfactor[m],
        mfactor[m] * device.nbytes / 1048576.0);
    }
    if (EXIT_SUCCESS == result && 0 < mesh[m].ntriangles) result = raycasting_mesh_tree(mesh + m, 0);
    if (EXIT_SUCCESS == result && 0 < mesh[m].ntriangles) {
      fprintf(text, "mesh x%g: eps=%.3g of the diagonal, %i triangles, %i vertices, %.2f MB (patches: %.2f MB)\n", mfactor[m],
        mesh[m].eps / LIBXS_MAX(sqrt(diagonal), 1E-30), mesh[m].ntriangles, mesh[m].nvertices,
        raycasting_mesh_bytes(mesh + m) / 1048576.0, device.nbytes / 1048576.0);
    }
    if (EXIT_SUCCESS == result && 0 < mesh[m].ntriangles && NULL != getenv("RAYCASTING_MESHDUMP")) { /* mesh, depth */
      result = raycasting_meshdump(getenv("RAYCASTING_MESHDUMP"), mesh + m, mfactor[m], &scene,
        mesh[m].eps / LIBXS_MAX(sqrt(diagonal), 1E-30), (double)device.nbytes, 0 == ndumped++ ? nframes : 0, up, reqw, reqh);
    }
  }
  if (EXIT_SUCCESS == result && 3 <= check) {
    dsurf = (int*)calloc((size_t)scene.nfile * 2, sizeof(int));
    rsurf = dsurf + scene.nfile;
    if (NULL == dsurf) result = EXIT_FAILURE;
  }
  /**
   * Frames orbit the scene. Pipelined, the host bins the next frame while the device renders the current one,
   * and a frame is shown after the next one was enqueued. The first of several frames warms up (not timed).
   */
  for (f = 0; f < nframes && EXIT_SUCCESS == result; ++f) {
    const int s = (0 != pipelined ? (f & 1) : 0);
    float* const frame = frames[s];
    unsigned char* const image = images[s];
    libxs_timer_tick_t tick;
    if (1 == f || 1 == nframes) start = libxs_timer_tick();
    tick = libxs_timer_tick();
    raycasting_camera(frame, &scene, 0.6 + 2.0 * M_PI * f / nframes, up, reqw, reqh);
    frame[14] = (float)nroots;
    frame[15] = alpha;
    if (0 == bins.bvh) result = raycasting_bins_update(&bins, frame, width, height); /* else nothing per frame */
    if (0 < f || 1 == nframes) binning += libxs_timer_duration(tick, libxs_timer_tick());
    if (EXIT_SUCCESS == result) {
      result = raycasting_render(stream, kernels, shading, &device, &bins, frame, width, height, solver, continuation);
    }
    if (EXIT_SUCCESS == result) {
      result = libxstream_mem_copy_d2h(device.image, image, (size_t)RAYCASTING_RGBA * npixels, stream);
    }
    if (EXIT_SUCCESS == result && 2 == solver) { /* tasks asked for (a queue too small renders again) */
      result = libxstream_mem_copy_d2h(device.counters, asked[s], sizeof(int) * 3, stream);
      ran[s] = device.capacity;
    }
    if (0 != pipelined && 0 < f) { /* show the previous frame while this one renders */
      if (EXIT_SUCCESS == result) result = libxstream_event_record(events[s], stream);
      if (EXIT_SUCCESS == result) result = libxstream_event_sync(events[1 - s]);
      if (EXIT_SUCCESS == result && ran[1 - s] < asked[1 - s][2]) {
        result = raycasting_redo(stream, kernels, shading, &device, &bins, frames[1 - s], images[1 - s], asked[1 - s],
          width, height, solver, continuation);
        ++nredo;
      }
      if (EXIT_SUCCESS == result) result = raycasting_show(images[1 - s], size, pitch, f - 1, nframes, preview, png, video, &nrows);
      if (EXIT_SUCCESS == result && nframes == f + 1) { /* last frame */
        result = libxstream_event_sync(events[s]);
        if (EXIT_SUCCESS == result && ran[s] < asked[s][2]) {
          result = raycasting_redo(stream, kernels, shading, &device, &bins, frame, image, asked[s], width, height, solver,
            continuation);
          ++nredo;
        }
        if (EXIT_SUCCESS == result) result = raycasting_show(image, size, pitch, f, nframes, preview, png, video, &nrows);
      }
      else raycasting_bins_swap(&bins); /* the next frame bins into the arrays of the frame shown */
    }
    else if (EXIT_SUCCESS == result) { /* frame by frame, or the first frame (warm-up) shown by the next one */
      if (0 != pipelined) result = libxstream_event_record(events[s], stream);
      if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
      if (EXIT_SUCCESS == result && ran[s] < asked[s][2]) {
        result = raycasting_redo(stream, kernels, shading, &device, &bins, frame, image, asked[s], width, height, solver,
          continuation);
        ++nredo;
      }
      if (EXIT_SUCCESS == result && NULL != ref) {
        result = raycasting_cpu_render(ref, aux, &scene, &bins, 3 == solver ? &shells : NULL, frame, width, height, solver,
          continuation);
        if (EXIT_SUCCESS == result) ndiff = LIBXS_MAX(ndiff, raycasting_diff(image, ref, npixels));
      }
      if (EXIT_SUCCESS == result && 2 <= check) {
        result = libxstream_mem_copy_d2h(device.info, info, sizeof(float) * RAYCASTING_INFO * npixels, stream);
        if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
        if (EXIT_SUCCESS == result) result = raycasting_ref_render(aux, &scene, frame, width, height);
        if (EXIT_SUCCESS == result && 0 != harvest) {
          result = raycasting_cases_harvest(&cases, &scene, &bins, frame, f, width, height, info, aux);
        }
        if (EXIT_SUCCESS == result) {
          int i;
          for (i = 0; i < npixels; ++i) nsteps += info[RAYCASTING_INFO * i + 1];
          for (i = 0; i < npixels; i += 16) { /* 16 neighbours in a row: SIMD lanes wait for the busiest */
            float most = 0;
            int j;
            for (j = i; j < LIBXS_MIN(i + 16, npixels); ++j) most = LIBXS_MAX(most, info[RAYCASTING_INFO * j + 1]);
            nlanes += 16 * most;
          }
          raycasting_compare(counts, image, info, aux, npixels);
          raycasting_outline(outline, info, aux, width, height);
          if (NULL != dsurf) { /* census: surface of the nearest patch, device and reference (both where they agree) */
            for (i = 0; i < npixels; ++i) {
              const int dp = (int)info[RAYCASTING_INFO * i + 2], rp = (int)aux[RAYCASTING_INFO * i + 2];
              const int ds = (0 <= dp && dp < scene.npatches ? scene.surface[dp] : -1);
              const int rs = (0 <= rp && rp < scene.npatches ? scene.surface[rp] : -1);
              const int same = (0 <= ds && 0 <= rs && ds != rs
                                && 0 > raycasting_cases_kind(info[RAYCASTING_INFO * i], aux[RAYCASTING_INFO * i]));
              if (0 <= ds) ++dsurf[ds];
              if (0 <= rs) ++rsurf[rs];
              if (0 != same) { /* coincident surfaces, e.g., one twice in the file */
                ++dsurf[rs];
                ++rsurf[ds];
              }
            }
          }
          for (m = 0; m < nmeshes && EXIT_SUCCESS == result; ++m) { /* meshes against the reference: the device's info reused */
            if (0 < mesh[m].ntriangles) result = raycasting_mesh_render(info, mesh + m, &scene, frame, width, height, 1);
            for (i = 0; i < npixels && EXIT_SUCCESS == result && 0 < mesh[m].ntriangles; ++i) {
              const int kind = raycasting_cases_kind(info[RAYCASTING_INFO * i], aux[RAYCASTING_INFO * i]);
              const double tref = aux[RAYCASTING_INFO * i], t = info[RAYCASTING_INFO * i];
              if (0 <= tref) ++mcounts[m][3];
              if (0 <= kind) ++mcounts[m][kind];
              if (0 <= tref && 0 <= t && 0 < tref) { /* depth deviation (kind 2 beyond 1E-3) */
                mdepth[m][0] += fabs(t - tref) / tref;
                ++mdepth[m][1];
              }
            }
          }
        }
        if (EXIT_SUCCESS == result && 1 < nroots) { /* all roots wanted against the reference */
          result = libxstream_mem_copy_d2h(device.layers, dlayers, sizeof(float) * RAYCASTING_LAYER * nroots * npixels, stream);
          if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
          if (EXIT_SUCCESS == result) result = raycasting_ref_layers(rlayers, &scene, frame, width, height, nroots);
          if (EXIT_SUCCESS == result) raycasting_layers(nlayers, dlayers, rlayers, nroots, npixels);
        }
      }
      if (EXIT_SUCCESS == result && 0 == pipelined) {
        result = raycasting_show(image, size, pitch, f, nframes, preview, png, video, &nrows);
      }
      if (EXIT_SUCCESS == result && 0 == pipelined && (0 < f || 1 == nframes)) {
        duration += libxs_timer_duration(tick, libxs_timer_tick());
        ++ntimed;
      }
    }
  }
  if (EXIT_SUCCESS == result && 0 != pipelined) { /* timed as a whole: frames overlap */
    duration = libxs_timer_duration(start, libxs_timer_tick());
    ntimed = nframes - 1;
  }
  if (EXIT_SUCCESS == result) {
    const double seconds = duration / LIBXS_MAX(ntimed, 1);
    fprintf(text, "raycasting: %i frames %.3f ms/frame (%.1f fps) binning %.3f ms %i items (last frame)", nframes,
      1E3 * seconds, 0 < seconds ? (1.0 / seconds) : 0.0, 1E3 * binning / LIBXS_MAX(ntimed, 1), bins.nitems);
    if (NULL != ref) fprintf(text, " differing pixels=%i (%.2f%%)", ndiff, 100.0 * ndiff / npixels);
    if (0 < nredo) fprintf(text, " queue of %i tasks (%i frames again)", device.capacity, nredo);
    fprintf(text, "\n");
    if (NULL != ref && 0 != solver) { /* the host's reference: decisions of the certificate, all frames */
      double tally[RAYCASTING_NTALLY], ncand;
      int k, last = RAYCASTING_TALLY_DEPTH;
      raycasting_cpu_tally(tally, 0);
      ncand = LIBXS_MAX(tally[RAYCASTING_TALLY_CAND], 1);
      fprintf(text, "certificate: candidates=%.0f cone=%.1f%% coefficients=%.1f%% mixed=%.1f%% limit=%.0f signs=%.0f"
        " pieces per level:", tally[RAYCASTING_TALLY_CAND], 100.0 * tally[RAYCASTING_TALLY_CONE] / ncand,
        100.0 * tally[RAYCASTING_TALLY_COEF] / ncand, 100.0 * tally[RAYCASTING_TALLY_MIXED] / ncand,
        tally[RAYCASTING_TALLY_LIMIT], tally[RAYCASTING_TALLY_SIGN]);
      for (k = RAYCASTING_TALLY_DEPTH; k < RAYCASTING_NTALLY; ++k) if (0 < tally[k]) last = k;
      for (k = RAYCASTING_TALLY_DEPTH; k <= last; ++k) fprintf(text, " %.0f", tally[k]);
      fprintf(text, "\n");
    }
    if (2 <= check) { /* percentages of the surface pixels, steps per pixel of all frames */
      const double n = LIBXS_MAX(counts[3], 1);
      const char* const name = (0 == solver ? "newton" : (1 == solver ? "certified" : (3 == solver ? "shells"
                                                                                   : "newton+certified")));
      fprintf(text, "%s: missed=%.2f%% false=%.2f%% other=%.2f%% %s/pixel=%.1f (busiest of 16: %.1f)\n", name,
        100.0 * counts[0] / n, 100.0 * counts[1] / n, 100.0 * counts[2] / n, 0 == solver ? "steps" : "pieces",
        nsteps / ((double)npixels * nframes), nlanes / ((double)npixels * nframes));
      fprintf(text, "outline: pixels=%.2f%% %s/pixel=%.1f inside=%.1f\n",
        100.0 * outline[0] / LIBXS_MAX(outline[0] + outline[2], 1), 0 == solver ? "steps" : "pieces",
        outline[1] / LIBXS_MAX(outline[0], 1), outline[3] / LIBXS_MAX(outline[2], 1));
      for (m = 0; m < nmeshes; ++m) if (0 < mesh[m].ntriangles) {
        const double nref = LIBXS_MAX(mcounts[m][3], 1);
        fprintf(text, "mesh x%g: missed=%.2f%% false=%.2f%% other=%.2f%% depth=%.2e\n", mfactor[m],
          100.0 * mcounts[m][0] / nref, 100.0 * mcounts[m][1] / nref, 100.0 * mcounts[m][2] / nref,
          mdepth[m][0] / LIBXS_MAX(mdepth[m][1], 1));
      }
      if (1 < nroots) { /* percentages of the surface pixels */
        fprintf(text, "roots in order: differing=%.2f%% all %i found=%.2f%%\n", 100.0 * nlayers[0] / n, nroots,
          100.0 * nlayers[1] / n);
      }
    }
    if (NULL != dsurf) { /* lost: seen by the reference (2 pixels at least), never by the device */
      int s, nd = 0, nr = 0, nlost = 0, nextra = 0;
      for (s = 0; s < scene.nfile; ++s) {
        nd += (0 < dsurf[s]);
        nr += (0 < rsurf[s]);
        nextra += (0 < dsurf[s] && 0 == rsurf[s]);
        if (2 <= rsurf[s] && 0 == dsurf[s]) {
          if (8 > nlost) fprintf(text, "census: lost surface %i (%i pixels of the reference)\n", s, rsurf[s]);
          ++nlost;
        }
      }
      fprintf(text, "census: %i of %i surfaces visible (reference: %i) over %i frames, lost %i, extra %i\n", nd,
        scene.nfile, nr, nframes, nlost, nextra);
      if (0 != nlost) result = EXIT_FAILURE;
    }
    if (0 != harvest) fprintf(text, "harvested: %i cases into %s\n", cases.ncases, env_harvest);
    if (NULL != ref && ndiff > npixels / 100) result = EXIT_FAILURE;
  }
  raycasting_kernels_release(registry);
  raycasting_release(&device);
  if (NULL != events[0]) libxstream_event_destroy(events[0]);
  if (NULL != events[1]) libxstream_event_destroy(events[1]);
  if (NULL != images[0]) libxstream_mem_host_deallocate(images[0], stream);
  if (NULL != images[1]) libxstream_mem_host_deallocate(images[1], stream);
  if (NULL != stream) libxstream_stream_destroy(stream);
  libxstream_finalize();
  raycasting_bins_release(&bins);
  raycasting_shells_release(&shells);
  raycasting_cases_release(&cases);
  for (m = 0; m < nmeshes; ++m) raycasting_mesh_release(mesh + m);
  raycasting_scene_release(&scene);
  free(ref);
  free(info);
  free(dsurf);
  free(aux);
  free(dlayers);
  free(rlayers);
  if (NULL != video && stdout != video) fclose(video);
  if (EXIT_SUCCESS != result) fprintf(stderr, "ERROR: raycasting failed (%i)\n", result);
  return (EXIT_SUCCESS == result ? EXIT_SUCCESS : EXIT_FAILURE);
}
