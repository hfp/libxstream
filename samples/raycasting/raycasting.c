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


typedef struct raycasting_device_t {
  void *points, *patches, *materials, *domain, *patch, *offset, *items, *frame, *image;
  size_t maxitems;
} raycasting_device_t;


static int raycasting_build(cl_kernel* kernel);
static int raycasting_build(cl_kernel* kernel)
{
  char flags[LIBXSTREAM_BUFFERSIZE];
  cl_program program = NULL;
  const int nchars = LIBXS_SNPRINTF(flags, sizeof(flags), "-DBEZIER_MAXDEG=%i", RAYCASTING_MAXDEG);
  int result = ((0 < nchars && (int)sizeof(flags) > nchars) ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_program(0 /*source_kind*/, OPENCL_KERNELS_SOURCE_RAYCASTING, "raycasting", flags,
      NULL /*options*/, NULL /*try*/, NULL /*try_ok*/, NULL /*exts*/, 0 /*nexts*/, &program);
  }
  if (EXIT_SUCCESS == result) result = libxstream_opencl_kernel_query(program, "raycasting", kernel);
  if (NULL != program) clReleaseProgram(program); /* the kernel keeps what it needs */
  return result;
}


/* Allocates device memory and copies size bytes of host into it. */
static int raycasting_put(void** dev, const void* host, size_t size, libxstream_stream_t* stream);
static int raycasting_put(void** dev, const void* host, size_t size, libxstream_stream_t* stream)
{
  int result = libxstream_mem_allocate(dev, size);
  if (EXIT_SUCCESS == result) result = libxstream_mem_copy_h2d(host, *dev, size, stream);
  return result;
}


/* Copies the scene and the candidates, which stay the same over all frames. */
static int raycasting_upload(raycasting_device_t* device, const raycasting_scene_t* scene,
  const raycasting_bins_t* bins, int npixels, libxstream_stream_t* stream);
static int raycasting_upload(raycasting_device_t* device, const raycasting_scene_t* scene,
  const raycasting_bins_t* bins, int npixels, libxstream_stream_t* stream)
{
  const size_t ntiles = (size_t)bins->ntiles_x * bins->ntiles_y;
  int result = raycasting_put(&device->points, scene->points, sizeof(float) * 3 * scene->npoints, stream);
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(
      &device->patches, scene->patches, sizeof(int) * RAYCASTING_PATCH * scene->npatches, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(
      &device->materials, scene->materials, sizeof(float) * RAYCASTING_MATERIAL * scene->nmaterials, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(
      &device->domain, bins->domain, sizeof(float) * RAYCASTING_DOMAIN * bins->ncandidates, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = raycasting_put(&device->patch, bins->patch, sizeof(int) * bins->ncandidates, stream);
  }
  if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->offset, sizeof(int) * (ntiles + 1));
  if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->frame, sizeof(float) * RAYCASTING_FRAME);
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_allocate(&device->image, (size_t)RAYCASTING_RGBA * npixels);
  }
  return result;
}


static void raycasting_release(raycasting_device_t* device);
static void raycasting_release(raycasting_device_t* device)
{
  if (NULL != device->points) libxstream_mem_deallocate(device->points);
  if (NULL != device->patches) libxstream_mem_deallocate(device->patches);
  if (NULL != device->materials) libxstream_mem_deallocate(device->materials);
  if (NULL != device->domain) libxstream_mem_deallocate(device->domain);
  if (NULL != device->patch) libxstream_mem_deallocate(device->patch);
  if (NULL != device->offset) libxstream_mem_deallocate(device->offset);
  if (NULL != device->items) libxstream_mem_deallocate(device->items);
  if (NULL != device->frame) libxstream_mem_deallocate(device->frame);
  if (NULL != device->image) libxstream_mem_deallocate(device->image);
  memset(device, 0, sizeof(*device));
}


/* Copies what changes with the camera, and renders one frame into the device image. */
static int raycasting_render(libxstream_stream_t* stream, cl_kernel kernel, raycasting_device_t* device,
  const raycasting_bins_t* bins, const float frame[], int width, int height);
static int raycasting_render(libxstream_stream_t* stream, cl_kernel kernel, raycasting_device_t* device,
  const raycasting_bins_t* bins, const float frame[], int width, int height)
{
  const size_t ntiles = (size_t)bins->ntiles_x * bins->ntiles_y, nitems = LIBXS_MAX(bins->nitems, 1);
  size_t global[2];
  int result = EXIT_SUCCESS;
  if (device->maxitems < nitems) { /* grows with the number of items, never shrinks */
    if (NULL != device->items) result = libxstream_mem_deallocate(device->items);
    device->items = NULL;
    device->maxitems = 0;
    if (EXIT_SUCCESS == result) result = libxstream_mem_allocate(&device->items, sizeof(int) * nitems);
    if (EXIT_SUCCESS == result) device->maxitems = nitems;
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_copy_h2d(bins->offset, device->offset, sizeof(int) * (ntiles + 1), stream);
  }
  if (EXIT_SUCCESS == result && 0 < bins->nitems) {
    result = libxstream_mem_copy_h2d(bins->items, device->items, sizeof(int) * bins->nitems, stream);
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_mem_copy_h2d(frame, device->frame, sizeof(float) * RAYCASTING_FRAME, stream);
  }
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 0, device->image);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 1, device->points);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 2, device->patches);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 3, device->materials);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 4, device->domain);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 5, device->patch);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 6, device->offset);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 7, device->items);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_set_kernel_ptr(kernel, 8, device->frame);
  if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 9, sizeof(int), &width);
  if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 10, sizeof(int), &height);
  if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 11, sizeof(int), &bins->tile);
  if (EXIT_SUCCESS == result) result = clSetKernelArg(kernel, 12, sizeof(int), &bins->ntiles_x);
  global[0] = (size_t)width;
  global[1] = (size_t)height;
  if (EXIT_SUCCESS == result) result = libxstream_opencl_launch(stream, kernel, 2, NULL, global, NULL, 0, NULL, NULL);
  return result;
}


/* Number of pixels where a channel differs by more than a few steps. */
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


int main(int argc, char* argv[])
{
  /* arguments and their defaults: scene, image width and height, frames (orbit), sub-patches per side */
  const char* const filename = (1 < argc ? argv[1] : "data/utah_teapot.iv");
  const int width = LIBXS_MAX(2 < argc ? atoi(argv[2]) : 320, 1);
  const int height = LIBXS_MAX(3 < argc ? atoi(argv[3]) : (width * 3 / 4), 1);
  const int nframes = LIBXS_MAX(4 < argc ? atoi(argv[4]) : 1, 1);
  const int nsub = LIBXS_MAX(5 < argc ? atoi(argv[5]) : 3, 1);
  const char *const env_up = getenv("RAYCASTING_UP"), *const env_preview = getenv("RAYCASTING_PREVIEW");
  const char *const env_png = getenv("RAYCASTING_PNG"), *const env_check = getenv("RAYCASTING_CHECK");
  const char *const env_columns = getenv("COLUMNS");
  const int up = (NULL != env_up ? atoi(env_up) : 1), check = (NULL != env_check ? atoi(env_check) : 0);
  const int preview = (NULL != env_preview ? atoi(env_preview)
                                           : (0 != RAYCASTING_ISATTY(stdout)
                                                 ? (NULL != env_columns ? atoi(env_columns) : 80) : 0));
  const char* const png = (NULL != env_png ? env_png : "raycasting.png");
  const int npixels = width * height;
  unsigned char *image = (unsigned char*)malloc((size_t)RAYCASTING_RGBA * npixels), *ref = NULL;
  libxstream_stream_t* stream = NULL;
  raycasting_device_t device;
  raycasting_scene_t scene;
  raycasting_bins_t bins;
  cl_kernel kernel = NULL;
  double duration = 0;
  float frame[RAYCASTING_FRAME];
  size_t size[2];
  int result = (NULL != image ? libxstream_init() : EXIT_FAILURE), f, nrows = 0, ndiff = 0;
  memset(&device, 0, sizeof(device));
  size[0] = (size_t)width;
  size[1] = (size_t)height;
  if (EXIT_SUCCESS == result) result = raycasting_scene_load(&scene, filename);
  else memset(&scene, 0, sizeof(scene));
  if (EXIT_SUCCESS == result) result = raycasting_bins_init(&bins, &scene, nsub, width, height, RAYCASTING_TILE);
  else memset(&bins, 0, sizeof(bins));
  if (EXIT_SUCCESS == result && 0 != check) {
    ref = (unsigned char*)malloc((size_t)RAYCASTING_RGBA * npixels);
    if (NULL == ref) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) result = libxstream_stream_create(&stream, "raycasting", LIBXSTREAM_STREAM_DEFAULT);
  if (EXIT_SUCCESS == result) result = raycasting_build(&kernel);
  if (EXIT_SUCCESS == result) result = raycasting_upload(&device, &scene, &bins, npixels, stream);
  if (EXIT_SUCCESS == result) {
    printf("%s %s %i %i %i %i: %i patches, %i candidates\n", argv[0], filename, width, height, nframes, nsub,
      scene.npatches, bins.ncandidates);
  }
  for (f = 0; f < nframes && EXIT_SUCCESS == result; ++f) {
    const libxs_timer_tick_t start = libxs_timer_tick();
    raycasting_camera(frame, &scene, 0.6 + 2 * 3.14159265358979323846 * f / nframes, up, width, height);
    result = raycasting_bins_update(&bins, frame, width, height);
    if (EXIT_SUCCESS == result) result = raycasting_render(stream, kernel, &device, &bins, frame, width, height);
    if (EXIT_SUCCESS == result) {
      result = libxstream_mem_copy_d2h(device.image, image, (size_t)RAYCASTING_RGBA * npixels, stream);
    }
    if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
    if (EXIT_SUCCESS == result) duration += libxs_timer_duration(start, libxs_timer_tick());
    if (EXIT_SUCCESS == result && NULL != ref) {
      result = raycasting_cpu_render(ref, &scene, &bins, frame, width, height);
      if (EXIT_SUCCESS == result) ndiff = LIBXS_MAX(ndiff, raycasting_diff(image, ref, npixels));
    }
    if (EXIT_SUCCESS == result && 0 < preview) {
      libxs_term_info_t term;
      memset(&term, 0, sizeof(term));
      term.columns = preview;
      term.rewind = nrows; /* overdraw the previous frame */
      nrows = libxs_term_write(stdout, size, NULL, RAYCASTING_RGBA, LIBXS_DATATYPE_U8, image, &term);
      if (0 > nrows) result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result && '\0' != *png && (NULL != strchr(png, '%') || nframes == f + 1)) {
      libxs_mhd_write_info_t info;
      char name[1024];
      memset(&info, 0, sizeof(info));
      info.range[1] = 255; /* identity, i.e., no rescaling */
      if (0 < LIBXS_SNPRINTF(name, sizeof(name), png, f)) {
        result = libxs_png_write(name, size, NULL, RAYCASTING_RGBA, LIBXS_DATATYPE_U8, image, &info);
      }
      else result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) {
    printf("raycasting: %i frames %.3f ms/frame %i items (last frame)", nframes, 1E3 * duration / nframes,
      bins.nitems);
    if (NULL != ref) printf(" differing pixels=%i (%.2f%%)", ndiff, 100.0 * ndiff / npixels);
    printf("\n");
    if (NULL != ref && ndiff > npixels / 100) result = EXIT_FAILURE;
  }
  if (NULL != kernel) clReleaseKernel(kernel);
  raycasting_release(&device);
  if (NULL != stream) libxstream_stream_destroy(stream);
  libxstream_finalize();
  raycasting_bins_release(&bins);
  raycasting_scene_release(&scene);
  free(image);
  free(ref);
  if (EXIT_SUCCESS != result) fprintf(stderr, "ERROR: raycasting failed (%i)\n", result);
  return (EXIT_SUCCESS == result ? EXIT_SUCCESS : EXIT_FAILURE);
}
