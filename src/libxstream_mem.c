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
#include <libxs/libxs_mem.h>
#include <string.h>
#if defined(_OPENMP)
# include <omp.h>
#endif
#if defined(_WIN32)
# include <Windows.h>
#else
# if !defined(__linux__) && defined(__APPLE__) && defined(__MACH__)
#   include <sys/types.h>
#   include <sys/sysctl.h>
# endif
# include <unistd.h>
#endif

#if !defined(LIBXSTREAM_MEM_ALLOC)
# if 1
#   define LIBXSTREAM_MEM_ALLOC(SIZE, ALIGNMENT) libxs_malloc(libxstream_opencl_config.pool_hst, SIZE, ALIGNMENT)
#   define LIBXSTREAM_MEM_FREE(PTR) libxs_free(PTR)
# else
#   define LIBXSTREAM_MEM_ALLOC(SIZE, ALIGNMENT) aligned_alloc(ALIGNMENT, SIZE)
#   define LIBXSTREAM_MEM_FREE(PTR) free(PTR)
# endif
#endif
#if !defined(LIBXSTREAM_MEM_ALIGNSCALE)
# define LIBXSTREAM_MEM_ALIGNSCALE 8
#endif
/**
 * Intel USM: the host pool prefers host memory over shared memory. Host memory is
 * pinned and read by the device in place, whereas shared memory may migrate, and
 * as a copy source it measured about a third slower.
 */
#if !defined(LIBXSTREAM_MEM_UNIFIED_SHARED) && 0
# define LIBXSTREAM_MEM_UNIFIED_SHARED
#endif
/**
 * A window rather than a mirror of the operand: a larger transfer is chunked,
 * which bounds the extra host memory per transferring thread.
 */
#if !defined(LIBXSTREAM_MEM_STAGE_MIN)
# define LIBXSTREAM_MEM_STAGE_MIN (1 << 20)
#endif
/**
 * NVIDIA's runtime fails clEnqueueFillBuffer for a range ending at or beyond this many
 * pattern elements into a buffer, wherever the range starts; copies and writes are not
 * affected. Zeros therefore take the widest pattern the range is a multiple of (at most
 * LIBXSTREAM_MEM_FILL_PMAX bytes). A range still out of reach is seeded (by a fill of at most
 * LIBXSTREAM_MEM_FILL_SEED bytes where that works, else by LIBXSTREAM_MEM_FILL_HSEED bytes
 * from the host) and doubled by copies inside the buffer.
 */
#if !defined(LIBXSTREAM_MEM_FILL_NVMAX)
# define LIBXSTREAM_MEM_FILL_NVMAX ((size_t)1 << 31)
#endif
#if !defined(LIBXSTREAM_MEM_FILL_PMAX)
# define LIBXSTREAM_MEM_FILL_PMAX 128
#endif
#if !defined(LIBXSTREAM_MEM_FILL_SEED)
# define LIBXSTREAM_MEM_FILL_SEED ((size_t)1 << 26)
#endif
#if !defined(LIBXSTREAM_MEM_FILL_HSEED)
# define LIBXSTREAM_MEM_FILL_HSEED 256
#endif
/**
 * Staging pays only if the copy outruns the pageable transport it replaces,
 * which a serial copy does not. More threads stop helping, so the count is
 * capped rather than taken from the team size.
 *
 * It needs both a parallel copy and a per-thread window: without OpenMP the
 * copy is slower than the transport it replaces, and without TLS a thread
 * losing the race for the window falls back to it silently.
 */
#if defined(_OPENMP) && !defined(LIBXS_NO_TLS)
# define LIBXSTREAM_MEM_STAGING
#endif
#if !defined(LIBXSTREAM_MEM_SVM_INTEL) && 0
# define LIBXSTREAM_MEM_SVM_INTEL
#endif
#if !defined(LIBXSTREAM_MEM_HST_INTEL) && 0
# define LIBXSTREAM_MEM_HST_INTEL
#endif
#if !defined(LIBXSTREAM_MEM_SVM_USM) && 0
# define LIBXSTREAM_MEM_SVM_USM
#endif
#if !defined(LIBXSTREAM_MEM_DEBUG) && 0
# if !defined(NDEBUG)
#   define LIBXSTREAM_MEM_DEBUG
# endif
#endif


#if defined(LIBXSTREAM_MEM_STAGING)
/**
 * Thread-local rather than shared so that no transfer can lose a race for it
 * and fall back silently to the transport this exists to avoid. Released
 * with the context at finalize.
 */
static LIBXS_TLS void* libxstream_mem_stage_ptr = NULL;
static LIBXS_TLS size_t libxstream_mem_stage_nbytes = 0;
#endif


LIBXSTREAM_API_INTERN int libxstream_memptr_register(cl_mem /*memory*/, void** /*memptr_out*/);
LIBXSTREAM_API_INTERN int libxstream_memptr_register(cl_mem memory, void** memptr_out)
{
  static const char source[] =
    "kernel void memptr(global unsigned long* ptr) {\n"
    "  const union { global unsigned long* p; unsigned long u; } cast = { ptr };\n"
    "  const size_t i = get_global_id(0);\n"
    "  ptr[i] = cast.u + i;\n"
    "}\n";
  libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  libxstream_opencl_info_memptr_t* info = NULL;
  const size_t size = 1;
  int result = EXIT_SUCCESS;
  void* memptr = NULL;

  assert(NULL != memptr_out && NULL != memory);
  assert(NULL != devinfo->stream.queue);
  assert(sizeof(size_t) == sizeof(cl_ulong));

  LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  if (devinfo->context != devinfo->memptr_context) {
    if (NULL != devinfo->memptr_kernel) {
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseKernel(devinfo->memptr_kernel));
      devinfo->memptr_kernel = NULL;
    }
    devinfo->memptr_context = NULL;
  }
  if (NULL == devinfo->memptr_kernel) {
    result = libxstream_opencl_kernel(0, source, "memptr",
      NULL, NULL, NULL, NULL, NULL, 0, &devinfo->memptr_kernel, NULL /*program*/);
    if (EXIT_SUCCESS == result) devinfo->memptr_context = devinfo->context;
  }
  CL_CHECK(result, clSetKernelArg(devinfo->memptr_kernel, 0, sizeof(cl_mem), &memory));
  if (EXIT_SUCCESS == result) {
    result = clEnqueueNDRangeKernel(devinfo->stream.queue, devinfo->memptr_kernel,
      1, NULL, &size, NULL, 0, NULL, NULL);
  }
  /* The shared kernel needed the lock up to here; the argument was captured at enqueue. */
  LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  if (EXIT_SUCCESS == result) {
    result = clEnqueueReadBuffer(devinfo->stream.queue, memory, CL_TRUE,
      0, sizeof(void*), &memptr, 0, NULL, NULL);
  }
  assert(EXIT_SUCCESS != result || NULL != memptr);
  if (EXIT_SUCCESS == result) { /* published under the lock the lookups scan with */
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    info = (libxstream_opencl_info_memptr_t*)libxs_pmalloc(
      (void**)libxstream_opencl_config.memptrs, &libxstream_opencl_config.nmemptrs);
    if (NULL != info) {
      info->memory = memory;
      info->memptr = memptr;
    }
    else result = EXIT_FAILURE;
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  }

  *memptr_out = memptr;
  return result;
}


/**
 * Takes the base of the allocation and its padded size rather than the
 * aligned pointer handed to the caller: registration is page-granular and
 * cudaHostUnregister accepts only the pointer that was registered. Failure
 * is not an error; the memory merely stays pageable.
 */
LIBXSTREAM_API_INTERN void libxstream_mem_host_register(void* /*memptr*/, size_t /*nbytes*/);
LIBXSTREAM_API_INTERN void libxstream_mem_host_register(void* memptr, size_t nbytes)
{
  if (NULL != libxstream_opencl_config.cudaHostRegister && NULL != memptr) {
    /* cudaHostRegisterPortable: pinned in every context, i.e. also after cudaSetDevice */
    const int status = libxstream_opencl_config.cudaHostRegister(memptr, nbytes, 0x01);
    LIBXS_ATOMIC_SIZE(LIBXS_ATOMIC_ADD_FETCH)(&libxstream_opencl_config.nhostreg, 1, LIBXS_ATOMIC_RELAXED);
    if (EXIT_SUCCESS == status) {
      LIBXS_ATOMIC_SIZE(LIBXS_ATOMIC_ADD_FETCH)(&libxstream_opencl_config.nhostreg_ok, 1, LIBXS_ATOMIC_RELAXED);
    }
  }
}


/**
 * Must run before the memory is given back: CUDA holding a mapping of pages
 * the OpenCL runtime released is a use-after-free inside the CUDA driver.
 * Acceptance is not tracked, so a rejected allocation is unregistered in
 * vain.
 */
LIBXSTREAM_API_INTERN void libxstream_mem_host_unregister(void* /*memptr*/);
LIBXSTREAM_API_INTERN void libxstream_mem_host_unregister(void* memptr)
{
  if (NULL != libxstream_opencl_config.cudaHostUnregister && NULL != memptr &&
      0 != libxstream_opencl_config.nhostreg_ok)
  {
    LIBXS_ELIDE_RESULT(int, libxstream_opencl_config.cudaHostUnregister(memptr));
  }
}


/** Whether libxstream_mem_host_allocate serves from the host pool (libxstream_mem_hst_xmalloc). */
LIBXSTREAM_API_INTERN int libxstream_mem_hst_pooled(void);
LIBXSTREAM_API_INTERN int libxstream_mem_hst_pooled(void)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  return (NULL != libxstream_opencl_config.pool_hst && (
#if (1 >= LIBXSTREAM_USM)
    NULL != devinfo->clMemFreeINTEL ||
#endif
#if (0 != LIBXSTREAM_USM)
    0 != devinfo->usm ||
#endif
    NULL == devinfo->context)) ? 1 : 0;
}


/** Whether libxstream_mem_allocate serves from the device pool. */
static int libxstream_mem_dev_pooled(void)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  return (NULL != libxstream_opencl_config.pool_dev && (
#if (1 >= LIBXSTREAM_USM)
    NULL != devinfo->clDeviceMemAllocINTEL ||
    NULL != devinfo->clSharedMemAllocINTEL ||
#endif
#if (0 != LIBXSTREAM_USM)
    0 != devinfo->usm ||
#endif
    0 /*sentinel*/)) ? 1 : 0;
}


LIBXSTREAM_API int libxstream_mem_pooled(void)
{
  return (0 != libxstream_mem_hst_pooled() ? 1 : 0) | (0 != libxstream_mem_dev_pooled() ? 2 : 0);
}


/** Decides once which kind of memory the host pool allocates (libxstream_opencl_mem_hst_t). */
LIBXSTREAM_API_INTERN void libxstream_mem_hst_resolve(void);
LIBXSTREAM_API_INTERN void libxstream_mem_hst_resolve(void)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  if (libxstream_opencl_mem_hst_unknown == libxstream_opencl_config.mem_hst) {
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    if (libxstream_opencl_mem_hst_unknown == libxstream_opencl_config.mem_hst) {
      libxstream_opencl_config.mem_hst = libxstream_opencl_mem_hst_malloc;
#if (1 >= LIBXSTREAM_USM)
      /**
       * Intel MPI without its offload support cannot read Intel USM host memory across
       * processes. Only a gap is filled: an explicit I_MPI_OFFLOAD stays in effect, even
       * where it fails.
       */
      if (NULL != devinfo->clMemFreeINTEL && (0 != libxstream_mpi_usm_host() || NULL != getenv("I_MPI_OFFLOAD"))) {
# if defined(LIBXSTREAM_MEM_UNIFIED_SHARED)
        const int host = (NULL == devinfo->clSharedMemAllocINTEL);
# else
        const int host = (NULL != devinfo->clHostMemAllocINTEL);
# endif
        if (0 != host && NULL != devinfo->clHostMemAllocINTEL) {
          libxstream_opencl_config.mem_hst = libxstream_opencl_mem_hst_host_intel;
          libxstream_opencl_config.pool_hst_clHostMemAllocINTEL = devinfo->clHostMemAllocINTEL;
          libxstream_opencl_config.pool_hst_clMemFreeINTEL = devinfo->clMemFreeINTEL;
        }
        else if (NULL != devinfo->clSharedMemAllocINTEL) {
          libxstream_opencl_config.mem_hst = libxstream_opencl_mem_hst_shared_intel;
          libxstream_opencl_config.pool_hst_clSharedMemAllocINTEL = devinfo->clSharedMemAllocINTEL;
          libxstream_opencl_config.pool_hst_clMemFreeINTEL = devinfo->clMemFreeINTEL;
        }
      }
#endif
#if (0 != LIBXSTREAM_USM)
      if (libxstream_opencl_mem_hst_malloc == libxstream_opencl_config.mem_hst &&
          0 != devinfo->usm && 0 != devinfo->unified)
      {
        libxstream_opencl_config.mem_hst = libxstream_opencl_mem_hst_svm;
      }
#endif
      if (libxstream_opencl_mem_hst_malloc != libxstream_opencl_config.mem_hst) {
        libxstream_opencl_config.pool_hst_context = devinfo->context;
        libxstream_opencl_config.pool_hst_device = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
#if (0 != LIBXSTREAM_USM)
        libxstream_opencl_config.pool_hst_usm = devinfo->usm;
#endif
        if (NULL != libxstream_opencl_config.pool_hst_context &&
            EXIT_SUCCESS != clRetainContext(libxstream_opencl_config.pool_hst_context))
        {
          libxstream_opencl_config.pool_hst_context = NULL;
          libxstream_opencl_config.mem_hst = libxstream_opencl_mem_hst_malloc;
        }
      }
#if (0 != LIBXSTREAM_USM)
      if (libxstream_opencl_mem_hst_svm == libxstream_opencl_config.mem_hst) {
        libxstream_opencl_config.pool_hst_queue = devinfo->stream.queue;
        if ((0 == ((CL_DEVICE_SVM_FINE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) &
                   libxstream_opencl_config.pool_hst_usm) && NULL == libxstream_opencl_config.pool_hst_queue) ||
            (NULL != libxstream_opencl_config.pool_hst_queue &&
             EXIT_SUCCESS != clRetainCommandQueue(libxstream_opencl_config.pool_hst_queue)))
        {
          libxstream_opencl_config.pool_hst_queue = NULL;
          if (NULL != libxstream_opencl_config.pool_hst_context) {
            LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseContext(libxstream_opencl_config.pool_hst_context));
            libxstream_opencl_config.pool_hst_context = NULL;
          }
          libxstream_opencl_config.mem_hst = libxstream_opencl_mem_hst_malloc;
        }
      }
#endif
    }
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  }
}


LIBXSTREAM_API_INTERN void* libxstream_mem_hst_xmalloc(size_t size, const void* extra)
{
  void* result = NULL;
  int status = EXIT_SUCCESS;
  LIBXS_UNUSED(extra);
  libxstream_mem_hst_resolve();
  switch (libxstream_opencl_config.mem_hst) {
    case libxstream_opencl_mem_hst_shared_intel: {
#if (1 >= LIBXSTREAM_USM)
      result = libxstream_opencl_config.pool_hst_clSharedMemAllocINTEL(
        libxstream_opencl_config.pool_hst_context, libxstream_opencl_config.pool_hst_device, NULL, size, 0, &status);
#endif
    } break;
    case libxstream_opencl_mem_hst_host_intel: {
#if (1 >= LIBXSTREAM_USM)
      result = libxstream_opencl_config.pool_hst_clHostMemAllocINTEL(
        libxstream_opencl_config.pool_hst_context, NULL, size, 0, &status);
#endif
    } break;
    case libxstream_opencl_mem_hst_svm: {
#if (0 != LIBXSTREAM_USM)
      const int svmflags = (0 != ((CL_DEVICE_SVM_FINE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) &
                  libxstream_opencl_config.pool_hst_usm)
                            ? CL_MEM_SVM_FINE_GRAIN_BUFFER : 0);
      result = clSVMAlloc(libxstream_opencl_config.pool_hst_context,
        (cl_svm_mem_flags)(CL_MEM_READ_WRITE | svmflags), size, 0);
      if (NULL != result && 0 == svmflags) {
        status = clEnqueueSVMMap(libxstream_opencl_config.pool_hst_queue, CL_TRUE,
          (CL_MAP_READ | CL_MAP_WRITE), result, size, 0, NULL, NULL);
        if (EXIT_SUCCESS != status) {
          clSVMFree(libxstream_opencl_config.pool_hst_context, result);
          result = NULL;
        }
      }
#endif
    } break;
    default: {
      result = malloc(size);
    } break;
  }
  if (EXIT_SUCCESS != status) result = NULL;
  /**
   * Registered here rather than per libxs_malloc because the pool hands out
   * pointers into these blocks: registration is page-granular, so two
   * sub-allocations sharing a page would collide and freeing one would unpin
   * the other.
   */
  if (libxstream_opencl_mem_hst_malloc != libxstream_opencl_config.mem_hst) {
    libxstream_mem_host_register(result, size);
  }
  return result;
}


LIBXSTREAM_API_INTERN void libxstream_mem_hst_xfree(void* pointer, const void* extra)
{
  LIBXS_UNUSED(extra);
  if (libxstream_opencl_mem_hst_malloc != libxstream_opencl_config.mem_hst) {
    libxstream_mem_host_unregister(pointer);
  }
  switch (libxstream_opencl_config.mem_hst) {
    case libxstream_opencl_mem_hst_shared_intel:
    case libxstream_opencl_mem_hst_host_intel: {
#if (1 >= LIBXSTREAM_USM)
      libxstream_opencl_config.pool_hst_clMemFreeINTEL(libxstream_opencl_config.pool_hst_context, pointer);
#endif
    } break;
    case libxstream_opencl_mem_hst_svm: {
#if (0 != LIBXSTREAM_USM)
      if (0 == ((CL_DEVICE_SVM_FINE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) & libxstream_opencl_config.pool_hst_usm)) {
        LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clEnqueueSVMUnmap(libxstream_opencl_config.pool_hst_queue, pointer, 0, NULL, NULL));
      }
      clSVMFree(libxstream_opencl_config.pool_hst_context, pointer);
#endif
    } break;
    default: {
      free(pointer);
    } break;
  }
}


LIBXSTREAM_API_INTERN void* libxstream_mem_dev_xmalloc(size_t size, const void* extra)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  void* result = NULL;
  int status = EXIT_SUCCESS;
  LIBXS_UNUSED(extra);
#if (1 >= LIBXSTREAM_USM)
  if (NULL != devinfo->clDeviceMemAllocINTEL) {
    const cl_device_id did = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
# if defined(LIBXSTREAM_XHINTS)
    if (0 != (8 & libxstream_opencl_config.xhints) && 0 != devinfo->intel && 0 == devinfo->unified) {
      const cl_ulong props[] = {0x4195 /*CL_MEM_ALLOC_FLAGS_INTEL*/, (1u << 22), 0};
      result = devinfo->clDeviceMemAllocINTEL(devinfo->context, did, props, size, 0, &status);
      if (CL_SUCCESS != status) { result = NULL; status = EXIT_SUCCESS; }
    }
    if (NULL == result)
# endif
    {
      result = devinfo->clDeviceMemAllocINTEL(devinfo->context, did, NULL, size, 0, &status);
    }
  }
  else if (NULL != devinfo->clSharedMemAllocINTEL) {
    const cl_device_id did = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
# if defined(LIBXSTREAM_XHINTS)
    if (0 != (8 & libxstream_opencl_config.xhints) && 0 != devinfo->intel && 0 == devinfo->unified) {
      const cl_ulong props[] = {0x4195 /*CL_MEM_ALLOC_FLAGS_INTEL*/, (1u << 22), 0};
      result = devinfo->clSharedMemAllocINTEL(devinfo->context, did, props, size, 0, &status);
      if (CL_SUCCESS != status) { result = NULL; status = EXIT_SUCCESS; }
    }
    if (NULL == result)
# endif
    {
      result = devinfo->clSharedMemAllocINTEL(devinfo->context, did, NULL, size, 0, &status);
    }
  }
  else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
    cl_svm_mem_flags svmflags = CL_MEM_READ_WRITE;
    if (0 != ((CL_DEVICE_SVM_FINE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) & devinfo->usm)) {
      svmflags |= CL_MEM_SVM_FINE_GRAIN_BUFFER;
    }
# if defined(LIBXSTREAM_XHINTS)
    if (0 != (8 & libxstream_opencl_config.xhints) && 0 != devinfo->intel && 0 == devinfo->unified &&
        0 != (CL_DEVICE_SVM_ATOMICS & devinfo->usm))
    {
      svmflags |= CL_MEM_SVM_ATOMICS;
    }
# endif
    result = clSVMAlloc(devinfo->context, svmflags, size, 0);
  }
  else
#endif
  {
    LIBXS_UNUSED(devinfo);
  }
  return (EXIT_SUCCESS == status) ? result : NULL;
}


LIBXSTREAM_API_INTERN void libxstream_mem_dev_xfree(void* pointer, const void* extra)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  /**
   * The stream recorded at allocation need not outlive the buffer: the pool is
   * drained at finalization, after the application destroyed its streams, and
   * a destroyed stream has nothing left to wait for.
   */
  if (NULL != extra) {
    const uintptr_t addr = (uintptr_t)extra;
    const libxstream_opencl_stream_t* const str = (const libxstream_opencl_stream_t*)addr;
    if (NULL != str->queue) libxstream_stream_sync((libxstream_stream_t*)addr);
  }
#if (1 >= LIBXSTREAM_USM)
  if (NULL != devinfo->clMemFreeINTEL) {
    devinfo->clMemFreeINTEL(devinfo->context, pointer);
  }
  else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
    clSVMFree(devinfo->context, pointer);
  }
  else
#endif
  {
    LIBXS_UNUSED(devinfo);
    LIBXS_UNUSED(pointer);
  }
}


/**
 * Release the sub-buffers created for pointers into the given parent buffer.
 * Caller holds lock_memory.
 */
LIBXSTREAM_API_INTERN void libxstream_opencl_subbuffer_release(cl_mem parent);
LIBXSTREAM_API_INTERN void libxstream_opencl_subbuffer_release(cl_mem parent)
{
  size_t i = 0;
  assert(NULL != parent);
  for (; i < libxstream_opencl_config.nsubs; ++i) {
    if (parent == libxstream_opencl_config.subs[i].parent) {
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(libxstream_opencl_config.subs[i].memory));
      libxstream_opencl_config.subs[i].memory = NULL;
      libxstream_opencl_config.subs[i].parent = NULL;
    }
  }
}


LIBXSTREAM_API int libxstream_mem_dev_allocate_hint(void** dev_mem, size_t nbytes, int hint)
{
  libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = EXIT_SUCCESS;
  void* memptr = NULL;
  LIBXS_STATIC_ASSERT(0 == (LIBXSTREAM_MEM_POOLED &
    (libxstream_opencl_mem_hint_atomics | libxstream_opencl_mem_hint_compress)));
  assert(NULL != dev_mem && NULL != devinfo->context);
  if (0 != (LIBXSTREAM_MEM_POOLED & hint)) {
    result = libxstream_mem_allocate(&memptr, nbytes);
  }
  else if (0 != nbytes) {
    libxstream_mem_release_poll(0 /*no wait*/);
#if (1 >= LIBXSTREAM_USM)
    if (NULL != devinfo->clDeviceMemAllocINTEL) {
      const cl_device_id did = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
      cl_int status = CL_SUCCESS;
# if defined(LIBXSTREAM_XHINTS)
      if (libxstream_opencl_mem_hint_compress != hint && 0 != devinfo->intel && 0 == devinfo->unified) {
        const cl_ulong props[] = {0x4195 /*CL_MEM_ALLOC_FLAGS_INTEL*/, (1u << 22), 0};
        memptr = devinfo->clDeviceMemAllocINTEL(devinfo->context, did, props, nbytes, 0, &status);
        if (CL_SUCCESS != status) memptr = NULL;
      }
      if (NULL == memptr)
# endif
      {
        memptr = devinfo->clDeviceMemAllocINTEL(devinfo->context, did, NULL, nbytes, 0, &status);
        if (CL_SUCCESS != status) { memptr = NULL; result = EXIT_FAILURE; }
      }
    }
    else if (NULL != devinfo->clSharedMemAllocINTEL) {
      const cl_device_id did = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
      cl_int status = CL_SUCCESS;
# if defined(LIBXSTREAM_XHINTS)
      if (libxstream_opencl_mem_hint_compress != hint && 0 != devinfo->intel && 0 == devinfo->unified) {
        const cl_ulong props[] = {0x4195 /*CL_MEM_ALLOC_FLAGS_INTEL*/, (1u << 22), 0};
        memptr = devinfo->clSharedMemAllocINTEL(devinfo->context, did, props, nbytes, 0, &status);
        if (CL_SUCCESS != status) memptr = NULL;
      }
      if (NULL == memptr)
# endif
      {
        memptr = devinfo->clSharedMemAllocINTEL(devinfo->context, did, NULL, nbytes, 0, &status);
        if (CL_SUCCESS != status) { memptr = NULL; result = EXIT_FAILURE; }
      }
    }
    else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
      cl_svm_mem_flags svmflags = CL_MEM_READ_WRITE;
      if (0 != ((CL_DEVICE_SVM_FINE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) & devinfo->usm)) {
        svmflags |= CL_MEM_SVM_FINE_GRAIN_BUFFER;
      }
# if defined(LIBXSTREAM_XHINTS)
      if (libxstream_opencl_mem_hint_compress != hint && 0 != devinfo->intel && 0 == devinfo->unified &&
          0 != (CL_DEVICE_SVM_ATOMICS & devinfo->usm))
      {
        svmflags |= CL_MEM_SVM_ATOMICS;
      }
# endif
      memptr = clSVMAlloc(devinfo->context, svmflags, nbytes, 0);
      if (NULL == memptr) result = EXIT_FAILURE;
    }
    else
#endif
    {
      cl_mem memory = NULL;
      const cl_mem_flags flags = (cl_mem_flags)(CL_MEM_READ_WRITE |
#   if defined(LIBXSTREAM_XHINTS)
        ((libxstream_opencl_mem_hint_compress != hint && 0 != devinfo->intel && 0 == devinfo->unified) ? (1u << 22) : 0)
#   else
        0
#   endif
      );
      /* At least a pointer: libxstream_memptr_register stores the address in the buffer. */
      memory = clCreateBuffer(devinfo->context, flags, LIBXS_MAX(sizeof(void*), nbytes), NULL, &result);
      if (EXIT_SUCCESS == result && NULL != memory) {
        result = libxstream_memptr_register(memory, &memptr);
        if (EXIT_SUCCESS != result) {
          LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(memory));
          memptr = NULL;
        }
      }
    }
  }
  *dev_mem = memptr;
  CL_RETURN(result, "");
}


/** Frees device memory that no command uses anymore (not pooled). */
static int libxstream_mem_dev_free(void* dev_mem)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = EXIT_SUCCESS;
  if (NULL != dev_mem) {
#if (1 >= LIBXSTREAM_USM)
    if (NULL != devinfo->clMemFreeINTEL) {
      result = devinfo->clMemFreeINTEL(devinfo->context, dev_mem);
    }
    else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
      clSVMFree(devinfo->context, dev_mem);
    }
    else
#endif
    {
      libxstream_opencl_info_memptr_t* info = NULL;
      LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
      info = libxstream_opencl_info_devptr_modify(NULL, dev_mem, 1, NULL, NULL);
      if (NULL != info && info->memptr == dev_mem && NULL != info->memory) {
        libxstream_opencl_info_memptr_t* const pfree = libxstream_opencl_config.memptrs[libxstream_opencl_config.nmemptrs];
        /* sub-buffers of this buffer are owned here (see libxstream_opencl_subbuffer) */
        libxstream_opencl_subbuffer_release(info->memory);
        LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(info->memory));
        libxs_pfree(pfree, (void**)libxstream_opencl_config.memptrs, &libxstream_opencl_config.nmemptrs);
        *info = *pfree;
        LIBXS_MEMZERO(pfree);
      }
      LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    }
  }
  return result;
}


/** Frees non-pooled host or device memory that no command uses anymore. */
static int libxstream_mem_free(void* pointer, int device)
{
  int result = EXIT_SUCCESS;
  if (0 != device) {
    result = libxstream_mem_dev_free(pointer);
  }
  else if (NULL != pointer) {
    libxstream_mem_hst_xfree(pointer, NULL);
  }
  return result;
}


LIBXSTREAM_API_INTERN void libxstream_mem_release_poll(int wait)
{
  libxstream_opencl_release_t *pending, *keep = NULL, *last = NULL;
  LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  pending = libxstream_opencl_config.releases;
  libxstream_opencl_config.releases = NULL;
  LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  while (NULL != pending) { /* outside the lock: freeing device memory takes it */
    libxstream_opencl_release_t* const release = pending;
    int done = 1;
    cl_uint i;
    pending = release->next;
    if (0 != wait) {
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clWaitForEvents(release->nevents, release->events));
    }
    else {
      for (i = 0; i < release->nevents && 0 != done; ++i) { /* an erroneous status counts as completed */
        cl_int status = CL_COMPLETE;
        if (EXIT_SUCCESS == clGetEventInfo(release->events[i], CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, NULL) &&
            CL_COMPLETE < status)
        {
          done = 0;
        }
      }
    }
    if (0 != done) {
      for (i = 0; i < release->nevents; ++i) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(release->events[i]));
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == libxstream_mem_free(release->pointer, release->device));
      free(release->events);
      free(release);
    }
    else {
      if (NULL == keep) last = release;
      release->next = keep;
      keep = release;
    }
  }
  if (NULL != keep) { /* releases deferred meanwhile stay in front */
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    last->next = libxstream_opencl_config.releases;
    libxstream_opencl_config.releases = keep;
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  }
}


/**
 * Like cudaFree/cudaFreeHost no command may use the memory anymore, but the
 * release does not wait for that: it is deferred until a marker in every
 * command queue completed (see libxstream_opencl_release_t).
 */
static int libxstream_mem_release(void* pointer, int device)
{
  int result = EXIT_SUCCESS;
  if (NULL != pointer) {
    cl_event* events = NULL;
    cl_uint nevents = 0;
    result = libxstream_opencl_device_markers(&events, &nevents);
    if (EXIT_SUCCESS == result && 0 != nevents) {
      libxstream_opencl_release_t* const release = (libxstream_opencl_release_t*)malloc(sizeof(libxstream_opencl_release_t));
      if (NULL != release) {
        release->pointer = pointer;
        release->events = events;
        release->nevents = nevents;
        release->device = device;
        LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
        release->next = libxstream_opencl_config.releases;
        libxstream_opencl_config.releases = release;
        LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
      }
      else { /* no record: wait for the markers */
        cl_uint i;
        result = clWaitForEvents(nevents, events);
        for (i = 0; i < nevents; ++i) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(events[i]));
        free(events);
        if (EXIT_SUCCESS == result) result = libxstream_mem_free(pointer, device);
      }
    }
    else if (EXIT_SUCCESS == result) { /* no command queue, hence no command */
      result = libxstream_mem_free(pointer, device);
    }
    else { /* no markers: synchronize */
      result = libxstream_device_sync();
      if (EXIT_SUCCESS == result) result = libxstream_mem_free(pointer, device);
    }
    libxstream_mem_release_poll(0 /*no wait*/);
  }
  return result;
}


LIBXSTREAM_API int libxstream_mem_dev_deallocate_hint(void* dev_mem, int hint)
{
  int result = EXIT_SUCCESS;
  if (0 != (LIBXSTREAM_MEM_POOLED & hint)) {
    result = libxstream_mem_deallocate(dev_mem);
  }
  else {
    result = libxstream_mem_release(dev_mem, 1 /*device*/);
  }
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_mem_host_allocate_hint(void** host_mem, size_t nbytes, int hint)
{
  int result = EXIT_SUCCESS;
  assert(NULL != host_mem);
  if (0 == (LIBXSTREAM_MEM_POOLED & hint) && 0 != libxstream_mem_hst_pooled()) {
    libxstream_mem_release_poll(0 /*no wait*/);
    *host_mem = (0 != nbytes ? libxstream_mem_hst_xmalloc(nbytes, NULL) : NULL);
    if (0 != nbytes && NULL == *host_mem) result = EXIT_FAILURE;
  }
  else { /* pooled, or host memory that is not pooled anyway */
    result = libxstream_mem_host_allocate(host_mem, nbytes, NULL);
  }
  return result;
}


LIBXSTREAM_API int libxstream_mem_host_deallocate_hint(void* host_mem, int hint)
{
  int result = EXIT_SUCCESS;
  if (0 == (LIBXSTREAM_MEM_POOLED & hint) && 0 != libxstream_mem_hst_pooled()) {
    result = libxstream_mem_release(host_mem, 0 /*host*/);
  }
  else {
    result = libxstream_mem_host_deallocate(host_mem, NULL);
  }
  return result;
}


LIBXSTREAM_API libxstream_opencl_info_memptr_t* libxstream_opencl_info_hostptr(const void* memory)
{
  libxstream_opencl_info_memptr_t* result = NULL;
  if (NULL == libxstream_opencl_config.device.clHostMemAllocINTEL &&
#if (0 != LIBXSTREAM_USM)
      0 == libxstream_opencl_config.device.usm &&
#endif
      NULL != memory)
  {
    assert(sizeof(libxstream_opencl_info_memptr_t) < (uintptr_t)memory);
    result = (libxstream_opencl_info_memptr_t*)((uintptr_t)memory - sizeof(libxstream_opencl_info_memptr_t));
  }
  return result;
}


LIBXSTREAM_API libxstream_opencl_info_memptr_t* libxstream_opencl_info_devptr_modify(
  libxs_lock_t* lock, void* memory, size_t elsize, const size_t* amount, size_t* offset)
{
  libxstream_opencl_info_memptr_t* result = NULL;
#if !defined(LIBXSTREAM_MEM_DEBUG)
  LIBXS_UNUSED(amount);
#endif
  if (NULL != memory) {
    assert(NULL != libxstream_opencl_config.device.context);
    if (/* USM-pointer */
#if (0 != LIBXSTREAM_USM)
      0 != libxstream_opencl_config.device.usm ||
#endif
      NULL != libxstream_opencl_config.device.clDeviceMemAllocINTEL ||
      NULL != libxstream_opencl_config.device.clSharedMemAllocINTEL)
    { /* assume only first item of libxstream_opencl_info_memptr_t is accessed */
      assert(0 != libxstream_opencl_config.device.usm || NULL != libxstream_opencl_config.device.clDeviceMemAllocINTEL ||
        NULL != libxstream_opencl_config.device.clSharedMemAllocINTEL);
      result = NULL; /*(libxstream_opencl_info_memptr_t*)memory*/
      if (NULL != offset) *offset = 0;
    }
    else { /* info-augmented pointer */
      const uintptr_t pointer = (uintptr_t)memory;
      const size_t n = LIBXSTREAM_MAXNITEMS * libxstream_opencl_config.nthreads;
      size_t hit = (size_t)-1, i;
      const libxstream_opencl_info_memptr_t* miss = NULL;
      assert(0 == libxstream_opencl_config.device.usm && NULL == libxstream_opencl_config.device.clDeviceMemAllocINTEL &&
        NULL == libxstream_opencl_config.device.clSharedMemAllocINTEL);
      assert(NULL != libxstream_opencl_config.memptrs);
      if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
      for (i = libxstream_opencl_config.nmemptrs; i < n; ++i) {
        libxstream_opencl_info_memptr_t* const info = libxstream_opencl_config.memptrs[i];
        if (NULL != info) {
          const uintptr_t memptr = (uintptr_t)info->memptr;
          if (memptr == pointer) { /* fast-path */
            if (NULL != offset) *offset = 0;
            result = info;
            break;
          }
          else if (memptr < pointer && NULL != offset) {
            size_t d = pointer - memptr, s = d;
            assert(0 < elsize && 0 != d);
            if (d < hit) miss = info;
            if (d < hit && (1 == elsize || 0 == (d % elsize)) &&
#if defined(LIBXSTREAM_MEM_DEBUG) /* TODO: verify enclosed conditions */
                (EXIT_SUCCESS == clGetMemObjectInfo(info->memory, CL_MEM_SIZE, sizeof(size_t), &s, NULL)) &&
                (NULL == amount || (*amount * elsize + d) <= s) &&
#endif
                (1 == elsize || 0 == (s % elsize)) && d <= s)
            {
              *offset = (1 == elsize ? d : (d / elsize));
              result = info;
              hit = d;
            }
#if defined(LIBXSTREAM_MEM_DEBUG)
            else if (d < hit && 0 != libxstream_opencl_config.debug && 0 != libxstream_opencl_config.verbosity) {
              fprintf(stderr, "ERROR ACC/OpenCL: memory=%p pointer=%p size=%llu offset=%llu info failed\n",
                (const void*)info->memory, info->memptr, (unsigned long long)s,
                (unsigned long long)(1 == elsize ? d : (d / elsize)));
            }
#endif
          }
        }
        else break;
      }
      if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
      if (NULL == result && 0 != libxstream_opencl_config.debug && 0 != libxstream_opencl_config.verbosity) {
        fprintf(stderr, "ERROR ACC/OpenCL: pointer=%p base=%p size=%llu offset=%llu registry=%llu/%llu info failed\n",
          memory, NULL != miss ? miss->memptr : NULL,
          (unsigned long long)(NULL != amount ? (*amount * elsize) : 0),
          (unsigned long long)(NULL != miss ? (pointer - (uintptr_t)miss->memptr) : 0),
          (unsigned long long)(n - libxstream_opencl_config.nmemptrs),
          (unsigned long long)n);
      }
    }
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_info_devptr_lock(libxstream_opencl_info_memptr_t* info, libxs_lock_t* lock, const void* memory,
  size_t elsize, const size_t* amount, size_t* offset)
{
  const libxstream_opencl_info_memptr_t* meminfo = NULL;
  int result = EXIT_SUCCESS;
  void* non_const;
  LIBXS_UNION_ASSIGN(void*, non_const, const void*, memory);
  /* Held until the entry is copied: the lookup's result does not outlive the lock. */
  if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
  meminfo = libxstream_opencl_info_devptr_modify(NULL, non_const, elsize, amount, offset);
  assert(NULL != info);
  if (NULL == meminfo) { /* USM-pointer */
    if (
#if (0 != LIBXSTREAM_USM)
      0 != libxstream_opencl_config.device.usm ||
#endif
      NULL != libxstream_opencl_config.device.clDeviceMemAllocINTEL ||
      NULL != libxstream_opencl_config.device.clSharedMemAllocINTEL)
    {
      LIBXS_MEMZERO(info);
      info->memory = (cl_mem)non_const;
    }
    else result = EXIT_FAILURE;
  }
  else { /* info-augmented pointer */
    assert(NULL != libxstream_opencl_config.device.context);
    LIBXS_ASSIGN(info, meminfo);
    info->memory = (cl_mem)meminfo->memptr;
  }
  if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
  return result;
}


LIBXSTREAM_API int libxstream_opencl_info_devptr(
  libxstream_opencl_info_memptr_t* info, const void* memory, size_t elsize, const size_t* amount, size_t* offset)
{
  libxs_lock_t* const lock_memory = ((
#if (0 != LIBXSTREAM_USM)
                                       0 != libxstream_opencl_config.device.usm ||
#endif
                                       NULL != libxstream_opencl_config.device.clSetKernelArgMemPointerINTEL)
                                       ? NULL /* no lock required */
                                       : libxstream_opencl_config.lock_memory);
  return libxstream_opencl_info_devptr_lock(info, lock_memory, memory, elsize, amount, offset);
}


/**
 * Buffer and offset of a device pointer, read out under lock_memory, or NULL for
 * a USM-pointer. Values rather than the entry: freeing any buffer moves the
 * table's last entry into the freed slot, so an entry pointer held past the lock
 * is relocated or zeroed by the deallocation of an unrelated buffer.
 */
static cl_mem libxstream_mem_devbuf(const void* dev_mem, size_t* nbytes, size_t* offset, void** memptr)
{
  const libxstream_opencl_info_memptr_t* info;
  cl_mem result = NULL;
  void* nconst;
  LIBXS_UNION_ASSIGN(void*, nconst, const void*, dev_mem);
  LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  info = libxstream_opencl_info_devptr_modify(NULL, nconst, 1 /*elsize*/, nbytes, offset);
  if (NULL != info) {
    result = info->memory;
    if (NULL != memptr) *memptr = info->memptr;
  }
  LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  return result;
}


LIBXSTREAM_API_INTERN int libxstream_mem_host_deallocate_internal(void* /*host_ptr*/, cl_command_queue /*queue*/);
LIBXSTREAM_API_INTERN int libxstream_mem_host_deallocate_internal(void* host_ptr, cl_command_queue queue)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = EXIT_FAILURE;
#if (1 >= LIBXSTREAM_USM)
  if (NULL != devinfo->clMemFreeINTEL) {
# if defined(LIBXSTREAM_MEM_SVM_INTEL) || defined(LIBXSTREAM_MEM_HST_INTEL)
    result = devinfo->clMemFreeINTEL(devinfo->context, host_ptr);
# else
    LIBXSTREAM_MEM_FREE(host_ptr);
    result = EXIT_SUCCESS;
# endif
  }
  else
#endif
#if (0 != LIBXSTREAM_USM) && ((1 >= LIBXSTREAM_USM) || defined(LIBXSTREAM_MEM_SVM_USM))
  if (0 != devinfo->usm && 0 != devinfo->unified) {
    if (0 == ((CL_DEVICE_SVM_FINE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) & devinfo->usm)) {
      result = clEnqueueSVMUnmap(queue, host_ptr, 0, NULL, NULL); /* clSVMFree below synchronizes */
    }
    else result = EXIT_SUCCESS;
    clSVMFree(devinfo->context, host_ptr);
  }
  else
#endif
  {
    LIBXS_UNUSED(queue);
    LIBXSTREAM_MEM_FREE(host_ptr);
    result = EXIT_SUCCESS;
  }
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_mem_host_allocate(void** host_mem, size_t nbytes, libxstream_stream_t* stream)
{
  void* result_ptr = NULL;
  assert(NULL != host_mem);
  if (0 != nbytes) {
    const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
    if (0 != libxstream_mem_hst_pooled()) {
      result_ptr = libxs_malloc(libxstream_opencl_config.pool_hst, nbytes, LIBXS_MALLOC_NATIVE);
    }
    else if (NULL != devinfo->context) {
      const libxstream_opencl_stream_t* str;
      int alignment = LIBXS_MAX(0x10000, sizeof(void*));
      int result = EXIT_SUCCESS;
      void* host_ptr = NULL;
      cl_mem memory = NULL;
      const size_t size_meminfo = sizeof(libxstream_opencl_info_memptr_t);
      int memflags = CL_MEM_ALLOC_HOST_PTR;
      str = (NULL != stream ? stream : libxstream_opencl_stream_default());
      assert(NULL != str);
      if ((LIBXSTREAM_MEM_ALIGNSCALE * LIBXS_CACHELINE) <= nbytes) {
        const int a = ((LIBXSTREAM_MEM_ALIGNSCALE * LIBXSTREAM_MAXALIGN) <= nbytes ? LIBXSTREAM_MAXALIGN : LIBXS_CACHELINE);
        if (alignment < a) alignment = a;
      }
      nbytes += alignment + size_meminfo - 1;
#if defined(LIBXSTREAM_XHINTS)
      if (0 != (4 & libxstream_opencl_config.xhints) && (0 != devinfo->nv || NULL != (LIBXSTREAM_XHINTS))) {
        host_ptr = LIBXSTREAM_MEM_ALLOC(nbytes, alignment);
        if (NULL != host_ptr) memflags = CL_MEM_USE_HOST_PTR;
      }
#endif
      memory = clCreateBuffer(devinfo->context, (cl_mem_flags)(CL_MEM_READ_WRITE | memflags), nbytes, host_ptr, &result);
      if (EXIT_SUCCESS == result) {
        void* mapped = host_ptr;
        if (NULL == host_ptr) {
          const int track = (LIBXSTREAM_STREAM_TRACK(stream) ? libxstream_stream_enter(stream) : 0);
          mapped = clEnqueueMapBuffer(str->queue, memory, CL_TRUE /*always block*/,
#if defined(LIBXSTREAM_XHINTS) && (defined(CL_VERSION_1_2) || defined(CL_MAP_WRITE_INVALIDATE_REGION))
            (16 & libxstream_opencl_config.xhints) ? CL_MAP_WRITE_INVALIDATE_REGION :
#endif
                                                   (CL_MAP_READ | CL_MAP_WRITE),
            0 /*offset*/, nbytes, 0, NULL, NULL, &result);
          if (0 != track) libxstream_stream_leave(stream, track, NULL, 0 /*shared*/); /* last command not known */
        }
        assert(EXIT_SUCCESS == result || NULL == mapped);
        if (EXIT_SUCCESS == result) {
          const uintptr_t address = (uintptr_t)mapped;
          const uintptr_t aligned = LIBXS_UP2(address + size_meminfo, alignment);
          libxstream_opencl_info_memptr_t* const meminfo = (libxstream_opencl_info_memptr_t*)(aligned - size_meminfo);
          assert(address + size_meminfo <= aligned && NULL != meminfo);
          meminfo->memory = memory;
          meminfo->memptr = mapped;
          result_ptr = (void*)aligned;
          assert(meminfo == libxstream_opencl_info_hostptr(result_ptr));
          libxstream_mem_host_register(mapped, nbytes);
        }
      }
      if (NULL == result_ptr) {
        if (NULL != memory) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(memory));
        if (NULL != host_ptr) LIBXSTREAM_MEM_FREE(host_ptr);
      }
    }
  }
  *host_mem = result_ptr;
  return (NULL != result_ptr || 0 == nbytes) ? EXIT_SUCCESS : EXIT_FAILURE;
}


LIBXSTREAM_API int libxstream_mem_host_device_accessible(void)
{
  int result = 0;
  if (0 != libxstream_mem_hst_pooled() && NULL != libxstream_opencl_config.device.context) {
    libxstream_mem_hst_resolve();
    switch (libxstream_opencl_config.mem_hst) {
      case libxstream_opencl_mem_hst_shared_intel:
      case libxstream_opencl_mem_hst_host_intel: result = 1; break;
#if (0 != LIBXSTREAM_USM)
      case libxstream_opencl_mem_hst_svm: { /* coarse-grain stays mapped, hence is not coherent */
        result = (0 != ((CL_DEVICE_SVM_FINE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) &
                        libxstream_opencl_config.pool_hst_usm));
      } break;
#endif
      default: break;
    }
  }
  return result;
}


LIBXSTREAM_API int libxstream_mem_host_deallocate(void* host_mem, libxstream_stream_t* stream)
{
  int result = EXIT_SUCCESS;
  if (NULL != host_mem) {
    const libxstream_opencl_info_memptr_t* const meminfo = libxstream_opencl_info_hostptr(host_mem);
    if (NULL == meminfo || NULL == meminfo->memory) { /* USM/SVM pointer */
      libxs_free(host_mem);
    }
    else { /* info-augmented pointer (clCreateBuffer path) */
      const libxstream_opencl_stream_t* const str = (NULL != stream ? stream : libxstream_opencl_stream_default());
      const libxstream_opencl_info_memptr_t info = *meminfo;
      int result_release = EXIT_SUCCESS;
      void* host_ptr = NULL;
      assert(NULL != str);
      libxstream_mem_host_unregister(info.memptr);
      if (EXIT_SUCCESS == clGetMemObjectInfo(info.memory, CL_MEM_HOST_PTR, sizeof(void*), &host_ptr, NULL) && NULL != host_ptr) {
        LIBXSTREAM_MEM_FREE(host_ptr);
      }
      else {
        const int track = (LIBXSTREAM_STREAM_TRACK(stream) ? libxstream_stream_enter(stream) : 0);
        result = clEnqueueUnmapMemObject(str->queue, info.memory, info.memptr, 0, NULL, NULL);
        if (0 != track) libxstream_stream_leave(stream, track, NULL, 0 /*shared*/); /* last command not known */
      }
      result_release = clReleaseMemObject(info.memory);
      if (EXIT_SUCCESS == result) result = result_release;
    }
  }
  CL_RETURN(result, "");
}


/**
 * Whether a declared range becomes a host buffer (pinmem): no CUDA runtime registers it,
 * and device memory is a buffer the copy can pair it with. A pointer copy from the
 * range would leave the runtime locking it per transfer, registered or not. AMD only:
 * its runtime uses the caller's memory in place, aligned or not, whereas a runtime may
 * keep a copy of it, which would miss what the host writes after the declaration.
 */
static int libxstream_mem_pinbuf_route(void)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  return (NULL == libxstream_opencl_config.cudaHostRegister && NULL != devinfo->context && 0 != devinfo->amd
#if (1 >= LIBXSTREAM_USM)
           && NULL == devinfo->clEnqueueMemcpyINTEL
#endif
#if (0 != LIBXSTREAM_USM)
           && 0 == devinfo->usm
#endif
           ) ? 1 : 0;
}


LIBXSTREAM_API_INTERN void libxstream_mem_host_pin_apply(void)
{
  libxstream_pin_resolve(); /* outside the lock: it may load a vendor runtime */
  if (2 <= libxstream_opencl_config.pin && 0 != libxstream_opencl_config.npins) {
    const int pinbuf = libxstream_mem_pinbuf_route();
    size_t i;
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    for (i = 0; i < libxstream_opencl_config.npins; ++i) {
      if (0 == libxstream_opencl_config.pinreg[i]) {
        void* range;
        LIBXS_UNION_ASSIGN(void*, range, const void*, libxstream_opencl_config.pinptr[i]);
        if (0 != pinbuf) { /* failure is not an error: the range stays pageable */
          cl_int status = CL_SUCCESS;
          const cl_mem memory = clCreateBuffer(libxstream_opencl_config.device.context,
            (cl_mem_flags)(CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR), libxstream_opencl_config.pinsize[i], range, &status);
          libxstream_opencl_config.pinmem[i] = (CL_SUCCESS == status ? memory : NULL);
        }
        else libxstream_mem_host_register(range, libxstream_opencl_config.pinsize[i]);
        libxstream_opencl_config.pinreg[i] = 1;
      }
    }
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  }
}


LIBXSTREAM_API_INTERN void libxstream_mem_host_pin_release(void)
{
  if (0 != libxstream_opencl_config.npins && NULL != libxstream_opencl_config.lock_memory) {
    size_t i;
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    for (i = 0; i < libxstream_opencl_config.npins; ++i) {
      if (NULL != libxstream_opencl_config.pinmem[i]) {
        LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(libxstream_opencl_config.pinmem[i]));
        libxstream_opencl_config.pinmem[i] = NULL;
        libxstream_opencl_config.pinreg[i] = 0;
      }
    }
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  }
}


LIBXSTREAM_API int libxstream_mem_host_pin(void* host_mem, size_t nbytes)
{
  int result = EXIT_SUCCESS;
  if (NULL != host_mem && 0 != nbytes) {
    /* this can be the first call into the library, and the mode is read below */
    if (NULL == libxstream_opencl_config.lock_main) libxstream_opencl_setup();
    /**
     * A declaration must not bring up a device: the mode is a device trait, so
     * the range is recorded first and the mode applied to it afterwards, which
     * is also what carries a range declared before any device existed.
     */
    if (0 != libxstream_opencl_config.pin) {
      LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
      if (libxstream_opencl_config.npins < (LIBXSTREAM_MAXNPINS)) {
        const size_t i = libxstream_opencl_config.npins;
        libxstream_opencl_config.pinptr[i] = (const char*)host_mem;
        libxstream_opencl_config.pinsize[i] = nbytes;
        libxstream_opencl_config.pinreg[i] = 0;
        libxstream_opencl_config.pinmem[i] = NULL;
        libxstream_opencl_config.npins = i + 1;
      }
      else result = EXIT_FAILURE;
      LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
      if (EXIT_SUCCESS == result) libxstream_mem_host_pin_apply();
    }
    if (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity) {
      fprintf(stderr, "INFO ACC/OpenCL: pin %p (%lu MB) mode=%i -> %s\n", host_mem,
        (unsigned long)(nbytes >> 20), libxstream_opencl_config.pin,
        EXIT_SUCCESS == result ? "ok" : "rejected");
    }
  }
  return result;
}


LIBXSTREAM_API int libxstream_mem_host_unpin(void* host_mem)
{
  int result = EXIT_SUCCESS;
  if (NULL != host_mem) {
    int registered = 0;
    size_t i;
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    for (i = 0; i < libxstream_opencl_config.npins; ++i) {
      if (libxstream_opencl_config.pinptr[i] == (const char*)host_mem) {
        const size_t last = libxstream_opencl_config.npins - 1;
        /* a copy in flight retains the buffer, so releasing it here is safe */
        if (NULL != libxstream_opencl_config.pinmem[i]) {
          LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(libxstream_opencl_config.pinmem[i]));
        }
        else registered = libxstream_opencl_config.pinreg[i];
        libxstream_opencl_config.pinptr[i] = libxstream_opencl_config.pinptr[last];
        libxstream_opencl_config.pinsize[i] = libxstream_opencl_config.pinsize[last];
        libxstream_opencl_config.pinreg[i] = libxstream_opencl_config.pinreg[last];
        libxstream_opencl_config.pinmem[i] = libxstream_opencl_config.pinmem[last];
        libxstream_opencl_config.npins = last;
        break;
      }
    }
    if (0 != registered) libxstream_mem_host_unregister(host_mem);
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  }
  return result;
}


LIBXSTREAM_API_INTERN void CL_CALLBACK libxstream_mem_copy_notify(cl_event /*event*/, cl_int /*event_status*/, void* /*data*/);
LIBXSTREAM_API_INTERN void CL_CALLBACK libxstream_mem_copy_notify(cl_event event, cl_int event_status, void* data)
{
#if defined(CL_VERSION_2_0)
  cl_command_type type = CL_COMMAND_SVM_MEMCPY;
#else
  cl_command_type type = 0;
#endif
  int result = EXIT_SUCCESS;
  /**
   * vals[0] is the binning key, reconstructed from the bucket's axis position
   * rather than from the samples, so a rate must not use it; the amount is
   * carried again in vals[1], which is averaged like the duration.
   */
  double vals[5];
  cl_ulong begin = 0, end = 0;
  result = libxstream_opencl_interval(event, &begin, &end);
  vals[2] = 1E-3 * LIBXS_DELTA(begin, end); /* Microseconds */
  LIBXS_UNUSED(event_status);
  assert(CL_COMPLETE == event_status && NULL != data && 8 == sizeof(data));
  if (EXIT_SUCCESS == result && EXIT_SUCCESS == clGetEventInfo(event, CL_EVENT_COMMAND_TYPE, sizeof(type), &type, NULL)) {
    const size_t size = LIBXSTREAM_EVENT_SIZE(data);
    const int kind = LIBXSTREAM_EVENT_KIND(data);
    libxs_hist_t* hist = NULL;
    const char* name = NULL;
    /**
     * The kind recorded at enqueue selects the histogram, but the command type
     * must corroborate it. An unrecognized type is accepted and a contradicting
     * one is not: the SVM and Intel-USM paths raise types matching no buffer
     * command, and keying on those alone dropped every sample on such stacks.
     */
    int agrees = 1;
    switch (type) {
      case CL_COMMAND_WRITE_BUFFER: agrees = (libxstream_event_kind_h2d == kind); break;
      case CL_COMMAND_READ_BUFFER: agrees = (libxstream_event_kind_d2h == kind); break;
      /* a declared host range is a buffer, so its transfers are copies between buffers */
      case CL_COMMAND_COPY_BUFFER: agrees = (libxstream_event_kind_zero != kind); break;
      case CL_COMMAND_FILL_BUFFER: agrees = (libxstream_event_kind_zero == kind); break;
      default: agrees = 1; /* not a buffer command: kind is the only source */
    }
    vals[0] = vals[1] = 1E-6 * size; /* Megabyte (key and stored amount) */
    if (0 != agrees) {
      switch (kind) {
        case libxstream_event_kind_h2d: {
          hist = libxstream_opencl_config.hist_h2d;
          name = "H2D";
        } break;
        case libxstream_event_kind_d2h: {
          hist = libxstream_opencl_config.hist_d2h;
          name = "D2H";
        } break;
        case libxstream_event_kind_d2d: {
          hist = libxstream_opencl_config.hist_d2d;
          name = "D2D";
        } break;
        case libxstream_event_kind_zero: {
          hist = libxstream_opencl_config.hist_zero;
          name = "ZERO";
        } break;
        default: assert(libxstream_event_kind_none == kind); /* should not happen */
      }
    }
    else assert(0 == "event kind contradicts command type");
    if (NULL != hist) {
      /**
       * Durations too close to the timer resolution would set the histogram range
       * for the useful samples.
       */
      const double floor_us = 1E-3 * (double)(LIBXSTREAM_PROFILE_TICKS * libxstream_opencl_config.device.timer_ns);
      vals[3] = libxstream_opencl_reltime(begin);
      vals[4] = libxstream_opencl_reltime(end);
      if (vals[2] >= floor_us) {
        libxs_hist_push(libxstream_opencl_config.lock_profile, hist, vals);
        libxs_hist_push(libxstream_opencl_config.lock_profile, libxstream_opencl_config.hist_device, vals + 3);
        LIBXS_ATOMIC_ADD_FETCH(&libxstream_opencl_config.nprofile, 1, LIBXS_ATOMIC_RELAXED);
        if (0 > libxstream_opencl_config.profile_mem) {
          /* Relative to the epoch: an absolute timestamp does not survive a double. */
          fprintf(stderr, "PROF ACC/OpenCL: %s mb=%.1f us=%.0f ns=%.0f-%.0f\n",
            name, vals[1], vals[2], vals[3], vals[4]);
        }
      }
      else {
        LIBXS_ATOMIC_ADD_FETCH(&libxstream_opencl_config.nprofile_short, 1, LIBXS_ATOMIC_RELAXED);
        if (0 > libxstream_opencl_config.profile_mem) {
          fprintf(stderr, "PROF ACC/OpenCL: %s mb=%.1f us=%.0f ns=%.0f-%.0f (below %.0f us, discarded)\n",
            name, vals[1], vals[2], vals[3], vals[4], floor_us);
        }
      }
    }
  }
  if (NULL != event) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(event));
}


LIBXSTREAM_API int libxstream_mem_allocate(void** dev_mem, size_t nbytes)
{
  /* assume no lock is needed to protect against context/device changes */
  libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = EXIT_SUCCESS;
  void* memptr = NULL;
  assert(NULL != dev_mem && NULL != devinfo->context);
  if (0 != nbytes) {
    if (0 != libxstream_mem_dev_pooled()) {
      memptr = libxs_malloc(libxstream_opencl_config.pool_dev, nbytes, LIBXS_MALLOC_NATIVE);
    }
    else {
      /* At least a pointer: libxstream_memptr_register stores the address in the buffer. */
      cl_mem memory = NULL;
#if defined(LIBXSTREAM_XHINTS)
      const int devuid = devinfo->uid, devuids = (0x4905 == devuid || 0x020a == devuid || (0x0bd0 <= devuid && 0x0bdb >= devuid));
      const int try_flag = ((0 != (8 & libxstream_opencl_config.xhints) && 0 != devinfo->intel && 0 == devinfo->unified &&
                              (devuids || NULL != (LIBXSTREAM_XHINTS)))
                              ? (1u << 22)
                              : 0);
      memory = clCreateBuffer(
        devinfo->context, (cl_mem_flags)(CL_MEM_READ_WRITE | try_flag), LIBXS_MAX(sizeof(void*), nbytes), NULL /*host_ptr*/, &result);
      if (0 != try_flag && EXIT_SUCCESS != result) /* retry without try_flag */
#endif
      {
        memory = clCreateBuffer(devinfo->context, CL_MEM_READ_WRITE, LIBXS_MAX(sizeof(void*), nbytes), NULL /*host_ptr*/, &result);
      }
      if (EXIT_SUCCESS == result) {
        result = libxstream_memptr_register(memory, &memptr);
      }
      if (EXIT_SUCCESS != result) {
        if (0 != libxstream_opencl_config.verbosity) {
          fprintf(stderr, "ERROR ACC/OpenCL: memory=%p pointer=%p size=%llu failed to allocate (%s, code=%i)\n",
            (const void*)memory, memptr, (unsigned long long)nbytes,
            libxstream_opencl_strerror(result), result);
        }
        if (NULL != memory) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(memory));
        memptr = NULL;
      }
    }
  }
  *dev_mem = memptr;
  return (NULL != memptr || 0 == nbytes) ? EXIT_SUCCESS : EXIT_FAILURE;
}


LIBXSTREAM_API int libxstream_mem_deallocate(void* dev_mem)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = EXIT_SUCCESS;
  if (NULL != dev_mem) {
    assert(NULL != devinfo->context);
    if (NULL != libxstream_opencl_config.pool_dev && (
#if (1 >= LIBXSTREAM_USM)
        NULL != devinfo->clDeviceMemAllocINTEL ||
        NULL != devinfo->clSharedMemAllocINTEL ||
#endif
#if (0 != LIBXSTREAM_USM)
        0 != devinfo->usm ||
#endif
        0 /*sentinel*/))
    {
      libxs_free(dev_mem);
    }
    else {
      libxstream_opencl_info_memptr_t* info = NULL;
      LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
      info = libxstream_opencl_info_devptr_modify(NULL, dev_mem, 1 /*elsize*/, NULL /*amount*/, NULL /*offset*/);
      if (NULL != info && info->memptr == dev_mem && NULL != info->memory) {
        libxstream_opencl_info_memptr_t* const pfree = libxstream_opencl_config.memptrs[libxstream_opencl_config.nmemptrs];
        /* sub-buffers of this buffer are owned here (see libxstream_opencl_subbuffer) */
        libxstream_opencl_subbuffer_release(info->memory);
        LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(info->memory));
        libxs_pfree(pfree, (void**)libxstream_opencl_config.memptrs, &libxstream_opencl_config.nmemptrs);
        *info = *pfree;
        LIBXS_MEMZERO(pfree);
      }
      LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    }
  }
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_mem_offset(void** dev_mem, void* other, size_t offset)
{
  int result = EXIT_SUCCESS;
  assert(NULL != dev_mem);
  if (NULL != other || 0 == offset) {
    *dev_mem = (char*)other + offset;
  }
  else {
    result = EXIT_FAILURE;
    *dev_mem = NULL;
  }
  CL_RETURN(result, "");
}


/**
 * A miss is not an error: the transfer then takes the ordinary route. The
 * list is short by construction, so a scan costs less than the smallest
 * transfer that reaches it. Under lock_memory, which owns the table; no caller
 * holds it, since the transfers that ask take no lock around the copy.
 */
#if defined(LIBXSTREAM_MEM_STAGING)
static int libxstream_mem_pinned(const void* host_mem, size_t nbytes)
{
  const char* const pointer = (const char*)host_mem;
  int result = 0;
  size_t i;
  LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  for (i = 0; i < libxstream_opencl_config.npins && 0 == result; ++i) {
    const char* const lo = libxstream_opencl_config.pinptr[i];
    if (NULL != lo && lo <= pointer && (size_t)(pointer - lo) + nbytes <= libxstream_opencl_config.pinsize[i]) {
      result = 1;
    }
  }
  LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  return result;
}
#endif


/**
 * Grown on demand up to the window size. NULL means "transfer the ordinary
 * way" rather than failure.
 */
static void* libxstream_mem_stage(size_t* nbytes)
{
  void* result = NULL;
#if defined(LIBXSTREAM_MEM_STAGING)
  /* rounded up to an even size: the window is used as two halves */
  const size_t limit = libxstream_opencl_config.stage;
  const size_t want = LIBXS_UP2((*nbytes < limit ? *nbytes : limit), 2);
  if (libxstream_mem_stage_nbytes < want) {
    void* buffer = NULL;
    if (NULL != libxstream_mem_stage_ptr) {
      LIBXS_EXPECT(EXIT_SUCCESS == libxstream_mem_host_deallocate(libxstream_mem_stage_ptr, NULL));
      libxstream_mem_stage_ptr = NULL;
      libxstream_mem_stage_nbytes = 0;
    }
    if (EXIT_SUCCESS == libxstream_mem_host_allocate(&buffer, want, NULL) && NULL != buffer) {
      libxstream_mem_stage_ptr = buffer;
      libxstream_mem_stage_nbytes = want;
    }
  }
  result = libxstream_mem_stage_ptr;
  *nbytes = libxstream_mem_stage_nbytes;
#else
  LIBXS_UNUSED(nbytes);
#endif
  return result;
}


/**
 * Parallel because a serial copy is slower than the transport it replaces. A
 * caller already inside a parallel region cannot open one, which is why
 * libxstream_mem_stage_ready refuses to stage there.
 */
static void libxstream_mem_stage_copy(void* dst, const void* src, size_t nbytes)
{
#if defined(_OPENMP)
  const int max_threads = omp_get_max_threads();
  const int want = libxstream_opencl_config.stage_nt;
  const int nthreads = (want < max_threads ? want : max_threads);
  /* only the transfer reads the window: streaming stores skip loading it into the cache */
# if (201307/*v4.0*/ <= _OPENMP)
#   pragma omp parallel num_threads(nthreads) proc_bind(spread)
# else
#   pragma omp parallel num_threads(nthreads)
# endif
  libxs_memcpy_nt_task(dst, src, nbytes, omp_get_thread_num(), omp_get_num_threads());
#else
  libxs_memcpy_nt(dst, src, nbytes);
#endif
}


/**
 * The mode asks for it, the range was declared, the transfer is large enough
 * to amortize a copy, and a parallel copy is available here.
 */
static int libxstream_mem_stage_ready(const void* host_mem, size_t nbytes)
{
  int result = 0;
#if defined(LIBXSTREAM_MEM_STAGING)
  if (1 == libxstream_opencl_config.pin && (LIBXSTREAM_MEM_STAGE_MIN) <= nbytes
    && 0 == omp_in_parallel() && 0 != libxstream_opencl_config.npins)
  {
    result = libxstream_mem_pinned(host_mem, nbytes);
    if (0 != result) {
      LIBXS_ATOMIC_SIZE(LIBXS_ATOMIC_ADD_FETCH)(&libxstream_opencl_config.nstaged, 1, LIBXS_ATOMIC_RELAXED);
      LIBXS_ATOMIC_SIZE(LIBXS_ATOMIC_ADD_FETCH)(&libxstream_opencl_config.nstaged_bytes, nbytes, LIBXS_ATOMIC_RELAXED);
    }
  }
#else
  LIBXS_UNUSED(host_mem);
  LIBXS_UNUSED(nbytes);
#endif
  return result;
}


/**
 * Host buffer of the declared range holding [host_mem, host_mem + nbytes), retained for
 * the caller, or NULL. A copy reaching past a range drops that range's buffer first: the
 * runtime locks and unlocks pageable memory per transfer, and its unlock would also
 * release pages the buffer holds.
 */
static cl_mem libxstream_mem_pinbuf(const void* host_mem, size_t nbytes, size_t* offset)
{
  const char* const pointer = (const char*)host_mem;
  cl_mem result = NULL;
  if (0 != libxstream_opencl_config.npins) {
    size_t i;
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    for (i = 0; i < libxstream_opencl_config.npins && NULL == result; ++i) {
      const cl_mem memory = libxstream_opencl_config.pinmem[i];
      if (NULL != memory) {
        const char* const lo = libxstream_opencl_config.pinptr[i];
        const size_t size = libxstream_opencl_config.pinsize[i];
        if (lo <= pointer && (size_t)(pointer - lo) + nbytes <= size) {
          if (EXIT_SUCCESS == clRetainMemObject(memory)) {
            *offset = (size_t)(pointer - lo);
            result = memory;
          }
        }
        else if (pointer < lo + size && lo < pointer + nbytes) { /* partial overlap */
          LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(memory));
          libxstream_opencl_config.pinmem[i] = NULL;
        }
      }
    }
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  }
  return result;
}


/** Copy between two buffers, blocking when the transfer it stands for blocks. */
static int libxstream_mem_copy_buffers(cl_command_queue queue, cl_mem src, size_t src_offset, cl_mem dst,
  size_t dst_offset, size_t nbytes, cl_bool finish, cl_event* event)
{
  cl_event done = NULL;
  int result = clEnqueueCopyBuffer(queue, src, dst, src_offset, dst_offset, nbytes, 0, NULL,
    (finish || NULL != event) ? &done : NULL);
  if (EXIT_SUCCESS == result && finish) result = clWaitForEvents(1, &done);
  if (NULL != event) *event = done;
  else if (NULL != done) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(done));
  return result;
}


/** Upload into a device buffer: from the host buffer of a declared range if there is one. */
static int libxstream_mem_h2d_buffer(
  const void* host_mem, void* dev_mem, size_t nbytes, cl_command_queue queue, cl_bool finish, cl_event* event)
{
  size_t offset = 0, host_offset = 0;
  const cl_mem memory = libxstream_mem_devbuf(dev_mem, &nbytes, &offset, NULL);
  const cl_mem pinned = (NULL != memory ? libxstream_mem_pinbuf(host_mem, nbytes, &host_offset) : NULL);
  int result = EXIT_FAILURE;
  if (NULL != pinned) {
    result = libxstream_mem_copy_buffers(queue, pinned, host_offset, memory, offset, nbytes, finish, event);
    LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(pinned));
  }
  else if (NULL != memory) {
    result = clEnqueueWriteBuffer(queue, memory, finish, offset, nbytes, host_mem, 0, NULL, event);
  }
  return result;
}


/** Download from a device buffer: into the host buffer of a declared range if there is one. */
static int libxstream_mem_d2h_buffer(const void* dev_mem, void* host_mem, size_t offset, size_t nbytes,
  cl_command_queue queue, cl_bool finish, cl_event* event)
{
  const cl_mem memory = (cl_mem)(uintptr_t)dev_mem;
  size_t host_offset = 0;
  const cl_mem pinned = libxstream_mem_pinbuf(host_mem, nbytes, &host_offset);
  int result;
  if (NULL != pinned) {
    result = libxstream_mem_copy_buffers(queue, memory, offset, pinned, host_offset, nbytes, finish, event);
    LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(pinned));
  }
  else result = clEnqueueReadBuffer(queue, memory, finish, offset, nbytes, host_mem, 0, NULL, event);
  return result;
}


/* like libxstream_mem_copy_h2d, but apply some async workaround. */
LIBXSTREAM_API_INTERN int libxstream_opencl_mem_copy_h2d(const void* /*host_mem*/, void* /*dev_mem*/, size_t /*nbytes*/,
  cl_command_queue /*queue*/, int /*blocking*/, cl_event* /*event*/);
LIBXSTREAM_API_INTERN int libxstream_opencl_mem_copy_h2d(
  const void* host_mem, void* dev_mem, size_t nbytes, cl_command_queue queue, int blocking, cl_event* event)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
#if defined(LIBXSTREAM_ASYNC)
  const cl_bool finish = (0 != blocking || 0 == (1 & libxstream_opencl_config.async));
#else
  const cl_bool finish = CL_TRUE;
#endif
  int result = EXIT_SUCCESS;
  assert(NULL != host_mem && NULL != dev_mem);
#if (1 >= LIBXSTREAM_USM)
  if (NULL != devinfo->clEnqueueMemcpyINTEL) {
    result = devinfo->clEnqueueMemcpyINTEL(queue, finish, dev_mem, host_mem, nbytes, 0, NULL, event);
  }
  else
#endif
#if (0 != LIBXSTREAM_USM)
  if (0 != devinfo->usm) {
# if (1 >= LIBXSTREAM_USM) || defined(LIBXSTREAM_MEM_SVM_USM)
    /**
     * Enqueue the copy rather than mapping and copying on the host: a transfer
     * needs no host access, and a queued command lets the runtime use its copy
     * engine asynchronously. The map/memcpy/unmap it replaces ran
     * single-threaded inside the enqueue at host store-to-device speed.
     */
    result = clEnqueueSVMMemcpy(queue, finish, dev_mem, host_mem, nbytes, 0, NULL, event);
# else
    memcpy(dev_mem, host_mem, nbytes);
# endif
  }
  else
#endif
  {
    result = libxstream_mem_h2d_buffer(host_mem, dev_mem, nbytes, queue, finish, event);
  }
  if (EXIT_SUCCESS != result && !finish) { /* retry synchronously */
    int result_sync = EXIT_FAILURE;
#if (1 >= LIBXSTREAM_USM)
    if (NULL != devinfo->clEnqueueMemcpyINTEL) {
      result_sync = devinfo->clEnqueueMemcpyINTEL(queue, CL_TRUE, dev_mem, host_mem, nbytes, 0, NULL, event);
    }
    else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
# if (1 >= LIBXSTREAM_USM) || defined(LIBXSTREAM_MEM_SVM_USM)
      /* blocking form of the enqueued copy (see above) */
      result_sync = clEnqueueSVMMemcpy(queue, CL_TRUE, dev_mem, host_mem, nbytes, 0, NULL, event);
# else
      memcpy(dev_mem, host_mem, nbytes);
      result_sync = EXIT_SUCCESS;
# endif
    }
    else
#endif
    {
      result_sync = libxstream_mem_h2d_buffer(host_mem, dev_mem, nbytes, queue, CL_TRUE, event);
    }
    if (EXIT_SUCCESS == result_sync) {
      libxstream_opencl_config.async &= ~1; /* retract async feature */
      if (0 != libxstream_opencl_config.verbosity) {
        fprintf(stderr, "WARN ACC/OpenCL: falling back to synchronous upload (code=%i).\n", result);
      }
      result = EXIT_SUCCESS;
    }
  }
  return result;
}


/**
 * A half may only be refilled once the transfer reading it has completed,
 * which is what the per-half event is for. Both halves are drained before
 * returning: the window belongs to the thread, so the next call would
 * otherwise overwrite memory still in flight.
 */
static int libxstream_mem_stage_h2d(const void* host_mem, void* dev_mem, size_t nbytes,
  void* stage, size_t window, cl_command_queue queue, cl_event* event)
{
  const size_t half = window / 2;
  cl_event pending[2];
  size_t done = 0;
  int slot = 0, i;
  int result = (NULL != stage && 0 != half) ? EXIT_SUCCESS : EXIT_FAILURE;
  pending[0] = NULL;
  pending[1] = NULL;
  while (done < nbytes && EXIT_SUCCESS == result) {
    const size_t n = ((nbytes - done) < half ? (nbytes - done) : half);
    const int last = (nbytes <= (done + n));
    char* const buffer = (char*)stage + (size_t)slot * half;
    if (NULL != pending[slot]) { /* this half is still being read by the device */
      result = clWaitForEvents(1, pending + slot);
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(pending[slot]));
      pending[slot] = NULL;
    }
    if (EXIT_SUCCESS == result) {
      libxstream_mem_stage_copy(buffer, (const char*)host_mem + done, n);
      result = libxstream_opencl_mem_copy_h2d(buffer, (char*)dev_mem + done, n, queue,
        0 /*asynchronous*/, (0 != last && NULL != event) ? event : (pending + slot));
    }
    done += n;
    slot ^= 1;
  }
  for (i = 0; i < 2; ++i) {
    if (NULL != pending[i]) {
      if (EXIT_SUCCESS == result) result = clWaitForEvents(1, pending + i);
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(pending[i]));
      pending[i] = NULL;
    }
  }
  /* the caller owns the event it asked for, so it is waited on but not released */
  if (EXIT_SUCCESS == result && NULL != event && NULL != *event) {
    result = clWaitForEvents(1, event);
  }
  if (EXIT_SUCCESS != result) { /* staging is best-effort: fall back to the direct transfer */
    result = libxstream_opencl_mem_copy_h2d(host_mem, dev_mem, nbytes, queue, 1 /*blocking*/, event);
  }
  return result;
}


LIBXSTREAM_API int libxstream_mem_copy_h2d(const void* host_mem, void* dev_mem, size_t nbytes, libxstream_stream_t* stream)
{
  int result = EXIT_SUCCESS;
  assert((NULL != host_mem && NULL != dev_mem) || 0 == nbytes);
  assert(NULL != libxstream_opencl_config.device.context);
  if (
#if (0 != LIBXSTREAM_USM)
    host_mem != dev_mem && /* fast-path only sensible without offsets */
#endif
    NULL != host_mem && NULL != dev_mem && 0 != nbytes)
  {
    const cl_bool finish = (NULL != stream ? CL_FALSE : CL_TRUE);
    int track = LIBXSTREAM_STREAM_TRACK(stream);
    const libxstream_opencl_stream_t* str;
    cl_event event = NULL;
    /**
     * Acquired before any command of this transfer is enqueued: allocating it
     * later would map a buffer on the default queue with work already in flight.
     *
     * No lock is held across the copy. The stream and the device pointer are
     * looked up under the locks of their own tables, and a completion callback
     * that fires meanwhile takes only lock_profile, so nothing here can hold a
     * lock while waiting for an event whose completion needs it.
     */
    size_t window = nbytes;
    void* const stage = (0 != libxstream_mem_stage_ready(host_mem, nbytes)
      ? libxstream_mem_stage(&window) : NULL);
    str = (NULL != stream ? stream : libxstream_opencl_stream(libxstream_opencl_config.lock_stream, libxs_tid()));
    assert(NULL != str);
    if (0 != track) track = libxstream_stream_enter(stream);
    if (NULL == stage) {
      result = libxstream_opencl_mem_copy_h2d(host_mem, dev_mem, nbytes, str->queue, finish,
        (NULL != libxstream_opencl_config.hist_h2d || 0 != track) ? &event : NULL);
    }
    else {
      result = libxstream_mem_stage_h2d(host_mem, dev_mem, nbytes, stage, window,
        str->queue, (NULL != libxstream_opencl_config.hist_h2d || 0 != track) ? &event : NULL);
    }
    if (0 != track) {
      event = libxstream_stream_leave(stream, track, EXIT_SUCCESS == result ? event : NULL,
        NULL != libxstream_opencl_config.hist_h2d);
    }
    if (NULL != event) {
      if (EXIT_SUCCESS == result) {
        void* const data = LIBXSTREAM_EVENT_DATA(nbytes, libxstream_event_kind_h2d);
        assert(NULL != libxstream_opencl_config.hist_h2d);
        if (!finish) { /* asynchronous */
          result = clSetEventCallback(event, CL_COMPLETE, libxstream_mem_copy_notify, data);
        }
        else libxstream_mem_copy_notify(event, CL_COMPLETE, data); /* synchronous */
      }
      else LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(event));
    }
  }
  CL_RETURN(result, "");
}


/* like libxstream_mem_copy_d2h, but apply some async workaround. */
LIBXSTREAM_API_INTERN int libxstream_opencl_mem_copy_d2h(const void* /*dev_mem*/, void* /*host_mem*/, size_t /*offset*/,
  size_t /*nbytes*/, cl_command_queue /*queue*/, int /*blocking*/, cl_event* /*event*/);
LIBXSTREAM_API_INTERN int libxstream_opencl_mem_copy_d2h(
  const void* dev_mem, void* host_mem, size_t offset, size_t nbytes, cl_command_queue queue, int blocking, cl_event* event)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
#if defined(LIBXSTREAM_ASYNC)
  const cl_bool finish = (0 != blocking || 0 == (2 & libxstream_opencl_config.async));
#else
  const cl_bool finish = CL_TRUE;
#endif
  int result = EXIT_SUCCESS;
  assert(NULL != dev_mem);
#if (1 >= LIBXSTREAM_USM)
  if (NULL != devinfo->clEnqueueMemcpyINTEL) {
    result = devinfo->clEnqueueMemcpyINTEL(queue, finish, host_mem, (const char*)dev_mem + offset, nbytes, 0, NULL, event);
  }
  else
#endif
#if (0 != LIBXSTREAM_USM)
  if (0 != devinfo->usm) {
# if (1 >= LIBXSTREAM_USM) || defined(LIBXSTREAM_MEM_SVM_USM)
    /* enqueued copy instead of map/memcpy/unmap: see libxstream_mem_copy_h2d */
    result = clEnqueueSVMMemcpy(queue, finish, host_mem, (const char*)dev_mem + offset, nbytes, 0, NULL, event);
# else
    memcpy(host_mem, (const char*)dev_mem + offset, nbytes);
# endif
  }
  else
#endif
  {
    result = libxstream_mem_d2h_buffer(dev_mem, host_mem, offset, nbytes, queue, finish, event);
  }
  if (EXIT_SUCCESS != result && !finish) { /* retry synchronously */
    int result_sync = EXIT_FAILURE;
#if (1 >= LIBXSTREAM_USM)
    if (NULL != devinfo->clEnqueueMemcpyINTEL) {
      result_sync = devinfo->clEnqueueMemcpyINTEL(queue, CL_TRUE, host_mem, (const char*)dev_mem + offset, nbytes, 0, NULL, event);
    }
    else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
# if (1 >= LIBXSTREAM_USM) || defined(LIBXSTREAM_MEM_SVM_USM)
      /* blocking form of the enqueued copy (see libxstream_mem_copy_h2d) */
      result_sync = clEnqueueSVMMemcpy(queue, CL_TRUE, host_mem, (const char*)dev_mem + offset, nbytes, 0, NULL, event);
# else
      memcpy(host_mem, (const char*)dev_mem + offset, nbytes);
# endif
    }
    else
#endif
    {
      result_sync = libxstream_mem_d2h_buffer(dev_mem, host_mem, offset, nbytes, queue, CL_TRUE, event);
    }
    if (EXIT_SUCCESS == result_sync) {
      libxstream_opencl_config.async &= ~2; /* retract async feature */
      if (0 != libxstream_opencl_config.verbosity) {
        fprintf(stderr, "WARN ACC/OpenCL: falling back to synchronous readback (code=%i).\n", result);
      }
      result = EXIT_SUCCESS;
    }
  }
  return result;
}


/**
 * The mirror of the upload: a half is copied out only after its read
 * completed, and the read of the next half is already enqueued by then.
 */
static int libxstream_mem_stage_d2h(const void* dev_mem, void* host_mem, size_t offset, size_t nbytes,
  void* stage, size_t window, cl_command_queue queue, cl_event* event)
{
  const size_t half = window / 2;
  cl_event pending[2];
  size_t done = 0, prev_off = 0, prev_n = 0;
  int slot = 0, prev = -1, i;
  int result = (NULL != stage && 0 != half) ? EXIT_SUCCESS : EXIT_FAILURE;
  pending[0] = NULL;
  pending[1] = NULL;
  while (done < nbytes && EXIT_SUCCESS == result) {
    const size_t n = ((nbytes - done) < half ? (nbytes - done) : half);
    const int last = (nbytes <= (done + n));
    result = libxstream_opencl_mem_copy_d2h(dev_mem, (char*)stage + (size_t)slot * half, offset + done, n,
      queue, 0 /*asynchronous*/, (0 != last && NULL != event) ? event : (pending + slot));
    if (EXIT_SUCCESS == result && 0 <= prev) { /* drain the half filled before this one */
      if (NULL != pending[prev]) {
        result = clWaitForEvents(1, pending + prev);
        LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(pending[prev]));
        pending[prev] = NULL;
      }
      if (EXIT_SUCCESS == result) {
        libxstream_mem_stage_copy((char*)host_mem + prev_off, (const char*)stage + (size_t)prev * half, prev_n);
      }
    }
    prev = slot;
    prev_off = done;
    prev_n = n;
    done += n;
    slot ^= 1;
  }
  if (EXIT_SUCCESS == result && 0 <= prev) { /* the final half, whose event may be the caller's */
    if (NULL != pending[prev]) result = clWaitForEvents(1, pending + prev);
    else if (NULL != event && NULL != *event) result = clWaitForEvents(1, event);
    if (EXIT_SUCCESS == result) {
      libxstream_mem_stage_copy((char*)host_mem + prev_off, (const char*)stage + (size_t)prev * half, prev_n);
    }
  }
  for (i = 0; i < 2; ++i) {
    if (NULL != pending[i]) {
      if (EXIT_SUCCESS == result) result = clWaitForEvents(1, pending + i);
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(pending[i]));
      pending[i] = NULL;
    }
  }
  if (EXIT_SUCCESS != result) { /* staging is best-effort: fall back to the direct transfer */
    result = libxstream_opencl_mem_copy_d2h(dev_mem, host_mem, offset, nbytes, queue, 1 /*blocking*/, event);
  }
  return result;
}


LIBXSTREAM_API int libxstream_mem_copy_d2h(const void* dev_mem, void* host_mem, size_t nbytes, libxstream_stream_t* stream)
{
  int result = EXIT_SUCCESS;
  assert((NULL != dev_mem && NULL != host_mem) || 0 == nbytes);
  if (
#if (0 != LIBXSTREAM_USM)
    host_mem != dev_mem && /* fast-path only sensible without offsets */
#endif
    NULL != host_mem && NULL != dev_mem && 0 != nbytes)
  {
    const cl_bool finish = (NULL != stream ? CL_FALSE : CL_TRUE);
    int track = LIBXSTREAM_STREAM_TRACK(stream);
    cl_mem memory = NULL;
    cl_event event = NULL;
    size_t offset = 0, window = nbytes;
    const libxstream_opencl_stream_t* str;
    /* acquired first, and no lock is held across the copy: see libxstream_mem_copy_h2d */
    void* const stage = (0 != libxstream_mem_stage_ready(host_mem, nbytes)
      ? libxstream_mem_stage(&window) : NULL);
    str = (NULL != stream ? stream : libxstream_opencl_stream(libxstream_opencl_config.lock_stream, libxs_tid()));
    assert(NULL != str);
    memory = libxstream_mem_devbuf(dev_mem, &nbytes, &offset, NULL);
    { const void* const source = (NULL == memory ? dev_mem : (const void*)memory);
      cl_event* const hist = ((NULL != libxstream_opencl_config.hist_d2h || 0 != track) ? &event : NULL);
      /* A USM-pointer has no buffer, and is then its own source. */
      if (0 != track) track = libxstream_stream_enter(stream);
      if (NULL == stage) {
        result = libxstream_opencl_mem_copy_d2h(source, host_mem, offset, nbytes, str->queue, finish, hist);
      }
      else {
        result = libxstream_mem_stage_d2h(source, host_mem, offset, nbytes, stage, window, str->queue, hist);
      }
    }
    if (0 != track) {
      event = libxstream_stream_leave(stream, track, EXIT_SUCCESS == result ? event : NULL,
        NULL != libxstream_opencl_config.hist_d2h);
    }
    if (NULL != event) {
      if (EXIT_SUCCESS == result) {
        void* const data = LIBXSTREAM_EVENT_DATA(nbytes, libxstream_event_kind_d2h);
        assert(NULL != libxstream_opencl_config.hist_d2h);
        if (!finish) { /* asynchronous */
          result = clSetEventCallback(event, CL_COMPLETE, libxstream_mem_copy_notify, data);
        }
        else libxstream_mem_copy_notify(event, CL_COMPLETE, data); /* synchronous */
      }
      else LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(event));
    }
  }
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_mem_copy_d2d(const void* devmem_src, void* devmem_dst, size_t nbytes, libxstream_stream_t* stream)
{
  int result = EXIT_SUCCESS;
  assert((NULL != devmem_src && NULL != devmem_dst) || 0 == nbytes);
  if (NULL != devmem_src && NULL != devmem_dst && devmem_src != devmem_dst && 0 != nbytes) {
#if defined(LIBXSTREAM_ASYNC)
    cl_event event = NULL, *const pevent = (0 == (4 & libxstream_opencl_config.async) || NULL == stream) ? &event : NULL;
#else
    cl_event event = NULL, *const pevent = NULL;
#endif
    int track = LIBXSTREAM_STREAM_TRACK(stream);
    cl_event* const request = ((NULL != libxstream_opencl_config.hist_d2d || NULL != pevent || 0 != track) ? &event : NULL);
    const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
    void* nconst;
    const libxstream_opencl_stream_t* str;
    LIBXS_UNION_ASSIGN(void*, nconst, const void*, devmem_src);
    str = (NULL != stream ? stream : libxstream_opencl_stream(libxstream_opencl_config.lock_stream, libxs_tid()));
    assert(NULL != str && NULL != devinfo->context);
    if (0 != track) track = libxstream_stream_enter(stream);
#if (1 >= LIBXSTREAM_USM)
    if (NULL != devinfo->clEnqueueMemcpyINTEL) {
      result = devinfo->clEnqueueMemcpyINTEL(str->queue, CL_FALSE /*blocking*/, devmem_dst, devmem_src, nbytes, 0, NULL,
        request);
    }
    else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
# if (1 >= LIBXSTREAM_USM) || defined(LIBXSTREAM_MEM_SVM_USM)
      result = clEnqueueSVMMemcpy(str->queue, CL_FALSE /*blocking*/, devmem_dst, devmem_src, nbytes, 0, NULL,
        request);
# else
      memcpy(devmem_dst, devmem_src, nbytes);
# endif
    }
    else
#endif
    {
      size_t offset_src = 0, offset_dst = 0;
      const cl_mem memory_src = libxstream_mem_devbuf(nconst, &nbytes, &offset_src, NULL);
      const cl_mem memory_dst = libxstream_mem_devbuf(devmem_dst, &nbytes, &offset_dst, NULL);
      if (NULL != memory_src && NULL != memory_dst) {
        result = clEnqueueCopyBuffer(str->queue, memory_src, memory_dst, offset_src, offset_dst, nbytes, 0, NULL, request);
      }
      else result = EXIT_FAILURE;
    }
    if (0 != track) {
      event = libxstream_stream_leave(stream, track, EXIT_SUCCESS == result ? event : NULL,
        NULL != libxstream_opencl_config.hist_d2d || NULL != pevent);
    }
    if (NULL != event) {
      if (EXIT_SUCCESS == result) {
        void* const data = LIBXSTREAM_EVENT_DATA(nbytes, libxstream_event_kind_d2d);
        if (NULL == pevent) { /* asynchronous */
          assert(NULL != libxstream_opencl_config.hist_d2d);
          result = clSetEventCallback(event, CL_COMPLETE, libxstream_mem_copy_notify, data);
        }
        else { /* synchronous */
          result = clWaitForEvents(1, &event);
          if (EXIT_SUCCESS == result) {
            if (NULL != libxstream_opencl_config.hist_d2d) {
              libxstream_mem_copy_notify(event, CL_COMPLETE, data);
            }
            else result = clReleaseEvent(event);
          }
          else LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(event));
        }
      }
      else LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(event));
    }
  }
  CL_RETURN(result, "");
}


/**
 * clEnqueueFillBuffer for a range the runtime fails to fill (LIBXSTREAM_MEM_FILL_NVMAX): the
 * start of the range is seeded and the seed doubled by copies, each waiting for the one
 * before. The last command's event stands for the whole.
 */
static int libxstream_mem_fill_copies(
  cl_command_queue queue, cl_mem memory, const void* pattern, size_t psize, size_t offset, size_t nbytes, cl_event* event)
{
  size_t done = LIBXS_MIN(nbytes, LIBXSTREAM_MEM_FILL_SEED);
  cl_event prev = NULL;
  int result;
  assert(NULL != pattern && 0 < psize && 0 == (nbytes % psize));
  if ((offset + done) < (psize * LIBXSTREAM_MEM_FILL_NVMAX)) {
    result = clEnqueueFillBuffer(queue, memory, pattern, psize, offset, done, 0, NULL, &prev);
  }
  else { /* beyond the reach of a fill: a short seed from the host, read before the call returns */
    char seed[LIBXSTREAM_MEM_FILL_HSEED];
    size_t i;
    done = LIBXS_MIN(nbytes, sizeof(seed));
    for (i = 0; i < done; ++i) seed[i] = ((const char*)pattern)[i % psize];
    result = clEnqueueWriteBuffer(queue, memory, CL_TRUE, offset, done, seed, 0, NULL, &prev);
  }
  while (EXIT_SUCCESS == result && done < nbytes) {
    const size_t n = LIBXS_MIN(done, nbytes - done);
    cl_event next = NULL;
    result = clEnqueueCopyBuffer(queue, memory, memory, offset, offset + done, n, 1, &prev, &next);
    LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(prev));
    prev = next;
    done += n;
  }
  if (NULL != event && EXIT_SUCCESS == result) *event = prev;
  else if (NULL != prev) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(prev));
  return result;
}


LIBXSTREAM_API int libxstream_opencl_memset(void* dev_mem, int value, size_t offset, size_t nbytes, libxstream_stream_t* stream)
{
  int result = EXIT_SUCCESS;
  assert(NULL != dev_mem || 0 == nbytes);
  if (0 != nbytes) {
#if defined(LIBXSTREAM_ASYNC)
    const cl_bool wait = (0 == (8 & libxstream_opencl_config.async) || NULL == stream);
#else
    const cl_bool wait = CL_TRUE;
#endif
    /**
     * Timing must not force a wait: that would serialize the fill against the
     * enqueuing thread and change what is being measured.
     */
    const int measure = (0 == value && NULL != libxstream_opencl_config.hist_zero);
    int track = LIBXSTREAM_STREAM_TRACK(stream);
    cl_event event = NULL, *const pevent = (0 != wait || 0 != measure || 0 != track) ? &event : NULL;
    const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
    const libxstream_opencl_stream_t* str;
    static const char zeros[LIBXSTREAM_MEM_FILL_PMAX] = {0};
    const void* pattern = &value;
    size_t base = 0, vsize = 1;
    if (0 == LIBXS_MOD2(nbytes, 4)) vsize = 4;
    else if (0 == LIBXS_MOD2(nbytes, 2)) vsize = 2;
    str = (NULL != stream ? stream : libxstream_opencl_stream(libxstream_opencl_config.lock_stream, libxs_tid()));
    assert(NULL != str && NULL != devinfo->context);
    if (0 != track) track = libxstream_stream_enter(stream);
#if (1 >= LIBXSTREAM_USM)
    if (NULL != devinfo->clEnqueueMemFillINTEL) {
      result = devinfo->clEnqueueMemFillINTEL(str->queue, (char*)dev_mem + offset, &value, vsize, nbytes, 0, NULL, pevent);
    }
    else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
# if (1 >= LIBXSTREAM_USM) || defined(LIBXSTREAM_MEM_SVM_USM)
      result = clEnqueueSVMMemFill(str->queue, (char*)dev_mem + offset, &value, vsize, nbytes, 0, NULL, pevent);
# else
      memset((char*)dev_mem + offset, value, nbytes);
# endif
    }
    else
#endif
    {
      void* memptr = NULL;
      const cl_mem memory = libxstream_mem_devbuf(dev_mem, &nbytes, &base, &memptr);
      if (NULL != memory) {
        if (0 != devinfo->nvrt && 0 == value) { /* zeros by the widest pattern the range is a multiple of */
          const size_t align = (base + offset) | nbytes | LIBXSTREAM_MEM_FILL_PMAX;
          vsize = align & (~align + 1);
          pattern = zeros;
        }
        if (0 == devinfo->nvrt || (base + offset + nbytes) < (vsize * LIBXSTREAM_MEM_FILL_NVMAX)) {
          result = clEnqueueFillBuffer(str->queue, memory, pattern, vsize, base + offset, nbytes, 0, NULL, pevent);
        }
        else {
          result = libxstream_mem_fill_copies(str->queue, memory, pattern, vsize, base + offset, nbytes, pevent);
        }
        dev_mem = memptr;
      }
      else result = EXIT_FAILURE;
    }
    if (0 != track) {
      event = libxstream_stream_leave(stream, track, EXIT_SUCCESS == result ? event : NULL, 0 != wait || 0 != measure);
    }
    if (NULL != event) {
      if (0 != wait) {
        int result_release;
        CL_CHECK(result, clWaitForEvents(1, &event));
        if (0 != measure && EXIT_SUCCESS == result) {
          /* Completed already: account for it directly (callback would never fire later). */
          libxstream_mem_copy_notify(event, CL_COMPLETE, LIBXSTREAM_EVENT_DATA(nbytes, libxstream_event_kind_zero));
          event = NULL; /* notify released the event */
        }
        if (NULL != event) {
          result_release = clReleaseEvent(event);
          if (EXIT_SUCCESS == result) result = result_release;
        }
      }
      else { /* asynchronous: notify releases the event when the fill completes */
        assert(0 != measure);
        if (EXIT_SUCCESS == result) {
          result = clSetEventCallback(event, CL_COMPLETE, libxstream_mem_copy_notify,
            LIBXSTREAM_EVENT_DATA(nbytes, libxstream_event_kind_zero));
        }
        else LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(event));
      }
    }
  }
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_mem_zero(void* dev_mem, size_t offset, size_t nbytes, libxstream_stream_t* stream)
{
  return libxstream_opencl_memset(dev_mem, 0 /*value*/, offset, nbytes, stream);
}


LIBXSTREAM_API int libxstream_opencl_info_devmem(
  cl_device_id device, size_t* mem_free, size_t* mem_total, size_t* mem_local, int* mem_unified)
{
  int result = EXIT_SUCCESS, unified = 0;
  size_t size_free = 0, size_total = 0, size_local = 0;
  cl_device_local_mem_type cl_local_type = CL_GLOBAL;
  cl_ulong cl_size_total = 0, cl_size_local = 0;
  cl_bool cl_unified = CL_FALSE;
  /* Host memory is libxs_mem_info's, including any cgroup limit; the clamp by
   * device memory below stays here, because which of the two bounds an
   * allocation depends on where it lands and that is this function's business. */
  if (EXIT_SUCCESS != libxs_mem_info(&size_free, &size_total)) {
    size_free = size_total = 0; /* unknown, as it read before */
  }
  CL_CHECK(result, clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(cl_ulong), &cl_size_total, NULL));
  CL_CHECK(result, clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_TYPE, sizeof(cl_device_local_mem_type), &cl_local_type, NULL));
  if (CL_LOCAL == cl_local_type) {
    CL_CHECK(result, clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &cl_size_local, NULL));
  }
  CL_CHECK(result, clGetDeviceInfo(device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(cl_bool), &cl_unified, NULL));
  if (EXIT_SUCCESS == result) {
    if (cl_size_total < size_total) size_total = cl_size_total;
    if (size_total < size_free) size_free = size_total;
    size_local = cl_size_local;
    unified = cl_unified;
    assert(size_free <= size_total);
  }
  assert(NULL != mem_local || NULL != mem_total || NULL != mem_free || NULL != mem_unified);
  if (NULL != mem_unified) *mem_unified = unified;
  if (NULL != mem_local) *mem_local = size_local;
  if (NULL != mem_total) *mem_total = size_total;
  if (NULL != mem_free) *mem_free = size_free;
  return result;
}


LIBXSTREAM_API int libxstream_mem_info(size_t* mem_free, size_t* mem_total)
{
  const cl_device_id device_id = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
  int result;
  result = libxstream_opencl_info_devmem(device_id, mem_free, mem_total, NULL /*mem_local*/, NULL /*mem_unified*/);
  CL_RETURN(result, "");
}
