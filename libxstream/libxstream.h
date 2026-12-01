/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXSTREAM_H
#define LIBXSTREAM_H

#include "libxstream_macros.h"


/** types */
typedef int libxstream_bool_t;
typedef struct libxstream_stream_t libxstream_stream_t;
typedef struct libxstream_event_t libxstream_event_t;

/** initialization and finalization */
typedef struct libxstream_init_config_t {
  int usm;        /* -1: env/default, 0: disable, 1: Intel USM ext, 2: SVM coarse, 3: SVM caps */
  int device;     /* -1: env/default (first), >=0: device index */
  int verbosity;  /* -1: env/default, >=0: explicit level */
  int subbuffer;  /* -1: env/default (off), 0: disable, 1: enable; no effect if USM is active */
} libxstream_init_config_t;

typedef enum libxstream_stream_flags_t {
  LIBXSTREAM_STREAM_DEFAULT = 0,
  LIBXSTREAM_STREAM_LOW = 1,
  LIBXSTREAM_STREAM_HIGH = 2,
  LIBXSTREAM_STREAM_PROFILING = 4
} libxstream_stream_flags_t;

/**
 * Pool control of hinted allocations (libxstream_mem_*_allocate_hint), combinable
 * with libxstream_opencl_mem_hint_t (Pro-API), whose bits it does not overlap.
 * Unpooled memory is allocated and released directly, and releasing it
 * synchronizes the device first (like cudaFree): it suits callers that pool.
 */
typedef enum libxstream_mem_pool_t {
  LIBXSTREAM_MEM_UNPOOLED = 0,
  LIBXSTREAM_MEM_POOLED = 4
} libxstream_mem_pool_t;


/** Fill config with sentinel values (all -1: no opinion, use env/defaults). */
LIBXSTREAM_API void libxstream_init_config_default(libxstream_init_config_t* cfg);
/** Initialize with explicit configuration (NULL: same as libxstream_init). */
LIBXSTREAM_API int libxstream_init_config(const libxstream_init_config_t* cfg);
/** Initialize with env/defaults (equivalent to libxstream_init_config(NULL)). */
LIBXSTREAM_API int libxstream_init(void);
LIBXSTREAM_API int libxstream_finalize(void);

/** devices */
LIBXSTREAM_API int libxstream_device_count(int* ndevices);
LIBXSTREAM_API int libxstream_device_set_active(int device_id);
LIBXSTREAM_API int libxstream_device_sync(void);

/** streams */
LIBXSTREAM_API int libxstream_stream_create(libxstream_stream_t** stream_p,
  const char* LIBXS_ARGDEF(name, NULL), int LIBXS_ARGDEF(flags, LIBXSTREAM_STREAM_DEFAULT));
LIBXSTREAM_API int libxstream_stream_destroy(libxstream_stream_t* stream);
LIBXSTREAM_API int libxstream_stream_sync(libxstream_stream_t* stream);
LIBXSTREAM_API int libxstream_stream_wait_event(libxstream_stream_t* stream, libxstream_event_t* event);
/** Enable CL_QUEUE_PROFILING_ENABLE on stream (no-op if already set). */
LIBXSTREAM_API int libxstream_stream_set_profiling(libxstream_stream_t* stream);

/** events */
LIBXSTREAM_API int libxstream_event_create(libxstream_event_t** event_p);
LIBXSTREAM_API int libxstream_event_destroy(libxstream_event_t* event);
LIBXSTREAM_API int libxstream_event_record(libxstream_event_t* event, libxstream_stream_t* stream);
LIBXSTREAM_API int libxstream_event_query(libxstream_event_t* event, libxstream_bool_t* has_occurred);
LIBXSTREAM_API int libxstream_event_sync(libxstream_event_t* event);

/** memory */
LIBXSTREAM_API int libxstream_mem_allocate(void** dev_mem, size_t nbytes);
LIBXSTREAM_API int libxstream_mem_deallocate(void* dev_mem);
LIBXSTREAM_API int libxstream_mem_offset(void** dev_mem, void* other, size_t lb);
LIBXSTREAM_API int libxstream_mem_info(size_t* mem_free, size_t* mem_total);
LIBXSTREAM_API int libxstream_mem_host_allocate(void** host_mem, size_t nbytes,
  libxstream_stream_t* LIBXS_ARGDEF(stream, NULL));
LIBXSTREAM_API int libxstream_mem_host_deallocate(void* host_mem,
  libxstream_stream_t* LIBXS_ARGDEF(stream, NULL));
/** Allocation with hint (libxstream_mem_pool_t); deallocation takes the same hint. */
LIBXSTREAM_API int libxstream_mem_dev_allocate_hint(void** dev_mem, size_t nbytes, int hint);
LIBXSTREAM_API int libxstream_mem_dev_deallocate_hint(void* dev_mem, int hint);
LIBXSTREAM_API int libxstream_mem_host_allocate_hint(void** host_mem, size_t nbytes, int hint);
LIBXSTREAM_API int libxstream_mem_host_deallocate_hint(void* host_mem, int hint);
/**
 * Whether the device reads memory from libxstream_mem_host_allocate directly and
 * coherently, i.e., such a pointer may be given to a kernel instead of a copy
 * (Intel USM, or fine-grain SVM). Requires an active device; zero otherwise.
 */
LIBXSTREAM_API int libxstream_mem_host_device_accessible(void);
/**
 * Whether memory is pooled by this library, so that a caller's own pool would
 * hold it twice: bit 0 for libxstream_mem_host_allocate, bit 1 for
 * libxstream_mem_allocate. Requires an active device for the latter.
 */
LIBXSTREAM_API int libxstream_mem_pooled(void);
/**
 * Declare a host range the library did not allocate, so that transfers to and
 * from it can take a faster route than the pageable one. What "faster" means is
 * LIBXSTREAM_PIN's mode: staging through a runtime-owned buffer, or registration
 * with a vendor runtime. Both are best-effort - a range that cannot be pinned
 * still transfers, only slower - so a caller need not treat failure as fatal.
 *
 * The pointer must NOT come from libxstream_mem_host_allocate: that memory is
 * already page-locked, and staging it would replace a fast transfer with a copy
 * plus a fast transfer. The library does not check this, because no portable
 * check exists that does not dereference memory it may not own.
 *
 * A declaration neither requires an initialized library nor brings up a device:
 * the range is recorded, and the mode is applied once a device is activated. A
 * process that never touches a device therefore never creates a context.
 */
LIBXSTREAM_API int libxstream_mem_host_pin(void* host_mem, size_t nbytes);
/** Counterpart of libxstream_mem_host_pin; unpinning what was never pinned is a no-op. */
LIBXSTREAM_API int libxstream_mem_host_unpin(void* host_mem);
LIBXSTREAM_API int libxstream_mem_copy_h2d(const void* host_mem, void* dev_mem, size_t nbytes,
  libxstream_stream_t* LIBXS_ARGDEF(stream, NULL));
LIBXSTREAM_API int libxstream_mem_copy_d2h(const void* dev_mem, void* host_mem, size_t nbytes,
  libxstream_stream_t* LIBXS_ARGDEF(stream, NULL));
LIBXSTREAM_API int libxstream_mem_copy_d2d(const void* devmem_src, void* devmem_dst, size_t nbytes,
  libxstream_stream_t* LIBXS_ARGDEF(stream, NULL));
LIBXSTREAM_API int libxstream_mem_zero(void* dev_mem, size_t offset, size_t nbytes,
  libxstream_stream_t* LIBXS_ARGDEF(stream, NULL));

/**
 * header-only: the implementation follows the declarations, unless a public header
 * which includes this one defers it to its own end (after its declarations).
 */
#if defined(LIBXSTREAM_SOURCE) && !defined(LIBXSTREAM_SOURCE_H) \
 && !defined(LIBXSTREAM_OPENCL_H) && !defined(LIBXSTREAM_DBCSR_H) && !defined(DBCSR_ACC_H) \
 && !defined(LIBXSTREAM_CP2K_H) && !defined(LIBXSTREAM_BLAS_H) && !defined(LIBXSTREAM_OZAKI_H) \
 && !defined(LIBXSTREAM_SYRK_H)
# include "libxstream_source.h"
#endif

#endif /*LIBXSTREAM_H*/
