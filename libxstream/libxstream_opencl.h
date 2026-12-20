/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXSTREAM_OPENCL_H
#define LIBXSTREAM_OPENCL_H

#if defined(__LIBXS) && !defined(LIBXS_SOURCE)
# include <libxs/libxs_malloc.h>
# include <libxs/libxs_hist.h>
# include <libxs/libxs_mem.h>
#else /* code depends on LIBXS */
# include <libxs/libxs_source.h>
# if !defined(__LIBXS)
#   define __LIBXS
# endif
#endif
/* signal header-only mode before libxstream_macros.h selects build-kind */
#if !defined(LIBXSTREAM_SOURCE) && !defined(LIBXSTREAM_BUILD) && !defined(__LIBXSTREAM)
# define LIBXSTREAM_SOURCE
#endif
#include "libxstream.h"

LIBXS_PRAGMA_DIAG_PUSH()
LIBXS_PRAGMA_DIAG_OFF_PEDANTIC()
#if !defined(CL_TARGET_OPENCL_VERSION)
# define CL_TARGET_OPENCL_VERSION 220
#endif
#if defined(__APPLE__)
# include <OpenCL/cl.h>
#else
# include <CL/cl.h>
#endif
#if !defined(LIBXSTREAM_NOEXT)
# if defined(__APPLE__)
#   include <OpenCL/cl_ext.h>
# else
#   include <CL/cl_ext.h>
# endif
#endif
LIBXS_PRAGMA_DIAG_POP()

#if !defined(LIBXSTREAM_MAXALIGN)
# define LIBXSTREAM_MAXALIGN (2 << 20 /*2MB*/)
#endif
#if !defined(LIBXSTREAM_BUFFERSIZE)
# define LIBXSTREAM_BUFFERSIZE (8 << 10 /*8KB*/)
#endif
#if !defined(LIBXSTREAM_MAXSTRLEN)
# define LIBXSTREAM_MAXSTRLEN 48
#endif
#if !defined(LIBXSTREAM_MAXNDEVS)
# define LIBXSTREAM_MAXNDEVS 64
#endif
/**
 * Default staging window per thread; LIBXSTREAM_STAGE overrides it in MB. The
 * window is used as two halves, so this also bounds the chunk that a copy and a
 * transfer overlap over, and it is what the extra host memory per transferring
 * thread costs. Measured with the fine-grained copy in place, where
 * the drop-in call at n=4096 fp64 takes 18.09 ms at 16 MB, 18.00 at 32, 18.16 at
 * 48 and 18.51 at 64, and at n=8192 takes 96.33, 93.36 and 96.86 at 16, 32 and
 * 64: too small and there are more chunks than the overlap can hide, too large
 * and the first copy has nothing to overlap with. A coarser copy preferred a
 * larger window (64 MB won before the copy was handed out in blocks), so window
 * and block (LIBXS_MEMCPY_NT_GRAIN) are not independent - retune them together.
 */
#if !defined(LIBXSTREAM_MEM_STAGE)
# define LIBXSTREAM_MEM_STAGE (32 << 20)
#endif
/**
 * Most threads of the staging copy, which takes half of the OpenMP threads up to
 * this; LIBXSTREAM_STAGE_NT sets the count. The copy saturates early, and every
 * thread more is one the driver lacks to feed the transfer: on 26 vCPUs, 12 beat
 * all 26 by 16-24% at n=2048-8192 fp64, while 2x56 cores keep the 32 tuned there.
 */
#if !defined(LIBXSTREAM_MEM_STAGE_NT)
# define LIBXSTREAM_MEM_STAGE_NT 32
#endif
/**
 * Host ranges libxstream_mem_host_pin can hold. Small on purpose: the list is
 * scanned per transfer, and a caller pins operands rather than allocations.
 */
#if !defined(LIBXSTREAM_MAXNPINS)
# define LIBXSTREAM_MAXNPINS 32
#endif
/* Counted on a per-thread basis! */
#if !defined(LIBXSTREAM_MAXNITEMS)
# define LIBXSTREAM_MAXNITEMS 1024
#endif
/**
 * Number of distinct kernels that can be profiled (LIBXSTREAM_PROFILE). Fixed,
 * because the event callback indexes this table and must not allocate; the index
 * is packed into the event data word, so raising this beyond the bits reserved
 * by LIBXSTREAM_EVENT_KIND_BITS is a compile-time error.
 */
#if !defined(LIBXSTREAM_MAXNKERNELS)
# define LIBXSTREAM_MAXNKERNELS 32
#endif
/**
 * Number of kernel handles the profiler remembers (LIBXSTREAM_PROFILE). A kernel
 * is identified by its program and name, hence copies of one kernel (e.g., one
 * per thread) share an entry; the handles map to that entry without a driver
 * query. Beyond this, a launch costs a query rather than its profile.
 */
#if !defined(LIBXSTREAM_MAXNHANDLES)
# define LIBXSTREAM_MAXNHANDLES (8 * (LIBXSTREAM_MAXNKERNELS))
#endif
/**
 * Interval segments each profiled histogram keeps open while folding a batch
 * into its union (libxs_hist_fold_union). Only the segments a later interval
 * could still merge with are retained, so this bounds the reach-back tolerated
 * across a fold rather than the number of intervals: completion callbacks
 * arrive in near-completion order, where a handful is ample.
 */
#if !defined(LIBXSTREAM_PROFILE_NSEG)
# define LIBXSTREAM_PROFILE_NSEG 8
#endif
/**
 * Least ratio of summed duration to covered time that is reported as overlap.
 * Anything closer to 1 is overlap the two decimals of the figure cannot show,
 * and a reported "1.00" would state overlap while displaying none.
 */
#if !defined(LIBXSTREAM_PROFILE_INFLIGHT)
# define LIBXSTREAM_PROFILE_INFLIGHT 1.005
#endif
/**
 * Accuracy target for profiled samples, expressed as a multiple of the device
 * timer granularity (CL_DEVICE_PROFILING_TIMER_RESOLUTION, queried per device
 * into timer_ns - this macro is not that granularity, it is how many of its
 * ticks a sample must span to be believed). A measurement covering n ticks has
 * a quantization error of about 1/n, so the default bounds the per-sample error
 * at roughly 10%: on a 1ns-resolution device the resulting floor is 10ns and
 * discards nothing, while at 1000ns it is 10us. Shorter operations are counted
 * (nprofile_short) rather than pushed, because a rate derived from one or two
 * ticks is noise presented as data. Set to 0 or 1 to record everything.
 */
#if !defined(LIBXSTREAM_PROFILE_TICKS)
# define LIBXSTREAM_PROFILE_TICKS 10
#endif
/**
 * Pack a transfer size and its kind into the single void* the OpenCL event
 * callback carries. Three bits hold the kind, leaving 2^61-1 bytes (2 EiB) for
 * the size, i.e. no practical restriction.
 */
#define LIBXSTREAM_EVENT_KIND_BITS 3
#define LIBXSTREAM_EVENT_KIND_SHIFT ((8 * sizeof(size_t)) - LIBXSTREAM_EVENT_KIND_BITS)
#define LIBXSTREAM_EVENT_SIZE_MASK ((((size_t)1) << LIBXSTREAM_EVENT_KIND_SHIFT) - 1)
#define LIBXSTREAM_EVENT_DATA(SIZE, KIND) \
  ((void*)(((size_t)(SIZE) & LIBXSTREAM_EVENT_SIZE_MASK) | (((size_t)(KIND)) << LIBXSTREAM_EVENT_KIND_SHIFT)))
#define LIBXSTREAM_EVENT_SIZE(DATA) (LIBXSTREAM_EVENT_SIZE_MASK & (size_t)(DATA))
#define LIBXSTREAM_EVENT_KIND(DATA) LIBXS_CAST_INT(((size_t)(DATA)) >> LIBXSTREAM_EVENT_KIND_SHIFT)
#if !defined(LIBXSTREAM_CMEM) && 1
# define LIBXSTREAM_CMEM
#endif
#if !defined(LIBXSTREAM_ASYNC) && 1
# define LIBXSTREAM_ASYNC getenv("LIBXSTREAM_ASYNC")
#endif
#if !defined(LIBXSTREAM_XHINTS) && 1
# define LIBXSTREAM_XHINTS getenv("LIBXSTREAM_XHINTS")
#endif
#if !defined(LIBXSTREAM_STREAM_PRIORITIES) && 0
# if defined(CL_QUEUE_PRIORITY_KHR)
#   define LIBXSTREAM_STREAM_PRIORITIES
# endif
#endif
#if !defined(LIBXSTREAM_USM)
# if defined(CL_VERSION_2_0) && 1
#   if defined(__OFFLOAD_UNIFIED_MEMORY)
/* Do not rely on an Intel extension for pointer arithmetic */
#     define LIBXSTREAM_USM 2
#   else
/* Rely on OpenCL 2.0 (eventually mix-in an Intel ext.) */
#     define LIBXSTREAM_USM 1
#   endif
# else
#   define LIBXSTREAM_USM 0
# endif
#endif
/* Activate device by default */
#if !defined(LIBXSTREAM_ACTIVATE)
# define LIBXSTREAM_ACTIVATE -1
#endif
/* Whether a stream keeps its last command's event (libxstream_stream_enter); LIBXSTREAM_XHINTS bit 128 disables it. */
#define LIBXSTREAM_STREAM_TRACK(STREAM) (NULL != (STREAM) && 0 == (128 & libxstream_opencl_config.xhints) && \
  (const void*)(STREAM) != (const void*)&libxstream_opencl_config.device.stream)
/**
 * Whether WA-16 applies to the given device, i.e. a unified-memory Intel GPU
 * (iGPU): no USM by default (see libxstream_opencl_config_t::wa).
 */
#define LIBXSTREAM_WA_UNIFIED(DEVINFO) \
  (0 != (16 & libxstream_opencl_config.wa) && 0 != (DEVINFO)->intel && 0 != (DEVINFO)->unified && \
    CL_DEVICE_TYPE_GPU == (DEVINFO)->type)

#if defined(CL_VERSION_2_0)
# define LIBXSTREAM_STREAM_PROPERTIES_TYPE cl_queue_properties
# define LIBXSTREAM_CREATE_COMMAND_QUEUE(CTX, DEV, PROPS, RESULT) clCreateCommandQueueWithProperties(CTX, DEV, PROPS, RESULT)
#else
# define LIBXSTREAM_STREAM_PROPERTIES_TYPE cl_int
# define LIBXSTREAM_CREATE_COMMAND_QUEUE(CTX, DEV, PROPS, RESULT) \
    clCreateCommandQueue(CTX, DEV, (cl_command_queue_properties)(NULL != (PROPS) ? ((PROPS)[1]) : 0), RESULT)
#endif

/** Skip-on-error: if RESULT is success, execute CALL and record any error. */
#if !defined(CL_CHECK)
# define CL_CHECK(RESULT, CALL) \
    do { \
      if (EXIT_SUCCESS == (RESULT)) { \
        const cl_int cl_check_result_ = (CALL); \
        if (CL_SUCCESS != cl_check_result_) { \
          (RESULT) = (int)cl_check_result_; \
          libxstream_opencl_config.device.error.name = libxstream_opencl_strerror(cl_check_result_); \
          libxstream_opencl_config.device.error.code = (RESULT); \
        } \
      } \
    } while (0)
#endif

/** Report error details from the error slot to stderr (if verbose). */
#define CL_ERROR_REPORT(NAME) \
  do { \
    if (0 != libxstream_opencl_config.verbosity && 0 != libxstream_opencl_config.device.error.code) { \
      const char* const cl_error_report_name_ = (const char*)('\0' != *#NAME ? (uintptr_t)(&(NAME)[0]) : 0); \
      if (NULL != cl_error_report_name_ && '\0' != *cl_error_report_name_) { \
        fprintf(stderr, "ERROR ACC/OpenCL: %s: %s (code=%i)\n", cl_error_report_name_, \
          libxstream_opencl_strerror(libxstream_opencl_config.device.error.code), libxstream_opencl_config.device.error.code); \
      } \
      else if (NULL != libxstream_opencl_config.device.error.name) { \
        fprintf(stderr, "ERROR ACC/OpenCL: %s (code=%i)\n", libxstream_opencl_config.device.error.name, \
          libxstream_opencl_config.device.error.code); \
      } \
      else { \
        fprintf(stderr, "ERROR ACC/OpenCL: code=%i\n", libxstream_opencl_config.device.error.code); \
      } \
    } \
  } while (0)

/** Return RESULT from function, reporting error with optional cause NAME. */
#define CL_RETURN(RESULT, NAME) \
  do { \
    if (EXIT_SUCCESS != (RESULT)) CL_ERROR_REPORT(NAME); \
    return (RESULT); \
  } while (0)


/** Rich type denoting an error. */
typedef struct libxstream_opencl_error_t {
  const char* name;
  int code;
} libxstream_opencl_error_t;

/** Information about streams (libxstream_stream_create). */
typedef struct libxstream_stream_t {
  cl_command_queue queue;
  int tid;
#if defined(LIBXSTREAM_STREAM_PRIORITIES)
  int priority;
#endif
} libxstream_opencl_stream_t;

/** A stream as libxstream_stream_create allocates it, followed by what only the library sees. */
typedef struct libxstream_stream_tracked_t {
  libxstream_opencl_stream_t stream;
  cl_event last; /* the last command's event, which an event record takes over (LIBXSTREAM_STREAM_TRACK) */
  int entries, inflight; /* enqueue windows (libxstream_stream_enter) */
  int serial; /* tells the stream from earlier streams in the same slot */
  volatile LIBXS_ATOMIC_LOCKTYPE guard;
} libxstream_stream_tracked_t;

/** Information about events (libxstream_event_create). */
struct libxstream_event_t {
  cl_event cl_evt;
};

/** An event as libxstream_event_create allocates it, followed by what only the library sees. */
typedef struct libxstream_event_tracked_t {
  struct libxstream_event_t event;
  const libxstream_stream_t* stream; /* recorded on (NULL: not tracked), see libxstream_stream_wait_event */
  int serial; /* of the stream it was recorded on */
} libxstream_event_tracked_t;

/** Settings updated during libxstream_device_set_active. */
typedef struct libxstream_opencl_device_t {
  /** Activated device context. */
  cl_context context;
  /**
   * Stream for internal purpose, e.g., stream-argument
   * (ACC-interface) can be NULL (synchronous)
   */
  libxstream_opencl_stream_t stream;
  /** Last error (not necessarily thread-safe/specific). */
  libxstream_opencl_error_t error;
  /** OpenCL compiler flag (language standard). */
  char std_flag[32];
  /** OpenCL support-level (major and minor). */
  cl_int std_level[2], std_clevel[2];
  /**
   * Maximum size of workgroup (WG), preferred multiple of WG-size (PM),
   * and size of subgoup (SG) only if larger-equal than PM. SG is signaled
   * smaller if an alternative SG-size exists (SG is zero if no support).
   */
  size_t wgsize[3];
  /** Maximum size of memory allocations and constant buffer. */
  cl_ulong size_maxalloc, size_maxcmem;
  /**
   * Granularity of event timestamps in nanoseconds (0 if unknown). The unit of
   * CL_PROFILING_COMMAND_* is nanoseconds by specification, but the resolution
   * is not: a device reporting 1000 quantizes every measurement to 1us, so a
   * duration shorter than a few ticks carries an error of order 100%.
   *
   * Per device, hence part of devinfo: the enumeration flattens all platforms
   * into one array, so a set-wide value would mix vendors and device types and
   * could apply a CPU's coarse tick as the floor for a fine-grained GPU.
   */
  size_t timer_ns;
  /** Kind of device (GPU, CPU, or other). */
  cl_device_type type;
  /** Whether host memory is unified, and SVM/USM capabilities. */
  cl_int unified, usm;
  /** See libxstream_opencl_device_pageable; -2 until it was asked. */
  int pageable;
  /** FP32 rate over FP64 rate as CUDA reports it, asked with the above: 2 with full FP64, 0 if unknown. */
  int fp64ratio;
  /** Device-UID. */
  cl_uint uid;
  /** Main vendor? */
  cl_int intel, amd, nv;
  /** NVIDIA compute capability (major * 10 + minor), 0 if unknown. */
  cl_int sm;
  /** NVIDIA's own runtime (platform), not another one for NVIDIA devices (PoCL). */
  cl_int nvrt;
  /** Large GRF mode (opt-in via LIBXSTREAM_BIGGRF). */
  cl_int biggrf;
  /** Helper kernel used to recover device-side pointer representations. */
  cl_context memptr_context;
  cl_kernel memptr_kernel;
  /* USM support functions */
  cl_int (*clSetKernelArgMemPointerINTEL)(cl_kernel, cl_uint, const void*);
  cl_int (*clEnqueueMemFillINTEL)(cl_command_queue, void*, const void*, size_t, size_t, cl_uint, const cl_event*, cl_event*);
  cl_int (*clEnqueueMemcpyINTEL)(cl_command_queue, cl_bool, void*, const void*, size_t, cl_uint, const cl_event*, cl_event*);
  void* (*clDeviceMemAllocINTEL)(cl_context, cl_device_id, const /*cl_mem_properties_intel*/ void*, size_t, cl_uint, cl_int*);
  void* (*clSharedMemAllocINTEL)(cl_context, cl_device_id, const /*cl_mem_properties_intel*/ void*, size_t, cl_uint, cl_int*);
  void* (*clHostMemAllocINTEL)(cl_context, const /*cl_mem_properties_intel*/ void*, size_t, cl_uint, cl_int*);
  cl_int (*clMemFreeINTEL)(cl_context, void*);
} libxstream_opencl_device_t;

typedef enum libxstream_event_kind_t {
  libxstream_event_kind_none,
  libxstream_event_kind_h2d,
  libxstream_event_kind_d2h,
  libxstream_event_kind_d2d,
  libxstream_event_kind_zero
} libxstream_event_kind_t;

/**
 * Callback data for a profiled kernel launch. Kernels carry per-launch work
 * amounts rather than a single packed value, so the record is taken from a pool
 * at enqueue and returned by the callback: one record per launch, hence no race
 * when the same kernel is enqueued again before the first launch completes.
 */
typedef struct libxstream_opencl_launch_info_t {
  /** Index into hist_kernel. */
  size_t slot;
  /** Work performed by this launch (0 if the caller did not state it). */
  double gflop, mb;
} libxstream_opencl_launch_info_t;

/** Information about host/device-memory pointer. */
typedef struct libxstream_opencl_info_memptr_t {
  cl_mem memory; /* first item! */
  void* memptr;
} libxstream_opencl_info_memptr_t;

/**
 * Sub-buffer handed to clSetKernelArg for a pointer into a registered buffer,
 * tracked so it can be released when its parent is deallocated. Only used when
 * sub-buffers are requested explicitly (LIBXSTREAM_SUBBUFFER): a kernel that
 * accepts a separate index argument needs none, since the offset is already
 * carried by the pointer and can be applied inside the kernel.
 *
 * Kept out of libxstream_opencl_info_memptr_t deliberately: that struct is
 * copied by value (libxstream_opencl_info_devptr hands callers a copy) and its
 * registry slots are recycled from uninitialized storage, so an owned pointer
 * inside it would alias or hold garbage. The parent cl_mem survives both.
 */
typedef struct libxstream_opencl_info_sub_t {
  cl_mem memory; /* the sub-buffer */
  cl_mem parent; /* NULL marks a free entry */
} libxstream_opencl_info_sub_t;

/** Enumeration of FP-atomic kinds. */
typedef enum libxstream_opencl_atomic_fp_t {
  libxstream_opencl_atomic_fp_no = 0,
  libxstream_opencl_atomic_fp_32 = 1,
  libxstream_opencl_atomic_fp_64 = 2
} libxstream_opencl_atomic_fp_t;

/** Hints for device memory allocation (Pro-API), combinable with libxstream_mem_pool_t. */
typedef enum libxstream_opencl_mem_hint_t {
  libxstream_opencl_mem_hint_default = 0,
  libxstream_opencl_mem_hint_atomics = 1,
  libxstream_opencl_mem_hint_compress = 2
} libxstream_opencl_mem_hint_t;

typedef enum libxstream_opencl_mem_hst_t {
  libxstream_opencl_mem_hst_unknown = 0,
  libxstream_opencl_mem_hst_malloc = 1,
  libxstream_opencl_mem_hst_shared_intel = 2,
  libxstream_opencl_mem_hst_host_intel = 3,
  libxstream_opencl_mem_hst_svm = 4
} libxstream_opencl_mem_hst_t;

/**
 * Memory release deferred until the commands enqueued before it completed, by
 * one marker event per command queue at the time of the release (freed by
 * libxstream_mem_release_poll). A release does not synchronize the device:
 * waiting there can wait for work that only the releasing thread completes
 * later, which inside a parallel region stalls the whole team.
 */
typedef struct libxstream_opencl_release_t {
  struct libxstream_opencl_release_t* next;
  void* pointer;
  cl_event* events;
  cl_uint nevents;
  int device; /* non-zero: device memory */
} libxstream_opencl_release_t;

/**
 * Settings discovered/setup during libxstream_init (independent of the device)
 * and settings updated during libxstream_device_set_active (devinfo).
 */
typedef struct libxstream_opencl_config_t {
  /** Table of ordered viable/discovered devices (matching criterion). */
  cl_device_id devices[LIBXSTREAM_MAXNDEVS];
  /** Active device (per process). */
  libxstream_opencl_device_t device;
  /**
   * Locks used by domain, each owning its tables: lock_stream the streams,
   * lock_memory the device pointers, sub-buffers and pins, lock_event the events
   * and the profiled kernels. LIBXSTREAM_NLOCKS decides whether the domains are
   * distinct or all aliases of lock_main (the default), and both are safe only
   * while two rules hold: no path holds one domain while acquiring another, which
   * under aliasing is a re-acquire of one spin lock, and every access to a table
   * is under its owner, which only splitting the domains can expose.
   */
  libxs_lock_t *lock_main, *lock_stream, *lock_event, *lock_memory;
  /**
   * The only lock a completion callback takes, and a leaf: nothing that can wait
   * on the device or call into the driver runs while it is held. A driver may run
   * callbacks on the thread that also completes events, so a callback blocked on
   * a lock whose holder waits for an event never lets that event complete. The
   * domains above are aliases of lock_main unless LIBXSTREAM_NLOCKS says otherwise
   * and are held across such waits, hence a lock of its own outside that table.
   */
  libxs_lock_t* lock_profile;
  /** All memptrs and related storage/counter. */
  libxstream_opencl_info_memptr_t **memptrs, *memptr_data;
  size_t nmemptrs; /* counter */
  /** Sub-buffers per parent cl_mem (see libxstream_opencl_info_sub_t). */
  libxstream_opencl_info_sub_t* subs;
  size_t nsubs; /* capacity, entries with parent == NULL are free */
  /** Host memory pool (3-arg libxs_malloc, LIBXS_MALLOC_NATIVE). */
  libxs_malloc_pool_t* pool_hst;
  cl_context pool_hst_context;
  cl_device_id pool_hst_device;
  cl_command_queue pool_hst_queue;
  void* (*pool_hst_clSharedMemAllocINTEL)(cl_context, cl_device_id, const void*, size_t, cl_uint, cl_int*);
  void* (*pool_hst_clHostMemAllocINTEL)(cl_context, const void*, size_t, cl_uint, cl_int*);
  cl_int (*pool_hst_clMemFreeINTEL)(cl_context, void*);
  cl_int pool_hst_usm;
  /** Device memory pool (3-arg libxs_malloc, LIBXS_MALLOC_NATIVE). */
  libxs_malloc_pool_t* pool_dev;
  /** Deferred releases (libxstream_opencl_release_t), guarded by lock_memory. */
  libxstream_opencl_release_t* releases;
  /**
   * CUDA host-memory registration, resolved at setup and NULL unless the
   * application links the CUDA runtime. Host memory handed out by this library
   * is pinned by OpenCL, which a CUDA context cannot see: a transfer issued by
   * CUDA from such a buffer is pageable and several times slower. Registering
   * the same pages with CUDA restores the transport, which matters as soon as
   * one process drives both runtimes (e.g. a cuBLAS reference GEMM).
   *
   * The presence of the symbols is the criterion, hence no setting: a process
   * without CUDA resolves nothing and pays nothing, and a process that links
   * CUDA is one that intends to use it. Declared here rather than taken from a
   * CUDA header so that neither the header nor the library is a dependency
   * (cudaError_t is an enum, i.e. int, and success is zero).
   */
  int (*cudaHostRegister)(void*, size_t, unsigned int);
  int (*cudaHostUnregister)(void*);
  /** Device attributes, which is how the pin mode resolves itself (see libxstream_init). */
  int (*cudaDeviceGetAttribute)(int*, int, int);
  /** Host allocations offered to cudaHostRegister, and those it accepted. */
  size_t nhostreg, nhostreg_ok;
  /**
   * LIBXSTREAM_PIN mode: 0 off, 1 stage foreign host memory through a
   * runtime-owned buffer, 2 register it with a loaded vendor runtime (on AMD, a
   * host buffer over it, see pinmem), 3 load
   * that runtime when the process has not. The modes are alternatives rather
   * than levels: they address different consumers of the memory. Negative until
   * an activated device resolves an unset knob (see libxstream_pin_resolve).
   */
  int pin;
  /** Staging window per thread in Bytes (LIBXSTREAM_STAGE, in MB). */
  size_t stage;
  /** Threads of the staging copy (LIBXSTREAM_STAGE_NT, else see LIBXSTREAM_MEM_STAGE_NT). */
  int stage_nt;
  /** Host ranges declared by libxstream_mem_host_pin (base and extent). */
  const char *pinptr[LIBXSTREAM_MAXNPINS];
  size_t pinsize[LIBXSTREAM_MAXNPINS];
  /**
   * Whether the range at the same index was handed to the vendor runtime. A
   * declaration is accepted before any device exists, so mode 2 registers what
   * it finds recorded once the mode resolves; the flag is what keeps that pass
   * from registering a range twice.
   */
  char pinreg[LIBXSTREAM_MAXNPINS];
  /**
   * Host buffer over the range at the same index (CL_MEM_USE_HOST_PTR), where no
   * CUDA runtime registers it and device memory is a buffer: the runtime locks
   * the range once, and a copy between two buffers needs no locking per transfer.
   */
  cl_mem pinmem[LIBXSTREAM_MAXNPINS];
  size_t npins;
  /** Transfers routed through the staging window, and bytes they carried. */
  size_t nstaged, nstaged_bytes;
  /** Handle-counter. */
  size_t nstreams, nevents;
  /** All streams and related storage. */
  libxstream_opencl_stream_t **streams, *stream_data;
  /** All events and related storage. */
  cl_event **events, *event_data;
  /** Device-ID to lookup devices-array. */
  cl_int device_id;
  /** Kernel-parameters are matched against device's UID */
  cl_uint devmatch;
  /** Split devices into sub-devices (if possible) */
  cl_int devsplit;
  /** Verbosity level (output on stderr). */
  cl_int verbosity;
  /** Non-zero if library is initialized (negative: no device). */
  cl_int ndevices;
  /** Maximum number of threads (omp_get_max_threads). */
  cl_int nthreads;
  /** Host pool allocation kind. */
  cl_int mem_hst;
#if defined(LIBXSTREAM_STREAM_PRIORITIES)
  /** Runtime-adjust LIBXSTREAM_STREAM_PRIORITIES. */
  cl_int priority;
#endif
  /**
   * LIBXSTREAM_PROFILE: per-kernel durations (also runtime-enables
   * LIBXSTREAM_PROFILE_DBCSR). LIBXSTREAM_PROFILE_MEM: transfer rates.
   * Separate because the two report different quantities in different units:
   * kernels have no byte count and hence no rate, so mixing the rows would
   * invite reading one as the other. Both may be requested at once, which is
   * the only case in which both appear.
   */
  cl_int profile, profile_mem;
  /** Detailed/optional insight (LIBXSTREAM_PROFILE_MEM). */
  libxs_hist_t *hist_h2d, *hist_d2h, *hist_d2d, *hist_zero;
  /**
   * Union of the intervals of each histogram above, and one across all of them.
   * Owned here because a histogram only borrows the context it folds into, and
   * it is what turns a sum of durations into the time actually covered.
   */
  libxs_span_t *span_h2d, *span_d2h, *span_d2d, *span_zero, *span_device;
  /**
   * Union of every profiled interval, kernels and transfers together. Separate
   * because a union cannot be combined from the per-kernel ones: two of them
   * may cover the same instant, and their totals cannot say whether they do.
   */
  libxs_hist_t* hist_device;
  /**
   * Origin subtracted from every device timestamp before it is pushed. Device
   * nanoseconds are far above 2^53, where a double no longer separates values
   * a few hundred nanoseconds apart - enough to make adjacent intervals appear
   * to touch, which would report overlap that never happened.
   */
  cl_ulong timer_epoch;
  /**
   * Per-kernel histograms (LIBXSTREAM_PROFILE), keyed by the cl_kernel handle
   * observed at launch. The name is not supplied by the caller: it is read from
   * the handle via CL_KERNEL_FUNCTION_NAME once, when a kernel is first seen, so
   * a launch site needs no identifier argument and the library needs no table of
   * known kernel names.
   *
   * Each sample is {ms, gflop, mb}: the measured duration plus whatever work the
   * caller stated for that launch (zero if unstated). Rates are derived per
   * sample, so numerator and denominator always describe the same launch --
   * unlike a facility that sums durations over a phase and divides one total by
   * another, which can report a faster time for strictly more work.
   *
   * Fixed capacity, because the callback must not grow the table. Overflow is
   * counted rather than silently dropped (see nprofile_kernel_lost).
   */
  libxs_hist_t* hist_kernel[LIBXSTREAM_MAXNKERNELS];
  libxs_span_t* span_kernel[LIBXSTREAM_MAXNKERNELS];
  const char* name_kernel[LIBXSTREAM_MAXNKERNELS];
  cl_program program_kernel[LIBXSTREAM_MAXNKERNELS];
  size_t nkernels;
  /** Kernel handles seen and their entry (LIBXSTREAM_MAXNKERNELS if not profiled). */
  cl_kernel handle_kernel[LIBXSTREAM_MAXNHANDLES];
  size_t slot_handle[LIBXSTREAM_MAXNHANDLES];
  size_t nhandles;
  /**
   * Pool of per-launch records (libxs_pmalloc), sized like the other handle
   * pools: one record is held only while its launch is in flight, so the pool
   * bounds concurrent profiled launches rather than total launches. Pooled
   * rather than malloc'ed per launch because the callback runs on a runtime
   * thread where allocator contention is worth avoiding.
   */
  libxstream_opencl_launch_info_t **launch_infos, *launch_info_data;
  size_t nlaunch_infos;
  /** Launches not profiled because hist_kernel is full (distinct programs and names). */
  size_t nprofile_kernel_lost;
  /**
   * Samples pushed into a histogram, and samples discarded because their
   * duration was too close to the device timer resolution to carry a meaningful
   * rate (see LIBXSTREAM_PROFILE_TICKS). Counted so that a sparse histogram is
   * never mistaken for a complete one, and so that a profile which attributed
   * nothing at all is distinguishable from a run that transferred nothing --
   * the failure mode of keying attribution on the command type was exactly that.
   * Invalid samples carry timestamps that are no measurement (see interval).
   */
  size_t nprofile, nprofile_short, nprofile_invalid;
  /** Configuration and execution-hints. */
  cl_int xhints;
  /** Asynchronous memory operations. */
  cl_int async;
  /**
   * Sub-buffers for offset kernel-arguments (default off), requested either by
   * LIBXSTREAM_SUBBUFFER or by libxstream_init_config_t::subbuffer, the latter
   * taking precedence like the other explicit settings.
   * Only meaningful without USM: with USM the offset travels in the pointer. A
   * kernel taking a separate index argument needs no sub-buffer, which is the
   * preferred route - creating one costs a driver object per distinct offset and
   * its lifetime must outlive the launch (clSetKernelArg does not retain it).
   */
  cl_int subbuffer;
  /** Debug (output/symbols, etc.). */
  cl_int debug;
  /** Dump level. */
  cl_int dump;
  /** WA level */
  cl_int wa;
  /** Fallback after a failure (see libxstream_opencl_fallback): 0 = refused, otherwise taken. */
  cl_int fallback;
  /** Vendor FP-atomics of the active device (fp32, fp64), test-compiled on first use: 0 = not yet, 1 = rejected, 2 = accepted. */
  cl_int atomics_probe[2];
} libxstream_opencl_config_t;

/** Configuration that precedes any use of the OpenCL runtime. */
LIBXSTREAM_API_INTERN void libxstream_opencl_setup(void);
LIBXSTREAM_API_INTERN void libxstream_pin_resolve(void);
/** Whether Intel USM host memory can be exchanged: Intel MPI is absent, or runs with its offload support. */
LIBXSTREAM_API_INTERN int libxstream_mpi_usm_host(void);
/** Resolves the pin mode and applies it to every range declared so far. */
LIBXSTREAM_API_INTERN void libxstream_mem_host_pin_apply(void);
/** Releases the host buffers of declared ranges ahead of their context; a later activation registers again. */
LIBXSTREAM_API_INTERN void libxstream_mem_host_pin_release(void);
LIBXSTREAM_API_INTERN void* libxstream_mem_hst_xmalloc(size_t, const void*);
LIBXSTREAM_API_INTERN void libxstream_mem_hst_xfree(void*, const void*);
LIBXSTREAM_API_INTERN void* libxstream_mem_dev_xmalloc(size_t, const void*);
LIBXSTREAM_API_INTERN void libxstream_mem_dev_xfree(void*, const void*);
/** One marker event per command queue (the caller releases them), see libxstream_opencl_release_t. */
LIBXSTREAM_API_INTERN int libxstream_opencl_device_markers(cl_event** events, cl_uint* nevents);
/** Frees the deferred releases whose commands completed (all of them if wait is non-zero). */
LIBXSTREAM_API_INTERN void libxstream_mem_release_poll(int wait);

LIBXSTREAM_API int libxstream_stream_priority_range(int* least, int* greatest);

/** Global configuration setup in libxstream_init. */
LIBXSTREAM_APIVAR_PUBLIC(libxstream_opencl_config_t libxstream_opencl_config);

/**
 * If buffers are hinted for non-concurrent writes aka "OpenCL constant".
 * size: desired constant allocation in bytes (0 = check against maxalloc).
 */
LIBXSTREAM_API int libxstream_opencl_use_cmem_size(const libxstream_opencl_device_t* devinfo, size_t size);
LIBXSTREAM_API int libxstream_opencl_use_cmem(const libxstream_opencl_device_t* devinfo);
/** Determines host-pointer registration (for modification). Returns NULL if memory is SVM/USM. */
LIBXSTREAM_API libxstream_opencl_info_memptr_t* libxstream_opencl_info_hostptr(const void* memory);
/**
 * Determines device-pointer registration (for modification; internal). The offset is measured in elsize.
 * Returns NULL if memory is SVM/USM (offset is zero in this case).
 * The result is valid only while the caller holds lock_memory: freeing any buffer moves the table's
 * last entry into the freed slot. A lock passed here is released before returning, so it only suits
 * a caller that reads nothing through the result.
 */
LIBXSTREAM_API libxstream_opencl_info_memptr_t* libxstream_opencl_info_devptr_modify(
  libxs_lock_t* lock, void* memory, size_t elsize, const size_t* amount, size_t* offset);
/** Determines device-pointer registration for info/ro (lock-control); offset is measured in elsize. */
LIBXSTREAM_API int libxstream_opencl_info_devptr_lock(libxstream_opencl_info_memptr_t* info, libxs_lock_t* lock, const void* memory,
  size_t elsize, const size_t* amount, size_t* offset);
/** Determines device-pointer registration for info/ro; offset is measured in elsize. */
LIBXSTREAM_API int libxstream_opencl_info_devptr(
  libxstream_opencl_info_memptr_t* info, const void* memory, size_t elsize, const size_t* amount, size_t* offset);
/** Finds an existing stream for the given thread-ID (or NULL). */
LIBXSTREAM_API const libxstream_opencl_stream_t* libxstream_opencl_stream(libxs_lock_t* lock, int thread_id);
/** Determines default-stream (see libxstream_opencl_device_t::stream). */
LIBXSTREAM_API const libxstream_opencl_stream_t* libxstream_opencl_stream_default(void);
/** Like libxstream_mem_zero, but supporting an arbitrary value used as initialization pattern. */
LIBXSTREAM_API int libxstream_opencl_memset(void* dev_mem, int value, size_t offset, size_t nbytes, libxstream_stream_t* stream);
/** Amount of device memory; local memory is only non-zero if separate from global. */
LIBXSTREAM_API int libxstream_opencl_info_devmem(
  cl_device_id device, size_t* mem_free, size_t* mem_total, size_t* mem_local, int* mem_unified);
/** Get device-ID for given device, and optionally global device-ID. */
LIBXSTREAM_API int libxstream_opencl_device_id(cl_device_id device, int* device_id, int* global_id);
/** Confirm the vendor of the given device. */
LIBXSTREAM_API int libxstream_opencl_device_vendor(cl_device_id device, const char vendor[], int use_platform_name);
/** Capture or calculate UID based on the device-name. */
LIBXSTREAM_API int libxstream_opencl_device_uid(cl_device_id device, const char devname[], unsigned int* uid);
/** Based on the device-ID, return the device's UID (capture or calculate), device name, and platform name. */
LIBXSTREAM_API int libxstream_opencl_device_name(
  cl_device_id device, char name[], size_t name_maxlen, char platform[], size_t platform_maxlen, int cleanup);
/** Strip noise tokens from device name (UID brackets, decorators, memory sizes) for fuzzy matching. */
LIBXSTREAM_API void libxstream_opencl_device_name_cleanup(char name[]);
/**
 * Index of the name in NAMES (NNAMES entries) the given device matches, or -1 if no
 * name shares a word with it. A name carrying the device's UID (non-zero, see
 * libxstream_opencl_device_uid) wins outright. Otherwise the most words in common
 * win (libxs_strimatch over cleaned names), a tie goes to the smaller edit distance
 * (libxs_strisimilar), and then to the earlier name.
 */
LIBXSTREAM_API int libxstream_opencl_device_match(
  const char device[], unsigned int uid, const char* const names[], int nnames);
/** Return the OpenCL support-level for the given device. */
LIBXSTREAM_API int libxstream_opencl_device_level(
  cl_device_id device, int std_clevel[2], int std_level[2], char std_flag[32], cl_device_type* type);
/** Check if given device supports the extensions. */
LIBXSTREAM_API int libxstream_opencl_device_ext(cl_device_id device, const char* const extnames[], int num_exts);
/** Create context for given device. */
LIBXSTREAM_API int libxstream_opencl_create_context(cl_device_id device_id, cl_context* context);
/** Internal variant of libxstream_device_set_active. */
LIBXSTREAM_API int libxstream_opencl_set_active_device(libxs_lock_t* lock, int device_id);
/**
 * Whether a caller may take a fallback after a failure (EXIT_SUCCESS), or must
 * report the failure instead (EXIT_FAILURE, LIBXSTREAM_FALLBACK=0). A fallback
 * is meant here when a path that should work did not, or when an explicit
 * request cannot be honored, but not when detection selects another path.
 * A refusal is printed, naming the origin and what the fallback would be.
 */
LIBXSTREAM_API int libxstream_opencl_fallback(const char origin[], const char what[]);
/** Assemble flags to support atomic operations. */
LIBXSTREAM_API int libxstream_opencl_flags_atomics(const libxstream_opencl_device_t* devinfo, libxstream_opencl_atomic_fp_t kind,
  const char* exts[], size_t* exts_maxlen, char flags[], size_t flags_maxlen);
/** Assemble given defines and internal definitions. */
LIBXSTREAM_API int libxstream_opencl_defines(const char defines[], char buffer[], size_t buffer_size, int cleanup);
/** Combines build-params, build-options, and extra flags. */
LIBXSTREAM_API int libxstream_opencl_kernel_flags(const char build_params[], const char build_options[], const char try_options[],
  cl_program program, char buffer[], size_t buffer_size);
/**
 * Build program from source with given build_params and build_options.
 * The build_params are meant to instantiate the kernel (-D) whereas build_options
 * are meant to be compiler-flags. The source_kind denotes source's content:
 *  0: OpenCL source code
 *  1: Filename (OpenCL or binary)
 * >1: Binary code (source_kind denotes size)
 * The name is used for dump-filenames and diagnostic messages.
 * try_build_options are extra flags appended speculatively: if the build fails
 * with them, the program is rebuilt without them. try_ok (if non-NULL) receives
 * EXIT_SUCCESS when try_build_options were accepted, EXIT_FAILURE otherwise.
 * extnames/num_exts prepend #pragma OPENCL EXTENSION ... enable directives
 * for the given extension names (only for OpenCL source, i.e. source_kind < 2).
 * Caller must release the program with clReleaseProgram.
 */
LIBXSTREAM_API int libxstream_opencl_program(size_t source_kind, const char source[], const char name[], const char build_params[],
  const char build_options[], const char try_build_options[], int* try_ok, const char* const extnames[], size_t num_exts,
  cl_program* program);
/**
 * Instantiates a kernel template as <name>.cl without building a program: the
 * build_params are applied as preprocessor defines and the includes are fused, so
 * the artifact compiles on its own and can be checked by a plain OpenCL C
 * compiler. Requires no context, no device, and no platform.
 *
 * This is what makes the kernels testable where they otherwise are not. CI has no
 * GPU and no OpenCL platform, so the kernels are never compiled at all; and a
 * device that merely lacks an extension stops the build before any dump is
 * written, which is why the artifact cannot be a side effect of building.
 *
 * nv selects the NVIDIA dialect (__NV_CL_C_VERSION) and std_flag is recorded in a
 * leading comment, both as libxstream_opencl_program would pass them, so a caller
 * naming a vendor obtains the same text that vendor's driver would receive.
 * instanced (if non-NULL) receives the preprocessed text, which the caller owns
 * and frees with libxs_free; it is not const for that reason. Returns EXIT_SUCCESS when the file was written.
 *
 * Because there is no device, build_params must carry what a device would
 * otherwise supply: LIBXSTREAM_OCLVER and LIBXSTREAM_OCLVER_C above all, which
 * libxstream/opencl/libxstream_common.h branches on and would otherwise default
 * to an undefined __OPENCL_VERSION__, i.e. zero. Stating them is the point rather
 * than a chore: it is what makes the configuration a named combination. The two
 * are also what the level the predefines carry is taken from here, so a kernel
 * asking __OPENCL_VERSION__ itself is instanced for the same level; with a device
 * that level, the extensions, and the optional features come from the device.
 * What no one states stays undefined, as it is on a device that lacks it.
 */
LIBXSTREAM_API int libxstream_opencl_dump(const char source[], size_t size_src, const char name[],
  const char build_params[], int nv, const char std_flag[], char** instanced);
/**
 * Retrieve the device binary of a built program, NUL-terminated so that text
 * representations stay usable as C strings (NVIDIA emits PTX text, which is what
 * makes the transform below possible). The caller frees with libxs_free.
 * Together with libxstream_opencl_program's binary form (source_kind denoting the
 * size), this expresses build-from-source, transform, rebuild-from-binary.
 */
LIBXSTREAM_API int libxstream_opencl_program_binary(cl_program program, char** binary, size_t* size);
/**
 * Whether the active device reads pageable host memory directly, i.e. sits on a
 * coherent link rather than being a discrete part: 1 or 0, or -1 where it cannot be
 * told. It asks the CUDA runtime (loading it where the application did not), since
 * OpenCL reports no such property, and the answer is kept per activated device.
 * A property of the device and not of LIBXSTREAM_PIN, whose default it decides.
 */
LIBXSTREAM_API int libxstream_opencl_device_pageable(void);
/**
 * Rewrite ".target sm_NN" to ".target sm_NNa", i.e. select NVIDIA's accelerated
 * target, and return the result (libxs_malloc'ed, caller frees with libxs_free).
 * The size is the text length without the terminator; result_size (if non-NULL)
 * receives the new length. Returns EXIT_FAILURE and leaves result_text untouched
 * when the text carries no plain numeric target, hence also when it already
 * names an accelerated one.
 *
 * This exists because instructions such as Hopper's warp-group MMA are rejected
 * on the plain target that the OpenCL front-end emits, and no build option
 * changes it: -cl-nv-arch is parsed but unusable (it reports the same error for
 * every value including none at all).
 *
 * maxnreg, when positive, additionally emits ".maxnreg <n>" on the entry named by
 * entry (every entry when entry is NULL), which caps registers per thread and so
 * raises the work-groups resident per unit. Zero emits nothing.
 *
 * It is expressed here rather than as a build option because both routes that
 * look easier do not work: -cl-nv-maxrregcount is accepted and then ignored,
 * since rebuilding from this text puts register allocation beyond the reach of
 * any option on the source build, and inline asm cannot carry it either because
 * .maxnreg is a directive on the entry rather than an instruction.
 *
 * Measure before using it. Capping a kernel whose registers ARE its accumulator
 * tile spills into the innermost loop: on one part 64 bytes of spill cost 63% and
 * the cap that doubled residency cost 17 times the runtime.
 */
LIBXSTREAM_API int libxstream_opencl_retarget_ptx(const char text[], size_t size,
  int maxnreg, const char entry[], char** result_text, size_t* result_size);
/** Extract a kernel from a built program. */
LIBXSTREAM_API int libxstream_opencl_kernel_query(cl_program program, const char kernel_name[], cl_kernel* kernel);
/**
 * Convenience: build program and extract kernel. Given a program (non-NULL), the caller
 * owns the built program (NULL on failure) and releases it, e.g., to create further
 * kernels (clCreateKernel). Otherwise, the program is released by this function.
 */
LIBXSTREAM_API int libxstream_opencl_kernel(size_t source_kind, const char source[], const char kernel_name[],
  const char build_params[], const char build_options[], const char try_build_options[], int* try_ok, const char* const extnames[],
  size_t num_exts, cl_kernel* kernel, cl_program* program);
/** Per-thread variant of libxstream_device_sync. */
LIBXSTREAM_API int libxstream_opencl_device_synchronize(libxs_lock_t* lock, int thread_id);
/** To support USM, call this function for pointer arguments instead of clSetKernelArg; NULL passes a NULL pointer. */
LIBXSTREAM_API int libxstream_opencl_set_kernel_ptr(cl_kernel kernel, cl_uint arg_index, const void* arg_value);

/**
 * Launch a kernel on the given stream: a drop-in for clEnqueueNDRangeKernel that
 * records the duration per kernel when LIBXSTREAM_PROFILE is set. The kernel is
 * identified by CL_KERNEL_FUNCTION_NAME, read once per distinct handle, so no
 * identifier argument is needed and callers keep the signature they already use.
 * If event is NULL, any event needed for profiling is created and released
 * internally; otherwise the caller owns the returned event as usual.
 */
LIBXSTREAM_API int libxstream_opencl_launch(libxstream_stream_t* stream, cl_kernel kernel, cl_uint work_dim,
  const size_t* global_work_offset, const size_t* global_work_size, const size_t* local_work_size,
  cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event);

/**
 * As libxstream_opencl_launch, but stating the work this launch performs so that
 * the profile can report rates instead of only time: nflops yields GFLOPS/s and
 * nbytes yields GB/s. Either may be 0 when unknown, and supplying both reports
 * both - which places a kernel on the roofline rather than merely timing it.
 * The counts are per launch, not per call to the surrounding routine.
 */
LIBXSTREAM_API int libxstream_opencl_launch_work(libxstream_stream_t* stream, cl_kernel kernel, cl_uint work_dim,
  const size_t* global_work_offset, const size_t* global_work_size, const size_t* local_work_size,
  cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event, size_t nflops, size_t nbytes);

/**
 * Absolute begin and end of the given event on the device clock (nanoseconds).
 * Timestamps from one device are directly comparable, which is what lets the
 * intervals of different kernels and transfers be related to each other; a
 * duration cannot express that. Either output may be NULL. An unset (zero)
 * timestamp or an end before the begin fails, i.e., is not a measurement.
 */
LIBXSTREAM_API int libxstream_opencl_interval(cl_event event, cl_ulong* begin, cl_ulong* end);

/** Measure time in seconds for the given event. */
LIBXSTREAM_API double libxstream_opencl_duration(cl_event event, int* result_code);

/**
 * Device timestamp relative to the profiling epoch, which the first call
 * establishes. Timestamps from one device share a clock, so relative values
 * from different kernels and transfers remain directly comparable - which is
 * what lets their intervals be unioned or intersected.
 */
LIBXSTREAM_API_INTERN double libxstream_opencl_reltime(cl_ulong timestamp);

/** Map a raw cl_int error code to a human-readable string. */
LIBXSTREAM_API const char* libxstream_opencl_strerror(cl_int err);
/** Consume and clear the last error. */
LIBXSTREAM_API int libxstream_opencl_error_consume(void);

/**
 * OpenCL-MPS: one context per device for all processes of a node, which forward
 * their OpenCL calls to a server process (libxstream_mpsd). The two ICD entry points
 * are what libxstream_icd exports to the OpenCL loader (OCL_ICD_FILENAMES).
 */
LIBXSTREAM_API void* libxstream_mps_icd_function(const char name[]);
LIBXSTREAM_API cl_int libxstream_mps_icd_platforms(cl_uint num_entries, cl_platform_id platforms[], cl_uint* num_platforms);
/**
 * A stream keeps the event of its last command, which an event record takes over rather
 * than enqueuing a marker: nearly every record follows a command. A command is enqueued
 * between libxstream_stream_enter and libxstream_stream_leave. Its event is kept only if
 * no other enqueue on the stream overlapped, else the stream forgets its last command.
 * Opens an enqueue window; returns a ticket (non-zero), negative if another window is open.
 */
LIBXSTREAM_API_INTERN int libxstream_stream_enter(libxstream_stream_t* stream);
/**
 * Closes the window of the given ticket with the command's event (NULL if failed or none).
 * An event the caller consumes as well (shared) is retained by the stream and returned,
 * otherwise the stream owns it and NULL is returned.
 */
LIBXSTREAM_API_INTERN cl_event libxstream_stream_leave(libxstream_stream_t* stream, int ticket, cl_event event, int shared);
/** Takes over the stream's last command event (NULL if none or not known). */
LIBXSTREAM_API_INTERN cl_event libxstream_stream_take(libxstream_stream_t* stream);
/** Serves the node until no process was attached for a while; returns at once if another server runs. */
LIBXSTREAM_API int libxstream_mps_server(void);
/** Points the OpenCL loader to the forwarding ICD (LIBXSTREAM_MPS, or a running server), before any OpenCL call. */
LIBXSTREAM_API_INTERN void libxstream_mps_presetup(int verbosity);

/* header-only: include implementation after the declarations */
#if defined(LIBXSTREAM_SOURCE) && !defined(LIBXSTREAM_SOURCE_H)
# include "libxstream_source.h"
#endif

#endif /*LIBXSTREAM_OPENCL_H*/
