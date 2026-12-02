/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXSTREAM_OZAKI_H
#define LIBXSTREAM_OZAKI_H

/**
 * GEMM emulated by integer products (Ozaki scheme) on the active device, configured like LIBXS'
 * Ozaki (libxs_ozaki_config_t, NULL or zero-initialized means automatic). A context serves one
 * precision (F64 or F32, real or complex) and one thread at a time. Matrices are column-major.
 */
#include "libxstream.h"
#include <libxs/libxs_ozaki.h>


/** Context of the Ozaki GEMM on the active device (see above). */
typedef struct libxstream_ozaki_t libxstream_ozaki_t;

/**
 * Create a context for datatype F64 or F32 (C64 or C32 select the same). Returns NULL if the
 * device cannot serve it, e.g., F64 without FP64 support, or kernels fail to build.
 */
LIBXSTREAM_API libxstream_ozaki_t* libxstream_ozaki_create(const libxs_ozaki_config_t* config, libxs_data_t datatype);

/** Release a context. Safe to call with NULL. */
LIBXSTREAM_API void libxstream_ozaki_release(libxstream_ozaki_t* ozaki);

/**
 * Enqueue C := alpha*op(A)*op(B) + beta*C on stream (NULL: the context's own), datatype of the
 * context, op given by transa and transb ('N', 'T', or 'C' if complex); alpha and beta point to
 * a value of that type. Operands are host memory, or device memory (libxstream_mem_allocate) if
 * device is nonzero (real datatypes only). C is valid after libxstream_ozaki_sync, and host
 * operands must stay valid until then. Returns EXIT_SUCCESS, or EXIT_FAILURE if nothing was
 * enqueued, and then the caller computes otherwise.
 */
LIBXSTREAM_API int libxstream_ozaki_gemm(libxstream_ozaki_t* ozaki, libxstream_stream_t* stream, libxs_data_t datatype,
  char transa, char transb, int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb,
  const void* beta, void* c, int ldc, int device);

/** Complete what was enqueued on stream (NULL: the context's own), including the context's helper streams. */
LIBXSTREAM_API int libxstream_ozaki_sync(libxstream_ozaki_t* ozaki, libxstream_stream_t* stream);

/** Host matrices a and b (either may be NULL) changed since a previous call: drop their preprocessed copies. */
LIBXSTREAM_API void libxstream_ozaki_invalidate(libxstream_ozaki_t* ozaki, const void* a, const void* b);

/**
 * Device scratch of Ozaki-2: libxstream_ozaki_scratch_size is an upper bound of the bytes one call
 * of the given shape can need, libxstream_ozaki_scratch_set installs caller-owned memory (allocate
 * it with libxstream_mem_dev_allocate_hint and libxstream_opencl_mem_hint_atomics), or returns to
 * the context's own arena if dev_mem is NULL. A scratch too small for a call is no error: that
 * call allocates per buffer.
 */
LIBXSTREAM_API size_t libxstream_ozaki_scratch_size(const libxstream_ozaki_t* ozaki, char transa, char transb,
  int m, int n, int k, int lda, int ldb, int ldc);
LIBXSTREAM_API int libxstream_ozaki_scratch_set(libxstream_ozaki_t* ozaki, void* dev_mem, size_t nbytes);

/** Ozaki-2 with nmoduli moduli from now on (at most the number the context was created with). */
LIBXSTREAM_API int libxstream_ozaki_crt_select(libxstream_ozaki_t* ozaki, int nmoduli);

/** What the context resolved (config, device name) and did (declined, nhits, nmisses); see libxs_ozaki_info_t. */
LIBXSTREAM_API void libxstream_ozaki_info(const libxstream_ozaki_t* ozaki, libxs_ozaki_info_t* info);

/**
 * Device of LIBXS' Ozaki (libxs_ozaki_device_t, see libxs_ozaki_create): computes host operands
 * synchronously with a context per precision, created on first use, and declines what it cannot
 * serve, as well as GEMMs smaller than LIBXSTREAM_OZAKI_DEVICE_MIN cubed (m*n*k, off by default).
 * libxstream_init registers it as LIBXS' provider (libxs_ozaki_register), libxstream_finalize
 * withdraws it. Returns EXIT_FAILURE if there is no device.
 */
LIBXSTREAM_API int libxstream_ozaki_device(const libxs_ozaki_config_t* config, libxs_ozaki_device_t* device);

/**
 * Splice the warp-group MMA (NVIDIA) into PTX of an Ozaki kernel that carries its markers, for a
 * runtime that does not hand out the PTX it built, or to assemble it with ptxas. A positive maxnreg
 * states the register budget of the entry. Returns the patched text (libxs_free) or NULL.
 */
LIBXSTREAM_API char* libxstream_ozaki_wgmma_splice(const char* ptx, size_t size, const char* entry_name, int maxnreg);

/* header-only: include implementation after the declarations */
#if defined(LIBXSTREAM_SOURCE) && !defined(LIBXSTREAM_SOURCE_H)
# include "libxstream_source.h"
#endif

#endif /*LIBXSTREAM_OZAKI_H*/
