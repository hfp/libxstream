# Ozaki

GEMM emulated by integer products (Ozaki scheme) on the active device (`libxstream_ozaki.h`): Ozaki-1 splits the significands into int8 slices, Ozaki-2 into residues of a set of moduli (CRT), on the matrix engines where a device has them (DPAS/XMX, `mma.sync`, warp-group MMA, MFMA/WMMA). The configuration is LIBXS' (`libxs_ozaki_config_t`, see [LIBXS' Ozaki](https://libxs.readthedocs.io/en/latest/libxs_ozaki/)): zero means automatic throughout. The [Ozaki sample](samples/libxstream_ozaki.md) benchmarks it.

## Context

```C
libxstream_ozaki_t* libxstream_ozaki_create(const libxs_ozaki_config_t* config, libxs_data_t datatype);
void libxstream_ozaki_release(libxstream_ozaki_t* ozaki);
void libxstream_ozaki_info(const libxstream_ozaki_t* ozaki, libxs_ozaki_info_t* info);
```

A context serves one precision, `LIBXS_DATATYPE_F64` or `F32` (`C64` or `C32` select the same), and one thread at a time. Creating one for F64 fails on a device without FP64 support. With a verbosity of 2 or more (or negative), a failure says why.

## Call

```C
int libxstream_ozaki_gemm(libxstream_ozaki_t* ozaki, libxstream_stream_t* stream, libxs_data_t datatype,
  char transa, char transb, int m, int n, int k, const void* alpha, const void* a, int lda,
  const void* b, int ldb, const void* beta, void* c, int ldc, int device);
int libxstream_ozaki_sync(libxstream_ozaki_t* ozaki, libxstream_stream_t* stream);
void libxstream_ozaki_invalidate(libxstream_ozaki_t* ozaki, const void* a, const void* b);
int libxstream_ozaki_crt_select(libxstream_ozaki_t* ozaki, int nmoduli);
```

C := alpha\*op(A)\*op(B) + beta\*C (column-major) is enqueued on the stream, or on LIBXSTREAM's own stream if NULL. Operands are host memory, or device memory (`libxstream_mem_allocate`) if `device` is nonzero (real datatypes only); C is valid after `libxstream_ozaki_sync`. Preprocessed host operands are kept across calls (`LIBXSTREAM_OZAKI_CACHE`), hence `libxstream_ozaki_invalidate` after a matrix changed in place. `libxstream_ozaki_crt_select` runs Ozaki-2 with `nmoduli` moduli from now on, clamped to 2 and the number the context was created with; fewer moduli carry fewer significand bits. It drops the preprocessed operands kept so far, and returns non-zero if the kernels for that count could not be built (the count then stays).

## Scratch

```C
size_t libxstream_ozaki_scratch_size(const libxstream_ozaki_t* ozaki, char transa, char transb,
  int m, int n, int k, int lda, int ldb, int ldc);
int libxstream_ozaki_scratch_set(libxstream_ozaki_t* ozaki, void* dev_mem, size_t nbytes);
```

Without caller-owned scratch, a context grows its own arena on first use where LIBXSTREAM has no device pool (`LIBXSTREAM_OZAKI_ARENA`). An application which owns device memory installs it instead (allocated with `libxstream_mem_dev_allocate_hint` and `libxstream_opencl_mem_hint_atomics`); a scratch too small for a call makes that call allocate per buffer.

## Warp-Group MMA

```C
char* libxstream_ozaki_wgmma_splice(const char* ptx, size_t size, const char* entry_name, int maxnreg);
```

Splices the warp-group MMA (NVIDIA) into the PTX of an Ozaki kernel that carries its markers, for a runtime that does not hand out the PTX it built, or to assemble it with `ptxas`. A positive `maxnreg` states the register budget of the entry. It returns the patched text (release with `libxs_free`), or NULL.

## LIBXS

```C
int libxstream_ozaki_device(const libxs_ozaki_config_t* config, libxs_ozaki_device_t* device);
```

The device of LIBXS' Ozaki (`libxs_ozaki_create`): host operands, synchronous, a context per precision created on first use and serialized, and declining what it cannot serve (then LIBXS computes on the host). `libxstream_init` registers it with LIBXS (`libxs_ozaki_register`), hence an application which initialized LIBXSTREAM gets the device for every Ozaki handle it creates (C or Fortran), unless `config.device` is negative or `LIBXS_OZAKI_DEVICE=0`. GEMMs smaller than `LIBXSTREAM_OZAKI_DEVICE_MIN` cubed (m\*n\*k) are declined, which is off by default.

## Device BLAS

With `LIBXSTREAM_BLAS=ozaki`, `libxstream_blas_gemm` and `libxstream_blas_gemm_batch` (F64 and F32, device operands) are computed by a context per precision, configured automatically and kept for the process, while the other functions of the [device BLAS](libxstream_opencl.md#device-blas) remain the plugin's. Calls stay asynchronous on their stream, but a call on another stream than the previous one waits for it (a context's scratch is reused once a call is enqueued).

## Environment Variables

The tuning knobs (`LIBXSTREAM_OZAKI_*`) are internal to the implementation and listed with the [Ozaki sample](samples/libxstream_ozaki.md). They change how a GEMM is computed, never what it promises, which is the configuration's.
