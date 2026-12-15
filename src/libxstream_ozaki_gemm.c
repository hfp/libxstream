/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include "libxstream_ozaki.h"
#include <libxstream/libxstream_blas.h>
#include <libxs/libxs_hash.h>
#include <libxs/libxs_mem.h>
#include <libxs/libxs_timer.h>

/* Descriptor strides the probe's marker states, as OZAKI_WGMMA_DESC does in ozaki2.cl. */
#define LIBXSTREAM_OZAKI_WGMMA_SBO 8
#define LIBXSTREAM_OZAKI_WGMMA_LBO(BN) (BN)

/* Mirrors OZAKI_TZ_BIAS in ozaki2.cl: the complement the kernels report. */
#define LIBXSTREAM_OZAKI_TZ_BIAS_HOST 64

/* Bytes of staged B a work-group may hold, which is what libxstream_ozaki_wgmma_probe validates. */
#define LIBXSTREAM_OZAKI_WGMMA_RING_MAX 131072
/* Both rings of the tensor-memory MMA with A in shared memory (A and B, four stages of 128 bytes of K) */
#define LIBXSTREAM_OZAKI_TC_RING_MAX 196608


/* Values the 64-bit mul_hi is checked on (libxstream_ozaki_mulhi_probe). */
#define LIBXSTREAM_OZAKI_MULHI_PROBE_N 8

/* Seconds a probe kernel runs at least, so the launch does not dominate (libxstream_ozaki_carrier_probe). */
#define LIBXSTREAM_OZAKI_CARRIER_PROBE_SECONDS 2E-3


static void libxstream_ozaki_cache_check(libxstream_ozaki_t* ctx, const void* a, const void* b, int M, int N, int K, int lda, int ldb, int ta,
  int tb, size_t as_size, size_t bs_size, size_t expa_size, size_t expb_size, void** d_as, void** d_bs, void** d_expa_g,
  void** d_expb_g, int* cache_hit_a, int* cache_hit_b, int* grade_a, int* grade_b);
static void libxstream_ozaki_cache_update(libxstream_ozaki_t* ctx, int result, const void* a, const void* b, int M, int N, int K, int lda,
  int ldb, int ta, int tb, size_t as_size, size_t bs_size, size_t expa_size, size_t expb_size, void* d_as, void* d_bs,
  void* d_expa_g, void* d_expb_g, int prev_owned, int* cache_hit_a, int* cache_hit_b, const int* grade_a,
  const int* grade_b);
static int libxstream_ozaki_set_ptr_base(cl_kernel kern, cl_int* i, const void* ptr, size_t elsize, int wide);
static int libxstream_ozaki_enqueue_preprocess(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern, void* d_src, void* d_slices,
  void* d_exp, size_t expsize, int M, int K, int ld, int trans, int k_pad, int pad, int k_chunk, int bm_pre, int bk_pre,
  void* d_occ, void* d_cert, void* d_grade, int kmajor, int window);
static int libxstream_ozaki_enqueue_scale_beta(
  libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern_scale, void* d_cg, int M, int N, int ldc, double beta);
static int libxstream_ozaki_grade_elem(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, const void* d_a, int M, int K,
  int lda, int ta, const void* d_b, int N, int ldb, int tb, const void* d_expa, const void* d_expb, void* d_out, int width,
  double target, int nmax, int ngroups);
static int libxstream_ozaki_grade_mm(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, int claimed, const void* d_a,
  int M, int K, int lda, int ta, const void* d_b, int N, int ldb, int tb, const void* d_expa, const void* d_expb, void* d_out,
  int width, double target, int nmax, int ngroups, int* settled);
static int libxstream_ozaki_launch_fused(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern_g, cl_kernel kern_r,
  void* d_as, void* d_bs, void* d_expa_g, void* d_expb_g, size_t expsize, void* d_cg, void* d_res, int M, int N, int k_pad,
  int n_pad, int ldc, int m_pad, int tm, int tn, int ntm, int ntn, double alpha, int first_pair, int use_double, int reduce,
  int racc, int ngroups);
static int libxstream_ozaki_crt_ngroups(const libxstream_ozaki_t* ctx, const libxstream_ozaki_crt_kernel_set_t* kset, int M, int N,
  int tm, int tn);
static int libxstream_ozaki_launch_reduce(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern_r, void* d_res,
  void* d_expa_g, void* d_expb_g, void* d_cg, int M, int N, int ldc, int tm, int tn, int ntm, int ntn, double alpha,
  int first_pair, int use_double);
static cl_kernel libxstream_ozaki_get_fused_kernel(libxstream_ozaki_t* ctx, int cutoff, int bounds, int tm, int tn, int rtm, int rtn);
static int libxstream_ozaki_npanel_memory(const libxstream_ozaki_t* ctx, int N, int nblk_m, int tn);
static int libxstream_ozaki_crt_npanel(const libxstream_ozaki_t* ctx, int M, int N, int K, int dev, int n_kgroups, int cacheable_b);
static void libxstream_ozaki_window_pair(int pair, int* p, int* q);
static const libxstream_ozaki_crt_kernel_set_t* libxstream_ozaki_get_crt_kernel(libxstream_ozaki_t* ctx, int bounds, int tm, int tn, int rtm, int rtn,
  int nmoduli, int trunc);
/**
 * Replace a source-built program by its spliced, sm_90a counterpart. On any
 * failure the program is released and NULL is returned through it, so the caller
 * refuses the kernel: an unspliced marker kernel would compute zeros silently.
 */
static void libxstream_ozaki_wgmma_program(const libxstream_ozaki_t* ctx, const char* name,
  int maxnreg, cl_program* program)
{
  char* binary = NULL;
  char* patched = NULL;
  size_t size = 0;
  cl_program spliced = NULL;
  int result = libxstream_opencl_program_binary(*program, &binary, &size);
  if (EXIT_SUCCESS == result) {
    patched = libxstream_ozaki_wgmma_splice(binary, size, "gemm_crt_fused", maxnreg);
    result = (NULL != patched) ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  /**
   * Complete the dump trio: the library writes <name>.cl (the OpenCL source) and
   * <name>.dump (the binary it retrieved, PTX carrying markers), neither of which
   * is what the device ends up running. Without <name>.ptx the ISA-level checks
   * (ptxas -arch=sm_90a --verbose) cannot be performed at all, and the marker PTX
   * is not a substitute: a comment-only asm lets ptxas fold the accumulator
   * operands away, so it reports register pressure the real kernel never has.
   */
  if (EXIT_SUCCESS == result) {
    const int dump = libxs_getenv_int("LIBXSTREAM_DUMP", 0);
    if (2 <= dump || 0 > dump) {
      char filename[256];
      if (0 < LIBXS_SNPRINTF(filename, sizeof(filename), "%s.ptx", name)) {
        FILE* const file = fopen(filename, "w");
        if (NULL != file) {
          fputs(patched, file);
          fclose(file);
        }
      }
    }
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_program(strlen(patched), patched, name, "" /*build_params*/, "" /*build_options*/,
      NULL /*try_options*/, NULL /*try_ok*/, NULL /*extnames*/, 0 /*num_exts*/, &spliced);
  }
  clReleaseProgram(*program);
  if (EXIT_SUCCESS == result && NULL != spliced) {
    *program = spliced;
  }
  else {
    if (0 != ctx->verbosity) {
      fprintf(stderr, "WARN OZAKI: wgmma splice failed for %s - kernel refused\n", name);
    }
    *program = NULL;
  }
  if (NULL != patched) libxs_free(patched);
  if (NULL != binary) libxs_free(binary);
}


/**
 * Decide at initialization whether the warp-group path is actually reachable, by
 * splicing a throwaway kernel that carries the same marker, the same descriptor
 * geometry and the same amount of shared memory as the real one.
 *
 * Needed because none of it can be inferred: NVIDIA's OpenCL reports less local
 * memory (CL_DEVICE_LOCAL_MEM_SIZE) than the driver accepts and correctly runs for
 * this path, a compute capability of 9.0 or above covers parts where sm_90a
 * assembles and parts where wgmma no longer exists, and the splice itself depends on
 * the shape of the PTX the front-end happens to emit. A build is the only oracle.
 *
 * It is build-only on purpose (program, splice, program, clCreateKernel, release),
 * so it needs nothing but the context that initialization already compiles in:
 * no stream, no device memory, no launch. The alternative, letting the first real
 * GEMM find out, would have to undo a geometry decision that the work-group clamp
 * and the tile request have already consumed, and would leave the mma.sync
 * fallback at RTN=16, a tiling it runs slower at.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_wgmma_probe(const libxstream_ozaki_t* ctx, int width, size_t lbytes)
{
  const int nacc = width / 2; /* RTN * XMX_FRAG accumulators per work-item */
  const unsigned int nvec = (unsigned int)(lbytes / 16);
  const size_t cap = 4096 + (size_t)nacc * 32;
  const char* const etype = (0 != ctx->use_bf16) ? "bf16" : ((0 != ctx->u8) ? "u8" : "s8");
  char* source = (char*)libxs_malloc(NULL, cap, 0 /*auto-align*/);
  char* binary = NULL;
  char* patched = NULL;
  cl_program program = NULL;
  cl_program spliced = NULL;
  cl_kernel kernel = NULL;
  size_t size = 0, off = 0;
  int result = (NULL != source && 0 < nacc && 64 >= nacc && 0 < nvec) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    int i;
    off += (size_t)LIBXS_SNPRINTF(source + off, cap - off,
      "kernel void ozaki_wgmma_probe(global int* restrict c, int n)\n{\n"
      "  local uint4 s[%u];\n"
      "  int d[%i];\n"
      "  int i;\n",
      nvec, nacc);
    off += (size_t)LIBXS_SNPRINTF(source + off, cap - off,
      "  const uint a0 = (uint)n, a1 = a0, a2 = a0, a3 = a0;\n");
    off += (size_t)LIBXS_SNPRINTF(source + off, cap - off,
      "  for (i = 0; i < %i; ++i) d[i] = n;\n"
      "  for (i = (int)get_local_id(0); i < %u; i += (int)get_local_size(0)) s[i] = (uint4)(0);\n"
      "  barrier(CLK_LOCAL_MEM_FENCE);\n"
      "  __asm__ volatile(\"// WGMMA_SLOT n%i %s sbo=%i lbo=%i d={",
      nacc, nvec, width, etype, LIBXSTREAM_OZAKI_WGMMA_SBO, LIBXSTREAM_OZAKI_WGMMA_LBO(width));
    for (i = 0; i < nacc; ++i) {
      off += (size_t)LIBXS_SNPRINTF(source + off, cap - off, "%s%%%i", (0 != i) ? "," : "", i);
    }
    off += (size_t)LIBXS_SNPRINTF(source + off, cap - off, "} a={%%%i,%%%i,%%%i,%%%i} pb=%%%i\"\n    : ",
      nacc, nacc + 1, nacc + 2, nacc + 3, nacc + 4);
    for (i = 0; i < nacc; ++i) {
      off += (size_t)LIBXS_SNPRINTF(source + off, cap - off, "%s\"+r\"(d[%i])", (0 != i) ? ", " : "", i);
    }
    off += (size_t)LIBXS_SNPRINTF(source + off, cap - off,
      " : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(s));\n");
    off += (size_t)LIBXS_SNPRINTF(source + off, cap - off,
      "  __asm__ volatile(\"// WGMMA_WAIT 0\" ::: \"memory\");\n"
      "  for (i = 0; i < %i; ++i) c[i] = d[i];\n}\n",
      nacc);
    result = (cap > off) ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_program(0 /*source*/, source, "oz2_wgmma_probe", "" /*build_params*/, "" /*build_options*/,
      NULL /*try_options*/, NULL /*try_ok*/, NULL /*extnames*/, 0 /*num_exts*/, &program);
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_program_binary(program, &binary, &size);
  }
  if (EXIT_SUCCESS == result) {
    patched = libxstream_ozaki_wgmma_splice(binary, size, "ozaki_wgmma_probe",
      0 /*the probe measures the issue rate, so it keeps the default budget*/);
    result = (NULL != patched) ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_program(strlen(patched), patched, "oz2_wgmma_probe", "" /*build_params*/, "" /*build_options*/,
      NULL /*try_options*/, NULL /*try_ok*/, NULL /*extnames*/, 0 /*num_exts*/, &spliced);
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_kernel_query(spliced, "ozaki_wgmma_probe", &kernel);
  }
  if (NULL != kernel) clReleaseKernel(kernel);
  if (NULL != spliced) clReleaseProgram(spliced);
  if (NULL != program) clReleaseProgram(program);
  if (NULL != patched) libxs_free(patched);
  if (NULL != binary) libxs_free(binary);
  if (NULL != source) libxs_free(source);
  return result;
}


/**
 * Whether the 64-bit mul_hi of the level-2 reduction can be relied on (see
 * oz2g_mod_l2): a device compiler can fold a constant operand into a
 * wrong result, and nothing short of running it tells, since the build succeeds
 * and only the values are off.
 *
 * A plain buffer and a direct launch on purpose, rather than the library's memory
 * and launch calls: the probe then leaves no row in a LIBXSTREAM_PROFILE report
 * and no transfer in its totals, so a device that passes sees nothing of it.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_mulhi_probe(int* emulate)
{
  const libxstream_opencl_stream_t* const stream = libxstream_opencl_stream_default();
  const uint64_t lit = ((uint64_t)2 << 32) | 1938325882u; /* 34 bits, like a level-2 Barrett constant */
  const cl_ulong seed = ((cl_ulong)0x9E3779B9u << 32) | 0x7F4A7C15u;
  uint64_t out[LIBXSTREAM_OZAKI_MULHI_PROBE_N];
  char source[512];
  cl_program program = NULL;
  cl_kernel kernel = NULL;
  cl_mem buffer = NULL;
  const size_t size = 1;
  int result = (NULL != emulate && NULL != stream && NULL != stream->queue) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    const int n = LIBXS_SNPRINTF(source, sizeof(source),
      "kernel void ozaki_mulhi_probe(global ulong* restrict out, ulong seed)\n{\n"
      "  ulong x = seed;\n"
      "  int i;\n"
      "  for (i = 0; i < %i; ++i) {\n"
      "    out[i] = mul_hi(x, %lluul);\n"
      "    x ^= x << 13;\n"
      "    x ^= x >> 7;\n"
      "    x ^= x << 17;\n"
      "  }\n}\n",
      LIBXSTREAM_OZAKI_MULHI_PROBE_N, (unsigned long long)lit);
    result = (0 < n && (int)sizeof(source) > n) ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_program(0 /*source*/, source, "oz2_mulhi_probe", "" /*build_params*/, "" /*build_options*/,
      NULL /*try_options*/, NULL /*try_ok*/, NULL /*extnames*/, 0 /*num_exts*/, &program);
  }
  if (EXIT_SUCCESS == result) result = libxstream_opencl_kernel_query(program, "ozaki_mulhi_probe", &kernel);
  if (EXIT_SUCCESS == result) {
    cl_int cl_result = CL_SUCCESS;
    buffer = clCreateBuffer(libxstream_opencl_config.device.context, CL_MEM_WRITE_ONLY, sizeof(out), NULL, &cl_result);
    if (CL_SUCCESS != cl_result || NULL == buffer) result = EXIT_FAILURE;
  }
  CL_CHECK(result, clSetKernelArg(kernel, 0, sizeof(cl_mem), &buffer));
  CL_CHECK(result, clSetKernelArg(kernel, 1, sizeof(cl_ulong), &seed));
  CL_CHECK(result, clEnqueueNDRangeKernel(stream->queue, kernel, 1, NULL, &size, NULL, 0, NULL, NULL));
  CL_CHECK(result, clEnqueueReadBuffer(stream->queue, buffer, CL_TRUE, 0, sizeof(out), out, 0, NULL, NULL));
  if (EXIT_SUCCESS == result) {
    uint64_t x = seed;
    int i;
    *emulate = 0;
    for (i = 0; i < LIBXSTREAM_OZAKI_MULHI_PROBE_N; ++i) {
      const uint64_t xl = x & 0xFFFFFFFFu, xh = x >> 32, bl = lit & 0xFFFFFFFFu, bh = lit >> 32;
      const uint64_t lh = xl * bh, hl = xh * bl, mid = ((xl * bl) >> 32) + (lh & 0xFFFFFFFFu) + (hl & 0xFFFFFFFFu);
      if (xh * bh + (lh >> 32) + (hl >> 32) + (mid >> 32) != out[i]) *emulate = 1;
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
    }
  }
  if (NULL != buffer) clReleaseMemObject(buffer);
  if (NULL != kernel) clReleaseKernel(kernel);
  if (NULL != program) clReleaseProgram(program);
  return result;
}


/* One launch of a carrier-probe kernel over n iterations, timed on the host. */
static int libxstream_ozaki_carrier_time(cl_kernel kernel, size_t gsize, size_t lsize, int n, double* seconds)
{
  const libxstream_opencl_stream_t* const stream = libxstream_opencl_stream_default();
  libxs_timer_tick_t t0 = 0, t1 = 0;
  int result = EXIT_SUCCESS;
  CL_CHECK(result, clSetKernelArg(kernel, 0, sizeof(int), &n));
  if (EXIT_SUCCESS == result) t0 = libxs_timer_tick();
  CL_CHECK(result, clEnqueueNDRangeKernel(stream->queue, kernel, 1, NULL, &gsize, &lsize, 0, NULL, NULL));
  CL_CHECK(result, clFinish(stream->queue));
  if (EXIT_SUCCESS == result) {
    t1 = libxs_timer_tick();
    *seconds = libxs_timer_duration(t0, t1);
  }
  return result;
}


/**
 * The matrix engine's bf16 rate over its int8 rate, measured: two kernels issue the
 * same number of independent mma.sync (int8 m16n8k32 and bf16 m16n8k16, available
 * from SM 8.0, so no splice is needed) over every compute unit, and their times give
 * the ratio of operations per second. The iteration count grows until a launch runs
 * long enough to be timed; a slow device (a simulator) stops at the first.
 *
 * A plain launch, as libxstream_ozaki_mulhi_probe, so a LIBXSTREAM_PROFILE report shows nothing
 * of it. The asm statements are volatile and need no result to stay.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_carrier_probe(double* ratio)
{
  static const char source[] =
    "#define S8(D0, D1, D2, D3) __asm__ volatile(\"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \" \\\n"
    "  \"{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};\" : \"+r\"(D0), \"+r\"(D1), \"+r\"(D2), \"+r\"(D3) : \"r\"(a))\n"
    "#define BF16(D0, D1, D2, D3) __asm__ volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \" \\\n"
    "  \"{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};\" : \"+f\"(D0), \"+f\"(D1), \"+f\"(D2), \"+f\"(D3) : \"r\"(a))\n"
    "kernel void ozaki_carrier_s8(int n)\n{\n"
    "  const uint a = 0x01010101u;\n"
    "  int d[16] = {0}, i;\n"
    "  for (i = 0; i < n; ++i) {\n"
    "    S8(d[0], d[1], d[2], d[3]); S8(d[4], d[5], d[6], d[7]);\n"
    "    S8(d[8], d[9], d[10], d[11]); S8(d[12], d[13], d[14], d[15]);\n"
    "  }\n}\n"
    "kernel void ozaki_carrier_bf16(int n)\n{\n"
    "  const uint a = 0x3F803F80u;\n"
    "  float d[16] = {0}; int i;\n"
    "  for (i = 0; i < n; ++i) {\n"
    "    BF16(d[0], d[1], d[2], d[3]); BF16(d[4], d[5], d[6], d[7]);\n"
    "    BF16(d[8], d[9], d[10], d[11]); BF16(d[12], d[13], d[14], d[15]);\n"
    "  }\n}\n";
  const libxstream_opencl_stream_t* const stream = libxstream_opencl_stream_default();
  const cl_device_id device = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
  const size_t lsize = 256;
  cl_program program = NULL;
  cl_kernel kernel[2] = {NULL, NULL};
  double seconds[2] = {0, 0};
  cl_uint nunits = 0;
  size_t gsize = 0;
  int n = 8;
  int result = (NULL != ratio && NULL != stream && NULL != stream->queue) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_program(0 /*source*/, source, "oz2_carrier_probe", "" /*build_params*/, "" /*build_options*/,
      NULL /*try_options*/, NULL /*try_ok*/, NULL /*extnames*/, 0 /*num_exts*/, &program);
  }
  if (EXIT_SUCCESS == result) result = libxstream_opencl_kernel_query(program, "ozaki_carrier_s8", &kernel[0]);
  if (EXIT_SUCCESS == result) result = libxstream_opencl_kernel_query(program, "ozaki_carrier_bf16", &kernel[1]);
  CL_CHECK(result, clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cl_uint), &nunits, NULL));
  gsize = (0 < nunits ? (size_t)nunits : 1) * lsize;
  /* the int8 kernel, longer each time, until a launch can be timed; then both once more */
  if (EXIT_SUCCESS == result) result = libxstream_ozaki_carrier_time(kernel[0], gsize, lsize, n, &seconds[0]);
  while (EXIT_SUCCESS == result && LIBXSTREAM_OZAKI_CARRIER_PROBE_SECONDS > seconds[0] && (1 << 20) > n) {
    n *= 4;
    result = libxstream_ozaki_carrier_time(kernel[0], gsize, lsize, n, &seconds[0]);
  }
  if (EXIT_SUCCESS == result) result = libxstream_ozaki_carrier_time(kernel[0], gsize, lsize, n, &seconds[0]);
  if (EXIT_SUCCESS == result) result = libxstream_ozaki_carrier_time(kernel[1], gsize, lsize, n, &seconds[1]);
  if (EXIT_SUCCESS == result) {
    /* m16n8k32 int8 is 8192 operations per instruction, m16n8k16 bf16 4096 */
    result = (0 < seconds[1]) ? EXIT_SUCCESS : EXIT_FAILURE;
    if (EXIT_SUCCESS == result) *ratio = 0.5 * seconds[0] / seconds[1];
  }
  if (NULL != kernel[1]) clReleaseKernel(kernel[1]);
  if (NULL != kernel[0]) clReleaseKernel(kernel[0]);
  if (NULL != program) clReleaseProgram(program);
  return result;
}


/**
 * Built, not run: a target's name tells a matrix instruction no better than it told the
 * FP atomics (gfx >= 90 matched RDNA, which lacks them). A rejected builtin is detection,
 * not a failure - but it has to be rejected by the front end: LLVM (22 included) accepts
 * some builtins for targets that lack the instruction, and the backend then aborts the
 * process (Cannot select), since the runtime compiles in-process. Hence the order, each
 * form tried only where every earlier one was rejected cleanly: 32x32x16 MFMA passes the
 * front end on gfx90a (guarded by the fp8 MFMA, which is gated right), RDNA4's WMMA on
 * gfx1250, and RDNA3's on both of them. gfx1250 stops the probe: no path takes it yet.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_amd_probe(void)
{
  static const char source[] =
    "typedef int v8i __attribute__((ext_vector_type(8)));\n"
    "kernel void ozaki_amd_probe(global R* restrict d, global const T* restrict a, global float4* restrict f)\n{\n"
    "  d[0] = MM(a[0], a[1], d[0]);\n"
    "#if defined(GUARD)\n  f[0] = GUARD(as_long(a[0]), as_long(a[1]), f[0], 0, 0, 0);\n#endif\n}\n";
  static const struct { const char* params; int level; } forms[] = {
    { "-DR=int16 -DT=int4 -DMM(A,B,C)=__builtin_amdgcn_mfma_i32_32x32x32_i8(A,B,C,0,0,0)", 3 },
    { "-DR=int16 -DT=long -DMM(A,B,C)=__builtin_amdgcn_mfma_i32_32x32x16_i8(A,B,C,0,0,0)"
      " -DGUARD=__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8", 2 },
    { "-DR=v8i -DT=v8i -DMM(A,B,C)=__builtin_amdgcn_wmma_i32_16x16x64_iu8(false,A,false,B,C,false,false)", 1 },
    { "-DR=v8i -DT=int2 -DMM(A,B,C)=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false,A,false,B,C,false)", 5 },
    { "-DR=v8i -DT=int4 -DMM(A,B,C)=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false,A,false,B,C,false)", 4 }
  };
  int level = 0, i;
  for (i = 0; i < (int)(sizeof(forms) / sizeof(*forms)) && 0 == level; ++i) {
    cl_program program = NULL;
    if (EXIT_SUCCESS == libxstream_opencl_program(0 /*source*/, source, "oz2_amd_probe", forms[i].params, "" /*build_options*/,
                          NULL /*try_options*/, NULL /*try_ok*/, NULL /*extnames*/, 0 /*num_exts*/, &program))
    {
      level = forms[i].level;
    }
    if (NULL != program) clReleaseProgram(program);
  }
  return (0 != level ? level : 1);
}


/**
 * Staging depth (KU) of the warp-group specialization for one tile, with the deferred wait and
 * the stage count that go with it. Per specialization rather than per context because depth
 * costs shared memory, which decides whether a second work-group stays resident: where the tile
 * grid does not fill the device half depth wins, while at a larger M*N full depth leads even at
 * short K. A narrowed tile stages proportionally fewer bytes per round, so it affords the depth
 * back within the footprint the probe validated. The deferred wait pays only with two warp
 * groups over 256 columns, structurally, since a forced-narrow request is still narrow. Three
 * stages take half the depth to keep the two-stage footprint.
 *
 * The resident tile (libxstream_ozaki_wgmma_resident) keeps two stages, no deferred wait and
 * half the ring, each chosen for that tile rather than inherited from the rule above, which
 * assumes one work-group per unit: with the second work-group hiding latency, depth is what
 * pays, and three stages lose whether they cost depth or a larger ring. Enabling the deferred
 * wait for 128x128 would change the resident tile too, so it needs that comparison again.
 *
 * libxstream_ozaki_enqueue pads K to this depth: the K-loop has no tail, so a K_pad that is not
 * a multiple of KU * BK would read past the residue planes.
 */
static int libxstream_ozaki_wgmma_depth(const libxstream_ozaki_t* ctx, int tm, int tn, int* defer, int* stages)
{
  /* Pins the depth against the rule below, which is what lets a probe hold the round length. */
  const int ku_pin = LIBXS_MAX(libxs_getenv_int("LIBXSTREAM_OZAKI_WGMMA_KU", 0), 0);
  const int wku_n = (0 < tn && tn < ctx->tn_req) ? (ctx->ku * (ctx->tn_req / tn)) : ctx->ku;
  const int wku = (tm < ctx->tm_req && 4 <= wku_n) ? (wku_n / 2) : wku_n;
  const int wide = (128 == tm && 256 == tn);
  /**
   * Tensor-memory MMA budgets differently: the accumulators (TN columns) and STAGES stages of A
   * (WKU*BK/4 columns each) share 512 columns per SM, the B ring shares the SM's shared memory,
   * and nothing is held in registers across the K-loop. Four stages (the warp-group path's int8
   * depth), as deep as both fit, and within 256 columns where the tile is 128 wide, so that two
   * work-groups fit an SM. The spare buffers come with the deferred wait the warp-group macros
   * pair them with.
   */
  const int stg_tc = (2 <= ctx->wgmma_stages) ? ctx->wgmma_stages : 4;
  const int dfr = (0 != ctx->tcgen05) ? ((2 < stg_tc) ? 1 : 0)
                : ((0 <= ctx->wgmma_defer ? ctx->wgmma_defer : wide) ? 1 : 0);
  const int stg = (0 != ctx->tcgen05) ? stg_tc : ((0 != dfr) ? ctx->wgmma_stages : 2);
  /* Halved once for any spare buffer, which holds the two-buffer footprint per buffer. */
  const int result = (2 == stg) ? wku : LIBXS_MAX(wku / 2, 2);
  int wku_r;
  if (NULL != defer) *defer = dfr;
  if (NULL != stages) *stages = stg;
  if (0 != ctx->tcgen05) { /* tensor memory holds the accumulators only, both rings share local memory */
    wku_r = (0 != ku_pin) ? ku_pin : 16;
    while (1 < wku_r && LIBXSTREAM_OZAKI_TC_RING_MAX < (size_t)stg * (tn + tm) * wku_r * ctx->bk_pre) wku_r >>= 1;
  }
  else { /* static local memory up to what the probe validated, shared by resident work-groups */
    const size_t ring_max = (0 != libxstream_ozaki_wgmma_resident(ctx, tm, tn)) ? (LIBXSTREAM_OZAKI_WGMMA_RING_MAX / 2) : LIBXSTREAM_OZAKI_WGMMA_RING_MAX;
    wku_r = (0 != ku_pin) ? ku_pin : result;
    while (2 < wku_r && ring_max < (size_t)stg * tn * wku_r * ctx->bk_pre) wku_r >>= 1;
  }
  return wku_r;
}


static int libxstream_ozaki_scratch_owns(const libxstream_ozaki_t* ctx, const void* ptr)
{
  int result = 0, i;
  for (i = 0; i < LIBXSTREAM_OZAKI_SCRATCH_NBLK && 0 == result && NULL != ptr; ++i) {
    const char *const base = (const char*)ctx->scratch.ptr[i], *const p = (const char*)ptr;
    result = (NULL != base && p >= base && p < (base + ctx->scratch.size[i]));
  }
  return result;
}


/* Capacity of the arena's blocks, which the growth keeps within LIBXSTREAM_OZAKI_ARENA. */
static size_t libxstream_ozaki_scratch_total(const libxstream_ozaki_t* ctx)
{
  size_t result = 0;
  int i;
  for (i = 0; i < LIBXSTREAM_OZAKI_SCRATCH_NBLK; ++i) result += ctx->scratch.size[i];
  return result;
}


/**
 * Take the arena for one call and, if it is ours, grow its first block towards nbytes before
 * anything is carved from it. Only the first block is ever reallocated, and only here: a
 * reallocation part-way through a call would dangle the pieces already handed out. What the
 * first block cannot hold (the device's allocation bound) is left to the carving, which adds
 * blocks. Returns 0 when the arena is unavailable (busy, disabled, or nothing to carve from),
 * which is not an error - the call then allocates per buffer.
 */
static int libxstream_ozaki_scratch_claim(libxstream_ozaki_t* ctx, size_t nbytes)
{
  int result = 0, i;
  if (0 != ctx->scratch.limit && 0 != LIBXS_ATOMIC_TRYLOCK(&ctx->scratch.busy, LIBXS_ATOMIC_LOCKORDER)) {
    for (i = 0; i < LIBXSTREAM_OZAKI_SCRATCH_NBLK; ++i) ctx->scratch.used[i] = 0;
    ctx->scratch.pending = nbytes;
    if (0 != ctx->scratch.owned) {
      const size_t other = libxstream_ozaki_scratch_total(ctx) - ctx->scratch.size[0];
      /* within the allocation bound, and within the cap what the other blocks leave of it */
      size_t first = (0 != ctx->scratch.blkmax) ? LIBXS_MIN(nbytes, ctx->scratch.blkmax) : nbytes;
      if (ctx->scratch.limit < other + first) {
        const size_t room = (other < ctx->scratch.limit) ? (ctx->scratch.limit - other) : 0;
        first = room / LIBXSTREAM_OZAKI_SCRATCH_ALIGN * LIBXSTREAM_OZAKI_SCRATCH_ALIGN;
      }
      if (ctx->scratch.size[0] < first) {
        void* ptr = NULL;
        if (EXIT_SUCCESS == libxstream_mem_dev_allocate_hint(&ptr, first, libxstream_opencl_mem_hint_atomics)) {
          if (NULL != ctx->scratch.ptr[0]) libxstream_mem_dev_deallocate_hint(ctx->scratch.ptr[0], libxstream_opencl_mem_hint_atomics);
          ctx->scratch.ptr[0] = ptr;
          ctx->scratch.size[0] = first;
        }
      }
    }
    if (NULL != ctx->scratch.ptr[0]) result = 1;
    else LIBXS_ATOMIC_RELEASE(&ctx->scratch.busy, LIBXS_ATOMIC_LOCKORDER);
  }
  return result;
}


/**
 * Add a block for a piece of need bytes no block has room for: sized for what the call still
 * has to carve, within the allocation bound and the arena's limit, and never below the piece.
 * A piece that only lacks room within its reach gets a block of its own size (exact), since
 * the room the others have still takes the rest of the call.
 * Existing blocks stay where they are, which is what makes growth safe part-way through a call.
 */
static int libxstream_ozaki_scratch_grow(libxstream_ozaki_t* ctx, size_t need, int exact)
{
  int result = -1, i;
  if (0 != ctx->scratch.owned && (0 == ctx->scratch.blkmax || need <= ctx->scratch.blkmax)) {
    const size_t total = libxstream_ozaki_scratch_total(ctx);
    size_t bsize = (0 != exact) ? need : LIBXS_MAX(need, ctx->scratch.pending);
    if (0 != ctx->scratch.blkmax && ctx->scratch.blkmax < bsize) bsize = ctx->scratch.blkmax;
    if (ctx->scratch.limit < total + bsize) bsize = need;
    for (i = 0; i < LIBXSTREAM_OZAKI_SCRATCH_NBLK && NULL != ctx->scratch.ptr[i]; ++i);
    if (i < LIBXSTREAM_OZAKI_SCRATCH_NBLK && total + bsize <= ctx->scratch.limit
        && EXIT_SUCCESS == libxstream_mem_dev_allocate_hint(&ctx->scratch.ptr[i], bsize,
                             libxstream_opencl_mem_hint_atomics))
    {
      ctx->scratch.size[i] = bsize;
      ctx->scratch.used[i] = 0;
      result = i;
    }
  }
  return result;
}


static void libxstream_ozaki_scratch_release(libxstream_ozaki_t* ctx, int claimed)
{
  if (0 != claimed) {
    int i;
    for (i = 0; i < LIBXSTREAM_OZAKI_SCRATCH_NBLK; ++i) ctx->scratch.used[i] = 0;
    ctx->scratch.pending = 0;
    LIBXS_ATOMIC_RELEASE(&ctx->scratch.busy, LIBXS_ATOMIC_LOCKORDER);
  }
}


/**
 * Where a buffer may end inside an arena block (0: anywhere): elsize is the element a kernel
 * indexes with an int offset (0: with a long), and fill says the runtime zeroes the buffer.
 */
static size_t libxstream_ozaki_scratch_reach(const libxstream_ozaki_t* ctx, size_t elsize, int fill)
{
  size_t result = (size_t)0x7FFFFFFF * elsize;
  if (0 != fill && 0 != ctx->scratch.fillmax && (0 == result || ctx->scratch.fillmax < result)) {
    result = ctx->scratch.fillmax;
  }
  return result;
}


/**
 * Carve nbytes from the arena, or allocate them. atomics selects the fallback
 * allocator so that a buffer keeps the properties it would have had without an
 * arena: only the device copy of C asks for the atomics hint, the rest goes
 * through the pooled path. reach bounds where the buffer may end inside a block
 * (libxstream_ozaki_scratch_reach): the first block with room within it, else a
 * block of its own, and a buffer larger than its reach is allocated by itself.
 */
static int libxstream_ozaki_scratch_alloc(
  libxstream_ozaki_t* ctx, int claimed, void** ptr, size_t nbytes, int atomics, size_t reach)
{
  const size_t need = LIBXS_UP2(nbytes, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
  int result, blk = -1;
  if (0 != claimed) {
    if (0 == reach || need <= reach) {
      int i, room = 0;
      for (i = 0; i < LIBXSTREAM_OZAKI_SCRATCH_NBLK && 0 > blk; ++i) {
        if (NULL != ctx->scratch.ptr[i] && need <= (ctx->scratch.size[i] - ctx->scratch.used[i])) {
          if (0 == reach || (ctx->scratch.used[i] + need) <= reach) blk = i;
          else room = 1;
        }
      }
      if (0 > blk) blk = libxstream_ozaki_scratch_grow(ctx, need, room);
    }
    ctx->scratch.pending -= LIBXS_MIN(ctx->scratch.pending, need);
  }
  if (0 <= blk) {
    *ptr = (char*)ctx->scratch.ptr[blk] + ctx->scratch.used[blk];
    ctx->scratch.used[blk] += need;
    result = EXIT_SUCCESS;
  }
  else if (0 != atomics) {
    result = libxstream_mem_dev_allocate_hint(ptr, nbytes, libxstream_opencl_mem_hint_atomics);
  }
  else result = LIBXSTREAM_OZAKI_DEV_ALLOC(ptr, nbytes);
  return result;
}


static void libxstream_ozaki_scratch_free(const libxstream_ozaki_t* ctx, void* ptr, int atomics)
{
  if (NULL != ptr && 0 == libxstream_ozaki_scratch_owns(ctx, ptr)) {
    if (0 != atomics) libxstream_mem_dev_deallocate_hint(ptr, libxstream_opencl_mem_hint_atomics);
    else LIBXSTREAM_OZAKI_DEV_FREE(ptr);
  }
}


LIBXSTREAM_API size_t libxstream_ozaki_scratch_size(const libxstream_ozaki_t* ctx, char transa, char transb, int M, int N, int K, int lda, int ldb, int ldc)
{
  const size_t elem_size = ctx->use_double ? sizeof(double) : sizeof(float);
  const int ta = ('N' != transa && 'n' != transa);
  const int tb = ('N' != transb && 'n' != transb);
  /**
   * Upper bound, so a caller sizing from it is never short: the operands are
   * counted as uploaded (a cache hit skips them), their residue planes as
   * carved (a cacheable side is allocated outside the arena instead), and the
   * planes are padded by a whole tile in each direction rather than by the tile
   * the call will actually select. Panelling only ever makes them smaller.
   */
  const size_t tm = (0 < ctx->tm) ? (size_t)ctx->tm : 256;
  const size_t tn = (0 < ctx->tn) ? (size_t)ctx->tn : 256;
  size_t result = LIBXS_UP2((size_t)ldc * N * elem_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
  result += LIBXS_UP2((size_t)lda * (ta ? (size_t)M : (size_t)K) * elem_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
  result += LIBXS_UP2((size_t)ldb * (tb ? (size_t)K : (size_t)N) * elem_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
  result += LIBXS_UP2((size_t)ctx->nmoduli * (M + tm) * (K + tm), LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
  result += LIBXS_UP2((size_t)ctx->nmoduli * (K + tm) * (N + tn), LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
  result += LIBXS_UP2(((size_t)(M + tm) + (N + tn)) * sizeof(cl_int), LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
  result += LIBXS_UP2((size_t)ctx->nmoduli * (M + tm) * (N + tn), LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
  return result;
}


LIBXSTREAM_API_INTERN void* libxstream_ozaki_scratch_get(const libxstream_ozaki_t* ctx, size_t* nbytes)
{
  if (NULL != nbytes) *nbytes = ctx->scratch.size[0];
  return ctx->scratch.ptr[0];
}


LIBXSTREAM_API int libxstream_ozaki_scratch_set(libxstream_ozaki_t* ctx, void* dev_mem, size_t nbytes)
{
  int result = EXIT_SUCCESS;
  int i;
  LIBXS_ATOMIC_ACQUIRE(&ctx->scratch.busy, LIBXS_NPAUSE_LOCK, LIBXS_ATOMIC_LOCKORDER);
  for (i = 0; i < LIBXSTREAM_OZAKI_SCRATCH_NBLK; ++i) {
    if (0 != ctx->scratch.owned && NULL != ctx->scratch.ptr[i]) {
      libxstream_mem_dev_deallocate_hint(ctx->scratch.ptr[i], libxstream_opencl_mem_hint_atomics);
    }
    ctx->scratch.ptr[i] = NULL;
    ctx->scratch.size[i] = 0;
    ctx->scratch.used[i] = 0;
  }
  /* caller's memory is one block and never grown */
  ctx->scratch.ptr[0] = dev_mem;
  ctx->scratch.size[0] = (NULL != dev_mem) ? nbytes : 0;
  ctx->scratch.owned = (NULL != dev_mem) ? 0 : 1;
  LIBXS_ATOMIC_RELEASE(&ctx->scratch.busy, LIBXS_ATOMIC_LOCKORDER);
  return result;
}


LIBXSTREAM_API_INTERN int libxstream_ozaki_enqueue(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, char transa, char transb, int M, int N, int K, double alpha,
  const void* a, int lda, const void* b, int ldb, double beta, void* c, int ldc, int dev)
{
  const size_t elem_size = ctx->use_double ? sizeof(double) : sizeof(float);

  libxstream_stream_t* const stream_a = ctx->stream_a;
  libxstream_stream_t* const stream_b = ctx->stream_b;
  libxstream_event_t* const evt_prep_a = ctx->evt_prep_a;
  libxstream_event_t* const evt_prep_b = ctx->evt_prep_b;
  size_t c_nbytes;
  const int ta = (transa != 'N' && transa != 'n') ? 1 : 0;
  const int tb = (transb != 'N' && transb != 'n') ? 1 : 0;
  int result = EXIT_SUCCESS;

  int use_scheme1;
  ctx->stream = stream;
  ctx->native = NULL;
  if (NULL != libxstream_opencl_config.pool_dev) {
    libxs_malloc_arg(libxstream_opencl_config.pool_dev, stream);
  }

  /**
   * Adaptive scheme selection (kind==3): stateless per-call comparison of the two bottlenecks,
   * Scheme-1 pairs*K int8 MACs vs Scheme-2 P*K MACs plus O(P^2) Garner reconstruction. Dividing
   * by K:
   *
   *   pairs < P + xover * P^2 / K
   *
   * The reconstruction term vanishes as K grows (amortized) and dominates at small K, so the
   * rule is a threshold in K alone: xover * P^2 / (pairs - P).
   *
   * Mind what `pairs` is: with the default flags it is 64 and not the 36 of the triangle,
   * because SYMMETRIZE counts each off-diagonal pair twice (both operand orders are needed),
   * which for 8 slices is the full square. Reading it as 36 understates the fp64 threshold.
   *
   * The pair count uses the static cutoff 2*(nslices-1)-oztrim, which depends only on (nslices,
   * oztrim) and is knowable on every call with no cross-call state, as required for correctness
   * under LD_PRELOAD with mixed matrix sizes. This is deliberately pessimistic for Scheme 1:
   * occupancy may trim further at run time (dynamic cutoff), so a chosen Scheme 1 can only be
   * faster than estimated, while Scheme 2 stays untrimmed (oztrim_crt forced to 0 at init) and
   * thus favored when accuracy matters. Trim is a Scheme-1-only knob here; trimmed Scheme 2
   * needs explicit kind==2. kind==1 or kind==2 force that scheme.
   *
   * In fp32 the comparison does not apply on Intel: four slices yield at most 16 pairs against
   * nine moduli, a ratio of 1.8 rather than the 4 seen in fp64 (64 vs 16), and Scheme 1
   * recovers that from its shorter K-loop and cheaper epilogue at every shape, so counting
   * GEMMs mispredicts there and Scheme 1 is selected outright; fp32 CRT stays reachable through
   * kind==2. NVIDIA is handled separately below, and for the opposite reason.
   */
  { const int sq = ctx->ozflags & (LIBXSTREAM_OZAKI_TRIANGULAR | LIBXSTREAM_OZAKI_SYMMETRIZE);
    if (2 == ctx->kind) {
      use_scheme1 = 0;
    }
    else if (1 == ctx->kind) {
      use_scheme1 = 1;
    }
    else if (0 != ctx->nv) {
      /**
       * On NVIDIA the comparison no longer describes the device: every Scheme-2 improvement of
       * the warp-group work (wgmma, the unfused reconstruction, the blocked B layout) landed on
       * that path and none of it on Scheme 1, whose pair loop still carries a per-pair
       * epilogue. Scheme 2 wins at every shape and both precisions, with comparable accuracy,
       * whereas counting GEMMs would pick Scheme 1 at short K and always in fp32.
       *
       * The gate is the vendor and not the matrix engine: Scheme 2 leads at every level
       * LIBXSTREAM_NV can force, since the unfused reconstruction applies at every level, so
       * wgmma is not the cause.
       *
       * This reflects the state of the two implementations, not the merit of the two schemes:
       * Scheme 1 on NVIDIA is untuned, with no warp-group path, no unfused epilogue and tile
       * defaults inherited from Intel, which is also why it is insensitive to the engine.
       * Revisit the selection if Scheme 1 ever gets the same treatment.
       */
      use_scheme1 = 0;
    }
    else if (0 == ctx->use_double) {
      use_scheme1 = 1;
    }
    else {
      const int co = ctx->cutoff_base - ctx->oztrim;
      const int pairs = libxstream_ozaki_count_pairs(ctx->nslices, co, sq);
      const double p = ctx->nmoduli;
      use_scheme1 = (0 < K && pairs < p + ctx->xover * p * p / K);
    }
    /* The certificate's own GEMM (dev >= 2) is Scheme 2, as is the call that asks for it. */
    if (2 <= dev) use_scheme1 = 0;
    /* Scheme 2 is absent when its kernels were not built (no fp64), which refuses an explicit kind==2 */
    if (0 == use_scheme1 && NULL == ctx->crt_registry) {
      if (2 != ctx->kind || EXIT_SUCCESS == libxstream_opencl_fallback("OZAKI", "Scheme 1 (OZAKI=2)")) use_scheme1 = 1;
      else result = EXIT_FAILURE;
    }
  }

  /**
   * GEMM path (Scheme 1): full-split-then-tiled-GEMM.
   * Preprocesses entire K dimension up front into dense per-slice
   * int8 matrices, then runs a proper tiled GEMM per slice pair.
   */
  if (0 != use_scheme1 && NULL != ctx->kernel_registry && 0 < K) {
    const int nslices_g = ctx->nslices;
    const int bk_pre = ctx->bk_pre;
    const int bm_pre = ctx->bm_pre;
    const int bn_pre = ctx->bn_pre;
    const libxstream_ozaki_tile_t rt = libxstream_ozaki_rtile_select(ctx, M, N, 0 /*Scheme 1*/);
    const libxstream_ozaki_tile_t tile = libxstream_ozaki_tile_select(ctx, M, N, K, rt.m, rt.n, 0 /*Scheme 1*/);
    const int tm = tile.m, tn = tile.n;
    int m_pad = LIBXS_UP(M, bm_pre);
    int n_pad = LIBXS_UP(N, bn_pre);
    const int nblk_gm = LIBXS_UPDIV(M, tm);
    const int nblk_gn = LIBXS_UPDIV(N, tn);
    const int ntm = tm / (LIBXSTREAM_OZAKI_XMX_M(ctx) * rt.m), ntn = tn / (LIBXSTREAM_OZAKI_XMX_N(ctx) * rt.n);
    const int cutoff = ctx->cutoff_base - ctx->oztrim;
    /* K-groups size the buffers for min(K, maxk); maxk=0 means one pass over all of K */
    const int k_grp_size = (0 < ctx->maxk ? ctx->maxk : K);
    const int k_grp_max = K < k_grp_size ? K : k_grp_size;
    int k_grp_pad = LIBXS_UP(k_grp_max, bk_pre);
    const int n_kgroups = LIBXS_UPDIV(K, k_grp_size);
    size_t as_size, bs_size, expa_size, expb_size;
    void *d_as = NULL, *d_bs = NULL;
    void *d_expa_g = NULL, *d_expb_g = NULL;
    void *d_ag = NULL, *d_bg = NULL, *d_cg = NULL;
    void *d_occ_a = NULL, *d_occ_b = NULL;
    int first_pair;
    int cache_hit_a = 0, cache_hit_b = 0;
    const int cacheable_a = (0 != (ctx->cache.flags & 1));
    const int cacheable_b = (0 != (ctx->cache.flags & 2));
    const size_t occ_size = (size_t)nslices_g * sizeof(cl_int);
    int claimed = 0;
    int kg;

    if (k_grp_pad < 64) k_grp_pad = 64;
    if (n_pad < 64) n_pad = 64;
    /* Cover the whole tile grid: see the CRT path below for why. */
    if (n_pad < nblk_gn * tn) n_pad = nblk_gn * tn;
    if (m_pad < nblk_gm * tm) m_pad = nblk_gm * tm;

    as_size = (size_t)nslices_g * m_pad * k_grp_pad;
    bs_size = (size_t)nslices_g * k_grp_pad * n_pad;
    expa_size = (size_t)nblk_gm * tm * elem_size;
    expb_size = (size_t)nblk_gn * tn * elem_size;
    c_nbytes = (size_t)ldc * (size_t)N * elem_size;

    /* Preprocessing cache: skip when K-grouping is active or a/b/c are device pointers */
    if (0 == dev && n_kgroups <= 1) {
      libxstream_ozaki_cache_check(ctx, a, b, M, N, K, lda, ldb, ta, tb, as_size, bs_size, expa_size, expb_size, &d_as, &d_bs, &d_expa_g,
        &d_expb_g, &cache_hit_a, &cache_hit_b, NULL, NULL);
    }

    /* Claim the arena for this call: see the CRT path below for what it removes. */
    { size_t need = 0;
      if (0 == dev) {
        need += LIBXS_UP2(c_nbytes, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
        if (0 == cache_hit_a) need += LIBXS_UP2((size_t)lda * (ta ? (size_t)M : (size_t)K) * elem_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
        if (0 == cache_hit_b) need += LIBXS_UP2((size_t)ldb * (tb ? (size_t)K : (size_t)N) * elem_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      }
      if (0 == cache_hit_a && 0 == cacheable_a) {
        need += LIBXS_UP2(as_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN) + LIBXS_UP2(expa_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      }
      if (0 == cache_hit_b && 0 == cacheable_b) {
        need += LIBXS_UP2(bs_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN) + LIBXS_UP2(expb_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      }
      need += 2 * LIBXS_UP2(occ_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      if (0 != need) claimed = libxstream_ozaki_scratch_claim(ctx, need);
    }

    /**
     * cached sides need no allocation, and dev != 0 means device operands already; a cacheable
     * side bypasses the arena (claimed=0), see the CRT path below. The small buffers first,
     * then C and the operands (an int indexes each), then the planes (a long).
     */
    {
      const size_t r_exp = libxstream_ozaki_scratch_reach(ctx, elem_size, 1);
      const size_t r_occ = libxstream_ozaki_scratch_reach(ctx, sizeof(cl_int), 1);
      const size_t r_fill = libxstream_ozaki_scratch_reach(ctx, 0, 1);
      if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
        result = libxstream_ozaki_scratch_alloc(ctx, cacheable_a ? 0 : claimed, &d_expa_g, expa_size, 0, r_exp);
      }
      if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
        result = libxstream_ozaki_scratch_alloc(ctx, cacheable_b ? 0 : claimed, &d_expb_g, expb_size, 0, r_exp);
      }
      if (EXIT_SUCCESS == result) result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_occ_a, occ_size, 0, r_occ);
      if (EXIT_SUCCESS == result) result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_occ_b, occ_size, 0, r_occ);
      if (0 != dev) {
        LIBXS_UNION_ASSIGN(void*, d_ag, const void*, a);
        LIBXS_UNION_ASSIGN(void*, d_bg, const void*, b);
        d_cg = c;
      }
      else {
        const size_t r_src = libxstream_ozaki_scratch_reach(ctx, elem_size, 0);
        if (EXIT_SUCCESS == result) result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_cg, c_nbytes, 1 /*atomics*/, r_exp);
        if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
          result = libxstream_ozaki_scratch_alloc(
            ctx, claimed, &d_ag, (size_t)lda * (ta ? (size_t)M : (size_t)K) * elem_size, 0, r_src);
        }
        if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
          result = libxstream_ozaki_scratch_alloc(
            ctx, claimed, &d_bg, (size_t)ldb * (tb ? (size_t)K : (size_t)N) * elem_size, 0, r_src);
        }
      }
      if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
        result = libxstream_ozaki_scratch_alloc(ctx, cacheable_a ? 0 : claimed, &d_as, as_size, 0, r_fill);
      }
      if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
        result = libxstream_ozaki_scratch_alloc(ctx, cacheable_b ? 0 : claimed, &d_bs, bs_size, 0, r_fill);
      }
    }

    /* C is uploaded only when beta != 0: the kernel does not read it otherwise */
    if (0 == dev) {
      if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
        result = libxstream_mem_copy_h2d(a, d_ag, (size_t)lda * (ta ? (size_t)M : (size_t)K) * elem_size, stream_a);
      }
      if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
        result = libxstream_mem_copy_h2d(b, d_bg, (size_t)ldb * (tb ? (size_t)K : (size_t)N) * elem_size, stream_b);
      }
      if (EXIT_SUCCESS == result && 0.0 != beta) {
        result = libxstream_mem_copy_h2d(c, d_cg, c_nbytes, stream);
      }
    }

    /**
     * Scale C by beta (once, before K-group loop).
     * When beta == 0, zero d_cg so the fused kernel's tile-by-tile
     * read-modify-write (OZAKI_SCALE_FLUSH) starts from zero.
     */
    if (EXIT_SUCCESS == result && 1.0 != beta) {
      if (0.0 != beta) {
        result = libxstream_ozaki_enqueue_scale_beta(ctx, stream, ctx->kern_scale_beta, d_cg, M, N, ldc, beta);
      }
      else {
        result = libxstream_mem_zero(d_cg, 0, c_nbytes, stream);
      }
    }
    first_pair = (0.0 == beta) ? 1 : 0;

    for (kg = 0; kg < n_kgroups && EXIT_SUCCESS == result; ++kg) {
      const int kb_grp = kg * k_grp_size;
      const int K_len = ((K - kb_grp) < k_grp_size) ? (K - kb_grp) : k_grp_size;
      int k_pad = LIBXS_UP(K_len, bk_pre);
      const size_t a_off = ta ? ((size_t)kb_grp * elem_size) : ((size_t)kb_grp * lda * elem_size);
      const size_t b_off = tb ? ((size_t)kb_grp * ldb * elem_size) : ((size_t)kb_grp * elem_size);
      if (k_pad < 64) k_pad = 64;

      /**
       * Ensure previous GEMM finished before helper streams zero/preprocess.
       * When dev != 0, a/b are device buffers produced by the caller on
       * stream (e.g. the 3M construct kernels), so the very first group must
       * wait too: the preprocess kernels below read them from stream_a and
       * stream_b, for which nothing else establishes the dependency.
       */
      if (kg > 0 || 0 != dev) {
        if (EXIT_SUCCESS == result) result = libxstream_event_record(evt_prep_a, stream);
        if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream_a, evt_prep_a);
        if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream_b, evt_prep_a);
      }

      if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
        result = libxstream_mem_zero(d_expa_g, 0, expa_size, stream_a);
        if (EXIT_SUCCESS == result) result = libxstream_mem_zero(d_as, 0, as_size, stream_a);
        if (EXIT_SUCCESS == result) result = libxstream_mem_zero(d_occ_a, 0, occ_size, stream_a);
      }
      if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
        result = libxstream_mem_zero(d_expb_g, 0, expb_size, stream_b);
        if (EXIT_SUCCESS == result) result = libxstream_mem_zero(d_bs, 0, bs_size, stream_b);
        if (EXIT_SUCCESS == result) result = libxstream_mem_zero(d_occ_b, 0, occ_size, stream_b);
      }

      if (EXIT_SUCCESS == result) result = libxstream_event_record(evt_prep_a, stream_a);
      if (EXIT_SUCCESS == result) result = libxstream_event_record(evt_prep_b, stream_b);

      if (0 == cache_hit_a && EXIT_SUCCESS == result) {
        result = libxstream_ozaki_enqueue_preprocess(ctx, stream_a, ctx->kern_preprocess_a, (char*)d_ag + a_off, d_as, d_expa_g, elem_size, M,
          K_len, lda, ta, k_pad, m_pad, 0 /*k_chunk*/, bm_pre, bk_pre, d_occ_a, NULL, NULL, 0 /*kmajor*/, -1 /*window*/);
      }
      if (0 == cache_hit_b && EXIT_SUCCESS == result) {
        result = libxstream_ozaki_enqueue_preprocess(ctx, stream_b, ctx->kern_preprocess_b, (char*)d_bg + b_off, d_bs, d_expb_g, elem_size, N,
          K_len, ldb, tb, k_pad, n_pad, 0 /*k_chunk*/, bn_pre, bk_pre, d_occ_b, NULL, NULL, 0 /*kmajor*/, -1 /*window*/);
      }

      if (EXIT_SUCCESS == result) result = libxstream_event_record(evt_prep_a, stream_a);
      if (EXIT_SUCCESS == result) result = libxstream_event_record(evt_prep_b, stream_b);
      if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream, evt_prep_a);
      if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream, evt_prep_b);

      /**
       * Compute adaptive cutoff from occupancy data.
       * On cache hit: reuse last_cutoff (no D2H readback, no sync bubble).
       * On miss: read occupancy from GPU, compute eff_cutoff, save for next time.
       */
      { int eff_cutoff = cutoff;
        if (0 != cache_hit_a && 0 != cache_hit_b && 0 != ctx->cache.last_cutoff) {
          eff_cutoff = ctx->cache.last_cutoff;
        }
        else if (0 == cache_hit_a && 0 == cache_hit_b) {
          cl_int occ_a[20], occ_b[20]; /* max NSLICES = 16 (fp64), pad to 20 */
          int sma = -1, smb = -1, si;
          if (EXIT_SUCCESS == result) result = libxstream_mem_copy_d2h(d_occ_a, occ_a, occ_size, stream);
          if (EXIT_SUCCESS == result) result = libxstream_mem_copy_d2h(d_occ_b, occ_b, occ_size, stream);
          if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
          for (si = nslices_g - 1; si >= 0; --si) { if (0 != occ_a[si]) { sma = si; break; } }
          for (si = nslices_g - 1; si >= 0; --si) { if (0 != occ_b[si]) { smb = si; break; } }
          if (sma >= 0 && smb >= 0) { eff_cutoff = sma + smb < cutoff ? sma + smb : cutoff; }
          else eff_cutoff = -1;
          ctx->cache.last_cutoff = eff_cutoff;
        }
        { const int bounds = (0 != M % tm || 0 != N % tn);
          { cl_kernel kern_g = libxstream_ozaki_get_fused_kernel(ctx, eff_cutoff, bounds, tm, tn, rt.m, rt.n);
            if (NULL != kern_g) {
              result = libxstream_ozaki_launch_fused(ctx, stream, kern_g, NULL /*kern_r*/, d_as, d_bs, d_expa_g, d_expb_g, elem_size, d_cg,
                NULL /*d_res*/, M, N, k_pad, n_pad, ldc, m_pad, tm,
                tn, ntm, ntn, alpha, first_pair, ctx->use_double, 1 /*reduce*/, 0 /*racc*/, 0 /*ngroups*/);
            }
            else result = EXIT_FAILURE;
          }
        }
      }
      first_pair = 0; /* subsequent groups accumulate */
    }

    /* cache a single K-group only, and never device operands (no valid cache key) */
    if (0 == dev && n_kgroups <= 1) {
      const int prev_owned = (0 != cache_hit_a || 0 != cache_hit_b);
      libxstream_ozaki_cache_update(ctx, result, a, b, M, N, K, lda, ldb, ta, tb, as_size, bs_size, expa_size, expb_size, d_as, d_bs, d_expa_g,
        d_expb_g, prev_owned, &cache_hit_a, &cache_hit_b, NULL, NULL);
    }

    if (0 == dev) {
      if (EXIT_SUCCESS == result) result = libxstream_mem_copy_d2h(d_cg, c, c_nbytes, stream);
    }

    /**
     * Synchronize every stream that reads a buffer before it is released: the device pool's
     * deallocator synchronizes only when it grows, so a released buffer could be handed out
     * again while a transfer still reads it. The main stream reads d_cg (D2H), stream_a d_ag
     * (preprocessing), stream_b d_bg (preprocessing).
     */
    if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
    if (EXIT_SUCCESS == result && NULL != stream_a && 0 == cache_hit_a) {
      result = libxstream_stream_sync(stream_a);
    }
    if (EXIT_SUCCESS == result && NULL != stream_b && 0 == cache_hit_b) {
      result = libxstream_stream_sync(stream_b);
    }

    if (0 == dev) {
      libxstream_ozaki_scratch_free(ctx, d_ag, 0);
      libxstream_ozaki_scratch_free(ctx, d_bg, 0);
      libxstream_ozaki_scratch_free(ctx, d_cg, 1 /*atomics*/);
    }
    libxstream_ozaki_scratch_free(ctx, d_occ_a, 0);
    libxstream_ozaki_scratch_free(ctx, d_occ_b, 0);
    if (0 == cache_hit_a) { /* a carved plane is recognized and left to the arena */
      libxstream_ozaki_scratch_free(ctx, d_as, 0);
      libxstream_ozaki_scratch_free(ctx, d_expa_g, 0);
    }
    if (0 == cache_hit_b) {
      libxstream_ozaki_scratch_free(ctx, d_bs, 0);
      libxstream_ozaki_scratch_free(ctx, d_expb_g, 0);
    }
    libxstream_ozaki_scratch_release(ctx, claimed);
    if (0 != cache_hit_a || 0 != cache_hit_b) {
      LIBXS_ATOMIC_SUB_FETCH(&ctx->cache.nusers, 1, LIBXS_ATOMIC_LOCKORDER);
    }
  }
  /**
   * CRT GEMM path (Scheme 2): preprocesses the entire K into dense per-modulus residue
   * matrices, then runs one kernel per tile that loops over all moduli internally (full-K
   * matrix-engine GEMM), and a second kernel for the reconstruction (Garner and Horner).
   */
  else if (NULL != ctx->crt_registry && 0 < K) {
    const libxstream_ozaki_crt_variant_t* const crt_var = libxstream_ozaki_crt_variant(ctx, ctx->nmoduli);
    const int nmoduli_g = ctx->nmoduli;
    const int nmoduli_max = ctx->nmoduli_max;
    const int bk_pre = ctx->bk_pre;
    const int bm_pre = ctx->bm_pre;
    const int bn_pre = ctx->bn_pre;
    const int k_grp_size = (0 < ctx->maxk ? ctx->maxk : K);
    const int n_kgroups = LIBXS_UPDIV(K, k_grp_size);
    const int cacheable_a = (0 != (ctx->cache.flags & 1));
    const int cacheable_b = (0 != (ctx->cache.flags & 2));
    const int n_panel = libxstream_ozaki_crt_npanel(ctx, M, N, LIBXS_MIN(K, k_grp_size), dev, n_kgroups, cacheable_b);
    /* Selected for the panel, the extent each launch has: residency and saturation count its tiles. */
    const libxstream_ozaki_tile_t rt0 = libxstream_ozaki_rtile_select(ctx, M, n_panel, 1 /*Scheme 2*/);
    const libxstream_ozaki_tile_t tile = libxstream_ozaki_tile_select(ctx, M, n_panel, LIBXS_MIN(K, k_grp_size), rt0.m, rt0.n, 1 /*Scheme 2*/);
    const int tm = tile.m, tn = tile.n;
    /**
     * wgmma's RTN is the tile width in sub-tiles: a tile the floor narrowed narrows the tiling
     */
    const int rtn_g = (0 != ctx->wgmma) ? (tn / LIBXSTREAM_OZAKI_XMX_N(ctx)) : rt0.n;
    int m_pad = LIBXS_UP(M, bm_pre);
    int n_pad;
    const int nblk_gm = LIBXS_UPDIV(M, tm);
    const int ntm = tm / (LIBXSTREAM_OZAKI_XMX_M(ctx) * rt0.m), ntn = tn / (LIBXSTREAM_OZAKI_XMX_N(ctx) * rtn_g);
    /* K-groups size the buffers for min(K, maxk); maxk=0 means one pass over all of K */
    const int k_grp_max = K < k_grp_size ? K : k_grp_size;
    /* K padded to the depth the specialization stages, since its K-loop has no tail. */
    const int ku_bk = ((0 != ctx->wgmma) ? libxstream_ozaki_wgmma_depth(ctx, tm, tn, NULL, NULL) : ctx->ku) * bk_pre;
    /* K-chunk (LIBXSTREAM_OZAKI_KCHUNK): whole K-steps, never below a padded K's 64 */
    const int k_chunk_req = (0 < ctx->kchunk)
                            ? LIBXS_UP(LIBXS_MAX(ctx->kchunk, 64), ku_bk) : 0;
    /* Past the accumulator's window, chunks it holds: the last takes the remainder, below two chunks. */
    const int k_chunk_max = (0 < ctx->kwindow)
                            ? LIBXS_MAX((ctx->kwindow / 2) / ku_bk * ku_bk, ku_bk) : 0;
    const int k_chunk = (0 != k_chunk_max && (0 == k_chunk_req || k_chunk_max < k_chunk_req)) ? k_chunk_max : k_chunk_req;
    int k_grp_pad = LIBXS_UP(k_grp_max, ku_bk);
    /**
     * N-panel pipeline. Each panel owns a disjoint column block of B and C, so
     * C is read and written exactly once regardless of the panel count (a
     * K-split would instead re-read and re-write all of C per group), and panel
     * GEMMs are independent rather than chained through C accumulation.
     * Panelling is bypassed when it would not pay: n_panel == N gives one
     * panel and the code below degenerates to the single-shot flow.
     * A is preprocessed once as a prologue; only B and C are panelled.
     *
     * Caching B is the one thing panelling cannot coexist with: a cached slice
     * buffer must hold all of B, whereas panels materialize one column block
     * per slot. The two are alternative ways to avoid the same work - reuse
     * across calls versus overlap within a call. Caching keeps precedence
     * (an explicit LIBXSTREAM_OZAKI_CACHE request is honored unchanged); it is the
     * absence of a B-cache request - the default - that enables panelling.
     */
    const int npanels = LIBXS_UPDIV(N, n_panel);
    /* Per-panel B upload: only when a panel is a contiguous column block. */
    const int b_panel_h2d = (0 == dev && 1 < npanels && 0 == tb) ? 1 : 0;
    const int nslots = (1 < npanels) ? LIBXSTREAM_OZAKI_NSLOTS : 1;
    const int nblk_pn = LIBXS_UPDIV(n_panel, tn); /* tiles per panel (n_panel is a tn multiple) */
    size_t as_size, bs_size, expa_size, expb_size, bs_slot, bs_used, expb_slot;
    void *d_as = NULL, *d_bs = NULL;
    void *d_expa_g = NULL, *d_expb_g = NULL;
    void *d_ag = NULL, *d_bg = NULL, *d_cg = NULL, *d_res = NULL, *d_tz = NULL, *d_cert = NULL;
    int first_tile;
    int cache_hit_a = 0, cache_hit_b = 0;
    /**
     * Exponent windows (LIBXSTREAM_OZAKI_WINDOWS): a pass per pair of a window p of A and a
     * window q of B with p + q below the window count, into C like a K-group. A pair's
     * contribution is 2^-((p + q) * width) of the aligned product's, hence the bound on p + q.
     *
     * Accuracy certificate (LIBXSTREAM_OZAKI_GRADE): a K-group's first pass (windows 0 and 0)
     * reports the statistics of A and of B's panel, by which each panel then takes the fewest
     * windows that meet the target, or the device's BLAS computes that part of C, or the call
     * declines to the host's native GEMM where host C is still untouched (or beta is zero, i.e.,
     * C is rewritten anyway). Windows add to C, so the first pass is never wasted. A cached
     * operand keeps one window, since its residue plane is the cache's. The certificate's own
     * GEMM (dev >= 2, libxstream_ozaki_grade_mm) takes one window and no certificate, but
     * passes the statistics buffer that kernels built for a certificate take.
     */
    const int grade_built = (0 != ctx->grade) ? 1 : 0;
    const int grade_on = (0 != grade_built && 2 > dev) ? 1 : 0;
    const double grade_target = (0 < ctx->grade) ? ctx->grade : (double)K;
    const int nwin_max = (2 <= dev) ? 1 : ((0 < ctx->nwindows) ? ctx->nwindows : (0 != grade_on ? LIBXSTREAM_OZAKI_WINDOWS_AUTO : 1));
    const int npairs_fix = (0 != grade_on) ? 1 : (nwin_max * (nwin_max + 1) / 2);
    int claimed = 0, cache_ok = (0 == dev && n_kgroups <= 1 && (0 != grade_on || 1 == nwin_max));
    int pass, kg = 0, pair = 0, npairs_g = npairs_fix, decline = 0, nd2h = 0, devblas = -1;
    int *npairs_pj = NULL; /* per panel, the pairs the current K-group runs (0: the device's BLAS) */
    void* d_grade = NULL;
    int grade_a[LIBXSTREAM_OZAKI_GRADE_NSTATS], grade_b[LIBXSTREAM_OZAKI_GRADE_NSTATS];
    /* Both residue planes carry the fragment's own element under bf16 (libxstream_ozaki_common.cl). */
    const size_t bs_esz = (0 != ctx->use_bf16) ? 2 : 1, as_esz = bs_esz;
    const size_t res_esz = (8 < ctx->mbits) ? 2 : 1; /* a residue of C: OZAKI_RES_BITS */

    if (k_grp_pad < 64) k_grp_pad = 64;
    /* A cached plane would have to be chunked like this call's, which depends on the tile. */
    if (0 != k_chunk && k_chunk < k_grp_pad) cache_ok = 0;
    /**
     * Column extent of one panel's Bs plane. The tile grid spans nblk_pn * tn
     * columns, which exceeds the panel rounded to bn_pre whenever tn does not
     * divide it (e.g. panel 1024, tn=96 reaches 1056). Bs planes are strided by
     * k_pad * n_pad, so a last-tile column past n_pad reads the next modulus's
     * plane and accumulates a foreign residue instead of the zero the padding
     * is meant to supply. Cover the whole grid.
     */
    n_pad = LIBXS_UP(n_panel, bn_pre);
    if (n_pad < 64) n_pad = 64;
    if (n_pad < nblk_pn * tn) n_pad = nblk_pn * tn;
    if (0 != ctx->bs_nb) n_pad = LIBXS_UP(n_pad, ctx->bs_nb); /* whole column blocks (OZAKI_BBLOCK=2) */
    if (m_pad < nblk_gm * tm) m_pad = nblk_gm * tm;

    /**
     * Residue planes are sized by the count the context may rise to, not by the one
     * in use: the plane stride is M_pad*K_pad either way, so a smaller count simply
     * leaves the upper planes unwritten and unread. That is what lets the modulus count
     * change between calls without reallocating, and it keeps the arena one size.
     */
    as_size = (size_t)nmoduli_max * m_pad * k_grp_pad * as_esz;
    bs_slot = (size_t)nmoduli_max * k_grp_pad * n_pad * bs_esz;
    bs_size = bs_slot * nslots;
    bs_used = (size_t)nmoduli_g * k_grp_pad * n_pad * bs_esz;
    expa_size = (size_t)nblk_gm * tm * sizeof(cl_int); /* pad to tile boundary */
    expb_slot = (size_t)nblk_pn * tn * sizeof(cl_int);
    expb_size = expb_slot * nslots;
    c_nbytes = (size_t)ldc * (size_t)N * elem_size;

    /**
     * Preprocessing cache: skip when K-grouping is active or a/b/c are device
     * pointers. Caching B excludes panelling (see cacheable_b), so the two
     * never both apply and no masking is needed here.
     */
    if (0 != cache_ok) {
      libxstream_ozaki_cache_check(ctx, a, b, M, N, K, lda, ldb, ta, tb, as_size, bs_size, expa_size, expb_size, &d_as, &d_bs, &d_expa_g,
        &d_expb_g, &cache_hit_a, &cache_hit_b, 0 != grade_on ? grade_a : NULL, 0 != grade_on ? grade_b : NULL);
    }
    /**
     * Claim the scratch arena for this call, sized to what this call carves and not to the
     * upper bound libxstream_ozaki_scratch_size reports: a cache hit removes an operand upload
     * and panelling shrinks the residue planes.
     *
     * The residue planes of the operands are carved too, but only where caching them is not
     * requested: a cached plane outlives the call, which is the one thing an arena reset per
     * call cannot express. They are the largest pieces of the call (nmoduli bytes per operand
     * element), so leaving them to per-call allocation would keep most of the churn.
     */
    { size_t need = 0;
      if (0 == dev) { /* a/b/c are host matrices, hence staged on the device */
        need += LIBXS_UP2(c_nbytes, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
        if (0 == cache_hit_a) need += LIBXS_UP2((size_t)lda * (ta ? (size_t)M : (size_t)K) * elem_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
        if (0 == cache_hit_b) need += LIBXS_UP2((size_t)ldb * (tb ? (size_t)K : (size_t)N) * elem_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      }
      if (0 == cache_hit_a && 0 == cacheable_a) {
        need += LIBXS_UP2(as_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN) + LIBXS_UP2(expa_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      }
      if (0 == cache_hit_b && 0 == cacheable_b) {
        need += LIBXS_UP2(bs_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN) + LIBXS_UP2(expb_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      }
      need += LIBXS_UP2((size_t)nmoduli_max * nblk_gm * tm * nblk_pn * tn * res_esz, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      if (0 != ctx->tzdetect) need += LIBXS_UP2(2 * sizeof(cl_int), LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      if (1 < ctx->certify) need += LIBXS_UP2(2 * sizeof(cl_int), LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      if (0 != grade_built) need += LIBXS_UP2(sizeof(grade_a) + sizeof(grade_b) + sizeof(cl_int), LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
      /* the certificate's own GEMM carves from the arena its caller holds (dev=3), if any */
      if (3 == dev) {
        claimed = 1;
        ctx->scratch.pending += need;
      }
      else if (0 != need) claimed = libxstream_ozaki_scratch_claim(ctx, need);
    }

    /**
     * A plane that will be handed to the cache must not come from the arena:
     * passing claimed=0 for a cacheable side selects the allocator that can
     * outlive the call, which is what libxstream_ozaki_cache_update takes ownership of. The
     * small buffers come first, which an int indexes and the runtime zeroes, then C and the
     * operands (an int), then the planes a long indexes, each within its reach.
     */
    { const size_t r_int = libxstream_ozaki_scratch_reach(ctx, sizeof(cl_int), 1);
      if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
        result = libxstream_ozaki_scratch_alloc(ctx, cacheable_a ? 0 : claimed, &d_expa_g, expa_size, 0, r_int);
      }
      if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
        result = libxstream_ozaki_scratch_alloc(ctx, cacheable_b ? 0 : claimed, &d_expb_g, expb_size, 0, r_int);
      }
      /* Two counters: the trimmable low bits of A and of B, minimised over the operand. */
      if (EXIT_SUCCESS == result && 0 != ctx->tzdetect) {
        result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_tz, 2 * sizeof(cl_int), 0, r_int);
        if (EXIT_SUCCESS == result) result = libxstream_mem_zero(d_tz, 0, 2 * sizeof(cl_int), stream);
      }
      /* The certificates of A and of B's panel: the kernels take them whenever built for them. */
      if (EXIT_SUCCESS == result && 1 < ctx->certify) {
        result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_cert, 2 * sizeof(cl_int), 0, r_int);
      }
      /* The certificate: statistics of A and of B's panel, the per-element answer, a decision per panel. */
      if (EXIT_SUCCESS == result && 0 != grade_built) {
        result = libxstream_ozaki_scratch_alloc(
          ctx, claimed, &d_grade, sizeof(grade_a) + sizeof(grade_b) + 3 * sizeof(cl_int), 0, r_int);
        if (EXIT_SUCCESS == result && 0 != grade_on) {
          npairs_pj = (int*)malloc(sizeof(int) * npanels);
          if (NULL == npairs_pj) result = EXIT_FAILURE;
        }
      }
    }
    /* cached sides need no allocation, and dev != 0 means device operands already */
    if (0 != dev) {
      LIBXS_UNION_ASSIGN(void*, d_ag, const void*, a);
      LIBXS_UNION_ASSIGN(void*, d_bg, const void*, b);
      d_cg = c;
    }
    else {
      const size_t r_src = libxstream_ozaki_scratch_reach(ctx, elem_size, 0);
      if (EXIT_SUCCESS == result) result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_cg, c_nbytes, 1 /*atomics*/, r_src);
      if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
        result = libxstream_ozaki_scratch_alloc(
          ctx, claimed, &d_ag, (size_t)lda * (ta ? (size_t)M : (size_t)K) * elem_size, 0, r_src);
      }
      if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
        result = libxstream_ozaki_scratch_alloc(
          ctx, claimed, &d_bg, (size_t)ldb * (tb ? (size_t)K : (size_t)N) * elem_size, 0, r_src);
      }
    }
    /* the planes are zeroed where the preprocessing leaves padding alone (see the fills below) */
    if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
      result = libxstream_ozaki_scratch_alloc(ctx, cacheable_a ? 0 : claimed, &d_as, as_size, 0,
        libxstream_ozaki_scratch_reach(ctx, 0, m_pad > M));
    }
    if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
      result = libxstream_ozaki_scratch_alloc(ctx, cacheable_b ? 0 : claimed, &d_bs, bs_size, 0,
        libxstream_ozaki_scratch_reach(ctx, 0, n_pad > n_panel || 0 != N % n_panel));
    }
    /**
     * Residue planes for the reconstruction: one byte per modulus and per
     * output of the tile grid (two with moduli of 9 bits), which the GEMM writes and
     * gemm_crt_reduce reads.
     * Padded to whole tiles so every work-item stores unconditionally, and sized
     * per panel because the reduce kernel derives the plane stride from the extent
     * it is launched with. Never cached: it is scratch between two kernels.
     */
    if (EXIT_SUCCESS == result) {
      result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_res,
        (size_t)nmoduli_max * nblk_gm * tm * nblk_pn * tn * res_esz, 0, 0 /*reach*/);
    }

    /**
     * C is uploaded only when beta != 0, since the kernel does not read it otherwise. B is
     * uploaded per panel inside the loop when its columns are contiguous (b_panel_h2d), so each
     * upload overlaps the previous panel's GEMM instead of stalling panel 0 behind all of B.
     * With transb a panel is a row block of a K-column matrix, i.e. strided, which one linear
     * copy cannot express, so it is uploaded whole up front in that case.
     */
    if (0 == dev) {
      if (EXIT_SUCCESS == result && 0 == cache_hit_a) {
        result = libxstream_mem_copy_h2d(a, d_ag, (size_t)lda * (ta ? (size_t)M : (size_t)K) * elem_size, stream_a);
      }
      if (EXIT_SUCCESS == result && 0 == cache_hit_b && 0 == b_panel_h2d) {
        result = libxstream_mem_copy_h2d(b, d_bg, (size_t)ldb * (tb ? (size_t)K : (size_t)N) * elem_size, stream_b);
      }
      if (EXIT_SUCCESS == result && 0.0 != beta) {
        result = libxstream_mem_copy_h2d(c, d_cg, c_nbytes, stream);
      }
    }

    if (EXIT_SUCCESS == result && 1.0 != beta && 0.0 != beta) {
      result = libxstream_ozaki_enqueue_scale_beta(ctx, stream, ctx->kern_crt_scale_beta, d_cg, M, N, ldc, beta);
    }
    first_tile = (0.0 == beta) ? 1 : 0;

    for (pass = 0; kg < n_kgroups && EXIT_SUCCESS == result && 0 == decline; ++pass) {
      int wa, wb, wa_prev = -1, wb_prev = -1, a_again, b_again;
      const int kb_grp = kg * k_grp_size;
      const int K_len = ((K - kb_grp) < k_grp_size) ? (K - kb_grp) : k_grp_size;
      int k_pad = LIBXS_UP(K_len, ku_bk);
      const size_t a_off = ta ? ((size_t)kb_grp * elem_size) : ((size_t)kb_grp * lda * elem_size);
      const size_t b_off = tb ? ((size_t)kb_grp * ldb * elem_size) : ((size_t)kb_grp * elem_size);
      int nmoduli = nmoduli_g; /* certified by K_len or per panel, else as configured */
      cl_int cert_a = -1; /* none until read */
      int pj, kc, nchunks;
      if (k_pad < 64) k_pad = 64;
      libxstream_ozaki_window_pair(pair, &wa, &wb);
      if (0 < pair) libxstream_ozaki_window_pair(pair - 1, &wa_prev, &wb_prev);
      /* A K-group starts with one pass per panel, but for panels the device's BLAS completed. */
      if (0 != grade_on && 0 == pair) {
        for (pj = 0; pj < npanels; ++pj) {
          if (0 == pass || 0 != npairs_pj[pj]) npairs_pj[pj] = 1;
        }
      }
      /* A window still in place is not preprocessed again, B's only where one panel holds it. */
      a_again = (wa == wa_prev);
      b_again = (wb == wb_prev && 1 == npanels);
      /* The last chunk also takes the remainder, so every chunk is at least kc long. */
      kc = (0 != k_chunk && k_chunk < k_pad) ? k_chunk : k_pad;
      nchunks = k_pad / kc;
      /* The configured count covers K up to OZAKI_MAXK, the group needs what K_len certifies. */
      if (1 == ctx->certify && 0 == ctx->use_bf16 && 0 == ctx->wgmma) {
        nmoduli = libxstream_ozaki_crt_certified(ctx, -1, -1, K_len, crt_var->trunc, nmoduli_g);
      }

      /**
       * Ensure previous GEMM finished before helper streams zero/preprocess.
       * When dev != 0, a/b are device buffers produced by the caller on
       * stream (e.g. the 3M construct kernels), so the very first group must
       * wait too: the preprocess kernels below read them from stream_a and
       * stream_b, for which nothing else establishes the dependency.
       */
      if (pass > 0 || 0 != dev) {
        if (EXIT_SUCCESS == result) result = libxstream_event_record(evt_prep_a, stream);
        if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream_a, evt_prep_a);
        if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream_b, evt_prep_a);
      }

      /**
       * Prologue: zero and preprocess A once for the whole K-group.
       *
       * The residue planes only need zeroing where preprocess_a leaves them alone, which is the
       * row padding: it writes every byte of every plane for rows below M, padding columns
       * included. Where M is already a tile multiple there is no padding and the memset is pure
       * cost on the critical path, which no per-kernel accounting shows because a fill is not a
       * kernel. Only the exponents always need it, being written for rows below M while the
       * epilogue reads the whole tile.
       */
      if (EXIT_SUCCESS == result && 0 == cache_hit_a && 0 == a_again) {
        result = libxstream_mem_zero(d_expa_g, 0, expa_size, stream_a);
        if (EXIT_SUCCESS == result && m_pad > M) result = libxstream_mem_zero(d_as, 0, as_size, stream_a);
        if (EXIT_SUCCESS == result && NULL != d_cert) result = libxstream_mem_zero(d_cert, 0, sizeof(cl_int), stream_a);
        if (EXIT_SUCCESS == result && NULL != d_grade && 0 == pair) {
          result = libxstream_mem_zero(d_grade, 0, sizeof(grade_a), stream_a);
        }
        if (EXIT_SUCCESS == result) {
          result = libxstream_ozaki_enqueue_preprocess(ctx, stream_a, crt_var->kern_preprocess_a, (char*)d_ag + a_off, d_as, d_expa_g,
            sizeof(cl_int), M, K_len, lda, ta, k_pad, m_pad, kc, bm_pre, bk_pre, d_tz, d_cert, d_grade, 1 /*kmajor*/, wa);
        }
        /* Read behind the work and only waited for once the first GEMM is enqueued. */
        if (EXIT_SUCCESS == result && NULL != d_grade && 0 == pair) {
          result = libxstream_mem_copy_d2h(d_grade, grade_a, sizeof(grade_a), stream_a);
        }
      }
      if (EXIT_SUCCESS == result) result = libxstream_event_record(evt_prep_a, stream_a);
      if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream, evt_prep_a);

      /**
       * Panel loop over N. Steady state overlaps three things: panel pj+1's
       * B preprocessing on stream_b, panel pj's GEMM on stream, and panel
       * pj-1's C download on stream_a. The slot events are what decouple them:
       * a panel reusing slot s waits only on the GEMM that consumed slot s
       * (LIBXSTREAM_OZAKI_NSLOTS panels back), not on the immediately preceding one.
       */
      for (pj = 0; pj < npanels && EXIT_SUCCESS == result && 0 == decline; ++pj) {
        const int nb = pj * n_panel;
        const int N_len = ((N - nb) < n_panel) ? (N - nb) : n_panel;
        const int slot = (1 < nslots) ? (pj % nslots) : 0;
        void *const d_bs_s = (char*)d_bs + (size_t)slot * bs_slot;
        void *const d_expb_s = (char*)d_expb_g + (size_t)slot * expb_slot;
        /* B column block: N-major operand, so the panel offset depends on tb. */
        const size_t bp_off = tb ? ((size_t)nb * elem_size) : ((size_t)nb * ldb * elem_size);
        /* C column block: column-major, always ldc-strided. */
        const size_t cp_off = (size_t)nb * ldc * elem_size;
        int panel_done;

        /* A panel the certificate wants fewer windows for, or the device's BLAS completed. */
        if (0 != grade_on && pair >= npairs_pj[pj]) continue;

        /**
         * Reuse of this slot must wait for the GEMM that last read it. With
         * nslots slots that GEMM is nslots panels back, so the wait is a no-op
         * until the pipeline is full - which is precisely the overlap.
         */
        if (pj >= nslots && EXIT_SUCCESS == result) {
          result = libxstream_stream_wait_event(stream_b, ctx->evt_slot[slot]);
        }

        /**
         * Upload this panel's B columns. Contiguous for the whole K extent, so
         * one copy covers the panel: column nb starts at nb*ldb and the panel
         * spans N_len columns. Enqueued on stream_b ahead of the preprocess
         * that consumes it, hence overlapped with the previous panel's GEMM.
         * A later pair of windows finds the panel already uploaded.
         */
        if (EXIT_SUCCESS == result && 0 != b_panel_h2d && 0 == pair) {
          result = libxstream_mem_copy_h2d((const char*)b + bp_off, (char*)d_bg + bp_off,
            (size_t)ldb * N_len * elem_size, stream_b);
        }

        /**
         * Zero and preprocess this panel's B slice into its slot. cache_hit_b
         * implies a single panel spanning all of B (panelling and a cached B
         * are mutually exclusive), so the hit skips the work as before.
         *
         * As on the A side, the slice needs zeroing only where preprocess_b leaves
         * it alone: every layout stores all K_pad rows of every column below N_len,
         * so only the column padding is untouched.
         */
        if (EXIT_SUCCESS == result && 0 == cache_hit_b && 0 == b_again) {
          result = libxstream_mem_zero(d_expb_s, 0, expb_slot, stream_b);
          if (EXIT_SUCCESS == result && n_pad > N_len) {
            result = libxstream_mem_zero(d_bs_s, 0, bs_used, stream_b);
          }
          if (EXIT_SUCCESS == result && NULL != d_cert) {
            result = libxstream_mem_zero(d_cert, sizeof(cl_int), sizeof(cl_int), stream_b);
          }
          if (EXIT_SUCCESS == result && NULL != d_grade && 0 == pair) {
            result = libxstream_mem_zero(d_grade, sizeof(grade_a), sizeof(grade_b), stream_b);
          }
          if (EXIT_SUCCESS == result) {
            result = libxstream_ozaki_enqueue_preprocess(ctx, stream_b, crt_var->kern_preprocess_b, (char*)d_bg + b_off + bp_off, d_bs_s,
              d_expb_s, sizeof(cl_int), N_len, K_len, ldb, tb, k_pad, n_pad, kc, bn_pre, bk_pre,
              (NULL != d_tz) ? ((char*)d_tz + sizeof(cl_int)) : NULL,
              (NULL != d_cert) ? ((char*)d_cert + sizeof(cl_int)) : NULL,
              (NULL != d_grade) ? ((char*)d_grade + sizeof(grade_a)) : NULL, 0 /*kmajor*/, wb);
          }
          if (EXIT_SUCCESS == result && NULL != d_grade && 0 == pair) {
            result = libxstream_mem_copy_d2h((char*)d_grade + sizeof(grade_a), grade_b, sizeof(grade_b), stream_b);
          }
        }
        if (EXIT_SUCCESS == result) result = libxstream_event_record(evt_prep_b, stream_b);
        if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream, evt_prep_b);

        /**
         * Certified modulus count per panel, since panels are disjoint columns of C. The host
         * waits for the preprocessing this panel's GEMM waits for anyway, A's once per K-group,
         * while the previous panel's GEMM keeps the device busy. A cached operand has no
         * certificate (its width bounds it); not for the bf16 carrier or wgmma.
         */
        if (EXIT_SUCCESS == result && NULL != d_cert && 0 == ctx->use_bf16 && 0 == ctx->wgmma) {
          cl_int cert_b = -1;
          if (0 == pj && 0 == cache_hit_a) {
            result = libxstream_mem_copy_d2h(d_cert, &cert_a, sizeof(cert_a), stream_a);
            if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream_a);
          }
          if (EXIT_SUCCESS == result && 0 == cache_hit_b) {
            result = libxstream_mem_copy_d2h((char*)d_cert + sizeof(cl_int), &cert_b, sizeof(cert_b), stream_b);
            if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream_b);
          }
          if (EXIT_SUCCESS == result) {
            nmoduli = libxstream_ozaki_crt_certified(ctx, cert_a, cert_b, K_len, crt_var->trunc, nmoduli_g);
          }
        }

        /**
         * GEMM for this panel. The kernel sees a standalone M x N_len problem:
         * C is offset to the panel's first column, and the exponent/slice
         * buffers are the panel's own, so no index translation is needed.
         * Bounds checking follows N_len, the extent this launch actually spans.
         *
         * One launch per K-chunk, each over its chunk's block of the residue planes (the
         * preprocessing's NMODULI planes per chunk), adding to the residues the previous
         * chunk stored; the reconstruction follows the last.
         */
        if (EXIT_SUCCESS == result) {
          const int bounds = (0 != M % tm || 0 != N_len % tn);
          const libxstream_ozaki_crt_kernel_set_t* const kset = libxstream_ozaki_get_crt_kernel(ctx, bounds, tm, tn, rt0.m, rtn_g,
            nmoduli, ctx->crt_trunc);
          int ck;
          if (NULL == kset) result = EXIT_FAILURE;
          for (ck = 0; ck < nchunks && EXIT_SUCCESS == result; ++ck) {
            const int k0 = ck * kc, kcc = (ck + 1 < nchunks) ? kc : (k_pad - k0);
            void *const d_as_c = (char*)d_as + (size_t)k0 * m_pad * nmoduli_g * as_esz;
            void *const d_bs_c = (char*)d_bs_s + (size_t)k0 * n_pad * nmoduli_g * bs_esz;
            result = libxstream_ozaki_launch_fused(ctx, stream, kset->kern_fused, kset->kern_reduce,
              d_as_c, d_bs_c, d_expa_g, d_expb_s, sizeof(cl_int), (char*)d_cg + cp_off, d_res,
              M, N_len, kcc, n_pad, ldc, m_pad, tm, tn, ntm, ntn, alpha, first_tile,
              ctx->use_double, (ck + 1 == nchunks) /*reduce*/, (0 < ck) /*racc*/,
              libxstream_ozaki_crt_ngroups(ctx, kset, M, N_len, tm, tn));
          }
        }
        /* Release the slot for a later panel, and gate this panel's D2H. */
        if (EXIT_SUCCESS == result) result = libxstream_event_record(ctx->evt_slot[slot], stream);

        /**
         * Accuracy certificate of this K-group and panel, decided with its first GEMM already
         * enqueued: the statistics were read behind the preprocessing, which finished before
         * that GEMM could start, so the wait costs the device nothing. Only what fails pays: a
         * certificate per element (from the operands on the device, which the host waits for),
         * more windows (additional passes into C), else the device's BLAS recomputes the panel
         * over all of K (from host C, which this panel has not overwritten yet), else the call
         * declines to the host's native GEMM. Neither applies with beta and device operands,
         * nor after a panel overwrote host C with beta, which then takes the most windows.
         */
        if (EXIT_SUCCESS == result && 0 != grade_on && 0 == pair) {
          /* a plane handed to the cache holds window 0 */
          const int nwin_cert = (0 != cache_ok && (0 != cacheable_a || 0 != cacheable_b)) ? 1 : nwin_max;
          int nwin = 0;
          if (0 == pj && 0 == cache_hit_a) result = libxstream_stream_sync(stream_a);
          if (EXIT_SUCCESS == result && 0 == cache_hit_b) result = libxstream_stream_sync(stream_b);
          if (EXIT_SUCCESS == result) {
            nwin = libxstream_ozaki_grade(ctx, grade_a, grade_b, K_len, crt_var->trunc, grade_target, nwin_cert, n_kgroups);
            ++ctx->ngraded[0];
            if (0 < nwin) ++ctx->ngraded[1];
          }
          /* Per element where the statistics fail, from the operands still on the device. */
          if (EXIT_SUCCESS == result && 0 == nwin && NULL != d_ag && NULL != d_bg && 0 != ctx->grade_kind) {
            const char *const d_ak = (const char*)d_ag + a_off, *const d_bk = (const char*)d_bg + b_off + bp_off;
            void *const d_need = (char*)d_grade + sizeof(grade_a) + sizeof(grade_b);
            const int width = (ctx->use_double ? 53 : 24) - crt_var->trunc;
            nwin = -1;
            /* bordered operands, unless zero elements leave the stacked ones a lower count */
            if (2 < ctx->grade_kind) {
              int settled = 0;
              nwin = libxstream_ozaki_grade_mm(ctx, stream, claimed, d_ak, M, K_len, lda, ta, d_bk, N_len, ldb, tb, d_expa_g,
                d_expb_s, d_need, width, grade_target, nwin_cert, n_kgroups, &settled);
              if (0 == settled) nwin = -1;
            }
            if (0 > nwin && 1 < ctx->grade_kind) {
              nwin = libxstream_ozaki_grade_mm(ctx, stream, claimed, d_ak, M, K_len, lda, ta, d_bk, N_len, ldb, tb, d_expa_g,
                d_expb_s, d_need, width, grade_target, nwin_cert, n_kgroups, NULL);
            }
            if (0 > nwin) {
              nwin = libxstream_ozaki_grade_elem(ctx, stream, d_ak, M, K_len, lda, ta, d_bk, N_len, ldb, tb, d_expa_g,
                d_expb_s, d_need, width, grade_target, nwin_cert, n_kgroups);
            }
            if (0 < nwin) ++ctx->ngraded[2];
          }
          if (0 < nwin) {
            npairs_pj[pj] = nwin * (nwin + 1) / 2;
            if (ctx->nwin_peak < nwin) ctx->nwin_peak = nwin;
          }
          else if (EXIT_SUCCESS == result) {
            const int native_ok = (NULL != d_ag && NULL != d_bg && (0.0 == beta || 0 == dev));
            if (0 > devblas && 0 != native_ok) {
              const char *const name = libxstream_blas_query(stream);
              devblas = (NULL != name && 0 != strcmp("ozaki", name)) ? 1 : 0;
            }
            if (0 < devblas && 0 != native_ok) {
              if (0.0 != beta) {
                result = libxstream_mem_copy_h2d((const char*)c + cp_off, (char*)d_cg + cp_off,
                  (size_t)ldc * N_len * elem_size, stream);
              }
              if (EXIT_SUCCESS == result) {
                result = libxstream_blas_gemm(stream, 0 != ctx->use_double ? LIBXS_DATATYPE_F64 : LIBXS_DATATYPE_F32,
                  0 != ta ? 'T' : 'N', 0 != tb ? 'T' : 'N', M, N_len, K, alpha, d_ag, lda, (char*)d_bg + bp_off, ldb,
                  beta, (char*)d_cg + cp_off, ldc);
              }
              npairs_pj[pj] = 0;
              ++ctx->ngraded[3];
              if (0 > ctx->verbosity || 2 < ctx->verbosity) {
                fprintf(stderr, "INFO OZAKI: panel %d of %d computed by the device's BLAS (%s)\n", pj + 1, npanels,
                  EXIT_SUCCESS == result ? "done" : "failed");
              }
            }
            else if (0 == dev && (0 == nd2h || 0.0 == beta)) {
              decline = 1;
              ++ctx->ngraded[4];
            }
            else { /* the most windows, uncertified */
              npairs_pj[pj] = nwin_cert * (nwin_cert + 1) / 2;
              if (ctx->nwin_peak < nwin_cert) ctx->nwin_peak = nwin_cert;
              if (0 == ctx->ngraded[5] && 0 != ctx->verbosity) {
                fprintf(stderr, "WARN OZAKI: accuracy not certified (no device BLAS, C already updated)\n");
              }
              ++ctx->ngraded[5];
            }
          }
          if (0 == decline && npairs_g < npairs_pj[pj]) npairs_g = npairs_pj[pj];
        }

        /**
         * Download this panel's C block on stream_a so it overlaps the next
         * panel's GEMM. Only once complete: earlier K-groups and windows still have
         * pending accumulation into the same C columns.
         */
        panel_done = (0 != grade_on && 0 == npairs_pj[pj])
                  || (kg + 1 == n_kgroups && pair + 1 == (0 != grade_on ? npairs_pj[pj] : npairs_g));
        if (EXIT_SUCCESS == result && 0 == decline && 0 == dev && 1 < npanels && 0 != panel_done) {
          result = libxstream_event_record(ctx->evt_panel, stream);
          if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream_a, ctx->evt_panel);
          if (EXIT_SUCCESS == result) {
            result = libxstream_mem_copy_d2h((char*)d_cg + cp_off, (char*)c + cp_off, (size_t)ldc * N_len * elem_size, stream_a);
          }
          ++nd2h;
        }
      }
      first_tile = 0; /* subsequent groups and windows accumulate */
      if (npairs_g <= ++pair) { /* next K-group */
        pair = 0;
        npairs_g = npairs_fix;
        ++kg;
      }
    }

    /* cache a single K-group only, and never device operands (no valid cache key) */
    if (0 != cache_ok) {
      const int prev_owned = (0 != cache_hit_a || 0 != cache_hit_b);
      libxstream_ozaki_cache_update(ctx, 0 == decline ? result : EXIT_FAILURE, a, b, M, N, K, lda, ldb, ta, tb, as_size, bs_size,
        expa_size, expb_size, d_as, d_bs, d_expa_g, d_expb_g, prev_owned, &cache_hit_a, &cache_hit_b,
        0 != grade_on ? grade_a : NULL, 0 != grade_on ? grade_b : NULL);
    }

    /**
     * D2H result. Skip when dev != 0: result is already in caller's device
     * buffer. While panelling, each panel already downloaded its own column
     * block overlapped with the following panel's GEMM.
     */
    if (0 == dev && 1 >= npanels && 0 == decline) {
      if (EXIT_SUCCESS == result) result = libxstream_mem_copy_d2h(d_cg, c, c_nbytes, stream);
    }

    /**
     * Synchronize every stream that reads a buffer before it is released: the device pool's
     * deallocator synchronizes only when it grows, so a released buffer could be handed out
     * again while a transfer still reads it. The main stream reads d_cg (D2H), stream_a d_ag
     * (preprocessing) and the panelled C download, stream_b d_bg (preprocessing).
     */
    if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
    if (EXIT_SUCCESS == result && NULL != stream_a && (0 == cache_hit_a || 1 < npanels)) {
      result = libxstream_stream_sync(stream_a);
    }
    if (EXIT_SUCCESS == result && NULL != stream_b && 0 == cache_hit_b) {
      result = libxstream_stream_sync(stream_b);
    }

    if (0 == dev) {
      libxstream_ozaki_scratch_free(ctx, d_ag, 0);
      libxstream_ozaki_scratch_free(ctx, d_bg, 0);
      libxstream_ozaki_scratch_free(ctx, d_cg, 1 /*atomics*/);
    }
    /**
     * What the data's precision actually was. The kernels report the complement so a
     * zeroed buffer and atomic_max give a minimum (see OZAKI_TZ_BIAS in ozaki2.cl),
     * and a zero means nothing was reported at all. The truncation applies to both
     * operands alike, so the width that is lossless for the pair is the smaller of the
     * two, and the moduli only have to carry that width rather than the full one.
     */
    if (NULL != d_tz) {
      cl_int tz[2] = {0, 0};
      if (EXIT_SUCCESS == result) result = libxstream_mem_copy_d2h(d_tz, tz, sizeof(tz), stream);
      if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
      if (EXIT_SUCCESS == result && 2 > dev) { /* not of the certificate's own GEMM */
        const int sig = ctx->use_double ? 53 : 24;
        const int tza = (0 < tz[0]) ? LIBXS_MIN(LIBXSTREAM_OZAKI_TZ_BIAS_HOST - tz[0], sig - 1) : 0;
        const int tzb = (0 < tz[1]) ? LIBXS_MIN(LIBXSTREAM_OZAKI_TZ_BIAS_HOST - tz[1], sig - 1) : 0;
        const int uniform = LIBXS_MIN(tza, tzb);
        const int np_min = libxstream_ozaki_crt_moduli(sig - uniform, ctx->crt_lgk, ctx->mbits);
        fprintf(stderr, "INFO OZAKI: data carries %i of %i significand bits (spare A=%i B=%i)"
                        " -> %i moduli suffice, %i in use (OZAKI_TRIM=%i)\n",
          sig - uniform, sig, tza, tzb, np_min, ctx->nmoduli, ctx->nmoduli - np_min);
      }
      libxstream_ozaki_scratch_free(ctx, d_tz, 0);
    }
    libxstream_ozaki_scratch_free(ctx, d_res, 0); /* scratch, never cached */
    libxstream_ozaki_scratch_free(ctx, d_cert, 0);
    libxstream_ozaki_scratch_free(ctx, d_grade, 0);
    free(npairs_pj);
    /* Declined for accuracy once every stream is idle: the caller's native GEMM computes C. */
    if (EXIT_SUCCESS == result && 0 != decline) {
      ctx->native = "accuracy not certified";
      result = EXIT_FAILURE;
    }
    if (0 == cache_hit_a) { /* a carved plane is recognized and left to the arena */
      libxstream_ozaki_scratch_free(ctx, d_as, 0);
      libxstream_ozaki_scratch_free(ctx, d_expa_g, 0);
    }
    if (0 == cache_hit_b) {
      libxstream_ozaki_scratch_free(ctx, d_bs, 0);
      libxstream_ozaki_scratch_free(ctx, d_expb_g, 0);
    }
    libxstream_ozaki_scratch_release(ctx, 3 != dev ? claimed : 0); /* dev=3: the caller's */
    if (0 != cache_hit_a || 0 != cache_hit_b) {
      LIBXS_ATOMIC_SUB_FETCH(&ctx->cache.nusers, 1, LIBXS_ATOMIC_LOCKORDER);
    }
  }

  /* C was written: passed later as A or B, the cache would return its old operand */
  if (0 != ctx->cache.flags) {
    libxstream_ozaki_invalidate(ctx, c, c);
  }

  return result;
}


/**
 * Set a buffer argument as a (pointer, index) pair. Emitting both from one place
 * is what keeps them consistent: a call site that offsets the pointer but forgets
 * the index would read the panel from the wrong place, silently.
 *
 * With USM the offset travels in the pointer and the index is zero. Without USM
 * clSetKernelArg takes a cl_mem that cannot express an offset, so the pointer is
 * resolved to its registered base and the index carries the remainder - which is
 * what lets panelling work with neither USM nor sub-buffers. The kernel applies
 * base unconditionally, so the two cases share one code path on the device.
 *
 * wide selects a long index for the slice buffers, whose element count exceeds
 * INT_MAX at a large K_pad/N_pad (nmoduli * k_pad * n_pad), while the matrices
 * stay within int.
 */
static int libxstream_ozaki_set_ptr_base(cl_kernel kern, cl_int* i, const void* ptr, size_t elsize, int wide)
{
  libxstream_opencl_info_memptr_t info;
  size_t offset = 0;
  int result = EXIT_SUCCESS;
  void* nc;
  LIBXS_UNION_ASSIGN(void*, nc, const void*, ptr);
  if (NULL != ptr) {
    result = libxstream_opencl_info_devptr(&info, ptr, elsize, NULL /*amount*/, &offset);
    /* info.memory is the base under registration, or the pointer itself under USM */
    if (EXIT_SUCCESS == result) LIBXS_ASSIGN(&nc, &info.memory);
  }
  CL_CHECK(result, libxstream_opencl_set_kernel_ptr(kern, (*i)++, nc));
  if (0 == wide) {
    const cl_int base = (cl_int)offset;
    /* Refused rather than truncated: a truncated offset reads another buffer's data */
    if (EXIT_SUCCESS == result && (size_t)base != offset) {
      fprintf(stderr, "ERROR OZAKI: buffer offset %llu exceeds an int kernel index\n", (unsigned long long)offset);
      result = EXIT_FAILURE;
    }
    CL_CHECK(result, clSetKernelArg(kern, (*i)++, sizeof(cl_int), &base));
  }
  else {
    const cl_long base = (cl_long)offset;
    CL_CHECK(result, clSetKernelArg(kern, (*i)++, sizeof(cl_long), &base));
  }
  return result;
}


/**
 * kmajor selects the work-group shape: 0 maps the M/N extent to dim 0 (the layout-following
 * mapping), 1 puts K there so a sub-group's lanes walk the contiguous axis of the slice buffer.
 * Only preprocess_a_crt_dense wants the latter, and the shape is declared per kernel via
 * reqd_work_group_size, so the two must agree. A non-negative window is the exponent window of
 * A that kernel takes (LIBXSTREAM_OZAKI_WINDOWS), which the others do not have.
 */
static int libxstream_ozaki_enqueue_preprocess(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern, void* d_src, void* d_slices,
  void* d_exp, size_t expsize, int M, int K, int ld, int trans, int k_pad, int pad, int k_chunk, int bm_pre, int bk_pre,
  void* d_occ, void* d_cert, void* d_grade, int kmajor, int window)
{
  int result = EXIT_SUCCESS;
  size_t global[2], local[2];
  const int nblk_m_pre = LIBXS_UPDIV(M, bm_pre);
  if (0 == kmajor) {
    local[0] = bm_pre;
    local[1] = bk_pre;
    global[0] = (size_t)nblk_m_pre * bm_pre;
    global[1] = bk_pre; /* single WG in K: kernel loops internally */
  }
  else {
    local[0] = bk_pre;
    local[1] = bm_pre;
    global[0] = bk_pre; /* single WG in K: kernel loops internally */
    global[1] = (size_t)nblk_m_pre * bm_pre;
  }
  {
    const size_t elsize = ctx->use_double ? sizeof(double) : sizeof(float);
    cl_int i = 0;
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_src, elsize, 0 /*int*/);
    CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &M));
    CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &K));
    CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &ld));
    CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &trans));
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_slices, 1 /*char*/, 1 /*long*/);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_exp, expsize, 0 /*int*/);
    CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &k_pad));
    CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &pad));
    /* Scheme 2 only: the extent its residues are chunked by (k_pad for one chunk). */
    if (0 < k_chunk) CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &k_chunk));
    if (0 <= window) CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &window));
    if (NULL != d_occ) {
      if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_occ, sizeof(cl_int), 0 /*int*/);
    }
    if (NULL != d_cert) {
      if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_cert, sizeof(cl_int), 0 /*int*/);
    }
    if (NULL != d_grade) {
      if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_grade, sizeof(cl_int), 0 /*int*/);
    }
  }
  CL_CHECK(result, libxstream_opencl_launch(stream, kern, 2, NULL, global, local, 0, NULL, NULL));
  return result;
}


static int libxstream_ozaki_enqueue_scale_beta(
  libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern_scale, void* d_cg, int M, int N, int ldc, double beta)
{
  int result = EXIT_SUCCESS;
  size_t global_s[2], local_s[2];
  local_s[0] = (size_t)ctx->bm_pre;
  local_s[1] = 1;
  global_s[0] = (size_t)LIBXS_UP(M, ctx->bm_pre);
  global_s[1] = (size_t)N;
  {
    const size_t elsize = ctx->use_double ? sizeof(double) : sizeof(float);
    cl_int i = 0;
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_scale, &i, d_cg, elsize, 0 /*int*/);
    CL_CHECK(result, clSetKernelArg(kern_scale, i++, sizeof(int), &M));
    CL_CHECK(result, clSetKernelArg(kern_scale, i++, sizeof(int), &N));
    CL_CHECK(result, clSetKernelArg(kern_scale, i++, sizeof(int), &ldc));
    if (ctx->use_double) {
      double dbeta = beta;
      CL_CHECK(result, clSetKernelArg(kern_scale, i++, sizeof(double), &dbeta));
    }
    else {
      float fbeta = (float)beta;
      CL_CHECK(result, clSetKernelArg(kern_scale, i++, sizeof(float), &fbeta));
    }
  }
  CL_CHECK(result, libxstream_opencl_launch(stream, kern_scale, 2, NULL, global_s, local_s, 0, NULL, NULL));
  return result;
}


/**
 * Per-element accuracy certificate (grade_elem in ozaki2.cl) of one K-group and panel, asked
 * once the statistics of rows and columns certified no window count: the fewest windows, at most
 * nmax, with which every output meets the target, 1 where no output has a product of two nonzero
 * factors (one window is exact then), else 0, also where the kernel is unavailable or K is past
 * its margins. d_expa and d_expb hold window 0, d_out one int. The wait for the answer idles the
 * device, which only data that failed the statistics pay.
 */
static int libxstream_ozaki_grade_elem(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, const void* d_a, int M, int K,
  int lda, int ta, const void* d_b, int N, int ldb, int tb, const void* d_expa, const void* d_expb, void* d_out, int width,
  double target, int nmax, int ngroups)
{
  cl_kernel kern = NULL;
  int result = 0;
  if (0 < K && K <= LIBXSTREAM_OZAKI_GRADE_KMAX && 0 < nmax) kern = libxstream_ozaki_grade_kernel(ctx, 0);
  if (NULL != kern) {
    const size_t elsize = ctx->use_double ? sizeof(double) : sizeof(float);
    const double margin = ldexp((double)K + 9, -23); /* float rounding over K terms, see the kernel */
    /* rounded down (target past 2^20 means nothing in single precision) and up as each needs */
    const float ftarget = (float)(LIBXS_MIN(target, ldexp(1.0, 20)) * (1.0 - ldexp(1.0, -20)));
    const float rstep = (float)(2 * ngroups), grow = (float)(1.0 + margin), shrink = (float)(1.0 - margin);
    size_t global[2], local[2];
    cl_int need = 0, i = 0;
    int status = libxstream_mem_zero(d_out, 0, sizeof(cl_int), stream);
    local[0] = local[1] = LIBXSTREAM_OZAKI_GRADE_TB;
    global[0] = (size_t)LIBXS_UP(M, LIBXSTREAM_OZAKI_GRADE_TB);
    global[1] = (size_t)LIBXS_UP(N, LIBXSTREAM_OZAKI_GRADE_TB);
    if (EXIT_SUCCESS == status) status = libxstream_ozaki_set_ptr_base(kern, &i, d_a, elsize, 0 /*int*/);
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &M));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &K));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &lda));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &ta));
    if (EXIT_SUCCESS == status) status = libxstream_ozaki_set_ptr_base(kern, &i, d_b, elsize, 0 /*int*/);
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &N));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &ldb));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &tb));
    if (EXIT_SUCCESS == status) status = libxstream_ozaki_set_ptr_base(kern, &i, d_expa, sizeof(cl_int), 0 /*int*/);
    if (EXIT_SUCCESS == status) status = libxstream_ozaki_set_ptr_base(kern, &i, d_expb, sizeof(cl_int), 0 /*int*/);
    if (EXIT_SUCCESS == status) status = libxstream_ozaki_set_ptr_base(kern, &i, d_out, sizeof(cl_int), 0 /*int*/);
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &width));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(int), &nmax));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(float), &ftarget));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(float), &rstep));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(float), &grow));
    CL_CHECK(status, clSetKernelArg(kern, i++, sizeof(float), &shrink));
    CL_CHECK(status, libxstream_opencl_launch(stream, kern, 2, NULL, global, local, 0, NULL, NULL));
    if (EXIT_SUCCESS == status) status = libxstream_mem_copy_d2h(d_out, &need, sizeof(need), stream);
    if (EXIT_SUCCESS == status) status = libxstream_stream_sync(stream);
    if (EXIT_SUCCESS == status) result = (0 == need) ? 1 : (need <= nmax ? need : 0);
    if (0 > ctx->verbosity || 2 < ctx->verbosity) {
      fprintf(stderr, "INFO OZAKI: per-element certificate (K=%d) -> %s%d window%s\n", K,
        0 != result ? "" : "none up to ", 0 != result ? result : nmax, 1 != (0 != result ? result : nmax) ? "s" : "");
    }
  }
  return result;
}


/* Stacks or borders op(X) (R x K) for libxstream_ozaki_grade_mm, see grade_stack in ozaki2.cl. */
static int libxstream_ozaki_grade_stack(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern,
  const void* d_x, int R, int K, int ldx, int vrow, const void* d_exp, void* d_y, int sv, int sk, void* d_zero, int border)
{
  const size_t elsize = ctx->use_double ? sizeof(double) : sizeof(float);
  size_t global[2], local[2];
  cl_int i = 0;
  int result = libxstream_ozaki_set_ptr_base(kern, &i, d_x, elsize, 0 /*int*/);
  local[0] = local[1] = LIBXSTREAM_OZAKI_GRADE_TB;
  global[0] = (size_t)LIBXS_UP(0 != vrow ? K : R, LIBXSTREAM_OZAKI_GRADE_TB);
  global[1] = (size_t)LIBXS_UP(0 != vrow ? R : K, LIBXSTREAM_OZAKI_GRADE_TB);
  CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &R));
  CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &K));
  CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &ldx));
  CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &vrow));
  if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_exp, sizeof(cl_int), 0 /*int*/);
  if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_y, elsize, 0 /*int*/);
  CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &sv));
  CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &sk));
  if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &i, d_zero, sizeof(cl_int), 0 /*int*/);
  CL_CHECK(result, clSetKernelArg(kern, i++, sizeof(int), &border));
  CL_CHECK(result, libxstream_opencl_launch(stream, kern, 2, NULL, global, local, 0, NULL, NULL));
  return result;
}


/**
 * Per-element accuracy certificate on the matrix engines (LIBXSTREAM_OZAKI_GRADE_ELEM=2), with
 * the answer of libxstream_ozaki_grade_elem: grade_stack forms [|A|; F_A] (2M x K) and
 * [|B|, F_B] (K x 2N) in units of the alignments, their product through this context (dev=2,
 * or 3 to carve from the arena the caller holds: Scheme 2, one window, no certificate of its
 * own) holds P, S and N of every output in four blocks, and grade_check decides. The margin
 * covers the product's reconstruction, which is exact on the integers but for a rounding per
 * K-chunk and the final one. Negative where the kernels, the buffers, or the GEMM are
 * unavailable, which leaves the answer to grade_elem.
 *
 * With settled (LIBXSTREAM_OZAKI_GRADE_ELEM=3), a row and a column of ones border |A| and |B|
 * instead: the product, (M + 1) x (N + 1) and hence about the GEMM it certifies, holds P and
 * the sums of rows and columns, which are S where no element is zero, with K as N. With zero
 * elements they are bounds from above, and the answer may ask for more windows than the
 * stacked operands would: settled reports whether it cannot, which the count of the zero
 * elements decides. d_out holds three integers.
 */
static int libxstream_ozaki_grade_mm(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, int claimed, const void* d_a,
  int M, int K, int lda, int ta, const void* d_b, int N, int ldb, int tb, const void* d_expa, const void* d_expb, void* d_out,
  int width, double target, int nmax, int ngroups, int* settled)
{
  cl_kernel kstack = NULL, kcheck = NULL;
  int result = -1;
  if (0 < K && K <= LIBXSTREAM_OZAKI_GRADE_KMAX && 0 < nmax) {
    kstack = libxstream_ozaki_grade_kernel(ctx, 1);
    kcheck = libxstream_ozaki_grade_kernel(ctx, 2);
  }
  if (NULL != kstack && NULL != kcheck) {
    const size_t elsize = ctx->use_double ? sizeof(double) : sizeof(float);
    const int border = (NULL != settled) ? 1 : 0;
    const int m2 = (0 != border) ? (M + 1) : (2 * M), n2 = (0 != border) ? (N + 1) : (2 * N);
    const double margin = ldexp((double)K + 1024, ctx->use_double ? -53 : -24) + ldexp(1.0, -20);
    const float ftarget = (float)(LIBXS_MIN(target, ldexp(1.0, 20)) * (1.0 - ldexp(1.0, -20)));
    const float rstep = (float)(2 * ngroups), grow = (float)(1.0 + margin), shrink = (float)(1.0 - margin);
    const float tail = (float)ldexp(1.0, -width);
    void *d_ys = NULL, *d_zs = NULL, *d_cs = NULL;
    size_t global[2], local[2];
    cl_int need[3] = {0, 0, 0}, i = 0;
    int unsettled = 0;
    const size_t nys = (size_t)m2 * K * elsize, nzs = (size_t)K * n2 * elsize, ncs = (size_t)m2 * n2 * elsize;
    int status;
    /* carved from the arena the caller holds, if any, as is what its own GEMM needs (dev=3) */
    if (0 != claimed) {
      ctx->scratch.pending += LIBXS_UP2(nys, LIBXSTREAM_OZAKI_SCRATCH_ALIGN) + LIBXS_UP2(nzs, LIBXSTREAM_OZAKI_SCRATCH_ALIGN)
                            + LIBXS_UP2(ncs, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
    }
    status = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_ys, nys, 0, libxstream_ozaki_scratch_reach(ctx, elsize, 0));
    if (EXIT_SUCCESS == status) {
      status = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_zs, nzs, 0, libxstream_ozaki_scratch_reach(ctx, elsize, 0));
    }
    if (EXIT_SUCCESS == status) {
      status = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_cs, ncs, 0, libxstream_ozaki_scratch_reach(ctx, elsize, 0));
    }
    if (EXIT_SUCCESS == status) status = libxstream_mem_zero(d_out, 0, sizeof(need), stream);
    if (EXIT_SUCCESS == status) {
      status = libxstream_ozaki_grade_stack(ctx, stream, kstack, d_a, M, K, lda, ta, d_expa, d_ys, 1, m2,
        (char*)d_out + sizeof(cl_int), border);
    }
    if (EXIT_SUCCESS == status) {
      status = libxstream_ozaki_grade_stack(ctx, stream, kstack, d_b, N, K, ldb, 0 == tb ? 1 : 0, d_expb, d_zs, K, 1,
        (char*)d_out + sizeof(cl_int), border);
    }
    if (EXIT_SUCCESS == status) {
      status = libxstream_ozaki_enqueue(ctx, stream, 'N', 'N', m2, n2, K, 1.0, d_ys, m2, d_zs, K, 0.0, d_cs, m2,
        0 != claimed ? 3 : 2);
    }
    local[0] = local[1] = LIBXSTREAM_OZAKI_GRADE_TB;
    global[0] = (size_t)LIBXS_UP(M, LIBXSTREAM_OZAKI_GRADE_TB);
    global[1] = (size_t)LIBXS_UP(N, LIBXSTREAM_OZAKI_GRADE_TB);
    if (EXIT_SUCCESS == status) status = libxstream_ozaki_set_ptr_base(kcheck, &i, d_cs, elsize, 0 /*int*/);
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(int), &M));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(int), &N));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(int), &m2));
    if (EXIT_SUCCESS == status) status = libxstream_ozaki_set_ptr_base(kcheck, &i, d_out, sizeof(cl_int), 0 /*int*/);
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(int), &width));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(int), &nmax));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(float), &ftarget));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(float), &rstep));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(float), &grow));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(float), &shrink));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(float), &tail));
    CL_CHECK(status, clSetKernelArg(kcheck, i++, sizeof(int), &border));
    CL_CHECK(status, libxstream_opencl_launch(stream, kcheck, 2, NULL, global, local, 0, NULL, NULL));
    if (EXIT_SUCCESS == status) status = libxstream_mem_copy_d2h(d_out, need, sizeof(need), stream);
    /* the buffers are released once nothing reads them, also where a step failed */
    if (EXIT_SUCCESS == libxstream_stream_sync(stream) && EXIT_SUCCESS == status) {
      result = (0 == need[0]) ? 1 : (need[0] <= nmax ? need[0] : 0);
      /* the stacked operands may ask for fewer windows */
      if (0 != border) unsettled = (result != ((0 == need[2]) ? 1 : (need[2] <= nmax ? need[2] : 0)));
      if (NULL != settled) *settled = (0 == unsettled);
    }
    libxstream_ozaki_scratch_free(ctx, d_ys, 0);
    libxstream_ozaki_scratch_free(ctx, d_zs, 0);
    libxstream_ozaki_scratch_free(ctx, d_cs, 0);
    if ((0 > ctx->verbosity || 2 < ctx->verbosity) && 0 > result) {
      fprintf(stderr, "INFO OZAKI: per-element certificate by %sGEMM (K=%d) -> failed\n", 0 != border ? "bordered " : "", K);
    }
    else if (0 > ctx->verbosity || 2 < ctx->verbosity) {
      fprintf(stderr, "INFO OZAKI: per-element certificate by %sGEMM (K=%d) -> %s%d window%s%s\n",
        0 != border ? "bordered " : "", K, 0 != result ? "" : "none up to ", 0 != result ? result : nmax,
        1 != (0 != result ? result : nmax) ? "s" : "", 0 != unsettled ? ", not settled" : "");
    }
  }
  return result;
}


static cl_kernel libxstream_ozaki_get_fused_kernel(libxstream_ozaki_t* ctx, int cutoff, int bounds, int tm, int tn, int rtm, int rtn)
{
  libxstream_ozaki_kernel_key_t key;
  libxstream_ozaki_kernel_set_t* kset;
  memset(&key, 0, sizeof(key));
  key.cutoff = cutoff;
  key.bounds = bounds;
  key.tm = tm;
  key.tn = tn;
  key.rtm = rtm;
  key.rtn = rtn;
  kset = (libxstream_ozaki_kernel_set_t*)libxs_registry_get(ctx->kernel_registry, &key,
    sizeof(key), libxs_registry_lock(ctx->kernel_registry));
  if (NULL == kset || NULL == kset->kern_fused) {
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, &ctx->kernel_lock);
    kset = (libxstream_ozaki_kernel_set_t*)libxs_registry_get(ctx->kernel_registry, &key,
      sizeof(key), libxs_registry_lock(ctx->kernel_registry));
    if (NULL == kset || NULL == kset->kern_fused) {
      char flags[1408];
      libxstream_ozaki_kernel_set_t newset;
      cl_program program = NULL;
      int n;
      memset(&newset, 0, sizeof(newset));
      { char pname[64];
        LIBXS_SNPRINTF(pname, sizeof(pname), "oz1_c%d_%dx%d_r%dx%d%s", cutoff, tm, tn, rtm, rtn, 0 != bounds ? "b" : "");
        n = LIBXS_SNPRINTF(flags, sizeof(flags), "%s -DBM=%d -DBN=%d -DRTM=%d -DRTN=%d -DOZAKI_CUTOFF=%d -DOZAKI_PREP_KERNELS=0%s",
          ctx->base_flags, tm, tn, rtm, rtn, cutoff, 0 != bounds ? " -DOZAKI_BOUNDS=1" : "");
        LIBXS_UNUSED(n);
        if (EXIT_SUCCESS == libxstream_opencl_program(
              0, libxstream_ozaki_source(1), pname, flags,
              ctx->base_options, NULL, NULL, NULL, 0, &program))
        {
          libxstream_opencl_kernel_query(program, "gemm_fused", &newset.kern_fused);
        }
      }
      if (NULL != program) clReleaseProgram(program);
      if (NULL != newset.kern_fused) {
        kset = (libxstream_ozaki_kernel_set_t*)libxs_registry_set(ctx->kernel_registry, &key,
          sizeof(key), &newset, sizeof(newset), libxs_registry_lock(ctx->kernel_registry));
      }
      if (0 > ctx->verbosity || 2 < ctx->verbosity) {
        fprintf(stderr, "INFO OZAKI: JIT cutoff=%d bounds=%d tile=%dx%d rt=%dx%d -> %s\n",
          cutoff, bounds, tm, tn, rtm, rtn, NULL != newset.kern_fused ? "OK" : "FAILED");
      }
    }
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, &ctx->kernel_lock);
  }
  return (NULL != kset) ? kset->kern_fused : NULL;
}


static const libxstream_ozaki_crt_kernel_set_t* libxstream_ozaki_get_crt_kernel(libxstream_ozaki_t* ctx, int bounds, int tm, int tn, int rtm, int rtn,
  int nmoduli, int trunc)
{
  libxstream_ozaki_crt_kernel_key_t key;
  libxstream_ozaki_crt_kernel_set_t* kset;
  memset(&key, 0, sizeof(key));
  key.bounds = bounds;
  key.tm = tm;
  key.tn = tn;
  key.rtm = rtm;
  key.rtn = rtn;
  key.nmoduli = nmoduli;
  key.trunc = trunc;
  kset = (libxstream_ozaki_crt_kernel_set_t*)libxs_registry_get(ctx->crt_registry, &key,
    sizeof(key), libxs_registry_lock(ctx->crt_registry));
  if (NULL == kset || NULL == kset->kern_fused) {
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, &ctx->kernel_lock);
    kset = (libxstream_ozaki_crt_kernel_set_t*)libxs_registry_get(ctx->crt_registry, &key,
      sizeof(key), libxs_registry_lock(ctx->crt_registry));
    if (NULL == kset || NULL == kset->kern_fused) {
      /**
       * An explicit cap wins over the one the resident tile derives. Warp-specialized, the work-group's two
       * extra warps must fit as well: registers go to warps in groups of four, hence NTM * NTN + 2 rounded up.
       */
      const int nsg_ws = ((tm / (LIBXSTREAM_OZAKI_XMX_M(ctx) * rtm)) * (tn / (LIBXSTREAM_OZAKI_XMX_N(ctx) * rtn)) + 2 + 3) / 4 * 4;
      const int maxnreg = (0 != ctx->maxnreg) ? ctx->maxnreg
                        : ((0 != ctx->tc_ws && 0 < ctx->nv_regs) ? (ctx->nv_regs / (ctx->sg * nsg_ws) / 8 * 8)
                                                                 : libxstream_ozaki_wgmma_resident(ctx, tm, tn));
      char base[sizeof(ctx->crt_flags) + 1024]; /* context flags plus the modulus tables */
      char flags[sizeof(base) + 256]; /* and every specialization suffix below */
      libxstream_ozaki_crt_kernel_set_t newset;
      cl_program program = NULL;
      int lds = 0; /* operands shared in local memory: 1 through registers, 2 by direct loads */
      memset(&newset, 0, sizeof(newset));
      { char pname[64], options_grf[sizeof(ctx->crt_options) + 32];
        const char* options = ctx->crt_options;
        int defer = 0, stages = 2;
        const int wku = libxstream_ozaki_wgmma_depth(ctx, tm, tn, &defer, &stages);
        char spec[64];
        /* The modulus count sizes the reconstruction tables, so it belongs in the base and in the name. */
        libxstream_ozaki_crt_base_flags(ctx, nmoduli, trunc, base, sizeof(base));
        LIBXS_SNPRINTF(pname, sizeof(pname), "oz2_%dx%d_r%dx%d_p%dt%d%s", tm, tn, rtm, rtn, nmoduli, trunc,
          0 != bounds ? "b" : "");
        /* NWAIT is what the buffers buy, and the kernel clamps it to STAGES-3 either way. */
        LIBXS_SNPRINTF(spec, sizeof(spec), " -DOZAKI_WGMMA_STAGES=%i -DOZAKI_WGMMA_NWAIT=%i",
          stages, LIBXS_MAX(stages - 3, 0));
        if (0 != ctx->crt_grf256 && 16 <= rtm * rtn) { /* the registers the 4x4 tile spends; see libxstream_ozaki_init */
          LIBXS_SNPRINTF(options_grf, sizeof(options_grf), "%s -cl-intel-256-GRF-per-thread", ctx->crt_options);
          options = options_grf;
        }
        if (0 != ctx->wgmma) {
          LIBXS_SNPRINTF(flags, sizeof(flags), "%s -DBM=%d -DBN=%d -DRTM=%d -DRTN=%d -DOZAKI_WGMMA_KU=%d -DOZAKI_PREP_KERNELS=0 -DOZAKI_3M_KERNELS=0%s%s%s",
            base, tm, tn, rtm, rtn, wku, 0 != bounds ? " -DOZAKI_BOUNDS=1" : "",
            0 != defer ? " -DOZAKI_WGMMA_DEFER=1" : "",
            /* The depth travels with the buffer count: a round stays in flight only if a buffer covers it. */
            (2 < stages) ? spec : "");
        }
        else {
          /**
           * MFMA with several waves per tile and the 4x4 pair: the waves share their loads in
           * local memory (OZAKI_LDS). Not for the 2x2 pair of small problems, which loses. On
           * CDNA4 the loads go straight into local memory (ctx->amd_dma). The 4x2 pair on twice
           * the waves shares its loads the same way (libxstream_ozaki_init), hence eight
           * accumulators suffice. NVIDIA's mma.sync (int8) shares them the same way by request
           * (LIBXSTREAM_OZAKI_LDS=1), on a tile whose bands split evenly between its warps.
           */
          const int ntm = tm / (LIBXSTREAM_OZAKI_XMX_M(ctx) * rtm), ntn = tn / (LIBXSTREAM_OZAKI_XMX_N(ctx) * rtn);
          if (1 < ntm * ntn && 0 == (rtm % ntn) && 0 == (rtn % ntm)
            && ((0 != ctx->amd_mfma && 8 <= rtm * rtn) || (0 != ctx->nv_lds && 0 != ctx->nv_mma && 0 == ctx->use_bf16)))
          {
            lds = (0 != ctx->amd_dma) ? 2 : 1;
          }
          LIBXS_SNPRINTF(flags, sizeof(flags), "%s -DBM=%d -DBN=%d -DRTM=%d -DRTN=%d -DOZAKI_PREP_KERNELS=0 -DOZAKI_3M_KERNELS=0%s%s%s%s",
            base, tm, tn, rtm, rtn, 0 != bounds ? " -DOZAKI_BOUNDS=1" : "", 0 != lds ? " -DOZAKI_LDS=1" : "",
            (2 == lds) ? " -DAMD_LDS_DMA=1" : "",
            (2 == lds && 0 != ctx->pingpong && 0 == (ntm * ntn) % 2) ? " -DAMD_LDS_PINGPONG=1" : "");
        }
        if (EXIT_SUCCESS == libxstream_opencl_program(
              0, libxstream_ozaki_source(2), pname, flags,
              options, NULL, NULL, NULL, 0, &program))
        {
          if (1 == ctx->wgmma) libxstream_ozaki_wgmma_program(ctx, pname, maxnreg, &program);
          if (NULL != program) {
            libxstream_opencl_kernel_query(program, "gemm_crt_fused", &newset.kern_fused);
            newset.lds = lds;
            newset.nmoduli = nmoduli;
            /* Both or neither: a GEMM that only wrote residues would leave C stale. */
            if (EXIT_SUCCESS != libxstream_opencl_kernel_query(program, "gemm_crt_reduce", &newset.kern_reduce)) {
              newset.kern_fused = NULL;
            }
          }
        }
      }
      if (NULL != program) clReleaseProgram(program);
      if (NULL != newset.kern_fused) {
        kset = (libxstream_ozaki_crt_kernel_set_t*)libxs_registry_set(ctx->crt_registry, &key,
          sizeof(key), &newset, sizeof(newset), libxs_registry_lock(ctx->crt_registry));
      }
      if (0 > ctx->verbosity || 2 < ctx->verbosity) {
        fprintf(stderr, "INFO OZAKI: JIT crt moduli=%d bounds=%d tile=%dx%d rt=%dx%d maxnreg=%d lds=%d -> %s\n",
          nmoduli, bounds, tm, tn, rtm, rtn, maxnreg, lds, NULL != newset.kern_fused ? "OK" : "FAILED");
      }
    }
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, &ctx->kernel_lock);
  }
  return (NULL != kset && NULL != kset->kern_fused) ? kset : NULL;
}


/**
 * Work-groups of the persistent GEMM (0: one per tile). The GEMM takes units of (modulus,
 * tile), so fewer work-groups than tiles take several units each and more than tiles split a
 * tile's moduli; at most one work-group per unit.
 */
static int libxstream_ozaki_crt_ngroups(const libxstream_ozaki_t* ctx, const libxstream_ozaki_crt_kernel_set_t* kset, int M, int N,
  int tm, int tn)
{
  int result = 0;
  if (0 != ctx->persist && (0 != kset->lds || 0 != ctx->persist_all)) {
    const long nunit = (long)kset->nmoduli * LIBXS_UPDIV(M, tm) * LIBXS_UPDIV(N, tn);
    const long ngroups = (0 < ctx->persist) ? ((long)ctx->persist * LIBXS_MAX(ctx->nunits, 1)) : -(long)ctx->persist;
    result = (int)LIBXS_MIN(ngroups, nunit);
  }
  return result;
}


static int libxstream_ozaki_launch_fused(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern_g, cl_kernel kern_r,
  void* d_as, void* d_bs, void* d_expa_g, void* d_expb_g, size_t expsize, void* d_cg, void* d_res, int M, int N, int k_pad,
  int n_pad, int ldc, int m_pad, int tm, int tn, int ntm, int ntn, double alpha, int first_pair, int use_double, int reduce,
  int racc, int ngroups)
{
  int result = EXIT_SUCCESS;
  size_t local_g[2], global_g[2];
  local_g[0] = (size_t)ctx->sg;
  local_g[1] = (size_t)(ntm * ntn + (0 != ctx->tc_ws ? 2 : 0)); /* warp-specialized: a producer and an issuer warp */
  if (0 < ngroups) { /* the kernel walks the units itself (libxstream_ozaki_crt_ngroups) */
    global_g[0] = (size_t)ngroups * local_g[0];
    global_g[1] = local_g[1];
  }
  else {
    const int nblk_gm = LIBXS_UPDIV(M, tm);
    const int nblk_gn = LIBXS_UPDIV(N, tn);
    global_g[0] = (size_t)nblk_gm * local_g[0];
    global_g[1] = (size_t)nblk_gn * local_g[1];
  }
  {
    const size_t elsize = use_double ? sizeof(double) : sizeof(float);
    cl_int i = 0;
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_g, &i, d_as, 1 /*char*/, 1 /*long*/);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_g, &i, d_bs, 1 /*char*/, 1 /*long*/);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_g, &i, d_expa_g, expsize, 0 /*int*/);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_g, &i, d_expb_g, expsize, 0 /*int*/);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_g, &i, d_cg, elsize, 0 /*int*/);
    CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(int), &M));
    CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(int), &N));
    CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(int), &k_pad));
    CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(int), &n_pad));
    CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(int), &ldc));
    CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(int), &m_pad));
    if (use_double) {
      double dalpha = alpha;
      CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(double), &dalpha));
    }
    else {
      float falpha = (float)alpha;
      CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(float), &falpha));
    }
    CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(int), &first_pair));
    /* Residue planes: Scheme 2 only (Scheme 1 reconstructs in its GEMM and has no reduce kernel). */
    if (NULL != kern_r) {
      if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_g, &i, d_res, 1 /*char*/, 1 /*long*/);
      CL_CHECK(result, clSetKernelArg(kern_g, i++, sizeof(int), &racc));
    }
  }
  /**
   * Report the GEMM this launch realizes in the caller's precision, i.e. without the npairs (or
   * nmoduli) INT8 products the decomposition needs to reach it. Multiplying by that factor
   * would state INT8 operation throughput instead: a hardware-utilization figure that reads as
   * impossible next to an FP peak, and not the rate a caller of DGEMM is asking about.
   */
  CL_CHECK(result, libxstream_opencl_launch_work(stream, kern_g, 2, NULL, global_g, local_g, 0, NULL, NULL,
                     2 * (size_t)M * (size_t)N * (size_t)k_pad, 0 /*nbytes*/));
  if (EXIT_SUCCESS == result && NULL != kern_r && 0 != reduce) {
    result = libxstream_ozaki_launch_reduce(ctx, stream, kern_r, d_res, d_expa_g, d_expb_g, d_cg, M, N, ldc, tm, tn, ntm, ntn, alpha,
      first_pair, use_double);
  }
  return result;
}


static int libxstream_ozaki_launch_reduce(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern_r, void* d_res,
  void* d_expa_g, void* d_expb_g, void* d_cg, int M, int N, int ldc, int tm, int tn, int ntm, int ntn, double alpha,
  int first_pair, int use_double)
{
  int result = EXIT_SUCCESS;
  /**
   * Reconstruction pass: the GEMM's geometry, with the register tile's sub-tiles
   * spread over a third dimension until the work-groups reach twice the compute
   * units (the memory-bound pass wants them, and a large problem has them already).
   * With MFMA a work-group holds at most four of a tile's sub-groups, as the kernel
   * states (OZAKI_RED_NSG). Enqueued on the same stream, which is what orders it after
   * the GEMM; it carries no flop count because the GEMM launch accounts for it.
   */
  {
    const size_t elsize = use_double ? sizeof(double) : sizeof(float);
    const int nsub = (tm / (ntm * LIBXSTREAM_OZAKI_XMX_M(ctx))) * (tn / (ntn * LIBXSTREAM_OZAKI_XMX_N(ctx)));
    const int nsg = ntm * ntn, nsg_wg = (0 != ctx->amd_mfma && 4 < nsg && 0 == (nsg % 4)) ? 4 : nsg;
    const int nwg = LIBXS_UPDIV(M, tm) * LIBXS_UPDIV(N, tn) * (nsg / nsg_wg);
    const int nsplit = (0 < ctx->nunits) ? LIBXS_MIN(nsub, LIBXS_UPDIV(2 * ctx->nunits, nwg)) : nsub;
    size_t local_r[3], global_r[3];
    cl_int i = 0;
    local_r[0] = (size_t)ctx->sg;
    local_r[1] = (size_t)nsg_wg;
    local_r[2] = 1;
    global_r[0] = (size_t)LIBXS_UPDIV(M, tm) * local_r[0];
    global_r[1] = (size_t)LIBXS_UPDIV(N, tn) * nsg;
    global_r[2] = (size_t)LIBXS_MAX(nsplit, 1);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_r, &i, d_res, 1 /*char*/, 1 /*long*/);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_r, &i, d_expa_g, sizeof(cl_int), 0 /*int*/);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_r, &i, d_expb_g, sizeof(cl_int), 0 /*int*/);
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern_r, &i, d_cg, elsize, 0 /*int*/);
    CL_CHECK(result, clSetKernelArg(kern_r, i++, sizeof(int), &M));
    CL_CHECK(result, clSetKernelArg(kern_r, i++, sizeof(int), &N));
    CL_CHECK(result, clSetKernelArg(kern_r, i++, sizeof(int), &ldc));
    if (use_double) {
      double dalpha = alpha;
      CL_CHECK(result, clSetKernelArg(kern_r, i++, sizeof(double), &dalpha));
    }
    else {
      float falpha = (float)alpha;
      CL_CHECK(result, clSetKernelArg(kern_r, i++, sizeof(float), &falpha));
    }
    CL_CHECK(result, clSetKernelArg(kern_r, i++, sizeof(int), &first_pair));
    CL_CHECK(result, libxstream_opencl_launch(stream, kern_r, 3, NULL, global_r, local_r, 0, NULL, NULL));
  }
  return result;
}


/**
 * N-panel width that bounds what scales with N - B's residue planes and the product
 * residues - by the panel rather than N: a memory policy, unlike the upload overlap
 * libxstream_ozaki_npanel serves. Aims for twice LIBXSTREAM_OZAKI_NSLOTS equal panels, never below the tiles
 * that saturate the device; an explicit LIBXSTREAM_OZAKI_NPANEL width is honored.
 */
static int libxstream_ozaki_npanel_memory(const libxstream_ozaki_t* ctx, int N, int nblk_m, int tn)
{
  const int nwg_min = (0 < ctx->nunits) ? (ctx->nunits / ctx->tile_sat) : 32;
  const int ntile_min = LIBXS_UPDIV(nwg_min, nblk_m);
  const int ntile_n = LIBXS_UPDIV(LIBXS_UPDIV(N, tn), 2 * LIBXSTREAM_OZAKI_NSLOTS);
  int width = (1 < ctx->npanel) ? LIBXS_UP(ctx->npanel, tn) : (LIBXS_MAX(ntile_n, ntile_min) * tn);
  width = LIBXS_MAX(LIBXS_MIN(width, N), 1);
  /* Equal panels for that count: a remainder panel of a tile or two falls below the floor. */
  if (1 >= ctx->npanel) width = LIBXS_MIN(LIBXS_UP(LIBXS_UPDIV(N, LIBXS_UPDIV(N, width)), tn), N);
  return width;
}


/**
 * Ozaki-2 N-panel width, chosen with the tile the whole problem would take: device
 * operands (the complex embedding) are panelled to bound memory, host ones for the
 * upload overlap. The caller then selects the tile for the panel, which is what each
 * launch is.
 */
static int libxstream_ozaki_crt_npanel(const libxstream_ozaki_t* ctx, int M, int N, int K, int dev, int n_kgroups, int cacheable_b)
{
  int result = N;
  if (n_kgroups <= 1 && 0 == cacheable_b) {
    const libxstream_ozaki_tile_t rt = libxstream_ozaki_rtile_select(ctx, M, N, 1 /*Scheme 2*/);
    const libxstream_ozaki_tile_t tile = libxstream_ozaki_tile_select(ctx, M, N, K, rt.m, rt.n, 1 /*Scheme 2*/);
    result = (0 == dev) ? libxstream_ozaki_npanel(ctx, M, N, tile.m, tile.n)
                        : libxstream_ozaki_npanel_memory(ctx, N, LIBXS_UPDIV(M, tile.m), tile.n);
  }
  return result;
}


/**
 * Pair of exponent windows (p of A, q of B) a pass runs, by diagonals p + q: the pairs of n
 * windows (p + q below n) are the first n * (n + 1) / 2, whatever count a panel ends up with.
 */
static void libxstream_ozaki_window_pair(int pair, int* p, int* q)
{
  int d = 0, rest = pair;
  while (d < rest) {
    rest -= d + 1;
    ++d;
  }
  *p = d - rest;
  *q = rest;
}


/* Residues of re+im into the third set from the first two (zgemm3m_sum), plane bytes per modulus. */
static int libxstream_ozaki_crt3m_sum(cl_kernel kern, libxstream_stream_t* stream, void* d_x3, size_t set_stride, size_t plane)
{
  const cl_long set = (cl_long)set_stride, pl = (cl_long)plane;
  size_t global = LIBXS_UPDIV(plane, 16);
  cl_int iarg = 0;
  int result = libxstream_ozaki_set_ptr_base(kern, &iarg, d_x3, 1 /*char*/, 1 /*long*/);
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(cl_long), &set));
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(cl_long), &pl));
  CL_CHECK(result, libxstream_opencl_launch(stream, kern, 1, NULL, &global, NULL, 0, NULL, NULL));
  return result;
}


/**
 * Preprocess op(X) from its interleaved complex form into the re and im residue sets
 * (preprocess_a_crt3m/preprocess_b_crt3m), in the geometry libxstream_ozaki_enqueue_preprocess uses:
 * one work-group per BM_PRE rows (A) or BN_PRE columns (B), looping over K itself.
 */
static int libxstream_ozaki_crt3m_preprocess(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, cl_kernel kern, int side,
  const void* d_z, int extent, int K, int ld, int trans, int conj, void* d_x3, size_t set_stride, void* d_exp, int K_pad,
  int pad)
{
  const size_t elsize = ctx->use_double ? sizeof(double) : sizeof(float);
  const int bx = (0 == side) ? ctx->bm_pre : ctx->bn_pre;
  const cl_long set = (cl_long)set_stride;
  size_t global[2], local[2];
  cl_int iarg = 0;
  int result;
  if (0 == side) {
    local[0] = (size_t)ctx->bk_pre;
    local[1] = (size_t)bx;
    global[0] = local[0];
    global[1] = (size_t)LIBXS_UPDIV(extent, bx) * bx;
  }
  else {
    local[0] = (size_t)bx;
    local[1] = (size_t)ctx->bk_pre;
    global[0] = (size_t)LIBXS_UPDIV(extent, bx) * bx;
    global[1] = local[1];
  }
  result = libxstream_ozaki_set_ptr_base(kern, &iarg, d_z, elsize, 0 /*int*/);
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(int), &extent));
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(int), &K));
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(int), &ld));
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(int), &trans));
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(int), &conj));
  if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &iarg, d_x3, 1 /*char*/, 1 /*long*/);
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(cl_long), &set));
  if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(kern, &iarg, d_exp, sizeof(cl_int), 0 /*int*/);
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(int), &K_pad));
  CL_CHECK(result, clSetKernelArg(kern, iarg++, sizeof(int), &pad));
  CL_CHECK(result, libxstream_opencl_launch(stream, kern, 2, NULL, global, local, 0, NULL, NULL));
  return result;
}


/* Panel width, then the tile, register tiling and K staging depth of one M x panel launch. */
static void libxstream_ozaki_crt3m_geometry(const libxstream_ozaki_t* ctx, int M, int N, int K, int* n_panel, libxstream_ozaki_tile_t* rt0,
  libxstream_ozaki_tile_t* tile, int* rtn_g, int* ku_bk)
{
  { const libxstream_ozaki_tile_t rt = libxstream_ozaki_rtile_select(ctx, M, N, 1 /*Scheme 2*/);
    const libxstream_ozaki_tile_t whole = libxstream_ozaki_tile_select(ctx, M, N, K, rt.m, rt.n, 1 /*Scheme 2*/);
    *n_panel = libxstream_ozaki_npanel_memory(ctx, N, LIBXS_UPDIV(M, whole.m), whole.n);
  }
  *rt0 = libxstream_ozaki_rtile_select(ctx, M, *n_panel, 1 /*Scheme 2*/);
  *tile = libxstream_ozaki_tile_select(ctx, M, *n_panel, K, rt0->m, rt0->n, 1 /*Scheme 2*/);
  *rtn_g = (0 != ctx->wgmma) ? (tile->n / LIBXSTREAM_OZAKI_XMX_N(ctx)) : rt0->n;
  *ku_bk = ((0 != ctx->wgmma) ? libxstream_ozaki_wgmma_depth(ctx, tile->m, tile->n, NULL, NULL) : ctx->ku) * ctx->bk_pre;
}


LIBXSTREAM_API_INTERN int libxstream_ozaki_crt3m_kpad(libxstream_ozaki_t* ctx, int M, int N, int K)
{
  int result = 0;
  const double min3m = (double)ctx->complex3m_min;
  if (0 != ctx->complex3m && 1 != ctx->kind && 0 == ctx->use_bf16 && 0 == ctx->tzdetect
    && NULL != ctx->crt_registry && 0 < K
    && (0 < ctx->complex3m || min3m * min3m * min3m <= (double)M * N * K))
  {
    libxstream_ozaki_tile_t rt0, tile;
    int n_panel, rtn_g, ku_bk, kh;
    libxstream_ozaki_crt3m_geometry(ctx, M, N, K, &n_panel, &rt0, &tile, &rtn_g, &ku_bk);
    kh = LIBXS_UP(LIBXS_MAX(K, 64), ku_bk);
    /* One K-group: the bit budget then covers Re = T1 - T2 (2*KH terms); only then build 3M. */
    if ((0 >= ctx->maxk || 2 * kh <= ctx->maxk) && (0 == ctx->kwindow || kh <= ctx->kwindow) /* one launch per product */
      && NULL != libxstream_ozaki_crt_variant3m(ctx, ctx->nmoduli))
    {
      result = kh;
    }
  }
  return result;
}


LIBXSTREAM_API_INTERN int libxstream_ozaki_enqueue_crt3m(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, char transa, char transb, int M, int N, int K,
  int KH, const void* a, int lda, const void* b, int ldb, void* c2)
{
  const libxstream_ozaki_crt_variant_t* const var = (0 < KH && KH == libxstream_ozaki_crt3m_kpad(ctx, M, N, K))
    ? libxstream_ozaki_crt_variant3m(ctx, ctx->nmoduli) : NULL;
  int result = (NULL != var) ? EXIT_SUCCESS : EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    const size_t elem_size = ctx->use_double ? sizeof(double) : sizeof(float);
    const int ta = ('N' != transa && 'n' != transa), ca = ('C' == transa || 'c' == transa);
    const int tb = ('N' != transb && 'n' != transb), cb = ('C' == transb || 'c' == transb);
    const int nmoduli_max = ctx->nmoduli_max;
    libxstream_ozaki_tile_t rt0, tile;
    int rtn_g, ku_bk, tm, tn, ntm, ntn, nblk_gm, nblk_pn, m_pad, n_pad, n_panel, npanels, nslots, pj, i;
    size_t as3_set, bs3_set, res_set, expa_size, expb_size, need = 0;
    void *d_as3 = NULL, *d_bs3 = NULL, *d_res = NULL, *d_expa = NULL, *d_expb = NULL;
    libxstream_stream_t* const sa = (NULL != ctx->stream_a) ? ctx->stream_a : stream;
    libxstream_stream_t* const sb = (NULL != ctx->stream_b) ? ctx->stream_b : stream;
    int claimed = 0;
    libxstream_ozaki_crt3m_geometry(ctx, M, N, K, &n_panel, &rt0, &tile, &rtn_g, &ku_bk);
    tm = tile.m;
    tn = tile.n;
    ntm = tm / (LIBXSTREAM_OZAKI_XMX_M(ctx) * rt0.m);
    ntn = tn / (LIBXSTREAM_OZAKI_XMX_N(ctx) * rtn_g);
    nblk_gm = LIBXS_UPDIV(M, tm);
    m_pad = LIBXS_MAX(LIBXS_UP(M, ctx->bm_pre), nblk_gm * tm);
    npanels = LIBXS_UPDIV(N, n_panel);
    nslots = (1 < npanels) ? LIBXSTREAM_OZAKI_NSLOTS : 1;
    nblk_pn = LIBXS_UPDIV(n_panel, tn);
    n_pad = LIBXS_MAX(LIBXS_MAX(LIBXS_UP(n_panel, ctx->bn_pre), 64), nblk_pn * tn);
    if (0 != ctx->bs_nb) n_pad = LIBXS_UP(n_pad, ctx->bs_nb); /* whole column blocks (OZAKI_BBLOCK=2) */
    /* Three sets per operand (re, im, re+im), each laid out like a real operand of K = KH. */
    as3_set = (size_t)nmoduli_max * m_pad * KH;
    bs3_set = (size_t)nmoduli_max * KH * n_pad;
    res_set = (size_t)nmoduli_max * nblk_gm * tm * nblk_pn * tn;
    expa_size = (size_t)nblk_gm * tm * sizeof(cl_int);
    expb_size = (size_t)npanels * nblk_pn * tn * sizeof(cl_int);
    need += LIBXS_UP2(expa_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN) + LIBXS_UP2(expb_size, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
    need += LIBXS_UP2(3 * as3_set, LIBXSTREAM_OZAKI_SCRATCH_ALIGN) + LIBXS_UP2(nslots * 3 * bs3_set, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
    need += LIBXS_UP2(3 * res_set, LIBXSTREAM_OZAKI_SCRATCH_ALIGN);
    claimed = libxstream_ozaki_scratch_claim(ctx, need);
    /* The exponents first: kernels index them with an int, the residue planes with a long. */
    result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_expa, expa_size, 0,
      libxstream_ozaki_scratch_reach(ctx, sizeof(cl_int), 1));
    if (EXIT_SUCCESS == result) {
      result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_expb, expb_size, 0,
        libxstream_ozaki_scratch_reach(ctx, sizeof(cl_int), 1));
    }
    if (EXIT_SUCCESS == result) {
      result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_as3, 3 * as3_set, 0,
        libxstream_ozaki_scratch_reach(ctx, 0, m_pad > M));
    }
    if (EXIT_SUCCESS == result) { /* zeroed where a panel is padded (see the fills below) */
      result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_bs3, nslots * 3 * bs3_set, 0,
        libxstream_ozaki_scratch_reach(ctx, 0, n_pad > n_panel || 0 != N % n_panel));
    }
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_scratch_alloc(ctx, claimed, &d_res, 3 * res_set, 0, 0 /*reach*/);

    /**
     * A once on stream_a, straight from its interleaved form into the re and im sets, then
     * their sum. B per panel on stream_b, into one of nslots slots, overlapped with the
     * previous panel's products.
     */
    if (EXIT_SUCCESS == result) result = libxstream_event_record(ctx->evt_prep_a, stream);
    if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(sa, ctx->evt_prep_a);
    if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(sb, ctx->evt_prep_a);
    if (EXIT_SUCCESS == result) result = libxstream_mem_zero(d_expa, 0, expa_size, sa);
    if (EXIT_SUCCESS == result && m_pad > M) result = libxstream_mem_zero(d_as3, 0, 2 * as3_set, sa);
    if (EXIT_SUCCESS == result) {
      result = libxstream_ozaki_crt3m_preprocess(ctx, sa, var->kern_pre3m_a, 0 /*A*/, a, M, K, lda, ta, ca, d_as3, as3_set, d_expa, KH,
        m_pad);
    }
    if (EXIT_SUCCESS == result) result = libxstream_ozaki_crt3m_sum(var->kern_sum3, sa, d_as3, as3_set, (size_t)m_pad * KH);
    if (EXIT_SUCCESS == result) result = libxstream_event_record(ctx->evt_prep_a, sa);
    if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream, ctx->evt_prep_a);
    if (EXIT_SUCCESS == result) result = libxstream_mem_zero(d_expb, 0, expb_size, sb);

    for (pj = 0; pj < npanels && EXIT_SUCCESS == result; ++pj) {
      const int nb = pj * n_panel, N_len = LIBXS_MIN(n_panel, N - nb);
      const int slot = (1 < nslots) ? (pj % nslots) : 0;
      char* const d_bs3_s = (char*)d_bs3 + (size_t)slot * 3 * bs3_set;
      char* const d_expb_p = (char*)d_expb + (size_t)nb * sizeof(cl_int);
      char* const c2_p = (char*)c2 + (size_t)nb * 2 * M * elem_size;
      /* op(B) column nb is complex element nb of a row of B when transposed, else column nb. */
      const char* const b_p = (const char*)b + (size_t)nb * (0 != tb ? 1 : ldb) * 2 * elem_size;
      const libxstream_ozaki_crt_kernel_set_t* const kset = libxstream_ozaki_get_crt_kernel(ctx, (0 != M % tm || 0 != N_len % tn), tm, tn,
        rt0.m, rtn_g, ctx->nmoduli, ctx->crt_trunc);
      if (NULL == kset || NULL == kset->kern_reduce) result = EXIT_FAILURE;
      /* A slot is reused once the products that read it, nslots panels back, are done. */
      if (EXIT_SUCCESS == result && pj >= nslots) result = libxstream_stream_wait_event(sb, ctx->evt_slot[slot]);
      if (EXIT_SUCCESS == result && n_pad > N_len) result = libxstream_mem_zero(d_bs3_s, 0, 2 * bs3_set, sb);
      if (EXIT_SUCCESS == result) {
        result = libxstream_ozaki_crt3m_preprocess(ctx, sb, var->kern_pre3m_b, 1 /*B*/, b_p, N_len, K, ldb, tb, cb, d_bs3_s, bs3_set,
          d_expb_p, KH, n_pad);
      }
      if (EXIT_SUCCESS == result) result = libxstream_ozaki_crt3m_sum(var->kern_sum3, sb, d_bs3_s, bs3_set, (size_t)KH * n_pad);
      if (EXIT_SUCCESS == result) result = libxstream_event_record(ctx->evt_prep_b, sb);
      if (EXIT_SUCCESS == result) result = libxstream_stream_wait_event(stream, ctx->evt_prep_b);

      /* T1 = re*re, T2 = im*im, T3 = sum*sum, each an M x N_len x KH product stored as residues. */
      for (i = 0; i < 3 && EXIT_SUCCESS == result; ++i) {
        result = libxstream_ozaki_launch_fused(ctx, stream, kset->kern_fused, kset->kern_reduce, (char*)d_as3 + i * as3_set,
          d_bs3_s + i * bs3_set, d_expa, d_expb_p, sizeof(cl_int), c2_p, (char*)d_res + i * res_set, M, N_len, KH, n_pad,
          2 * M, m_pad, tm, tn, ntm, ntn, 1.0, 1, ctx->use_double, 0 /*reduce*/, 0 /*racc*/,
          libxstream_ozaki_crt_ngroups(ctx, kset, M, N_len, tm, tn));
      }
      /**
       * Re = T1 - T2 into T1's planes and Im = T3 - T1 - T2 into T3's, then both reconstructed
       * into the rows C2 holds them in. Combining inside the reduce instead is slower: this
       * pass is bandwidth-bound where the reduce is bound by the reconstruction.
       */
      if (EXIT_SUCCESS == result) {
        const cl_long set = (cl_long)res_set, rplane = (cl_long)nblk_gm * tm * LIBXS_UPDIV(N_len, tn) * tn, tsize = (cl_long)tm * tn;
        size_t global = (size_t)LIBXS_UPDIV(rplane, 16);
        cl_int iarg = 0;
        if (EXIT_SUCCESS == result) result = libxstream_ozaki_set_ptr_base(var->kern_combine3, &iarg, d_res, 1 /*char*/, 1 /*long*/);
        CL_CHECK(result, clSetKernelArg(var->kern_combine3, iarg++, sizeof(cl_long), &set));
        CL_CHECK(result, clSetKernelArg(var->kern_combine3, iarg++, sizeof(cl_long), &rplane));
        CL_CHECK(result, clSetKernelArg(var->kern_combine3, iarg++, sizeof(cl_long), &tsize));
        CL_CHECK(result, libxstream_opencl_launch(stream, var->kern_combine3, 1, NULL, &global, NULL, 0, NULL, NULL));
      }
      if (EXIT_SUCCESS == result) {
        result = libxstream_ozaki_launch_reduce(ctx, stream, kset->kern_reduce, d_res, d_expa, d_expb_p, c2_p, M, N_len, 2 * M, tm, tn,
          ntm, ntn, 1.0, 1, ctx->use_double);
      }
      if (EXIT_SUCCESS == result) {
        result = libxstream_ozaki_launch_reduce(ctx, stream, kset->kern_reduce, (char*)d_res + 2 * res_set, d_expa, d_expb_p,
          c2_p + (size_t)M * elem_size, M, N_len, 2 * M, tm, tn, ntm, ntn, 1.0, 1, ctx->use_double);
      }
      if (EXIT_SUCCESS == result) result = libxstream_event_record(ctx->evt_slot[slot], stream);
    }
    if (EXIT_SUCCESS == result) result = libxstream_stream_sync(stream);
    if (EXIT_SUCCESS == result && sa != stream) result = libxstream_stream_sync(sa);
    if (EXIT_SUCCESS == result && sb != stream) result = libxstream_stream_sync(sb);
    libxstream_ozaki_scratch_free(ctx, d_as3, 0);
    libxstream_ozaki_scratch_free(ctx, d_bs3, 0);
    libxstream_ozaki_scratch_free(ctx, d_res, 0);
    libxstream_ozaki_scratch_free(ctx, d_expa, 0);
    libxstream_ozaki_scratch_free(ctx, d_expb, 0);
    libxstream_ozaki_scratch_release(ctx, claimed);
  }
  return result;
}


LIBXSTREAM_API_INTERN unsigned int libxstream_ozaki_cache_fingerprint(const void* ptr, size_t elem_size, int ncontig, int nld, int ld)
{
  const unsigned char* p = (const unsigned char*)ptr;
  const size_t stride = (size_t)ld * elem_size;
  const int rows = 0 < ncontig ? ncontig : 1;
  const int cols = 0 < nld ? nld : 1;
  unsigned int fp = 0;
  int pr[8], pc[8], i;
  pr[0] = 0;
  pc[0] = 0;
  pr[1] = 0;
  pc[1] = cols - 1;
  pr[2] = rows - 1;
  pc[2] = 0;
  pr[3] = rows - 1;
  pc[3] = cols - 1;
  pr[4] = rows / 2;
  pc[4] = cols / 2;
  pr[5] = rows / 3;
  pc[5] = cols / 3;
  pr[6] = rows - 1;
  pc[6] = cols / 2;
  pr[7] = 0;
  pc[7] = cols / 2;
  for (i = 0; i < 8; ++i) {
    const size_t offset = (size_t)pc[i] * stride + (size_t)pr[i] * elem_size;
    fp = libxs_hash(p + offset, (unsigned int)elem_size, fp);
  }
  return fp;
}


static void libxstream_ozaki_cache_check(libxstream_ozaki_t* ctx, const void* a, const void* b, int M, int N, int K, int lda, int ldb, int ta,
  int tb, size_t as_size, size_t bs_size, size_t expa_size, size_t expb_size, void** d_as, void** d_bs, void** d_expa_g,
  void** d_expb_g, int* cache_hit_a, int* cache_hit_b, int* grade_a, int* grade_b)
{
  const size_t elem_size = ctx->use_double ? sizeof(double) : sizeof(float);
  LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, &ctx->cache.lock);
  if (0 != (ctx->cache.flags & 1) && a == ctx->cache.a.ptr && M == ctx->cache.a.dim && K == ctx->cache.a.K &&
      lda == ctx->cache.a.ld && ta == ctx->cache.a.trans && as_size == ctx->cache.a.slices_size &&
      expa_size == ctx->cache.a.exp_size && NULL != ctx->cache.a.d_slices && NULL != ctx->cache.a.d_exp &&
      (NULL == grade_a || 0 != ctx->cache.a.graded) &&
      ctx->cache.a.fingerprint == libxstream_ozaki_cache_fingerprint(a, elem_size, ta ? K : M, ta ? M : K, lda))
  {
    *d_as = ctx->cache.a.d_slices;
    *d_expa_g = ctx->cache.a.d_exp;
    if (NULL != grade_a) memcpy(grade_a, ctx->cache.a.grade, sizeof(ctx->cache.a.grade));
    *cache_hit_a = 1;
  }
  if (0 != (ctx->cache.flags & 2) && b == ctx->cache.b.ptr && N == ctx->cache.b.dim && K == ctx->cache.b.K &&
      ldb == ctx->cache.b.ld && tb == ctx->cache.b.trans && bs_size == ctx->cache.b.slices_size &&
      expb_size == ctx->cache.b.exp_size && NULL != ctx->cache.b.d_slices && NULL != ctx->cache.b.d_exp &&
      (NULL == grade_b || 0 != ctx->cache.b.graded) &&
      ctx->cache.b.fingerprint == libxstream_ozaki_cache_fingerprint(b, elem_size, tb ? N : K, tb ? K : N, ldb))
  {
    *d_bs = ctx->cache.b.d_slices;
    *d_expb_g = ctx->cache.b.d_exp;
    if (NULL != grade_b) memcpy(grade_b, ctx->cache.b.grade, sizeof(ctx->cache.b.grade));
    *cache_hit_b = 1;
  }
  if (0 != *cache_hit_a || 0 != *cache_hit_b) ++ctx->cache.nusers;
  if (0 != (ctx->cache.flags & 1)) {
    if (0 != *cache_hit_a) ++ctx->cache.nhits;
    else ++ctx->cache.nmisses;
  }
  if (0 != (ctx->cache.flags & 2)) {
    if (0 != *cache_hit_b) ++ctx->cache.nhits;
    else ++ctx->cache.nmisses;
  }
  LIBXS_LOCK_RELEASE(LIBXS_LOCK, &ctx->cache.lock);
}


static void libxstream_ozaki_cache_update(libxstream_ozaki_t* ctx, int result, const void* a, const void* b, int M, int N, int K, int lda,
  int ldb, int ta, int tb, size_t as_size, size_t bs_size, size_t expa_size, size_t expb_size, void* d_as, void* d_bs,
  void* d_expa_g, void* d_expb_g, int prev_owned, int* cache_hit_a, int* cache_hit_b, const int* grade_a,
  const int* grade_b)
{
  const size_t elem_size = ctx->use_double ? sizeof(double) : sizeof(float);
  LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, &ctx->cache.lock);
  if ((0 == *cache_hit_a || 0 == *cache_hit_b) && EXIT_SUCCESS == result) {
    ctx->cache.last_cutoff = 0;
  }
  if (0 == *cache_hit_a && 0 != (ctx->cache.flags & 1) && EXIT_SUCCESS == result) {
    if (NULL != ctx->cache.a.d_slices) {
      LIBXSTREAM_OZAKI_DEV_FREE(ctx->cache.a.d_slices);
      ctx->cache.a.d_slices = NULL;
    }
    if (NULL != ctx->cache.a.d_exp) {
      LIBXSTREAM_OZAKI_DEV_FREE(ctx->cache.a.d_exp);
      ctx->cache.a.d_exp = NULL;
    }
    ctx->cache.a.ptr = a;
    ctx->cache.a.dim = M;
    ctx->cache.a.K = K;
    ctx->cache.a.ld = lda;
    ctx->cache.a.trans = ta;
    ctx->cache.a.d_slices = d_as;
    ctx->cache.a.d_exp = d_expa_g;
    ctx->cache.a.slices_size = as_size;
    ctx->cache.a.exp_size = expa_size;
    ctx->cache.a.fingerprint = libxstream_ozaki_cache_fingerprint(a, elem_size, ta ? K : M, ta ? M : K, lda);
    ctx->cache.a.graded = (NULL != grade_a) ? 1 : 0;
    if (NULL != grade_a) memcpy(ctx->cache.a.grade, grade_a, sizeof(ctx->cache.a.grade));
    *cache_hit_a = 1; /* ownership transferred; suppress cleanup free */
  }
  if (0 == *cache_hit_b && 0 != (ctx->cache.flags & 2) && EXIT_SUCCESS == result) {
    if (NULL != ctx->cache.b.d_slices) {
      LIBXSTREAM_OZAKI_DEV_FREE(ctx->cache.b.d_slices);
      ctx->cache.b.d_slices = NULL;
    }
    if (NULL != ctx->cache.b.d_exp) {
      LIBXSTREAM_OZAKI_DEV_FREE(ctx->cache.b.d_exp);
      ctx->cache.b.d_exp = NULL;
    }
    ctx->cache.b.ptr = b;
    ctx->cache.b.dim = N;
    ctx->cache.b.K = K;
    ctx->cache.b.ld = ldb;
    ctx->cache.b.trans = tb;
    ctx->cache.b.d_slices = d_bs;
    ctx->cache.b.d_exp = d_expb_g;
    ctx->cache.b.slices_size = bs_size;
    ctx->cache.b.exp_size = expb_size;
    ctx->cache.b.fingerprint = libxstream_ozaki_cache_fingerprint(b, elem_size, tb ? N : K, tb ? K : N, ldb);
    ctx->cache.b.graded = (NULL != grade_b) ? 1 : 0;
    if (NULL != grade_b) memcpy(ctx->cache.b.grade, grade_b, sizeof(ctx->cache.b.grade));
    *cache_hit_b = 1; /* ownership transferred; suppress cleanup free */
  }
  if (0 == prev_owned && (0 != *cache_hit_a || 0 != *cache_hit_b)) ++ctx->cache.nusers;
  LIBXS_LOCK_RELEASE(LIBXS_LOCK, &ctx->cache.lock);
}
