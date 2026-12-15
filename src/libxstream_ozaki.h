/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXSTREAM_OZAKI_INTERNAL_H
#define LIBXSTREAM_OZAKI_INTERNAL_H

#include <libxstream/libxstream_ozaki.h>
#include <libxstream/libxstream_opencl.h>
#include <libxs/libxs_reg.h>
#include <libxs/libxs_str.h>

#if !defined(LIBXSTREAM_OZAKI_KGROUP)
# define LIBXSTREAM_OZAKI_KGROUP 32768
#endif

/**
 * Groups the hierarchical CRT's level-2 stage can reconstruct. The kernel writes
 * its group-product, Barrett and inverse tables out for this many groups and
 * restates the bound with #error, so the leaf group size must be chosen to keep
 * ceil(nmoduli / HIER_GS) within it - see libxstream_ozaki_hier_gs.
 */
#if !defined(LIBXSTREAM_OZAKI_HIER_NGROUPS_MAX)
# define LIBXSTREAM_OZAKI_HIER_NGROUPS_MAX 5
#endif

/**
 * Max K per preprocessing pass when the caller leaves it unset and OZAKI_MAXK is
 * absent. It bounds the CRT's accumulation headroom as well as the grouping, so
 * there is no "unbounded" setting: an undeclared K would force the bit budget to
 * assume the worst case. Matches K_GRP, the same default the LIBXS wrapper applies.
 */
#if !defined(LIBXSTREAM_OZAKI_MAXK_DEFAULT)
# define LIBXSTREAM_OZAKI_MAXK_DEFAULT 32768
#endif

/**
 * Slots in the N-panel pipeline. Two suffice to cover one GEMM's worth of
 * upload+preprocess latency; more only helps if panel preprocessing time
 * varies enough to stall, at a proportional cost in B-slice memory.
 */
#if !defined(LIBXSTREAM_OZAKI_NSLOTS)
# define LIBXSTREAM_OZAKI_NSLOTS 2
#endif
/**
 * Device scratch arena (see libxstream_ozaki_scratch_t). Sub-allocations are aligned well
 * past what the kernels need, because the arena's whole purpose is to be handed
 * out in a few large pieces: the residue planes are read as 16-byte vectors and
 * the operand planes as uint4, so anything coarser than 16 is free, and a page
 * keeps a piece from sharing a cache line with its neighbour.
 */
#if !defined(LIBXSTREAM_OZAKI_SCRATCH_ALIGN)
# define LIBXSTREAM_OZAKI_SCRATCH_ALIGN 4096
#endif
/* Blocks of the scratch arena: one call can need more than a device allocates at once. */
#if !defined(LIBXSTREAM_OZAKI_SCRATCH_NBLK)
# define LIBXSTREAM_OZAKI_SCRATCH_NBLK 8
#endif
/**
 * Accuracy certificate (LIBXSTREAM_OZAKI_GRADE): thresholds 2^-1 to 2^-NT below an alignment
 * whose element counts the preprocessing reports (the kernels' OZAKI_GRADE_NT), and the most
 * exponent windows the certificate escalates to unless LIBXSTREAM_OZAKI_WINDOWS says otherwise.
 */
#if !defined(LIBXSTREAM_OZAKI_GRADE_NT)
# define LIBXSTREAM_OZAKI_GRADE_NT 8
#endif
#define LIBXSTREAM_OZAKI_GRADE_NSTATS (2 + LIBXSTREAM_OZAKI_GRADE_NT)
#if !defined(LIBXSTREAM_OZAKI_WINDOWS_AUTO)
# define LIBXSTREAM_OZAKI_WINDOWS_AUTO 3
#endif
/**
 * Per-element certificate (grade_elem in ozaki2.cl): outputs per side of its work-group (the
 * kernel's OZAKI_GRADE_TB), and the largest K of one group its float margins are set up for.
 */
#if !defined(LIBXSTREAM_OZAKI_GRADE_TB)
# define LIBXSTREAM_OZAKI_GRADE_TB 16
#endif
#define LIBXSTREAM_OZAKI_GRADE_KMAX (1 << 20)

#define LIBXSTREAM_OZAKI_DEV_ALLOC(PTR, SIZE) \
    ((NULL != libxstream_opencl_config.pool_dev) \
      ? (NULL != (*(PTR) = libxs_malloc(libxstream_opencl_config.pool_dev, SIZE, LIBXS_MALLOC_NATIVE)) \
          ? EXIT_SUCCESS : EXIT_FAILURE) \
      : libxstream_mem_allocate((void**)(PTR), SIZE))
#define LIBXSTREAM_OZAKI_DEV_FREE(PTR) \
    do { \
      if (NULL != (PTR)) { \
        if (NULL != libxstream_opencl_config.pool_dev) libxs_free(PTR); \
        else libxstream_mem_deallocate(PTR); \
      } \
    } while (0)

/**
 * Stream of a call that passes none (libxstream_ozaki_gemm, libxstream_ozaki_sync): LIBXSTREAM's
 * own stream of the active device, which exists anyway. A stream of the context's own would be
 * one more queue, and a runtime with few hardware queues maps a further queue onto one that
 * another stream already uses, where the two can wait on each other's work.
 */
#define LIBXSTREAM_OZAKI_STREAM (&libxstream_opencl_config.device.stream)


/**
 * Hardware sub-tile dimensions, mirroring XMX_M/XMX_N in libxstream_ozaki_common.cl.
 * The MMA path transposes them (16x8 instead of 8x16), so any host-side
 * NTM/NTN arithmetic must derive from these rather than hard-code 8 and 16:
 * the kernel's reqd_work_group_size is SG x (NTM*NTN), and a mismatch means
 * sub-groups that never launch, i.e. silently unwritten parts of C.
 */
#define LIBXSTREAM_OZAKI_XMX_M(CTX) ((0 != (CTX)->nv_mma || 0 != (CTX)->amd_wmma) ? 16 : ((0 != (CTX)->amd_mfma) ? 32 : 8))
#define LIBXSTREAM_OZAKI_XMX_N(CTX) ((0 != (CTX)->nv_mma) ? 8 : ((0 != (CTX)->amd_mfma) ? 32 : 16))


typedef enum libxstream_ozaki_flags_t { LIBXSTREAM_OZAKI_TRIANGULAR = 1, LIBXSTREAM_OZAKI_SYMMETRIZE = 2 } libxstream_ozaki_flags_t;

/* Per-side preprocessing cache; dim is the outer dimension (M for A, N for B). */
typedef struct libxstream_ozaki_cache_side_t {
  const void* ptr;
  int dim, K, ld, trans;
  void* d_slices;
  void* d_exp;
  size_t slices_size, exp_size;
  unsigned int fingerprint; /* content fingerprint to detect in-place modifications */
  int grade[LIBXSTREAM_OZAKI_GRADE_NSTATS], graded; /* certificate statistics of the cached operand, if any */
} libxstream_ozaki_cache_side_t;

typedef struct libxstream_ozaki_cache_t {
  libxs_lock_t lock;
  volatile LIBXS_ATOMIC_LOCKTYPE nusers;
  int flags; /* bitmask: 1=A, 2=B */
  int last_cutoff; /* occupancy-derived Scheme-1 cutoff cached across calls (reused on cache hit to skip D2H readback) */
  size_t nhits, nmisses; /* per operand looked up (libxstream_ozaki_info) */
  libxstream_ozaki_cache_side_t a, b;
} libxstream_ozaki_cache_t;

/**
 * Persistent workspace for the complex path, kept per context and grown on demand rather than
 * created and destroyed per call: on a device whose runtime has no memory pool that churn
 * dominates the wall clock.
 *
 * Separate allocations rather than pieces carved from the scratch arena: a carved pointer is an
 * offset into one allocation, and clSetKernelArg cannot express an offset. The real path's
 * kernels take a (base, index) pair for exactly that reason (libxstream_ozaki_set_ptr_base),
 * but the block-embedding kernels take plain pointers, so carving would fail every launch and
 * the call would fall back to host embedding without saying so. Reuse gets the same saving and
 * needs no kernel change.
 */
typedef struct libxstream_ozaki_zwork_t {
  void* ptr[6];
  size_t size[6];
} libxstream_ozaki_zwork_t;


/**
 * Device scratch arena for the transient buffers of one call: the residue planes, the device
 * copy of C, and the operand uploads. They are carved from one allocation that outlives the
 * call instead of being created and destroyed per call, which on a device without a memory pool
 * is what dominates the wall clock (libxstream's pool is gated on USM).
 *
 * Per context, because that is what a BLAS interceptor can use: it holds one context for the
 * process and has no way to be handed memory by the application. A caller that does own device
 * memory can install it instead (libxstream_ozaki_scratch_set), in which case the arena is
 * never grown or freed here.
 *
 * The arena is claimed for the duration of a call, so a second call on the same context does
 * not wait for it: it falls back to per-call allocation. That is the same property a cuBLAS
 * handle's workspace has, and it keeps the footprint one arena rather than one per thread; a
 * caller that wants concurrency without the fallback should use a context per thread.
 *
 * A device bounds what one allocation can be (CL_DEVICE_MAX_MEM_ALLOC_SIZE), and a large call
 * needs more: the arena is therefore up to LIBXSTREAM_OZAKI_SCRATCH_NBLK blocks, each within
 * that bound. A buffer is carved from the first block with room, and a call that finds none
 * adds a block; blocks only ever grow in number, so a repeated shape allocates nothing.
 */
typedef struct libxstream_ozaki_scratch_t {
  void* ptr[LIBXSTREAM_OZAKI_SCRATCH_NBLK]; /* blocks, NULL until used, the first first */
  size_t size[LIBXSTREAM_OZAKI_SCRATCH_NBLK]; /* capacity of each block */
  size_t used[LIBXSTREAM_OZAKI_SCRATCH_NBLK]; /* bump offsets, meaningful only while claimed */
  size_t pending; /* what the claim announced and the call has not carved yet */
  size_t limit; /* upper bound for growth (LIBXSTREAM_OZAKI_ARENA), 0 disables the arena */
  size_t blkmax; /* largest block, the device's allocation bound (0: none known) */
  int owned; /* 1: allocated here, grown on demand, freed at destroy; 0: caller's */
  volatile LIBXS_ATOMIC_LOCKTYPE busy;
} libxstream_ozaki_scratch_t;

/**
 * Ozaki-1 kernel specialization key: compile-time cutoff.
 * bounds: 0 = tile-aligned, 1 = bounds-checked variant.
 * tm/tn: output tile baked into the kernel (size-aware selection).
 * rtm/rtn: register tiling, likewise size-aware - it decides both the
 * work-group size and the tile granularity, so the two travel together.
 */
typedef struct libxstream_ozaki_kernel_key_t {
  int cutoff;
  int bounds;
  int tm, tn;
  int rtm, rtn;
} libxstream_ozaki_kernel_key_t;

/* Ozaki-1 kernel set: one entry per registry specialization. */
typedef struct libxstream_ozaki_kernel_set_t {
  cl_kernel kern_fused;
} libxstream_ozaki_kernel_set_t;

/* Ozaki-2 kernel key: output tile and bounds variant (Scheme 2 has no cutoff) */
typedef struct libxstream_ozaki_crt_kernel_key_t {
  int bounds;
  int tm, tn;
  int rtm, rtn;
  int nmoduli; /* the reconstruction tables are sized by it, so it specializes too */
  int trunc; /* a certified count keeps the truncation of the configured one */
} libxstream_ozaki_crt_kernel_key_t;

/**
 * Ozaki-2 preprocessing per modulus count: both kernels write one residue plane per
 * modulus and truncate the significand to what those moduli carry, so a context that
 * serves more than one modulus count needs one of these per count. scale_beta is not
 * here because it touches neither.
 */
typedef struct libxstream_ozaki_crt_variant_t {
  cl_kernel kern_preprocess_a, kern_preprocess_b;
  /* Complex 3M on residues (OZAKI_COMPLEX_3M), a program of their own: NULL until built. */
  cl_kernel kern_pre3m_a, kern_pre3m_b, kern_sum3, kern_combine3;
  int pass3m; /* the 3M kernels: 0 not built yet, 1 built, -1 failed */
  int nmoduli, trunc;
} libxstream_ozaki_crt_variant_t;

/**
 * Ozaki-2 kernel set: one entry per registry specialization. kern_reduce is the
 * separate reconstruction pass (LIBXSTREAM_OZAKI_UNFUSE) and NULL when the epilogue is fused;
 * it shares the specialization because it must agree with the GEMM on the tile,
 * the register tiling and hence the blocked residue layout.
 */
typedef struct libxstream_ozaki_crt_kernel_set_t {
  cl_kernel kern_fused;
  cl_kernel kern_reduce;
  int lds; /* operands shared in local memory (OZAKI_LDS): the GEMM takes (modulus, tile) units */
  int nmoduli; /* the count the set was built for, which the units are counted in */
} libxstream_ozaki_crt_kernel_set_t;

/* Ozaki session state; libxstream_ozaki_init sets every tuning parameter (0 = auto) */
struct libxstream_ozaki_t {
  /* Ozaki-1: preprocessing + scale kernels (shared across specializations) */
  cl_kernel kern_preprocess_a;
  cl_kernel kern_preprocess_b;
  cl_kernel kern_scale_beta;
  /* Ozaki-1: registry of cutoff-specialized fused kernels */
  libxs_registry_t* kernel_registry;
  libxs_lock_t kernel_lock;
  char base_flags[1024]; /* base compile flags (without OZAKI_CUTOFF) */
  char base_options[128]; /* build options (e.g. -cl-intel-256-GRF-per-thread) */
  /* CRT GEMM-mode kernels (Scheme-2 tiled path) */
  cl_kernel kern_crt_scale_beta;
  /* Ozaki-2: registry of tile-specialized fused kernels */
  libxs_registry_t* crt_registry;
  /* Ozaki-2: registry of preprocessing kernels, keyed by modulus count */
  libxs_registry_t* crt_variants;
  char crt_flags[2048]; /* base compile flags (without BM/BN and without the modulus count) */
  char crt_pp_tile[96]; /* tile flags the preprocessing program compiles with */
  char crt_options[128]; /* build options for CRT kernels */
  int use_double; /* 1: fp64, 0: fp32 */
  int sg; /* sub-group size used for compilation */
  int ndecomp; /* number of decomposition components (slices or moduli, per active kind) */
  int nslices; /* Ozaki-1: number of mantissa slices (compiled into Scheme-1 kernels) */
  int nmoduli; /* Ozaki-2: number of CRT moduli (compiled into Scheme-2 kernels) */
  int crt_lgk; /* Ozaki-2: accumulation headroom in bits (see libxstream_ozaki_crt_lgk). */
  int nmoduli_max; /* Ozaki-2: modulus count the residue planes are sized for. */
  int crt_trunc; /* Ozaki-2: significand bits dropped at the active modulus count. */
  int kind; /* resolved: 1 = ozaki1 int8, 2 = ozaki2 int8 (CRT), 3 = adaptive */
  int ozflags; /* bitmask: LIBXSTREAM_OZAKI_TRIANGULAR | LIBXSTREAM_OZAKI_SYMMETRIZE */
  int oztrim; /* Precision levels to trim (~2 bits each); negative buys precision back. */
  int cutoff_base; /* Scheme-1 pair cutoff before trim (the slices the significand needs). */
  int verbosity; /* 0: quiet, 1: info, 2+: debug */
  /* block sizes for preprocessing WGs */
  int bm_pre, bn_pre, bk_pre;
  /** tcgen05's B column block (OZAKI_BBLOCK=2), to which N is padded; 0 otherwise */
  int bs_nb;
  /**
   * Output tile size. tm/tn hold the largest legal tile (the upper bound for
   * selection); tm_req/tn_req are explicit user overrides (0 = auto), in which
   * case selection is bypassed and tm/tn are used verbatim.
   */
  int tm, tn;
  int tm_req, tn_req;
  /* Device compute units: saturation target for size-aware tile selection. */
  int nunits;
  int tile_sat; /* divisor for nwg_min: nunits / tile_sat work-groups */
  /* work-group size ceiling of tile selection below the hardware bound (0 = max_wgs) */
  int wgs_max;
  int crt_wgs_big; /* the same ceiling for Scheme 2's promoted pair (0 = wgs_max) */
  size_t max_wgs; /* work-group size bound (halved under 256-GRF) */
  /**
   * register tiling: sub-tiles per sub-group (compiled into kernel). crt_rtm may differ from
   * rtm when adaptive (kind=3) uses HIER+GRF128 for CRT while Scheme 1 uses GRF256. crt_rtn
   * likewise: the two schemes prefer opposite aspect ratios under MMA (Scheme 1 peaks at RTN=2,
   * Scheme 2 keeps gaining up to RTN=8), so the column tiling is per-scheme rather than shared.
   */
  int rtm, rtn, crt_rtm, crt_rtn;
  /**
   * The next step of register tiling, or the same pair when there is none. More accumulators
   * per work-item is the only way to spend a fixed work-group budget on more output per thread,
   * and it pays once the problem is large enough to keep the device busy with the coarser tile
   * granularity it implies, but loses below that. So it is a per-call choice like the tile: see
   * libxstream_ozaki_rtile_select, which picks between this pair and the base one and hands the
   * result to the registry key.
   */
  int rtm_big, rtn_big, crt_rtm_big, crt_rtn_big;
  int crt_grf256; /* the 4x4 CRT specialization alone builds with 256 GRF (see libxstream_ozaki_init) */
  int ku; /* K-loop unroll factor (compiled into kernel) */
  int sb; /* Scheme-1 slice-block width for the pair loop (1 = unblocked) */
  int rc; /* DPAS repeat count: 8 (default) or 4 (split) */
  int nv_mma; /* NV MMA path enabled (m16n8k32, SG=32) */
  int amd_mfma; /* AMD matrix cores (32x32 tiles, SG=64): 1=32x32x16 (CDNA3), 2=32x32x32 (CDNA4) int8 */
  int amd_wmma; /* AMD WMMA (16x16x16 tiles, SG=32): 1=RDNA3, 2=RDNA4 int8 */
  int amd_dma; /* CDNA4: the operands shared in local memory are loaded straight into it (AMD_LDS_DMA) */
  /**
   * The unfused GEMM takes units of (modulus, tile): work-groups per compute unit that take them
   * in turn, or the total if negative; 0 launches one work-group per tile. By default one per
   * compute unit for every unfused GEMM on NVIDIA, and on AMD where the operands are shared in
   * local memory by direct loads (amd_dma); LIBXSTREAM_OZAKI_PERSIST applies it to every
   * unfused GEMM (persist_all).
   */
  int persist, persist_all;
  int pingpong; /* direct loads into local memory: half the waves a phase behind (AMD_LDS_PINGPONG) */
  int nv_lds; /* mma.sync: the warps share their operands in local memory (OZAKI_LDS, opt-in) */
  int nv_consumer; /* int8 mma.sync on compute capability 12.x: one coherent configuration (consumer parts) */
  /**
   * NVIDIA GPU (devinfo->nv level, 0 = not NVIDIA). Scheme selection needs it: every Scheme-2
   * improvement of this port is NVIDIA-side, so the crossover model does not describe that
   * device.
   */
  int nv;
  int u8; /* Sch.2: unsigned residues (moduli<=256) rather than signed i8 */
  /**
   * Warp-group MMA (Hopper): the fused CRT kernel carries markers that the host
   * splices into real wgmma instructions, since OpenCL C cannot express them.
   * A marker-only kernel accumulates nothing, so a failed splice must never be
   * used - libxstream_ozaki_get_crt_kernel refuses the kernel instead.
   */
  int wgmma;
  /* tcgen05 (Blackwell): warp-group geometry with accumulators in tensor memory, spliced too */
  int tcgen05;
  /* tcgen05 warp-specialized (default, but bf16 with unsigned residues or on SM 10.3): a producer and an issuer warp, two accumulators by unit (1, int8) or by fold segment (2, bf16) */
  int tc_ws;
  /* deferred MMA wait: -1 for the full tile only, where it pays; 0 and 1 force it off or on */
  int wgmma_defer;
  /* B staging depth of the deferred-wait loop, 2 or 3 (LIBXSTREAM_OZAKI_WGMMA_STAGES). */
  int wgmma_stages;
  /**
   * Unfused reconstruction: the GEMM stores residue bytes and a second kernel
   * reconstructs C. Trades one round trip through global memory for the
   * per-work-item group-value frame the fused epilogue has to keep live across
   * the modulus loop, which is what makes that epilogue memory-bound.
   */
  int unfuse;
  /**
   * Complex GEMM as three real products on the residues (OZAKI_COMPLEX_3M) rather than
   * one embedded product (4M): 1 always, 0 never, -1 (unset) from complex3m_min on, the
   * cube root of M*N*K (LIBXSTREAM_OZAKI_COMPLEX_3M_MIN). Applies where libxstream_ozaki_enqueue_crt3m does, else
   * 4M runs.
   */
  int complex3m, complex3m_min;
  /**
   * Precision detection (LIBXSTREAM_OZAKI_TZDETECT): the preprocessing reports how many low
   * bits of the aligned mantissas are provably zero, which is how far MANT_TRUNC could shift
   * losslessly and hence how many moduli the data actually needs. It only reports: acting on it
   * needs a kernel variant per modulus count, since the reconstruction tables are emitted per
   * NMODULI.
   */
  int tzdetect;
  /**
   * Certified modulus count (LIBXSTREAM_OZAKI_CERTIFY): the GEMM runs on the fewest moduli
   * that hold the product, never more than configured. 1: as bounded by a K-group's length,
   * 2: as bounded by the operands' row and column norms (the preprocessing forms them), 0: as
   * configured. The operands keep the configured truncation, hence all reconstruct the same
   * exact integer.
   */
  int certify;
  /**
   * Exponent windows (LIBXSTREAM_OZAKI_WINDOWS): a row of A or a column of B is taken as up to
   * this many operands, window w holding the bits w aligned widths below its alignment, and the
   * GEMM runs once per pair of windows whose indexes sum below the count, into the same C.
   * Elements below the first window then still count, which an operand spanning more binades
   * than one aligned value needs. 1 is the plain alignment, 0 leaves the count to the
   * certificate (up to LIBXSTREAM_OZAKI_WINDOWS_AUTO), and without a certificate it is the count.
   */
  int nwindows;
  /**
   * Accuracy certificate (LIBXSTREAM_OZAKI_GRADE): per K-group and N-panel, the fewest windows
   * whose truncation error stays below grade * u * |A||B| everywhere (u the unit roundoff),
   * else the device's BLAS computes that part, else the host's (the call declines, see native).
   * Negative is K, the bound of the native GEMM, and 0 disables the certificate.
   */
  double grade;
  /* The last call declined for accuracy (NULL otherwise): the host's native GEMM computes it. */
  const char* native;
  /**
   * The per-element certificate (LIBXSTREAM_OZAKI_GRADE_ELEM): none (0), on the vector units (1),
   * or as one more GEMM of stacked operands on the matrix engines (2), which falls back to 1;
   * 3, the default, tries bordered operands first (about the GEMM it certifies, not four of
   * them), which settle it unless zero elements leave the stacked ones a lower count.
   */
  int grade_kind;
  /* Its kernels, compiled on first use: built (1), not yet (0), or failed (-1). */
  cl_kernel kern_grade_elem, kern_grade_stack, kern_grade_check;
  int grade_elem;
  /**
   * Parts of GEMMs (K-group and panel) the certificate graded: all of them, then by outcome:
   * windows from the statistics, windows per element, the device's BLAS, declined to the native
   * GEMM, not certified. Reported at teardown (libxstream_ozaki_destroy) with the most windows.
   */
  size_t ngraded[6];
  int nwin_peak;
  int pb; /* CRT modulus batching factor (compiled into kernel) */
  int hier; /* Hierarchical CRT: two-level Garner (compiled into kernel) */
  int crt_hier; /* resolved hierarchical reconstruction, as compiled */
  int fraccrt; /* resolved fractional-CRT mode (0 = exact reconstruction) */
  int use_sym; /* symmetric residues |r| <= m/2 (needs the u8 table) */
  int use_bf16; /* Sch.2 carrier is bf16 rather than int8 (WIP: splice only) */
  int mbits; /* Sch.2 width of the moduli: 8, or 9 with the bf16 carrier (LIBXSTREAM_OZAKI_MBITS) */
  /**
   * Registers per thread the spliced fused GEMM is capped to, 0 for the default, overriding the
   * cap the resident tile derives (see libxstream_ozaki_wgmma_resident). As a blanket setting
   * it loses: on the 128x256 tile the registers ARE the accumulators, so a cap spills them.
   */
  int maxnreg;
  /**
   * Registers per work-group (CL_DEVICE_REGISTERS_PER_BLOCK_NV), 0 where unknown,
   * and the tile count per compute unit below which the 128x256 tile yields to the
   * resident 128x128 one (LIBXSTREAM_OZAKI_WGMMA_RESIDE, 0 disables). The resident form is
   * never selected without the register count, because its cap derives from it and
   * uncapped the same tile loses at every size.
   */
  int nv_regs, wgmma_reside;
  /**
   * Bound on M * K * (wide tiles per compute unit) for the resident tile
   * (LIBXSTREAM_OZAKI_WGMMA_RESIDE_MKT, 0 disables the bound). Past it the resident tile's doubled
   * A traffic outweighs the epilogue it hides behind a second work-group.
   */
  double wgmma_reside_mkt;
  /**
   * Compile-time specializations of the CRT GEMM, each 0 for the kernel's own default. bounds=0
   * drops the output-range tests, which is valid only where the shape is a whole number of
   * tiles; alpha_one and first assert the epilogue's two common arguments. All three are
   * neutral where the kernel is bandwidth- and issue-bound rather than instruction-bound, so
   * they are opt-in for a part or a shape where that balance differs.
   */
  int nobounds, alpha_one, first_only;
  double xover; /* Scheme-1/2 crossover weight: reconstruction cost per Garner op vs int8 MAC */
  int maxk; /* max K per preprocessing pass (0 = no grouping) */
  /**
   * N-panel width for the pipelined Scheme-2 path (0 = auto, 1 = disabled).
   * Panels split the columns of B and C, so each panel owns a disjoint block
   * of C: unlike a K-split it adds no repeated read-modify-write of C, and
   * panel GEMMs are mutually independent. See libxstream_ozaki_npanel.
   */
  int npanel;
  int kchunk; /* K per launch of the unfused Scheme-2 GEMM (0 = all), LIBXSTREAM_OZAKI_KCHUNK */
  int kwindow; /* terms an accumulator holds, where OZAKI_MAXK exceeds them: bounds the K-chunks (0 = none) */
  int biggrf; /* Ozaki-local 256-GRF decision */
  /* Main stream (set per libxstream_ozaki_enqueue call for pool realloc sync) */
  libxstream_stream_t* stream;
  /* Persistent helper streams for overlapped preprocessing */
  libxstream_stream_t *stream_a, *stream_b;
  /* Persistent synchronization events */
  libxstream_event_t *evt_prep_a, *evt_prep_b;
  /**
   * Per-slot events for the N-panel pipeline: evt_slot[i] is recorded after
   * the GEMM consuming slot i, so a later panel reusing that slot can wait on
   * it without serializing against the immediately preceding panel.
   */
  libxstream_event_t* evt_slot[LIBXSTREAM_OZAKI_NSLOTS];
  libxstream_event_t* evt_panel; /* GEMM completion, gates the panel D2H */
  /* Preprocessing cache (LIBXSTREAM_OZAKI_CACHE env, bitmask: 1=A, 2=B, 3=both). */
  libxstream_ozaki_cache_t cache;
  libxstream_ozaki_scratch_t scratch;
  libxstream_ozaki_zwork_t zwork;
  /* Complex GEMM block-embedding kernels (construct A_hat, B_hat, finalize) */
  cl_kernel kern_zgemm_block_construct_a;
  cl_kernel kern_zgemm_block_construct_b_n;
  cl_kernel kern_zgemm_block_construct_b_t;
  cl_kernel kern_zgemm_block_finalize;
  int zblock; /* the kernels above: 0 not built yet, 1 built, -1 failed */
  /* serialization of the device hook, last decline */
  libxs_lock_t lock;
  const char* declined;
};

/* Selected output tile (BM x BN) for one GEMM call. */
typedef struct libxstream_ozaki_tile_t {
  int m, n;
} libxstream_ozaki_tile_t;

/**
 * Compute a lightweight fingerprint by sampling matrix elements at
 * deterministic positions. Catches in-place modifications that
 * pointer comparison alone cannot detect. The extents are passed
 * per layout rather than as a transpose flag, since the flag implies
 * opposite extents for A and B.
 */
LIBXSTREAM_API_INTERN unsigned int libxstream_ozaki_cache_fingerprint(const void* ptr, size_t elem_size, int ncontig, int nld, int ld);

LIBXS_API_INLINE int libxstream_ozaki_count_pairs(int nslices, int co, int flags)
{
  int sa, n = 0;
  for (sa = 0; sa < nslices && sa <= co; ++sa) {
    const int sb_start = (0 != (flags & LIBXSTREAM_OZAKI_TRIANGULAR)) ? sa : 0;
    const int sb_end = nslices < (co + 1 - sa) ? nslices : (co + 1 - sa);
    int sb;
    for (sb = sb_start; sb < sb_end; ++sb) {
      ++n;
      if (0 != (flags & LIBXSTREAM_OZAKI_SYMMETRIZE) && sa != sb) ++n;
    }
  }
  return n;
}


/** Embedded source of the Ozaki-1 (scheme 1) or Ozaki-2 kernels (otherwise). */
LIBXSTREAM_API_INTERN const char* libxstream_ozaki_source(int scheme);

/**
 * Initialize a context from LIBXS' configuration (NULL: automatic, see libxs_ozaki_config_t), whose
 * zeros ask for the defaults resolved here rather than in each driver. A scheme forces it, otherwise
 * the scheme is adaptive per call. use_double selects FP64 (a device without FP64 support fails).
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_init(libxstream_ozaki_t* ctx, const libxs_ozaki_config_t* config, int use_double);
LIBXSTREAM_API_INTERN void libxstream_ozaki_destroy(libxstream_ozaki_t* ctx);

/**
 * The CRT bit budget, shared with the callers that report or re-select against it.
 * libxstream_ozaki_crt_bits: significand bits nmoduli moduli carry with lgk bits of accumulation
 * headroom. libxstream_ozaki_crt_moduli: the fewest moduli carrying that many. libxstream_ozaki_crt_lgk:
 * the headroom a declared K needs. libxstream_ozaki_crt_nmax: the length of the table. The moduli are those
 * of mbits bits (8, or 9). See the definitions for the accounting.
 *
 * libxstream_ozaki_crt_window is a SEPARATE constraint on the same K and not part of that
 * budget: the moduli decide whether the reconstructed value wraps, the window
 * whether one accumulator overflows before reconstruction ever runs. More moduli
 * do not widen it.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_crt_bits(int nmoduli, int lgk, int mbits);
LIBXSTREAM_API_INTERN int libxstream_ozaki_crt_moduli(int bits, int lgk, int mbits);
LIBXSTREAM_API_INTERN int libxstream_ozaki_crt_nmax(int mbits);
LIBXSTREAM_API_INTERN int libxstream_ozaki_crt_lgk(int maxk);
/** libxstream_ozaki_crt_certified: fewest moduli (at most nmoduli) the certificates admit (negative: none). */
LIBXSTREAM_API_INTERN int libxstream_ozaki_crt_certified(const libxstream_ozaki_t* ctx, int cert_a, int cert_b, int k,
  int trunc, int nmoduli);
LIBXSTREAM_API_INTERN int libxstream_ozaki_crt_window(int use_bf16, int use_sym, int mbits);
/** libxstream_ozaki_grade: fewest windows (at most nmax) the accuracy certificate admits, else 0. */
LIBXSTREAM_API_INTERN int libxstream_ozaki_grade(const libxstream_ozaki_t* ctx, const int sa[], const int sb[], int k,
  int trunc, double target, int nmax, int ngroups);
/**
 * libxstream_ozaki_grade_kernel: a kernel of the per-element certificate (0: grade_elem,
 * 1: grade_stack, 2: grade_check), compiled on first use; NULL if unavailable.
 */
LIBXSTREAM_API_INTERN cl_kernel libxstream_ozaki_grade_kernel(libxstream_ozaki_t* ctx, int which);

/** Preprocessing kernels for one modulus count, compiled on first use. */
LIBXSTREAM_API_INTERN const libxstream_ozaki_crt_variant_t* libxstream_ozaki_crt_variant(libxstream_ozaki_t* ctx, int nmoduli);
/** The same entry once its complex 3M kernels are compiled as well; NULL if they are unavailable. */
LIBXSTREAM_API_INTERN const libxstream_ozaki_crt_variant_t* libxstream_ozaki_crt_variant3m(libxstream_ozaki_t* ctx, int nmoduli);
/** Block-embedding kernels of complex GEMM, compiled on first use; EXIT_FAILURE if unavailable. */
LIBXSTREAM_API_INTERN int libxstream_ozaki_zblock(libxstream_ozaki_t* ctx);

/** Scheme-2 flags for a modulus count and truncation, before the tile specialization. */
LIBXSTREAM_API_INTERN int libxstream_ozaki_crt_base_flags(const libxstream_ozaki_t* ctx, int nmoduli, int trunc,
  char* buf, size_t size);

/** Make nmoduli the active modulus count, dropping operand planes that predate it. */
LIBXSTREAM_API int libxstream_ozaki_crt_select(libxstream_ozaki_t* ctx, int nmoduli);

/**
 * Device scratch (Scheme 2) - see libxstream_ozaki_scratch_t. Both are optional: without
 * them the context grows its own arena on first use, which is what a BLAS
 * interceptor relies on.
 *
 * libxstream_ozaki_scratch_size reports the bytes one call of the given shape can need. It
 * is an upper bound (no cached operand, unpanelled), so it never under-sizes;
 * the internal arena instead grows to the exact requirement of the call.
 *
 * libxstream_ozaki_scratch_set installs caller-owned memory, or reverts to the internal
 * arena and releases it when dev_mem is NULL. Allocate it with
 * libxstream_mem_dev_allocate_hint(..., libxstream_opencl_mem_hint_atomics):
 * the device copy of C is carved from it and that is the hint it would
 * otherwise be allocated with. An arena too small for a given call is not an
 * error - that call falls back to allocating per buffer.
 */
LIBXSTREAM_API size_t libxstream_ozaki_scratch_size(const libxstream_ozaki_t* ctx, char transa, char transb, int M, int N, int K, int lda, int ldb, int ldc);
LIBXSTREAM_API int libxstream_ozaki_scratch_set(libxstream_ozaki_t* ctx, void* dev_mem, size_t nbytes);

/**
 * The arena's first block as it currently stands (NULL when there is none yet), so a caller
 * can see what it is holding or reuse it. Reuse is limited by what the pointer
 * is: without USM it is a token resolved to a cl_mem plus an offset rather than
 * an address, and it belongs to the OpenCL context either way - handing it to
 * another runtime is the OZAKI_CUBLAS_XPTR experiment in samples/ozaki/ozaki_bench.c, which
 * faults by design. It is a device pointer for libxstream and for nothing else.
 */
LIBXSTREAM_API_INTERN void* libxstream_ozaki_scratch_get(const libxstream_ozaki_t* ctx, size_t* nbytes);
/**
 * Size-aware output tile selection: pick the largest legal tile that still
 * saturates the device, breaking ties on least padding waste. rtm/rtn are
 * passed explicitly because Scheme 1 and Scheme 2 may use different register
 * tiling (rtm vs crt_rtm, rtn vs crt_rtn), which changes both the tile
 * granularity and the resulting work-group size. crt names the scheme (Scheme 2's
 * promoted pair may have its own work-group ceiling, crt_wgs_big).
 */
LIBXSTREAM_API_INTERN libxstream_ozaki_tile_t libxstream_ozaki_tile_select(const libxstream_ozaki_t* ctx, int M, int N, int K, int rtm, int rtn, int crt);

/**
 * Register cap under which a warp-group tile keeps two work-groups resident per
 * compute unit, or 0 where the tile has no resident form. Derived from the tile,
 * like the depth and the register tiling: the tile is the one decision per call.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_wgmma_resident(const libxstream_ozaki_t* ctx, int tm, int tn);

/**
 * Register tiling for one call (crt: 0 = Scheme 1, 1 = Scheme 2), as an (m, n) pair of
 * sub-tiles per sub-group rather than an output tile. Takes the larger of the context's two
 * pairs when the problem still yields one tile per compute unit at that granularity, since
 * promoting halves the tile count and loses below that. The result must be fed to
 * libxstream_ozaki_tile_select and to the kernel getter, which key their specializations on it.
 */
LIBXSTREAM_API_INTERN libxstream_ozaki_tile_t libxstream_ozaki_rtile_select(const libxstream_ozaki_t* ctx, int M, int N, int crt);

/**
 * Whether warp-group MMA is reachable on this device, answered by splicing and
 * building a throwaway kernel with the same marker, descriptor geometry (wbk) and
 * shared-memory footprint (lbytes) as the real one. width is the instruction's N
 * (64 or 128) and rs selects the operand form the real kernel will use, since the
 * two do not assemble alike. Build-only, hence no stream: see the definition for
 * why nothing cheaper is conclusive. EXIT_SUCCESS means the path may be enabled.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_wgmma_probe(const libxstream_ozaki_t* ctx, int width, size_t lbytes);

/**
 * Splice real warp-group MMA instructions into the PTX of the entry entry_name.
 *
 * OpenCL C cannot express wgmma: the front-end emits .target sm_90 while the
 * instruction requires sm_90a. The kernel therefore carries comment-only asm
 * markers with the real operands, so the compiler performs register allocation
 * and names them, and this pass rewrites the target and replaces every marker by
 * the instruction sequence using those names. A marker also states the element
 * type and the descriptor strides of the staged B tile (OZAKI_WGMMA_DESC), which
 * makes the PTX alone sufficient: the kernel that writes the layout is the one
 * that describes it, and nothing on the host has to agree with the build.
 *
 * A arrives in registers and only B is described out of shared memory, so every
 * marker carries "a={" and a marker without it is refused rather than guessed at.
 * A marker "// SPLICE " carries the instruction itself (tcgen05), which the pass
 * uncomments: the rest of the line, its operands named by the compiler.
 *
 * fence.proxy.async.shared::cta is not optional: the tiles are written with
 * ordinary shared-memory stores, and wgmma reads them through the async proxy,
 * which the work-group barrier does not order against (wgmma.fence orders
 * register access, not memory). Without it the kernel is correct only while at
 * most one work-group per SM is resident, so it fails only once the grid exceeds
 * the SM count, which is the kind of bug that looks like a size threshold. It
 * comes from its own marker because both fences order a whole round's issues,
 * so the kernel decides how often to pay for them.
 *
 * A positive maxnreg states the register budget of the entry (.maxnreg).
 * Returns the patched text (libxs_free by the caller) or NULL, in which case the
 * kernel must be refused rather than run: markers alone accumulate nothing.
 */
LIBXSTREAM_API char* libxstream_ozaki_wgmma_splice(const char* ptx, size_t size, const char* entry_name, int maxnreg);

/**
 * Whether the device compiler gets the 64-bit mul_hi with a constant operand wrong,
 * found by running it: emulate is then 1, which is LIBXSTREAM_OZAKI_MULHI of the Scheme-2
 * kernels (the high half from 32-bit halves), and 0 otherwise. EXIT_SUCCESS means
 * the probe ran; if not, nothing is known and the caller keeps the built-in.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_mulhi_probe(int* emulate);

/**
 * The matrix engine's bf16 rate over its int8 rate (operations per second), timed
 * on the device with mma.sync. EXIT_SUCCESS means the probe ran and ratio is set.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_carrier_probe(double* ratio);

/**
 * AMD matrix-core level the device compiler accepts (the LIBXSTREAM_AMD levels),
 * test-compiled rather than told by the target's name: 3 CDNA4's 32x32x32 int8 MFMA,
 * 2 CDNA3's 32x32x16, 5 RDNA4's 16x16x16 int8 WMMA, 4 RDNA3's, 1 none of them.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_amd_probe(void);

/**
 * N-panel width for the pipelined path, or N itself when panelling does not
 * apply (small N, too few tiles to keep the device busy, or npanel == 1).
 * Chosen jointly with the tile: the panel must stay a multiple of tn so tiles
 * never straddle a panel boundary, and the per-panel tile count must still
 * saturate the device, otherwise pipelining trades throughput for latency.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_npanel(const libxstream_ozaki_t* ctx, int M, int N, int tm, int tn);
/**
 * libxstream_ozaki_enqueue enqueues the entire GEMM pipeline on stream and returns without
 * synchronizing: the caller must sync the stream before consuming the result. Helper streams
 * (ctx->stream_a/b) and events persist in the context, so no call creates them. On the pool's
 * grow path, the wrapped deallocator syncs all streams before reallocating. dev: 0 for host
 * operands, 1 for device operands, 2 for the per-element certificate's own GEMM (device
 * operands, see libxstream_ozaki_grade_mm), and 3 for the same carving from the arena its
 * caller holds.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_enqueue(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, char transa, char transb, int M, int N, int K, double alpha,
  const void* a, int lda, const void* b, int ldb, double beta, void* c, int ldc, int dev);

/**
 * Complex GEMM via block embedding - GPU-native version.
 * All complex matrices are in standard BLAS interleaved format.
 * alpha and beta each point to 2 consecutive real values [real, imag].
 * All intermediate buffers remain on device - no round-trips through host.
 * Returns EXIT_SUCCESS or EXIT_FAILURE.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_enqueue_complex(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, char transa, char transb, int M, int N, int K,
  const double* alpha, const void* a, int lda, const void* b, int ldb, const double* beta, void* c, int ldc);

/**
 * Complex product C2 = [Re; Im] (2M x N, ld 2M) of op(A) (M x K) and op(B) (K x N), both
 * interleaved complex device operands and op one of 'N', 'T', 'C', by the 3M method on
 * residues; KH comes from libxstream_ozaki_crt3m_kpad. Enqueues nothing and returns EXIT_FAILURE
 * where it does not apply (no unfused reconstruction, bf16 carrier, more than one K-group,
 * kernels missing), so the caller can run the embedded product instead.
 */
LIBXSTREAM_API_INTERN int libxstream_ozaki_enqueue_crt3m(libxstream_ozaki_t* ctx, libxstream_stream_t* stream, char transa, char transb, int M, int N, int K,
  int KH, const void* a, int lda, const void* b, int ldb, void* c2);
/* Half width KH of the 3M operands for a K-term product, or 0 where the method does not apply. */
LIBXSTREAM_API_INTERN int libxstream_ozaki_crt3m_kpad(libxstream_ozaki_t* ctx, int M, int N, int K);

/**
 * Invalidate preprocessing cache entries for the given matrix pointers.
 * This function must be called when matrices are modified outside of
 * libxstream_ozaki_enqueue (e.g., by CPU-side BLAS operations) to prevent stale
 * cached data from being reused. Pass NULL for pointers that should
 * not be invalidated. Thread-safe.
 */
LIBXSTREAM_API void libxstream_ozaki_invalidate(libxstream_ozaki_t* ctx, const void* a, const void* b);

#endif /*LIBXSTREAM_OZAKI_INTERNAL_H*/
