/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/**
 * Compiles every OpenCL kernel, which is otherwise never compiled at all: CI has
 * no GPU and no OpenCL platform, so about 4200 lines of kernel go unchecked.
 *
 * libxstream_opencl_dump instantiates each template without a device, and an
 * OpenCL C compiler then checks the result. Levels are named rather than numbered
 * because the version does not order the feature space: OpenCL 3.0 rebased on 1.2
 * and made the 2.x collectives optional, so a higher number can guarantee less.
 *
 * The DPAS builtins are out of reach for any compiler but the vendor's own, so
 * they are not attempted here. With KERNELS_PTXAS naming NVIDIA's assembler, the
 * NVIDIA flavors are also compiled to PTX and assembled, which checks the
 * operands of their inline PTX that a syntax check accepts unread.
 */
#if defined(LIBXSTREAM_SOURCE)
# include <libxstream/libxstream_source.h>
#else
# include <libxstream/libxstream_opencl.h>
#endif

/**
 * Root of the source tree, which the tests read kernels and headers from. Not a
 * relative path: CTest runs from the build directory, where "../samples" does not
 * exist, whereas the Makefile runs from the source directory, where it does. The
 * build systems state it; the default keeps the in-source case working.
 */
#if !defined(LIBXSTREAM_SRCDIR)
# define LIBXSTREAM_SRCDIR ".."
#endif

#if !defined(KERNELS_CC)
# define KERNELS_CC "clang"
#endif
/* what the NVIDIA runtime targets for the flavors with NV >= 4, and a superset for the others */
#if !defined(KERNELS_PTXARCH)
# define KERNELS_PTXARCH "sm_90"
#endif
#define KERNELS_MAXSRC (1 << 20)

/**
 * Root kernels with the parameters their host supplies: shape and configuration
 * are mandatory and have no defaults, so every level must provide them, and the
 * levels below vary only the language version and the optional features. Taken
 * from the build strings in src/libxstream_ozaki.c rather than invented.
 *
 * INTEL stays below 2: the DPAS path needs 2D-block-read builtins that no compiler
 * but the vendor's own accepts, whereas INTEL=1 reaches only the sub-group builtins
 * clang declares, and below cl3_subgroups the same text takes the layout fallback.
 * NV is not - the warp-group MMA path carries
 * its PTX in comment-only asm markers a host pass splices, so clang compiles it once
 * the inline asm is spelled __asm__ (plain asm is a GNU extension clang rejects in
 * OpenCL C) and the target is nvptx, whose operand constraints the asm uses and a
 * host target need not have. That path is the largest and most intricate part of
 * ozaki2.cl and went uncovered until a stray brace in it reached hardware, where a
 * failed kernel build merely downgrades to mma.sync and every correctness check
 * still passes.
 */
#define KERNELS_OZAKI_BASE \
  "-DBK=32 -DKU=2 -DRC=8 -DSG=16 -DINTEL=0 -DNV=0 -DBM_PRE=16 -DBN_PRE=16" \
  " -DBK_PRE=32 -DOZAKI_SB=1 -DCONSTANT=global -DBM=64 -DBN=64 -DRTM=2 -DRTN=2" \
  " -DOZAKI_CUTOFF=14 -DLU=0"
#define KERNELS_OZAKI_FP64 \
  KERNELS_OZAKI_BASE " -DNSLICES=8 -DUSE_DOUBLE=1 -DMANT_BITS=53" \
  " -DBIAS_PLUS_MANT=1075 -DOZAKI_TRI=0 -DOZAKI_SYM=0"
#define KERNELS_OZAKI_FP32 \
  KERNELS_OZAKI_BASE " -DNSLICES=4 -DUSE_DOUBLE=0 -DMANT_BITS=23" \
  " -DBIAS_PLUS_MANT=150 -DOZAKI_TRI=1 -DOZAKI_SYM=1"
#define KERNELS_OZAKI_SYM \
  KERNELS_OZAKI_BASE " -DNSLICES=8 -DUSE_DOUBLE=1 -DMANT_BITS=53" \
  " -DBIAS_PLUS_MANT=1075 -DOZAKI_TRI=1 -DOZAKI_SYM=1"
/* The host builds the preprocessing, the GEMM and the 3M passes as separate programs. */
#define KERNELS_OZAKI_PREP " -DOZAKI_GEMM_KERNELS=0 -DOZAKI_3M_KERNELS=0"
/* The chunked residue layout (LIBXSTREAM_OZAKI_KCHUNK), which only the preparation varies. */
#define KERNELS_OZAKI_KCHUNK KERNELS_OZAKI_FP64 KERNELS_OZAKI_PREP " -DOZAKI_KCHUNKED=1"
/**
 * The statistics of the accuracy certificate (LIBXSTREAM_OZAKI_GRADE), which only the
 * preparation emits: once per element run of one, and once with four elements in a run,
 * where B reduces each run position over a plane of its own.
 */
#define KERNELS_OZAKI_GRADE KERNELS_OZAKI_FP64 KERNELS_OZAKI_PREP " -DOZAKI_GRADE=8"
#define KERNELS_OZAKI_GRADE4 KERNELS_OZAKI_GRADE " -DOZAKI_CRT_RUN=4"
/* The per-element certificate, a program of its own as the host builds it. */
#define KERNELS_OZAKI_GRADE_ELEM \
  KERNELS_OZAKI_FP64 " -DOZAKI_GRADE=8 -DOZAKI_PREP_KERNELS=0 -DOZAKI_GEMM_KERNELS=0" \
  " -DOZAKI_3M_KERNELS=0 -DOZAKI_GRADE_KERNELS=1"
#define KERNELS_OZAKI_GEMM " -DOZAKI_PREP_KERNELS=0 -DOZAKI_3M_KERNELS=0"
#define KERNELS_OZAKI_3M " -DOZAKI_PREP_KERNELS=0 -DOZAKI_GEMM_KERNELS=0"
/**
 * Warp-group MMA as the host emits it, shape included: SG=32, RTM=1 and RTN=BN/8 are
 * not choices here but what the instruction fixes, so this flavor cannot share
 * KERNELS_OZAKI_BASE.
 *
 * The staging depth is not free either, and is not part of the base: the ring is static
 * local memory, the kernel refuses more of it than the reachability probe validates, and
 * a value over that bound only compiled here because a host C compiler has no
 * local-memory budget to exceed. Each depth below is what libxstream_ozaki_wgmma_depth resolves for
 * this shape at that buffer count, NWAIT included - appending an override instead would
 * redefine the macro, which is an error at the warning level this test compiles with.
 */
#define KERNELS_OZAKI_WG_COMMON \
  "-DBK=32 -DKU=8 -DRC=8 -DSG=32 -DINTEL=0 -DNV=4 -DNV_MMA=1 -DBM_PRE=16" \
  " -DBN_PRE=16 -DBK_PRE=32 -DOZAKI_SB=1 -DCONSTANT=global -DLU=0" \
  " -DNSLICES=8 -DUSE_DOUBLE=1 -DMANT_BITS=53 -DBIAS_PLUS_MANT=1075" \
  " -DOZAKI_TRI=0 -DOZAKI_SYM=0 -DOZAKI_CUTOFF=14" \
  " -DOZAKI_WGMMA=1 -DBM=128 -DBN=256 -DRTM=1" \
  " -DRTN=32 -DOZAKI_WGMMA_DEFER=1"
#define KERNELS_OZAKI_WGMMA_BASE KERNELS_OZAKI_WG_COMMON " -DOZAKI_BBLOCK=1 -DOZAKI_ABLOCK=1"
/**
 * Both realizable buffer counts, because the ring is sized in the preprocessor and the
 * four-buffer case sits exactly ON the bound: an off-by-one in that arithmetic passes at
 * three buffers and fails only here. Three halves the depth to 96 KB, four holds 128 KB.
 */
#define KERNELS_OZAKI_WGMMA_D3 \
  " -DOZAKI_WGMMA_KU=4 -DOZAKI_WGMMA_STAGES=3 -DOZAKI_WGMMA_NWAIT=0"
#define KERNELS_OZAKI_WGMMA_D4 \
  " -DOZAKI_WGMMA_KU=4 -DOZAKI_WGMMA_STAGES=4 -DOZAKI_WGMMA_NWAIT=1"
#define KERNELS_OZAKI_WGMMA KERNELS_OZAKI_WGMMA_BASE KERNELS_OZAKI_WGMMA_D3 " -DOZAKI_U8=1"
#define KERNELS_OZAKI_WGMMA4 KERNELS_OZAKI_WGMMA_BASE KERNELS_OZAKI_WGMMA_D4 " -DOZAKI_U8=1"
/**
 * The two residue representations and the two carriers, because each one selects a
 * different datapath through the same kernel and a build failure in any of them would
 * only show up as a silent fallback at run time. OZAKI_SYMRES is signed, so it leaves
 * OZAKI_U8 off; OZAKI_BF16 exercises the fp32 accumulator and its periodic fold.
 */
#define KERNELS_OZAKI_SYMRES \
  KERNELS_OZAKI_WGMMA_BASE KERNELS_OZAKI_WGMMA_D3 " -DOZAKI_SYMRES=1"
#define KERNELS_OZAKI_BF16_SYMRES \
  KERNELS_OZAKI_WGMMA_BASE KERNELS_OZAKI_WGMMA_D3 " -DOZAKI_SYMRES=1 -DOZAKI_BF16=1"
/* The moduli of 9 bits, which bf16 alone carries: the other table, its group size and residues of C of two bytes. */
#define KERNELS_OZAKI_BF16_SYMRES_M9 KERNELS_OZAKI_BF16_SYMRES " -DOZAKI_MBITS=9"
/**
 * The fifth generation (tcgen05) on the warp-group geometry: A and B by bulk copies in their blocked layouts,
 * four stages at the depth the host resolves for the full tile, both representations of both
 * carriers (bf16 with its fold in tensor memory), and the warp-specialized loop (two accumulators).
 */
#define KERNELS_OZAKI_TCGEN05 \
  KERNELS_OZAKI_WG_COMMON KERNELS_OZAKI_WGMMA_D4 " -DOZAKI_TCGEN05=1 -DOZAKI_ABLOCK=3 -DOZAKI_BBLOCK=2 -DOZAKI_BS_NB=256 -DOZAKI_U8=1"
#define KERNELS_OZAKI_TCGEN05_SYMRES \
  KERNELS_OZAKI_WG_COMMON KERNELS_OZAKI_WGMMA_D4 " -DOZAKI_TCGEN05=1 -DOZAKI_ABLOCK=3 -DOZAKI_BBLOCK=2 -DOZAKI_BS_NB=256 -DOZAKI_SYMRES=1"
#define KERNELS_OZAKI_TCGEN05_BF16_SYMRES \
  KERNELS_OZAKI_WG_COMMON KERNELS_OZAKI_WGMMA_D4 " -DOZAKI_TCGEN05=1 -DOZAKI_ABLOCK=3 -DOZAKI_BBLOCK=2 -DOZAKI_BS_NB=256 -DOZAKI_SYMRES=1 -DOZAKI_BF16=1"
#define KERNELS_OZAKI_TCGEN05_WS KERNELS_OZAKI_TCGEN05 " -DOZAKI_TC_WS=1"
#define KERNELS_OZAKI_TCGEN05_SEG KERNELS_OZAKI_TCGEN05_WS " -DOZAKI_TC_SEG=512 -DOZAKI_TC_SEG_KMIN=0"
#define KERNELS_OZAKI_TCGEN05_UNIT KERNELS_OZAKI_TCGEN05_WS " -DOZAKI_TC_SEG=0"
/* Symmetric residues fold in fp32; the probes: two pairs of accumulators, the integer fold, no fold at all. */
#define KERNELS_OZAKI_TCGEN05_BF16_SYMRES_WS2 KERNELS_OZAKI_TCGEN05_BF16_SYMRES " -DOZAKI_TC_WS=2"
#define KERNELS_OZAKI_TCGEN05_BF16_SYMRES_M9 KERNELS_OZAKI_TCGEN05_BF16_SYMRES " -DOZAKI_MBITS=9"
#define KERNELS_OZAKI_TCGEN05_BF16_SYMRES_WS2_M9 KERNELS_OZAKI_TCGEN05_BF16_SYMRES_WS2 " -DOZAKI_MBITS=9"
/* AMD matrix cores as the host emits them: one wave per sub-group, the 32x32 tile, signed residues, B by columns. */
#define KERNELS_OZAKI_MFMA_CORE \
  "-DBK=32 -DKU=2 -DRC=8 -DSG=64 -DINTEL=0 -DNV=0 -DBM_PRE=16 -DBN_PRE=16" \
  " -DBK_PRE=32 -DOZAKI_SB=1 -DCONSTANT=global" \
  " -DOZAKI_CUTOFF=14 -DLU=0 -DNSLICES=8 -DUSE_DOUBLE=1 -DMANT_BITS=53" \
  " -DBIAS_PLUS_MANT=1075 -DOZAKI_TRI=0 -DOZAKI_SYM=0"
#define KERNELS_OZAKI_MFMA_BASE KERNELS_OZAKI_MFMA_CORE " -DBM=128 -DBN=128 -DRTM=2 -DRTN=2"
#define KERNELS_OZAKI1_MFMA KERNELS_OZAKI_MFMA_BASE " -DAMD_MFMA=1"
#define KERNELS_OZAKI_MFMA KERNELS_OZAKI_MFMA_BASE " -DAMD_MFMA=1 -DOZAKI_SYMRES=1 -DOZAKI_BKMAJOR=1"
#define KERNELS_OZAKI_MFMA4 KERNELS_OZAKI_MFMA_BASE " -DAMD_MFMA=2 -DOZAKI_SYMRES=1 -DOZAKI_BKMAJOR=1"
/* The waves sharing their operands in local memory (OZAKI_LDS), the 4x4 pair on a 256x256 tile. */
#define KERNELS_OZAKI_MFMA4_LDS \
  KERNELS_OZAKI_MFMA_CORE " -DBM=256 -DBN=256 -DRTM=4 -DRTN=4 -DAMD_MFMA=2 -DOZAKI_SYMRES=1" \
  " -DOZAKI_BKMAJOR=1 -DOZAKI_LDS=1"
/* mma.sync (no warp-group MMA), int8 as the host emits it: KU=1, B interleaved by four K. */
#define KERNELS_OZAKI_MMA_CORE \
  "-DBK=32 -DKU=1 -DRC=8 -DSG=32 -DINTEL=0 -DNV=4 -DNV_MMA=1 -DBM_PRE=16 -DBN_PRE=16" \
  " -DBK_PRE=32 -DOZAKI_SB=1 -DCONSTANT=global -DLU=0 -DNSLICES=8" \
  " -DUSE_DOUBLE=1 -DMANT_BITS=53 -DBIAS_PLUS_MANT=1075 -DOZAKI_TRI=0" \
  " -DOZAKI_SYM=0 -DOZAKI_CUTOFF=14 -DOZAKI_U8=1 -DOZAKI_BVNNI=1 -DBM=128 -DBN=128"
#define KERNELS_OZAKI_MMA KERNELS_OZAKI_MMA_CORE " -DRTM=2 -DRTN=2"
/* The warps sharing their operands in local memory: bands split evenly (RTM by NTN, RTN by NTM). */
#define KERNELS_OZAKI_MMA_LDS KERNELS_OZAKI_MMA_CORE " -DRTM=4 -DRTN=4 -DOZAKI_LDS=1"
/* WMMA: one wave32 per sub-group, 16x16 tiles, either residue representation. */
#define KERNELS_OZAKI_WMMA_BASE \
  "-DBK=32 -DKU=2 -DRC=8 -DSG=32 -DINTEL=0 -DNV=0 -DBM_PRE=16 -DBN_PRE=16" \
  " -DBK_PRE=32 -DOZAKI_SB=1 -DCONSTANT=global -DBM=64 -DBN=64 -DRTM=2 -DRTN=2" \
  " -DOZAKI_CUTOFF=14 -DLU=0 -DNSLICES=8 -DUSE_DOUBLE=1 -DMANT_BITS=53" \
  " -DBIAS_PLUS_MANT=1075 -DOZAKI_TRI=0 -DOZAKI_SYM=0"
#define KERNELS_OZAKI1_WMMA KERNELS_OZAKI_WMMA_BASE " -DAMD_WMMA=2"
#define KERNELS_OZAKI_WMMA3 KERNELS_OZAKI_WMMA_BASE " -DAMD_WMMA=1 -DOZAKI_BKMAJOR=1"
#define KERNELS_OZAKI_WMMA KERNELS_OZAKI_WMMA_BASE " -DAMD_WMMA=2 -DOZAKI_BKMAJOR=1"
#define KERNELS_OZAKI_WMMA_SYMRES KERNELS_OZAKI_WMMA_BASE " -DAMD_WMMA=2 -DOZAKI_SYMRES=1 -DOZAKI_BKMAJOR=1"
/**
 * DBM as dbm_opencl.c composes it, atomics included: the prototype form the host
 * emits for an Intel device below OpenCL 2.0, and the inline-PTX add it emits for
 * NVIDIA. The per-task flavors are the sub-group broadcast, which the kernel
 * refuses without SG_EXACT, so the Intel one is compiled only where the level
 * provides sub-groups and NVIDIA's at every level. Block reads are vendor builtins.
 * The kernel names its header as <opencl/...>, which resolves against libxstream/.
 */
#define KERNELS_DBM_BASE "-I" LIBXSTREAM_SRCDIR "/libxstream -DGPU -DCONSTANT=global -DSM=0 -DLU=0 -DPFORMAT=8 -DBK=8 -DTAN=2"
#define KERNELS_DBM_ATOMICS " -DATOMIC_PROTOTYPES=1 -D\"ATOMIC_ADD_GLOBAL(A,B)=atomic_add(A,B)\""
#define KERNELS_DBM_ATOMICS_NV " -DTA=long -D\"ATOMIC_ADD_GLOBAL(A,B)=atomic_add_global_xchg(A,B)\""
#define KERNELS_DBM_FLAT KERNELS_DBM_BASE KERNELS_DBM_ATOMICS \
  " -DBN=8 -DSG=0 -DINTEL=0 -DNV=0 -DWG=0 -DDBM_M=23 -DDBM_N=23 -DDBM_K=23"
#define KERNELS_DBM_SGB KERNELS_DBM_BASE KERNELS_DBM_ATOMICS \
  " -DBN=8 -DSG=16 -DINTEL=1 -DNV=0 -DWG=64 -DMAX_M=23 -DSGBCST"
#define KERNELS_DBM_SGB_NV KERNELS_DBM_BASE KERNELS_DBM_ATOMICS_NV \
  " -DBN=2 -DSG=32 -DINTEL=0 -DNV=1 -DWG=64 -DMAX_M=23 -DSGBCST"
/**
 * SYRK: the generic kernel, the host's hard-coded plan (SYRK_*), and the sub-group code version (Intel),
 * whose header resolves against libxstream/ like DBM's.
 */
#define KERNELS_SYRK_BASE "-I" LIBXSTREAM_SRCDIR "/libxstream "
#define KERNELS_SYRK_FIXED \
  " -DLU=-1 -DSYRK_TRANS=0 -DSYRK_TWOK=0 -DSYRK_HASD=1 -DSYRK_UPPER=0 -DSYRK_LDA=1088 -DSYRK_LDB=1088"
#define KERNELS_SYRK_SG KERNELS_SYRK_BASE "-DGPU -DSG=16 -DINTEL=1 -DSYRK_SG=1 "
/**
 * SMM in the shape that broadcasts A to its columns (BM == SM, BN == BK == 1, so
 * WRK == SM), with the host's Intel atomics below OpenCL 2.0. The work-group
 * broadcast needs the 2.x collectives, which no level states.
 */
#define KERNELS_SMM_BCST \
  "-DT=float -DGPU=1 -DCONSTANT=global -DWG=16 -DSG=16 -DINTEL=1 -DFN=smm -DREPEAT=1" \
  " -DLU=0 -DSM=16 -DSN=16 -DSK=16 -DBS=1 -DVL=4 -DBM=16 -DBN=1 -DBK=1 -DTAN=1" \
  " -DATOMIC_PROTOTYPES=1 -D\"ATOMIC_ADD_GLOBAL(A,B)=atomic_add(A,B)\"" \
  " -D\"BARRIER(A)=barrier(A)\""


/**
 * GRID as grid_opencl.c composes it, for lmax = 2 and 8x4x4 tiles: collocation of the plain density
 * (GRID_FUNC_AB) in an orthorhombic and a general cell, with the centred model and its window, with the
 * single-precision tails, pruned (centred, orthorhombic), and with border masks (CP2K's rules); integration
 * without and with forces and virial (whose window takes the moments of w' too), with border masks, for a
 * general cell, and of tau. The kernels include CP2K's src/grid/common, which KERNELS_CP2K
 * (CP2K's root) brings in; without it they are stated as not attempted.
 */
#define KERNELS_GRID_COMMON "-I" LIBXSTREAM_SRCDIR "/libxstream"
/* the required sub-group size of the main kernels (REQD_SG), emitted for an Intel device with sub-groups */
#define KERNELS_GRID_PLAIN " -DINTEL=0 -DSG=0"
#define KERNELS_GRID_SG16 " -DINTEL=1 -DSG=16"
#define KERNELS_GRID_COLLOCATE KERNELS_GRID_COMMON \
  " -DGRID_FUNC=100 -DNPAB=10 -DNCAB=10 -DLMAX1=3 -DLP1=5 -DTX=8 -DTY=4 -DTZ=4"
#define KERNELS_GRID_INTEGRATE KERNELS_GRID_COMMON " -DENGINE=16 -DROWS=8 -DNPAB=10"
#define KERNELS_GRID_HAB " -DFORCES=0 -DVIRIAL=0 -DTAU=0 -DNCA=10 -DNCB=10 -DLMAX1A=3 -DLMAX1B=3 -DLP1=5"
#define KERNELS_GRID_FV " -DFORCES=1 -DVIRIAL=1 -DTAU=0 -DNCA=35 -DNCB=20 -DLMAX1A=5 -DLMAX1B=4 -DLP1=8"
#define KERNELS_GRID_TAU " -DFORCES=0 -DVIRIAL=0 -DTAU=1 -DNCA=20 -DNCB=20 -DLMAX1A=4 -DLMAX1B=4 -DLP1=7"


/**
 * Raycasting: the solvers (0 Newton, 1 certified, 2 both, queued), a version of fixed degrees or of any
 * degrees up to BEZIER_MAXDEG, roots in order (RAYCASTING_ROOTS), and the optional fold certificate.
 */
#define KERNELS_RAYCASTING "-I" LIBXSTREAM_SRCDIR "/libxstream -DBEZIER_MAXDEG=3 -DRAYCASTING_TRIMMED=1 "
#define KERNELS_RAYCASTING_BICUBIC KERNELS_RAYCASTING "-DRAYCASTING_PU=3 -DRAYCASTING_PV=3 "


/**
 * A flavor is a variant of one kernel's parameters, not of the level: the level
 * says what the language provides, the flavor what the host asked to emit.
 *
 * vendor states what a flavor is emitted for (0 any, 1 NVIDIA, AMD 2 gfx942, 3
 * gfx950, 4 gfx1100, 5 gfx1201), which decides two things at once: the dialect it
 * is instantiated in (NVIDIA's __NV_CL_C_VERSION, which turns on the unroll hints
 * below OpenCL C 2.0, so without it the lint checks a text no driver receives),
 * and the target it is checked against. Inline PTX is validated by the target
 * clang compiles for, and the host is the wrong one: an asm operand constraint
 * that PTX defines and the host target does not fails on that host and passes on
 * another, so the verdict would depend on where the test ran. AMD's matrix
 * builtins exist only for the targets that have the instructions, hence a gfx
 * target rather than amdgcn alone.
 *
 * sg marks a flavor the host emits only for a device with sub-groups, which is
 * then compiled at the levels that provide them (kernels_level_t.sg).
 */
typedef struct { const char* path; const char* flavor; const char* params; int vendor; int sg; int cp2k; } kernels_file_t;

/**
 * A level names what it selects, and states the language its artifact is in and
 * what that language provides. The fp64 flavors need the extension whether or not
 * the host target advertises it, and from OpenCL C 3.0 on the extension and the
 * feature are one fact stated twice: a compiler that checks the pair refuses a
 * build that names only one of them, and the feature does not exist before 3.0.
 */
typedef struct { const char* name; const char* defines; const char* std; const char* ext; int sg; } kernels_level_t;

static const kernels_file_t kernel_files[] = {
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki_gemm3m.cl", "", "", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki1.cl", "fp64", KERNELS_OZAKI_FP64, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki1.cl", "fp32", KERNELS_OZAKI_FP32, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki1.cl", "sym", KERNELS_OZAKI_SYM, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki1.cl", "prep", KERNELS_OZAKI_FP64 KERNELS_OZAKI_PREP, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki1.cl", "gemm", KERNELS_OZAKI_FP64 KERNELS_OZAKI_GEMM, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "fp64", KERNELS_OZAKI_FP64, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "fp32", KERNELS_OZAKI_FP32, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "prep", KERNELS_OZAKI_FP64 KERNELS_OZAKI_PREP, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "kchunk", KERNELS_OZAKI_KCHUNK, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "grade", KERNELS_OZAKI_GRADE, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "grade4", KERNELS_OZAKI_GRADE4, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "gradeelem", KERNELS_OZAKI_GRADE_ELEM, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "gemm", KERNELS_OZAKI_FP64 KERNELS_OZAKI_GEMM, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "3m", KERNELS_OZAKI_FP64 KERNELS_OZAKI_3M, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "wgmma", KERNELS_OZAKI_WGMMA, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "wgmma4", KERNELS_OZAKI_WGMMA4, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "symres", KERNELS_OZAKI_SYMRES, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "bf16sym", KERNELS_OZAKI_BF16_SYMRES, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "bf16symm9", KERNELS_OZAKI_BF16_SYMRES_M9, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "mma", KERNELS_OZAKI_MMA, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "mmalds", KERNELS_OZAKI_MMA_LDS, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05", KERNELS_OZAKI_TCGEN05, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05sym", KERNELS_OZAKI_TCGEN05_SYMRES, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05bf16sym", KERNELS_OZAKI_TCGEN05_BF16_SYMRES, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05ws", KERNELS_OZAKI_TCGEN05_WS, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05seg", KERNELS_OZAKI_TCGEN05_SEG, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05unit", KERNELS_OZAKI_TCGEN05_UNIT, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05bf16symws2", KERNELS_OZAKI_TCGEN05_BF16_SYMRES_WS2, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05bf16symm9", KERNELS_OZAKI_TCGEN05_BF16_SYMRES_M9, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "tcgen05bf16symws2m9", KERNELS_OZAKI_TCGEN05_BF16_SYMRES_WS2_M9, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki1.cl", "mfma", KERNELS_OZAKI1_MFMA, 2, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "mfma", KERNELS_OZAKI_MFMA, 2, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "mfma4", KERNELS_OZAKI_MFMA4, 3, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "mfma4lds", KERNELS_OZAKI_MFMA4_LDS, 3, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "wmma3", KERNELS_OZAKI_WMMA3, 4, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki1.cl", "wmma", KERNELS_OZAKI1_WMMA, 5, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "wmma", KERNELS_OZAKI_WMMA, 5, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_ozaki2.cl", "wmmasym", KERNELS_OZAKI_WMMA_SYMRES, 5, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_syrk.cl", "fp64", KERNELS_SYRK_BASE "-DT=double", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_syrk.cl", "fp32", KERNELS_SYRK_BASE "-DT=float", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_syrk.cl", "fixed", KERNELS_SYRK_BASE "-DT=double" KERNELS_SYRK_FIXED, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_syrk.cl", "vec64", KERNELS_SYRK_BASE "-DT=double -DVT=1 -DSV=2", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_syrk.cl", "vec32",
    KERNELS_SYRK_BASE "-DT=float -DVT=1 -DSV=4 -DRX=8 -DRY=8 -DBK=32", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_syrk.cl", "sg64", KERNELS_SYRK_SG "-DT=double -DRX=4 -DRY=16", 0, 1, 0 },
  { LIBXSTREAM_SRCDIR "/src/kernels/libxstream_syrk.cl", "sg32", KERNELS_SYRK_SG "-DT=float -DRX=4 -DRY=16", 0, 1, 0 },
  { LIBXSTREAM_SRCDIR "/samples/smm/kernels/transpose.cl", "",
    "-DT=float -DSM=32 -DSN=32 -DWG=32 -DCONSTANT=global" /* WG must equal SM */, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/smm/kernels/norms.cl", "", "-DWG=64", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/stencil/kernels/stencil_int8.cl", "", "", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/stencil/kernels/stencil_int8.cl", "intel", "-DINTEL=1 -DSG=16", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/stencil/kernels/stencil_int8.cl", "nv", "-DNV=1 -DSG=32", 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/stencil/kernels/stencil_bf16.cl", "", "-DUSE_BF16=1", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/stencil/kernels/stencil_bf16.cl", "intel", "-DUSE_BF16=1 -DINTEL=1 -DSG=16", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/stencil/kernels/stencil_bf16.cl", "nv", "-DUSE_BF16=1 -DNV=1 -DSG=32", 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/stencil/kernels/stencil_fp32.cl", "", "", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/smm/kernels/multiply.cl", "bcst", KERNELS_SMM_BCST, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/raycasting/kernels/raycasting.cl", "newton",
    KERNELS_RAYCASTING_BICUBIC "-DRAYCASTING_SOLVER=0 -DRAYCASTING_ROOTS=1", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/raycasting/kernels/raycasting.cl", "certified",
    KERNELS_RAYCASTING_BICUBIC "-DRAYCASTING_SOLVER=1 -DRAYCASTING_ROOTS=1", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/raycasting/kernels/raycasting.cl", "queue",
    KERNELS_RAYCASTING_BICUBIC "-DRAYCASTING_SOLVER=2 -DRAYCASTING_ROOTS=1", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/raycasting/kernels/raycasting.cl", "any",
    KERNELS_RAYCASTING "-DRAYCASTING_SOLVER=2 -DRAYCASTING_ROOTS=1", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/raycasting/kernels/raycasting.cl", "roots",
    KERNELS_RAYCASTING_BICUBIC "-DRAYCASTING_SOLVER=1 -DRAYCASTING_ROOTS=4", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/raycasting/kernels/raycasting.cl", "fold",
    KERNELS_RAYCASTING_BICUBIC "-DRAYCASTING_SOLVER=1 -DRAYCASTING_ROOTS=1 -DRAYCASTING_FOLD", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/raycasting/kernels/raycasting.cl", "nv",
    KERNELS_RAYCASTING_BICUBIC "-DRAYCASTING_SOLVER=2 -DRAYCASTING_ROOTS=1", 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/raycasting/kernels/raycasting.cl", "shading",
    KERNELS_RAYCASTING "-DRAYCASTING_SOLVER=0 -DRAYCASTING_ROOTS=4 -DRAYCASTING_SHADING", 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/dbm/kernels/multiply.cl", "flat", KERNELS_DBM_FLAT, 0, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/dbm/kernels/multiply.cl", "sgb", KERNELS_DBM_SGB, 0, 1, 0 },
  { LIBXSTREAM_SRCDIR "/samples/dbm/kernels/multiply.cl", "sgbnv", KERNELS_DBM_SGB_NV, 1, 0, 0 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/collocate.cl", "ortho",
    KERNELS_GRID_COLLOCATE " -DGRID_ORTHO=1 -DFP32=0 -DCENTRED=0 -DWINDOW=0" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/collocate.cl", "general",
    KERNELS_GRID_COLLOCATE " -DGRID_ORTHO=0 -DFP32=0 -DCENTRED=0 -DWINDOW=0" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/collocate.cl", "window",
    KERNELS_GRID_COLLOCATE " -DGRID_ORTHO=1 -DFP32=0 -DCENTRED=1 -DWINDOW=1" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/collocate.cl", "generalwindow",
    KERNELS_GRID_COLLOCATE " -DGRID_ORTHO=0 -DFP32=0 -DCENTRED=1 -DWINDOW=1" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/collocate.cl", "fp32",
    KERNELS_GRID_COLLOCATE " -DGRID_ORTHO=1 -DFP32=1 -DCENTRED=0 -DWINDOW=0" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/collocate.cl", "prune",
    KERNELS_GRID_COLLOCATE " -DGRID_ORTHO=1 -DFP32=0 -DCENTRED=1 -DWINDOW=0 -DPRUNE=1" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/collocate.cl", "border",
    KERNELS_GRID_COLLOCATE " -DGRID_ORTHO=1 -DFP32=0 -DCENTRED=0 -DWINDOW=0 -DBORDER=1" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/integrate.cl", "hab",
    KERNELS_GRID_INTEGRATE KERNELS_GRID_HAB " -DGRID_ORTHO=1 -DCENTRED=0 -DWINDOW=0" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/integrate.cl", "forces",
    KERNELS_GRID_INTEGRATE KERNELS_GRID_FV " -DGRID_ORTHO=1 -DCENTRED=0 -DWINDOW=0" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/integrate.cl", "window",
    KERNELS_GRID_INTEGRATE KERNELS_GRID_FV " -DGRID_ORTHO=1 -DCENTRED=1 -DWINDOW=1" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/integrate.cl", "border",
    KERNELS_GRID_INTEGRATE KERNELS_GRID_FV " -DGRID_ORTHO=1 -DCENTRED=0 -DWINDOW=0 -DBORDER=1" KERNELS_GRID_PLAIN,
    0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/integrate.cl", "general",
    KERNELS_GRID_INTEGRATE KERNELS_GRID_FV " -DGRID_ORTHO=0 -DCENTRED=1 -DWINDOW=1" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/integrate.cl", "tau",
    KERNELS_GRID_INTEGRATE KERNELS_GRID_TAU " -DGRID_ORTHO=1 -DCENTRED=0 -DWINDOW=0" KERNELS_GRID_PLAIN, 0, 0, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/collocate.cl", "sg16",
    KERNELS_GRID_COLLOCATE " -DGRID_ORTHO=1 -DFP32=0 -DCENTRED=0 -DWINDOW=0" KERNELS_GRID_SG16, 0, 1, 1 },
  { LIBXSTREAM_SRCDIR "/samples/grid/kernels/integrate.cl", "sg16",
    KERNELS_GRID_INTEGRATE KERNELS_GRID_FV " -DGRID_ORTHO=1 -DCENTRED=1 -DWINDOW=1" KERNELS_GRID_SG16, 0, 1, 1 }
};
static const kernels_level_t kernel_levels[] = {
  { "floor", "-DLIBXSTREAM_OCLVER_C=120 -DLIBXSTREAM_OCLVER=120", "CL1.2", "+cl_khr_fp64", 0 },
  { "cl3_bare", "-DLIBXSTREAM_OCLVER_C=300 -DLIBXSTREAM_OCLVER=300 -DGPU=1", "CL3.0",
    "+cl_khr_fp64,+__opencl_c_fp64", 0 },
  { "cl3_subgroups",
    "-DLIBXSTREAM_OCLVER_C=300 -DLIBXSTREAM_OCLVER=300 -DGPU=1 -D__opencl_c_subgroups",
    "CL3.0", "+cl_khr_fp64,+__opencl_c_fp64,+__opencl_c_subgroups", 1 }
};
static int kernels_nassembled = 0;


static const char* kernels_cc(void);
static const char* kernels_ptxas(void);
static const char* kernels_cp2k(void);
static char* loads(const char path[]);
static void dirname_of(const char path[], char buffer[], size_t size);
static const char* kernels_target(int vendor);
static int compiles(const char artifact[], const kernels_level_t* level, int vendor, const char flags[]);
static int one(const kernels_file_t* file, const kernels_level_t* level);


int main(void)
{
  const int nfiles = (int)(sizeof(kernel_files) / sizeof(*kernel_files));
  const int nlevels = (int)(sizeof(kernel_levels) / sizeof(*kernel_levels));
  int result = EXIT_SUCCESS, skip = 0, ncp2k = 0, namd = 0, i, j, n = 0;
  int known[6] = {1, 1, 1, 1, 1, 1};
#if defined(__APPLE__)
  /**
   * Apple's clang does not support the OpenCL C extensions these kernels need,
   * so a failure here would report the platform and not the kernels. Stated
   * rather than skipped, and overridden by naming a compiler that can: e.g.
   * KERNELS_CC=$(brew --prefix llvm)/bin/clang.
   */
  if (NULL == getenv("KERNELS_CC")) {
    printf("kernels: NOT ATTEMPTED on this platform"
      " (set KERNELS_CC to an OpenCL C compiler)\n");
    skip = 1;
  }
#endif
  /**
   * Required, not optional: a lint that skips itself reports success on every
   * machine that cannot run it, which is indistinguishable from passing.
   */
  if (0 == skip) {
    char probe[512];
    if (0 >= LIBXS_SNPRINTF(probe, sizeof(probe), "%s --version >/dev/null 2>&1", kernels_cc())
      || EXIT_SUCCESS != system(probe))
    {
      fprintf(stderr, "kernels: %s is required to compile the kernels\n", kernels_cc());
      result = EXIT_FAILURE;
    }
    else if (NULL != kernels_ptxas()) { /* named, hence required as well */
      if (0 >= LIBXS_SNPRINTF(probe, sizeof(probe), "%s --version >/dev/null 2>&1", kernels_ptxas())
        || EXIT_SUCCESS != system(probe))
      {
        fprintf(stderr, "kernels: KERNELS_PTXAS=%s does not run\n", kernels_ptxas());
        result = EXIT_FAILURE;
      }
    }
    for (i = 2; i < 6 && EXIT_SUCCESS == result; ++i) { /* an AMD target the compiler does not know (gfx950 before LLVM 20) */
      known[i] = (0 < LIBXS_SNPRINTF(probe, sizeof(probe), "%s -x cl -fsyntax-only%s /dev/null >/dev/null 2>&1",
                        kernels_cc(), kernels_target(i)) && EXIT_SUCCESS == system(probe));
    }
  }
  for (i = 0; i < nlevels && 0 == skip && EXIT_SUCCESS == result; ++i) {
    for (j = 0; j < nfiles && EXIT_SUCCESS == result; ++j) {
      if (0 != kernel_files[j].sg && 0 == kernel_levels[i].sg) continue;
      if (0 != kernel_files[j].cp2k && NULL == kernels_cp2k()) {
        ++ncp2k;
        continue;
      }
      if (0 == known[kernel_files[j].vendor]) {
        ++namd;
        continue;
      }
      result = one(kernel_files + j, kernel_levels + i);
      if (EXIT_SUCCESS == result) ++n;
    }
  }
  if (0 == skip && EXIT_SUCCESS == result) {
    printf("kernels: %d compiled at -Wall -Wextra -pedantic -Wshadow -Werror\n", n);
    if (0 != ncp2k) { /* stated rather than skipped */
      printf("kernels: %d NOT ATTEMPTED (they include CP2K's src/grid: set KERNELS_CP2K to CP2K's root)\n", ncp2k);
    }
    if (0 != namd) {
      printf("kernels: %d NOT ATTEMPTED (an AMD target %s does not know)\n", namd, kernels_cc());
    }
    if (NULL != kernels_ptxas()) {
      printf("kernels: %d assembled by ptxas -arch=%s\n", kernels_nassembled, KERNELS_PTXARCH);
    }
  }
  return result;
}


/**
 * KERNELS_CC in the environment overrides the default, which is how a platform
 * names a compiler that can build OpenCL C (Homebrew LLVM on macOS) and how icx
 * is asked for the Intel dialect instead.
 */
static const char* kernels_cc(void)
{
  const char* const env = getenv("KERNELS_CC");
  return (NULL != env && '\0' != *env) ? env : KERNELS_CC;
}


/* KERNELS_PTXAS names NVIDIA's assembler, which adds the PTX pass for the NVIDIA flavors. */
static const char* kernels_ptxas(void)
{
  const char* const env = getenv("KERNELS_PTXAS");
  return (NULL != env && '\0' != *env) ? env : NULL;
}


/* KERNELS_CP2K names CP2K's root, whose src/grid/common the GRID kernels include. */
static const char* kernels_cp2k(void)
{
  const char* const env = getenv("KERNELS_CP2K");
  return (NULL != env && '\0' != *env) ? env : NULL;
}


static char* loads(const char path[])
{
  char* result = NULL;
  FILE* const file = fopen(path, "rb");
  if (NULL != file) {
    result = (char*)malloc(KERNELS_MAXSRC);
    if (NULL != result) {
      const size_t n = fread(result, 1, KERNELS_MAXSRC - 1, file);
      result[n] = '\0';
      if (0 == n) {
        free(result);
        result = NULL;
      }
    }
    fclose(file);
  }
  return result;
}


/* Directory of a path, so cpp can resolve the kernel's relative includes. */
static void dirname_of(const char path[], char buffer[], size_t size)
{
  const char* const slash = strrchr(path, '/');
  const size_t n = (NULL != slash) ? (size_t)(slash - path) : 0;
  if (0 != n && size > n) {
    memcpy(buffer, path, n);
    buffer[n] = '\0';
  }
  else LIBXS_EXPECT(0 < LIBXS_SNPRINTF(buffer, size, "%s", "."));
}


/* The target a vendor's flavors are checked against, empty for the host's. */
static const char* kernels_target(int vendor)
{
  static const char* const targets[] = {
    "", " --target=nvptx64-nvidia-cuda",
    " --target=amdgcn-amd-amdhsa -mcpu=gfx942 -nogpulib", " --target=amdgcn-amd-amdhsa -mcpu=gfx950 -nogpulib",
    " --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -nogpulib", " --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -nogpulib"
  };
  return (0 <= vendor && (int)(sizeof(targets) / sizeof(*targets)) > vendor) ? targets[vendor] : "";
}


static int compiles(const char artifact[], const kernels_level_t* level, int vendor, const char flags[])
{
  char command[1024], ptx[512];
  const char* const ptxas = kernels_ptxas();
  const char* const dot = strrchr(artifact, '.');
  const int nstem = (NULL != dot ? (int)(dot - artifact) : (int)strlen(artifact));
  int result = EXIT_FAILURE;
  if (0 < LIBXS_SNPRINTF(command, sizeof(command),
        "%s -x cl -cl-std=%s -fsyntax-only%s"
        /* -Wno-unused-parameter as the library's own C build does: a kernel
         * signature is fixed by the host argument list, so an unused parameter
         * is a interface constraint and not a defect. -Wshadow because a macro
         * local that shadows the caller's captures every argument spelled with
         * that name, which compiles clean and computes something else. */
        " -Wall -Wextra -pedantic -Wshadow -Wno-unused-parameter -Werror"
        " -Xclang -cl-ext=%s -Xclang -finclude-default-header%s %s",
        kernels_cc(), level->std, kernels_target(vendor), level->ext, flags, artifact))
  {
    result = (EXIT_SUCCESS == system(command) ? EXIT_SUCCESS : EXIT_FAILURE);
  }
  /**
   * Relocatable (ptxas -c): without the vendor's library the OpenCL builtins stay
   * external calls, which a complete program would have to resolve. Warnings are
   * not repeated, the first pass already held the same text to -Werror.
   */
  if (EXIT_SUCCESS == result && 1 == vendor && NULL != ptxas) {
    result = EXIT_FAILURE;
    if (0 < LIBXS_SNPRINTF(ptx, sizeof(ptx), "%.*s.ptx", nstem, artifact)
      && 0 < LIBXS_SNPRINTF(command, sizeof(command),
           "%s -x cl -cl-std=%s --target=nvptx64-nvidia-cuda -march=%s -O2 -w -S"
           " -Xclang -cl-ext=%s -Xclang -finclude-default-header -o %s %s"
           " && %s -c -arch=%s -o /dev/null %s",
           kernels_cc(), level->std, KERNELS_PTXARCH, level->ext, ptx, artifact, ptxas, KERNELS_PTXARCH, ptx))
    {
      result = (EXIT_SUCCESS == system(command) ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    if (EXIT_SUCCESS == result) {
      ++kernels_nassembled;
      remove(ptx);
    }
    else fprintf(stderr, "kernels: %s did not assemble (kept for inspection)\n", ptx);
  }
  return result;
}


static int one(const kernels_file_t* file, const kernels_level_t* level)
{
  char name[256], defines[1024], dir[512], artifact[512], stem[128];
  const char* const path = file->path;
  char* source = loads(path);
  int result = (NULL != source ? EXIT_SUCCESS : EXIT_FAILURE);
  const char* base;
  if (EXIT_SUCCESS != result) {
    fprintf(stderr, "kernels: cannot read %s\n", path);
  }
  else {
    base = strrchr(path, '/');
    base = (NULL != base ? base + 1 : path);
    { /* strip the .cl so the artifact is not named twice over */
      const char* const dot = strrchr(base, '.');
      if (NULL != dot && 0 == strcmp(dot, ".cl")) {
        LIBXS_EXPECT(0 < LIBXS_SNPRINTF(stem, sizeof(stem), "%.*s", (int)(dot - base), base));
        base = stem;
      }
    }
    dirname_of(path, dir, sizeof(dir));
    if (0 >= LIBXS_SNPRINTF(name, sizeof(name), "k_%s_%s%s%s", level->name, base,
          ('\0' != *file->flavor) ? "_" : "", file->flavor)
      || 0 >= LIBXS_SNPRINTF(defines, sizeof(defines), "-I%s %s %s%s%s%s", dir, level->defines, file->params,
           0 != file->cp2k ? " -I" : "", 0 != file->cp2k ? kernels_cp2k() : "", 0 != file->cp2k ? "/src/grid/common" : "")
      || 0 >= LIBXS_SNPRINTF(artifact, sizeof(artifact), "%s.cl", name))
    {
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      result = libxstream_opencl_dump(source, 0 /*strlen*/, name, defines, 1 == file->vendor, "", NULL);
      if (EXIT_SUCCESS != result) {
        fprintf(stderr, "kernels: %s did not instantiate [%s %s]\n", path, level->name, file->flavor);
      }
    }
    if (EXIT_SUCCESS == result) {
      /* CP2K's shared headers define the helpers of host and device code alike, which no one kernel all uses */
      result = compiles(artifact, level, file->vendor, 0 != file->cp2k ? " -Wno-unused-function" : "");
      if (EXIT_SUCCESS != result) {
        fprintf(stderr, "kernels: %s failed to compile [%s %s]\n", path, level->name, file->flavor);
      }
      else remove(artifact);
    }
  }
  free(source);
  return result;
}
