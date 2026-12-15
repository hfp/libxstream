/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef OZAKI_COMMON_CL
#define OZAKI_COMMON_CL

/**
 * OZAKI_U8=1 selects unsigned u8 DPAS: Scheme 2 (CRT) defaults to it, since moduli up to 256
 * fit (signed: 128); Scheme 1 always slices into signed digits.
 */

#include "../../libxstream/opencl/libxstream_common.h"

/**
 * The kernels a program carries. A device compiler generates code for every kernel in a program,
 * whether or not the host ever creates it, so the host builds the preprocessing, the GEMM and
 * the complex 3M passes (Scheme 2) as separate programs and turns off the other parts in each.
 * Without any of these flags a build has all kernels, which is what a plain compile checks.
 */
#if !defined(OZAKI_PREP_KERNELS)
# define OZAKI_PREP_KERNELS 1
#endif
#if !defined(OZAKI_GEMM_KERNELS)
# define OZAKI_GEMM_KERNELS 1
#endif
#if !defined(OZAKI_3M_KERNELS)
# define OZAKI_3M_KERNELS 1
#endif
/**
 * The per-element accuracy certificate (Scheme 2 with OZAKI_GRADE) is the exception: no program
 * the host builds otherwise carries it, so it is compiled only where asked for, into a program
 * of its own built on first use.
 */
#if !defined(OZAKI_GRADE_KERNELS)
# define OZAKI_GRADE_KERNELS 0
#endif


/**
 * PTX state space matching CONSTANT, for inline asm that dereferences a
 * CONSTANT-qualified pointer. CONSTANT is supplied by the host (-DCONSTANT=)
 * and is "constant" when the operand fits constant memory (see
 * libxstream_opencl_use_cmem_size), otherwise "global". Inline asm must not
 * hard-code .global: the mismatch compiles silently and reads the wrong state
 * space. The .nc (non-coherent) qualifier is only valid on .global.
 *
 * Resolved only where that asm exists: the paste reads the spelling of the
 * address space, which a host translation (libxstream_cpu_begin.h) defines away,
 * so elsewhere it would select a state space for nothing on an empty argument.
 */
#if defined(NV) && (2 <= NV)
# define OZAKI_CONSTANT_IS_global 1
# define OZAKI_CONSTANT_IS_constant 0
# if CAT(OZAKI_CONSTANT_IS_, CONSTANT)
#   define OZAKI_PTX_LD_V4 "ld.global.nc.v4.u32"
# else
#   define OZAKI_PTX_LD_V4 "ld.const.v4.u32"
# endif
#endif

/**
 * Element format of the preprocessed operands. The residues are the same integers either way
 * and the moduli table does not move: only the carrier changes, and OZAKI_BF16 makes it bf16 so
 * a floating-point matrix engine can consume them, which is the only option left on a device
 * without an integer one.
 *
 * BOTH operands pay the second byte, for different reasons. B has to: wgmma reads it from
 * shared memory and cp.async cannot convert what it copies. A does not have to, since it goes
 * from global straight into registers and could be widened there, but the widening costs
 * far more than the extra traffic, so it carries the fragment's own format too.
 *
 * OZAKI_BS_BLOG is the log2 length of a contiguous K-block in ELEMENTS, chosen so a block stays
 * 16 BYTES either way: that is the unit one copy moves and the unit the descriptor counts in,
 * so both formats share one staging loop, one descriptor and one set of tile constants, and a
 * bf16 stage simply spans half the K.
 */
#if defined(OZAKI_BF16) && (OZAKI_BF16)
# define OZAKI_AS_ESZ 2
# define OZAKI_BS_ESZ 2
# define OZAKI_BS_BLOG 3
/**
 * Two engines read a two-byte residue, and each wants its own operand layout: the
 * warp-group MMA needs the blocked B and the fragment-ordered A, the warp-level one needs
 * B transposed so a fragment register is two adjacent K of a column. Nothing else does,
 * so the combination is checked here rather than discovered as a wrong result.
 */
# if defined(OZAKI_WGMMA) && (OZAKI_WGMMA)
#   if !defined(OZAKI_BBLOCK) || (0 == OZAKI_BBLOCK) || !defined(OZAKI_ABLOCK) || (0 == OZAKI_ABLOCK)
#     error OZAKI_BF16 on warp-group MMA needs the blocked B layout and the fragment-ordered A.
#   endif
# elif defined(NV_MMA) && (NV_MMA)
#   if !defined(OZAKI_BKMAJOR) || (0 == OZAKI_BKMAJOR)
#     error OZAKI_BF16 on warp-level MMA needs the transposed B layout (OZAKI_BKMAJOR).
#   endif
# else
#   error OZAKI_BF16 needs a matrix engine that reads it: warp-group or warp-level MMA.
# endif
#else
# define OZAKI_AS_ESZ 1
# define OZAKI_BS_ESZ 1
# define OZAKI_BS_BLOG 4
#endif
#define OZAKI_BS_BLK (1 << OZAKI_BS_BLOG)

/**
 * Residue to bf16, exact and by truncation rather than rounding: an integer through
 * 256 needs eight significand bits, which is what bf16 carries, so the low half of
 * the fp32 form is zero and dropping it loses nothing; a symmetric residue of 9 bits
 * (OZAKI_MBITS) ends at 256 in magnitude and fits as well. Every residue reaches the
 * matrix engine through this one macro, which is what keeps the producer and the
 * register-side conversion from disagreeing about the sign of a byte - and what lets
 * symmetric residues, whose sign bit costs no significand, reuse the format with
 * nothing else moved. The sign extension is written out rather than left to a cast
 * to a signed char, whose result on overflow C99 leaves to the implementation.
 */
#if !defined(OZAKI_MBITS) /* width of a residue: 8, or 9 where the moduli reach 512 (Scheme 2, bf16) */
# define OZAKI_MBITS 8
#endif
#if defined(OZAKI_U8) && (OZAKI_U8)
# define OZAKI_BF16_VAL(B) ((float)(uint)((B) & 0xFF))
#else
# define OZAKI_BF16_VAL(B) \
    ((float)(((int)((B) & ((1 << OZAKI_MBITS) - 1)) ^ (1 << (OZAKI_MBITS - 1))) - (1 << (OZAKI_MBITS - 1))))
#endif
#define OZAKI_BF16_OF(B) ((ushort)(as_uint(OZAKI_BF16_VAL(B)) >> 16))
#define OZAKI_BF16X2(LO, HI) (((uint)OZAKI_BF16_OF(LO)) | ((uint)OZAKI_BF16_OF(HI) << 16))

/**
 * B storage layout for the preprocessed residue/slice matrices.
 *
 * Default (Intel DPAS, scalar): plain K-major [K_pad][N_pad]. The DPAS path relies on this
 * because the VNNI interleave is applied by the hardware on read (2d_block_read_transform).
 *
 * OZAKI_BVNNI (NVIDIA dp4a): pre-interleaved so the 4 K-values a single dp4a consumes are
 * adjacent in memory. A column's 4-value group becomes one aligned uint, turning the 4-way
 * strided gather into a single load. Layout: [K_pad/4][N_pad][4], i.e. quad-of-K major, then
 * column, then the K-phase within the quad. Producer and consumer must agree, so both go
 * through OZAKI_IDX_BS().
 *
 * OZAKI_BKMAJOR (NVIDIA warp-level MMA and dp4a): fully transposed [N_pad][K_pad], i.e. a
 * column's K-values are contiguous; warp-group MMA uses OZAKI_BBLOCK instead. It serves these
 * paths better than the interleave does: a b-fragment's two registers land 16 bytes apart in
 * one segment instead of 4*N_pad apart in two, and a dp4a column becomes 8 consecutive uints.
 *
 * OZAKI_BBLOCK is the interleave one step coarser: 16 consecutive K-values of one column are
 * contiguous, columns are 16 bytes apart. That is the only layout where BOTH sides are
 * coalesced and the consumer can move 16 bytes per copy - K-major gives the consumer its 16
 * bytes but scatters the producer, the 4-byte interleave coalesces both but forces four times
 * the copies, and copy count is what the warp-group loop is bound by.
 *
 * OZAKI_ABLOCK (warp-group MMA with A in registers): A permuted into the fragment order the
 * instruction wants, so the four registers one lane holds are 16 contiguous bytes and the load
 * is a single vector fetch of a 512-byte run per warp. Row-major A instead needs four 4-byte
 * loads per lane, each touching eight 32-byte sectors at half efficiency. A 16x32-byte block
 * holds one k=32 fragment; within it the byte for (row, k) belongs to the lane and register
 * that OZAKI_WGMMA_ALOAD reads it from.
 */
#if defined(OZAKI_ABLOCK) && (3 == OZAKI_ABLOCK)
/**
 * OZAKI_ABLOCK=3 (tensor-memory MMA, A by bulk copy into shared memory): the blocked layout of
 * B, in bands of the instruction's 128 rows. A 16-byte K block holds the band's rows at 16
 * bytes each, so a stage of A is one contiguous run and the descriptor reads 8x16-byte core
 * matrices (LBO the band, SBO 8 rows), either carrier (OZAKI_BS_BLOG). Within a band the rows
 * are permuted (row 16b+r at 32(b%4)+16(b/4)+r): the MMA writes output row p to lane p, and
 * warp b reaches only the lanes 32(b%4) onwards, which is where its readout finds its rows.
 */
# define OZAKI_TC_APERM(ROW) (((ROW) & 15) | (((ROW) >> 2) & 16) | (((ROW) << 1) & 96))
# define OZAKI_IDX_AS(ROW, COL, K_PAD) \
    (((((((long)(ROW) >> 7) * ((K_PAD) >> OZAKI_BS_BLOG) + ((COL) >> OZAKI_BS_BLOG)) << 7) \
      | OZAKI_TC_APERM((ROW) & 127)) << OZAKI_BS_BLOG) | ((COL) & (OZAKI_BS_BLK - 1)))
#elif defined(OZAKI_ABLOCK) && (OZAKI_ABLOCK)
# if defined(OZAKI_BF16) && (OZAKI_BF16)
/**
 * An ELEMENT index, A being two bytes per element here: 16 rows x 16 K per warp, so a lane's
 * eight elements are sixteen contiguous bytes and one vector load per instruction, the same
 * request the int8 path makes (see OZAKI_AS_ESZ for why A is stored widened).
 *
 * The three bits below the lane select the element the way the fragment orders it: the k-phase
 * within a register, then the row half, then the k half.
 */
#  define OZAKI_IDX_AS(ROW, COL, K_PAD) \
    (((((long)(ROW) >> 4) * ((K_PAD) >> 4) + ((COL) >> 4)) << 8) \
      | ((long)((((ROW) & 7) << 2) | (((COL) & 7) >> 1)) << 3) \
      | ((long)(((((ROW) >> 3) & 1) << 1) | ((((COL) >> 3) & 1) << 2))) \
      | ((COL) & 1))
# else
#  define OZAKI_IDX_AS(ROW, COL, K_PAD) \
    (((((long)(ROW) >> 4) * ((K_PAD) >> 5) + ((COL) >> 5)) << 9) \
      | ((long)((((ROW) & 7) << 2) | (((COL) & 15) >> 2)) << 4) \
      | ((long)(((((ROW) >> 3) & 1) | ((((COL) >> 4) & 1) << 1))) << 2) \
      | ((COL) & 3))
# endif
#elif defined(AMD_FRAG) && (AMD_FRAG)
/**
 * AMD matrix cores: blocks of XMX_M (32) rows by AMD_MM_KSTEP of K, row-major within. The
 * fragments a wave loads for one instruction are then one block, i.e., contiguous memory and
 * whole cache lines, where row-major A makes every load a gather over XMX_M rows (far slower
 * than a contiguous load, cached or not).
 */
# define OZAKI_IDX_AS(ROW, COL, K_PAD) \
    (((((long)((ROW) >> 5) * ((K_PAD) >> AMD_MM_KLOG) + ((COL) >> AMD_MM_KLOG)) << 5 | ((ROW) & 31)) << AMD_MM_KLOG) \
      | ((COL) & (AMD_MM_KSTEP - 1)))
#else
# define OZAKI_IDX_AS(ROW, COL, K_PAD) ((long)(ROW) * (K_PAD) + (COL))
#endif

/**
 * OZAKI_BS_KRUN states which axis the layout makes contiguous, because the residue
 * store walks a run of it: K for the transposed and interleaved forms, N for the
 * plain one. Getting this wrong stores a run to unrelated addresses and only the
 * paths that select the other layout come out wrong.
 */
#if defined(AMD_FRAG) && (AMD_FRAG)
/* As A (OZAKI_IDX_AS), with the columns in the rows' place: blocks of XMX_N columns by AMD_MM_KSTEP of K. */
# define OZAKI_IDX_BS(ROW, COL, N_PAD, K_PAD) \
    (((((long)((COL) >> 5) * ((K_PAD) >> AMD_MM_KLOG) + ((ROW) >> AMD_MM_KLOG)) << 5 | ((COL) & 31)) << AMD_MM_KLOG) \
      | ((ROW) & (AMD_MM_KSTEP - 1)))
# define OZAKI_BS_KRUN 1
#elif defined(OZAKI_BBLOCK) && (2 == OZAKI_BBLOCK)
/**
 * Tensor-memory MMA: the layout below within blocks of OZAKI_BS_NB columns (the requested tile
 * width), so a tile's K blocks are adjacent and a stage of B is one copy. The width is a build
 * constant of its own because the preprocessing and the GEMM need not share BN.
 */
# if !defined(OZAKI_BS_NB)
#   error OZAKI_BBLOCK=2 needs the column block (OZAKI_BS_NB).
# endif
# define OZAKI_IDX_BS(ROW, COL, N_PAD, K_PAD) \
    (((((long)(COL) / OZAKI_BS_NB) * ((K_PAD) >> OZAKI_BS_BLOG) + ((ROW) >> OZAKI_BS_BLOG)) * OZAKI_BS_NB \
      + ((COL) % OZAKI_BS_NB)) * OZAKI_BS_BLK + ((ROW) & (OZAKI_BS_BLK - 1)))
# define OZAKI_BS_KRUN 1
#elif defined(OZAKI_BBLOCK) && (OZAKI_BBLOCK)
/* Element index, not a byte one: the block length follows the carrier (OZAKI_BS_BLK). */
# define OZAKI_IDX_BS(ROW, COL, N_PAD, K_PAD) \
    ((((long)(ROW) >> OZAKI_BS_BLOG) * (N_PAD) + (COL)) * OZAKI_BS_BLK \
      + ((ROW) & (OZAKI_BS_BLK - 1)))
# define OZAKI_BS_KRUN 1
#elif defined(OZAKI_BKMAJOR) && (OZAKI_BKMAJOR)
# define OZAKI_IDX_BS(ROW, COL, N_PAD, K_PAD) ((long)(COL) * (K_PAD) + (ROW))
# define OZAKI_BS_KRUN 1
#elif defined(OZAKI_BVNNI) && (OZAKI_BVNNI)
# define OZAKI_IDX_BS(ROW, COL, N_PAD, K_PAD) \
    ((((long)(ROW) >> 2) * (N_PAD) + (COL)) * 4 + ((ROW) & 3))
# define OZAKI_BS_KRUN 1
#else
# define OZAKI_IDX_BS(ROW, COL, N_PAD, K_PAD) ((long)(ROW) * (N_PAD) + (COL))
# define OZAKI_BS_KRUN 0
#endif

/* Small integer type for loop counters (states value range) */
#if !defined(SINT)
# define SINT signed char
#endif

/**
 * RTM x RTN sub-tiles per sub-group, RTM*RTN DPAS per K-step; 4x4 needs 256-GRF mode
 * (LIBXSTREAM_BIGGRF=1)
 */
#if !defined(RTM)
# define RTM 1
#endif
#if !defined(RTN)
# define RTN 1
#endif

/* DPAS repeat count: 8 (default) or 4 (split for scheduling). */
#if !defined(RC)
# define RC 8
#endif

/**
 * Hardware sub-tile dimensions.
 * Intel DPAS:            8 rows x 16 cols, K=32  (SG=16)
 * NVIDIA dp4a:           8 rows x 16 cols, K=32  (SG=16)
 * NVIDIA MMA m16n8k32:  16 rows x  8 cols, K=32  (SG=32)
 * AMD MFMA 32x32:       32 rows x 32 cols, K=32  (SG=64)
 * AMD WMMA 16x16:       16 rows x 16 cols, K=32  (SG=32)
 * Scalar fallback:       8 rows x 16 cols, K=32  (SG=16)
 */
#if defined(NV_MMA) && (NV_MMA)
# define XMX_M 16
# define XMX_N 8
# define XMX_K 32
#elif defined(AMD_MFMA) && (AMD_MFMA)
# define XMX_M 32
# define XMX_N 32
# define XMX_K 32
#elif defined(AMD_WMMA) && (AMD_WMMA)
# define XMX_M 16
# define XMX_N 16
# define XMX_K 32
#else
# define XMX_M 8
# define XMX_N 16
#endif

/* Work-group tile and slicing defaults shared by both schemes (KU is per scheme). */
#if !defined(BM)
# define BM 256
#endif
#if !defined(BN)
# define BN 256
#endif
#if !defined(BK)
# define BK 32
#endif
#if !defined(SG)
# define SG 16
#endif
#if !defined(MANT_BITS)
# define MANT_BITS 52
#endif
#if !defined(BIAS_PLUS_MANT)
# define BIAS_PLUS_MANT 1075
#endif

/* sub-tiles per work-group dimension, after register tiling */
#define NTM (BM / (XMX_M * RTM))
#define NTN (BN / (XMX_N * RTN))

/* Minimum strides for 2D block I/O (64 bytes for int8) */
#if !defined(BN_A_PAD)
# define BN_A_PAD 64
#endif
#if !defined(BN_B_PAD)
# define BN_B_PAD 64
#endif

/* without OZAKI_BOUNDS=1 the host must pad C to tile boundaries */
#if defined(OZAKI_BOUNDS) && (OZAKI_BOUNDS)
# define OZAKI_IN_BOUNDS(R, M, COL, N) ((R) < (M) && (COL) < (N))
#else
/* consumes its arguments so a caller's index is not "unused" here */
# define OZAKI_IN_BOUNDS(R, M, COL, N) ((void)(R), (void)(M), (void)(COL), (void)(N), 1)
#endif

/* OZAKI_FIRST overrides the runtime first argument (C = result rather than C + result) */
#if defined(OZAKI_FIRST)
# define OZAKI_IS_FIRST(ARG) (OZAKI_FIRST)
#else
# define OZAKI_IS_FIRST(ARG) (ARG)
#endif

#if defined(OZAKI_ALPHA_ONE) && (OZAKI_ALPHA_ONE)
# define OZAKI_ALPHA_MUL(A, X) (X)
#else
# define OZAKI_ALPHA_MUL(A, X) ((A) * (X))
#endif

/**
 * An operand may hold more than INT_MAX elements where the device allocates that much.
 * Without OZAKI_TRANSA/OZAKI_TRANSB, the kernel's transa/transb argument decides.
 */
#if defined(OZAKI_TRANSA)
# define OZAKI_IDX_A(ROW, COL, LD) \
  ((OZAKI_TRANSA) ? ((long)(ROW) * (LD) + (COL)) : ((long)(COL) * (LD) + (ROW)))
#else
# define OZAKI_IDX_A(ROW, COL, LD) \
  (transa ? ((long)(ROW) * (LD) + (COL)) : ((long)(COL) * (LD) + (ROW)))
#endif
#if defined(OZAKI_TRANSB)
# define OZAKI_IDX_B(ROW, COL, LD) \
  ((OZAKI_TRANSB) ? ((long)(ROW) * (LD) + (COL)) : ((long)(COL) * (LD) + (ROW)))
#else
# define OZAKI_IDX_B(ROW, COL, LD) \
  (transb ? ((long)(ROW) * (LD) + (COL)) : ((long)(COL) * (LD) + (ROW)))
#endif

/**
 * Accumulator fragment: the XMX_M * XMX_N / SG outputs of one sub-tile that a
 * single work-item owns, and where each of them lands.
 *
 * DPAS, dp4a and the scalar fallback give a lane one whole column: XMX_FRAG
 * equals XMX_M, element f is row f, and the column is the lane itself. MMA
 * splits the tile differently - a lane holds 2 rows x 2 cols at (lane/4,
 * (lane%4)*2), the second row +8 and the second column +1 - so element f is
 * row (f/2)*8 and column (f%2), both offset by the lane. MFMA 32x32 gives a lane
 * one column again (lane%32), but 16 of its 32 rows: four runs of four, 8 apart,
 * the lane's half (lane/32) selecting the second four of every eight. WMMA 16x16
 * gives a lane one column (lane%16) and 8 rows: the lane half's eight on RDNA4,
 * every other row (from lane/16) on RDNA3.
 *
 * Everything after the K-loop (mod-reduce, residue strides, exponent caching,
 * C store) is expressed in XMX_FRAG and this mapping, so one body serves both
 * layouts and the layout is stated exactly once.
 */
#if defined(NV_MMA) && (NV_MMA)
# define XMX_FRAG 4
# define OZAKI_ACC_T int4
# define OZAKI_ACC_ZERO VEC_ZERO(int4)
# define OZAKI_FRAG_ROW(F, LANE) (((F) / 2) * 8 + (int)(LANE) / 4)
# define OZAKI_FRAG_NCOL 2
# define OZAKI_FRAG_COLIDX(F) ((F) & 1)
# define OZAKI_FRAG_COL(CI, LANE) (((int)(LANE) % 4) * 2 + (CI))
#elif defined(AMD_MFMA) && (AMD_MFMA)
# define XMX_FRAG 16
# define OZAKI_ACC_T int16
# define OZAKI_ACC_ZERO VEC_ZERO(int16)
# define OZAKI_FRAG_ROW(F, LANE) (((F) / 4) * 8 + ((int)(LANE) / 32) * 4 + (F) % 4)
# define OZAKI_FRAG_NCOL 1
# define OZAKI_FRAG_COLIDX(F) 0
# define OZAKI_FRAG_COL(CI, LANE) ((int)(LANE) % 32)
#elif defined(AMD_WMMA) && (AMD_WMMA)
# define XMX_FRAG 8
# define OZAKI_ACC_T int8
# define OZAKI_ACC_ZERO VEC_ZERO(int8)
# if (1 == AMD_WMMA)
#   define OZAKI_FRAG_ROW(F, LANE) (2 * (F) + (int)(LANE) / 16)
# else
#   define OZAKI_FRAG_ROW(F, LANE) (((int)(LANE) / 16) * 8 + (F))
# endif
# define OZAKI_FRAG_NCOL 1
# define OZAKI_FRAG_COLIDX(F) 0
# define OZAKI_FRAG_COL(CI, LANE) ((int)(LANE) % 16)
#else
# define XMX_FRAG 8
# define OZAKI_ACC_T int8
# define OZAKI_ACC_ZERO VEC_ZERO(int8)
# define OZAKI_FRAG_ROW(F, LANE) (F)
# define OZAKI_FRAG_NCOL 1
# define OZAKI_FRAG_COLIDX(F) 0
# define OZAKI_FRAG_COL(CI, LANE) ((int)(LANE))
#endif

/* Accumulators as fragments placed by OZAKI_FRAG_ROW/OZAKI_FRAG_COL (warp-level matrix instructions). */
#if (defined(NV_MMA) && (NV_MMA)) || (defined(AMD_MFMA) && (AMD_MFMA)) || (defined(AMD_WMMA) && (AMD_WMMA))
# define OZAKI_FRAGACC
#endif

/* Reinterpret an accumulator fragment as XMX_FRAG scalars. */
#define OZAKI_ACC_UNION(NAME) \
  union { \
    OZAKI_ACC_T v_; \
    int a_[XMX_FRAG]; \
  } NAME


/**
 * One DPAS step, 8x32 A by 32x16 B into 8x16 int32, a lane holding one column; 2D block I/O
 * needs SG=16 and a surface pitch >= 64 bytes. INTEL < 2 runs the same tile contract as scalar
 * loops.
 */
#if defined(INTEL) && (2 <= INTEL)

/**
 * 2D block prefetch into cache, no register cost; out-of-bounds prefetches are clamped by the
 * hardware
 */
# define OZAKI_PREFETCH_A(AS, K_PAD, M_HT, KOFF, MI) \
    intel_sub_group_2d_block_prefetch_8b_8r32x1c((global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)))
# define OZAKI_PREFETCH_B(BS, N_PAD, K_PAD, KOFF, NJ) \
    intel_sub_group_2d_block_prefetch_8b_32r16x1c((global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)))

# if defined(OZAKI_U8) && (OZAKI_U8)
# define OZAKI_MAD_K32_8(A, B, ACC) intel_sub_group_u8_u8_matrix_mad_k32(A, B, ACC)
# define OZAKI_MAD_K32_4(A, B, ACC) intel_sub_group_u8_u8_matrix_mad_k32(A, B, ACC)
# else
# define OZAKI_MAD_K32_8(A, B, ACC) intel_sub_group_i8_i8_matrix_mad_k32(as_short8(A), as_int8(B), ACC)
# define OZAKI_MAD_K32_4(A, B, ACC) intel_sub_group_i8_i8_matrix_mad_k32(as_short4(A), as_int8(B), ACC)
# endif

# if (8 == RC)
# define OZAKI_DPAS(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
      do { \
        ushort8 a_blk_; \
        uint8 b_blk_; \
        intel_sub_group_2d_block_read_8b_8r32x1c( \
          (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)), (private ushort*)&a_blk_); \
        intel_sub_group_2d_block_read_transform_8b_32r16x1c( \
          (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)), (private uint*)&b_blk_); \
        (ACC) = OZAKI_MAD_K32_8(a_blk_, b_blk_, (ACC)); \
      } while (0)
# elif (4 == RC)
# define OZAKI_DPAS(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
      do { \
        ushort8 a_blk_; \
        uint8 b_blk_; \
        int4 lo_, hi_; \
        intel_sub_group_2d_block_read_8b_8r32x1c( \
          (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)), (private ushort*)&a_blk_); \
        intel_sub_group_2d_block_read_transform_8b_32r16x1c( \
          (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)), (private uint*)&b_blk_); \
        lo_ = (ACC).lo; \
        hi_ = (ACC).hi; \
        lo_ = OZAKI_MAD_K32_4(a_blk_.lo, b_blk_, lo_); \
        hi_ = OZAKI_MAD_K32_4(a_blk_.hi, b_blk_, hi_); \
        (ACC) = (int8)(lo_, hi_); \
      } while (0)
# endif

# if (8 == RC)
# define OZAKI_DPAS_ONE(A, B, ACC) (ACC) = OZAKI_MAD_K32_8(A, B, (ACC))
# elif (4 == RC)
# define OZAKI_DPAS_ONE(A, B, ACC) \
      do { \
        int4 lo1_ = (ACC).lo, hi1_ = (ACC).hi; \
        lo1_ = OZAKI_MAD_K32_4((A).lo, B, lo1_); \
        hi1_ = OZAKI_MAD_K32_4((A).hi, B, hi1_); \
        (ACC) = (int8)(lo1_, hi1_); \
      } while (0)
# endif

/**
 * ACC[rm * RTN + rn]; wider 2D block reads load all RTM (RTN) sub-tiles in one message where
 * the shape allows, other shapes read per sub-tile
 */
# if (RTM == 4) && (RTN == 2)
# define OZAKI_DPAS_TILED(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
      do { \
        ushort8 a_rt_[4]; \
        uint8 b_rt_[2]; \
        intel_sub_group_2d_block_read_8b_32r32x1c( \
          (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)), (private ushort*)a_rt_); \
        intel_sub_group_2d_block_read_transform_8b_32r16x2c( \
          (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)), (private uint*)b_rt_); \
        OZAKI_DPAS_ONE(a_rt_[0], b_rt_[0], (ACC)[0]); \
        OZAKI_DPAS_ONE(a_rt_[0], b_rt_[1], (ACC)[1]); \
        OZAKI_DPAS_ONE(a_rt_[1], b_rt_[0], (ACC)[2]); \
        OZAKI_DPAS_ONE(a_rt_[1], b_rt_[1], (ACC)[3]); \
        OZAKI_DPAS_ONE(a_rt_[2], b_rt_[0], (ACC)[4]); \
        OZAKI_DPAS_ONE(a_rt_[2], b_rt_[1], (ACC)[5]); \
        OZAKI_DPAS_ONE(a_rt_[3], b_rt_[0], (ACC)[6]); \
        OZAKI_DPAS_ONE(a_rt_[3], b_rt_[1], (ACC)[7]); \
      } while (0)
# elif (RTM == 4) && (RTN == 4)
# define OZAKI_DPAS_TILED(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
      do { \
        ushort8 a_rt_[4]; \
        uint8 b_rt_[4]; \
        intel_sub_group_2d_block_read_8b_32r32x1c( \
          (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)), (private ushort*)a_rt_); \
        intel_sub_group_2d_block_read_transform_8b_32r16x4c( \
          (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)), (private uint*)b_rt_); \
        OZAKI_DPAS_ONE(a_rt_[0], b_rt_[0], (ACC)[0]); \
        OZAKI_DPAS_ONE(a_rt_[0], b_rt_[1], (ACC)[1]); \
        OZAKI_DPAS_ONE(a_rt_[0], b_rt_[2], (ACC)[2]); \
        OZAKI_DPAS_ONE(a_rt_[0], b_rt_[3], (ACC)[3]); \
        OZAKI_DPAS_ONE(a_rt_[1], b_rt_[0], (ACC)[4]); \
        OZAKI_DPAS_ONE(a_rt_[1], b_rt_[1], (ACC)[5]); \
        OZAKI_DPAS_ONE(a_rt_[1], b_rt_[2], (ACC)[6]); \
        OZAKI_DPAS_ONE(a_rt_[1], b_rt_[3], (ACC)[7]); \
        OZAKI_DPAS_ONE(a_rt_[2], b_rt_[0], (ACC)[8]); \
        OZAKI_DPAS_ONE(a_rt_[2], b_rt_[1], (ACC)[9]); \
        OZAKI_DPAS_ONE(a_rt_[2], b_rt_[2], (ACC)[10]); \
        OZAKI_DPAS_ONE(a_rt_[2], b_rt_[3], (ACC)[11]); \
        OZAKI_DPAS_ONE(a_rt_[3], b_rt_[0], (ACC)[12]); \
        OZAKI_DPAS_ONE(a_rt_[3], b_rt_[1], (ACC)[13]); \
        OZAKI_DPAS_ONE(a_rt_[3], b_rt_[2], (ACC)[14]); \
        OZAKI_DPAS_ONE(a_rt_[3], b_rt_[3], (ACC)[15]); \
      } while (0)
# elif (RTM == 2) && (RTN == 2)
# define OZAKI_DPAS_TILED(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
      do { \
        ushort8 a_rt_[2]; \
        uint8 b_rt_[2]; \
        intel_sub_group_2d_block_read_8b_16r32x1c( \
          (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)), (private ushort*)a_rt_); \
        intel_sub_group_2d_block_read_transform_8b_32r16x2c( \
          (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)), (private uint*)b_rt_); \
        OZAKI_DPAS_ONE(a_rt_[0], b_rt_[0], (ACC)[0]); \
        OZAKI_DPAS_ONE(a_rt_[0], b_rt_[1], (ACC)[1]); \
        OZAKI_DPAS_ONE(a_rt_[1], b_rt_[0], (ACC)[2]); \
        OZAKI_DPAS_ONE(a_rt_[1], b_rt_[1], (ACC)[3]); \
      } while (0)
# else
# define OZAKI_DPAS_TILED(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
      do { \
        ushort8 a_rt_[RTM]; \
        uint8 b_rt_[RTN]; \
        int rm_t_, rn_t_; \
        UNROLL_FORCE(RTM) for (rm_t_ = 0; rm_t_ < RTM; ++rm_t_) \
        { \
          intel_sub_group_2d_block_read_8b_8r32x1c( \
            (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI) + rm_t_ * XMX_M), (private ushort*)&a_rt_[rm_t_]); \
        } \
        UNROLL_FORCE(RTN) for (rn_t_ = 0; rn_t_ < RTN; ++rn_t_) \
        { \
          intel_sub_group_2d_block_read_transform_8b_32r16x1c( \
            (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ) + rn_t_ * XMX_N, (KOFF)), (private uint*)&b_rt_[rn_t_]); \
        } \
        UNROLL_FORCE(RTM) for (rm_t_ = 0; rm_t_ < RTM; ++rm_t_) \
        { \
          UNROLL_FORCE(RTN) for (rn_t_ = 0; rn_t_ < RTN; ++rn_t_) \
          { \
            OZAKI_DPAS_ONE(a_rt_[rm_t_], b_rt_[rn_t_], (ACC)[rm_t_ * RTN + rn_t_]); \
          } \
        } \
      } while (0)
# endif

/* Split load and compute, so a caller can share loaded fragments (Scheme 1's slice blocking). */
# if (RTM == 4)
# define OZAKI_LOAD_A_TILED(AS, K_PAD, M_HT, MI, KOFF, A_BUF) \
      intel_sub_group_2d_block_read_8b_32r32x1c( \
        (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)), (private ushort*)(A_BUF))
# elif (RTM == 2)
# define OZAKI_LOAD_A_TILED(AS, K_PAD, M_HT, MI, KOFF, A_BUF) \
      intel_sub_group_2d_block_read_8b_16r32x1c( \
        (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)), (private ushort*)(A_BUF))
# else
# define OZAKI_LOAD_A_TILED(AS, K_PAD, M_HT, MI, KOFF, A_BUF) \
      do { \
        int rl_m_; \
        UNROLL_FORCE(RTM) for (rl_m_ = 0; rl_m_ < RTM; ++rl_m_) \
        { \
          intel_sub_group_2d_block_read_8b_8r32x1c( \
            (global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI) + rl_m_ * XMX_M), (private ushort*)&(A_BUF)[rl_m_]); \
        } \
      } while (0)
# endif
# if (RTN == 4)
# define OZAKI_LOAD_B_TILED(BS, N_PAD, K_PAD, NJ, KOFF, B_BUF) \
      intel_sub_group_2d_block_read_transform_8b_32r16x4c( \
        (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)), (private uint*)(B_BUF))
# elif (RTN == 2)
# define OZAKI_LOAD_B_TILED(BS, N_PAD, K_PAD, NJ, KOFF, B_BUF) \
      intel_sub_group_2d_block_read_transform_8b_32r16x2c( \
        (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)), (private uint*)(B_BUF))
# else
# define OZAKI_LOAD_B_TILED(BS, N_PAD, K_PAD, NJ, KOFF, B_BUF) \
      do { \
        int rl_n_; \
        UNROLL_FORCE(RTN) for (rl_n_ = 0; rl_n_ < RTN; ++rl_n_) \
        { \
          intel_sub_group_2d_block_read_transform_8b_32r16x1c( \
            (global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ) + rl_n_ * XMX_N, (KOFF)), (private uint*)&(B_BUF)[rl_n_]); \
        } \
      } while (0)
# endif
# define OZAKI_COMPUTE_TILED(A_BUF, B_BUF, ACC) \
    do { \
      int rc_m_, rc_n_; \
      UNROLL_FORCE(RTM) for (rc_m_ = 0; rc_m_ < RTM; ++rc_m_) \
      { \
        UNROLL_FORCE(RTN) for (rc_n_ = 0; rc_n_ < RTN; ++rc_n_) \
        { \
          OZAKI_DPAS_ONE((A_BUF)[rc_m_], (B_BUF)[rc_n_], (ACC)[rc_m_ * RTN + rc_n_]); \
        } \
      } \
    } while (0)

# if (RTM == 4)
# define OZAKI_PREFETCH_A_TILED(AS, K_PAD, M_HT, KOFF, MI) \
      intel_sub_group_2d_block_prefetch_8b_32r32x1c((global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)))
# elif (RTM == 2)
# define OZAKI_PREFETCH_A_TILED(AS, K_PAD, M_HT, KOFF, MI) \
      intel_sub_group_2d_block_prefetch_8b_16r32x1c((global void*)(AS), (K_PAD), (M_HT), (K_PAD), (int2)((KOFF), (MI)))
# else
# define OZAKI_PREFETCH_A_TILED(AS, K_PAD, M_HT, KOFF, MI) \
      do { \
        int rp_m_; \
        UNROLL_FORCE(RTM) for (rp_m_ = 0; rp_m_ < RTM; ++rp_m_) \
        { \
          OZAKI_PREFETCH_A(AS, K_PAD, M_HT, KOFF, (MI) + rp_m_ * XMX_M); \
        } \
      } while (0)
# endif
# if (RTN == 4)
# define OZAKI_PREFETCH_B_TILED(BS, N_PAD, K_PAD, KOFF, NJ) \
      intel_sub_group_2d_block_prefetch_8b_32r16x4c((global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)))
# elif (RTN == 2)
# define OZAKI_PREFETCH_B_TILED(BS, N_PAD, K_PAD, KOFF, NJ) \
      intel_sub_group_2d_block_prefetch_8b_32r16x2c((global void*)(BS), (N_PAD), (K_PAD), (N_PAD), (int2)((NJ), (KOFF)))
# else
# define OZAKI_PREFETCH_B_TILED(BS, N_PAD, K_PAD, KOFF, NJ) \
      do { \
        int rp_n_; \
        UNROLL_FORCE(RTN) for (rp_n_ = 0; rp_n_ < RTN; ++rp_n_) \
        { \
          OZAKI_PREFETCH_B(BS, N_PAD, K_PAD, KOFF, (NJ) + rp_n_ * XMX_N); \
        } \
      } while (0)
# endif
# define OZAKI_PREFETCH_TILED(AS, BS, K_PAD, N_PAD, M_HT, KOFF, MI, NJ) \
    do { \
      OZAKI_PREFETCH_A_TILED(AS, K_PAD, M_HT, KOFF, MI); \
      OZAKI_PREFETCH_B_TILED(BS, N_PAD, K_PAD, KOFF, NJ); \
    } while (0)
/* NV_MMA (m16n8k32, SG=32): fragments load straight from global memory, a thread accumulating four int32 */
#elif defined(NV_MMA) && (NV_MMA)

# define OZAKI_PREFETCH_A(AS, K_PAD, M_HT, KOFF, MI)
# define OZAKI_PREFETCH_B(BS, N_PAD, K_PAD, KOFF, NJ)
# define OZAKI_PREFETCH_TILED(AS, BS, K_PAD, N_PAD, M_HT, KOFF, MI, NJ)

# if defined(OZAKI_U8) && (OZAKI_U8)
#   define OZAKI_BYTE_T uchar
#   define OZAKI_BYTE4_T uchar4
#   define NV_MMA_16x8x32(D0,D1,D2,D3, A0,A1,A2,A3, B0,B1) \
      __asm__("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 " \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" \
        : "=r"(D0), "=r"(D1), "=r"(D2), "=r"(D3) \
        : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1), \
          "r"(D0), "r"(D1), "r"(D2), "r"(D3))
# else
#   define OZAKI_BYTE_T signed char
#   define OZAKI_BYTE4_T char4
#   define NV_MMA_16x8x32(D0,D1,D2,D3, A0,A1,A2,A3, B0,B1) \
      __asm__("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" \
        : "=r"(D0), "=r"(D1), "=r"(D2), "=r"(D3) \
        : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1), \
          "r"(D0), "r"(D1), "r"(D2), "r"(D3))
# endif

/**
 * Load the 2-register b-fragment: b[reg] byte j = B[k = K0 + j + reg*16, COL].
 *
 * With OZAKI_BVNNI the 4 K-values of one fragment register are already adjacent
 * (layout [K_pad/4][N_pad][4]) and K0 is a multiple of 4, so each register is a
 * single aligned uint - 2 loads instead of 8 strided byte gathers. Plain
 * K-major layout keeps the gather.
 */
#if defined(OZAKI_BKMAJOR) && (OZAKI_BKMAJOR)
/* K-major: both registers are aligned uints 16 bytes apart in one segment. */
# define NV_MMA_LOAD_BFRAG(BS, N_PAD, K_PAD, NJ, KOFF, K0, COL, B0, B1) \
    do { \
      CONSTANT const OZAKI_BYTE_T* bk_ = (CONSTANT const OZAKI_BYTE_T*)(BS) \
        + OZAKI_IDX_BS((KOFF) + (K0), (NJ) + (COL), (N_PAD), (K_PAD)); \
      (B0) = *(CONSTANT const uint*)bk_; \
      (B1) = *(CONSTANT const uint*)(bk_ + 16); \
    } while (0)
#elif defined(OZAKI_BVNNI) && (OZAKI_BVNNI)
# define NV_MMA_LOAD_BFRAG(BS, N_PAD, K_PAD, NJ, KOFF, K0, COL, B0, B1) \
    do { \
      CONSTANT const uint* bq_ = (CONSTANT const uint*)((CONSTANT const OZAKI_BYTE_T*)(BS) \
        + OZAKI_IDX_BS((KOFF) + (K0), (NJ) + (COL), (N_PAD), (K_PAD))); \
      (B0) = bq_[0]; \
      (B1) = bq_[4 * (N_PAD)]; \
    } while (0)
#else
# define NV_MMA_LOAD_BFRAG(BS, N_PAD, K_PAD, NJ, KOFF, K0, COL, B0, B1) \
    do { \
      CONSTANT const OZAKI_BYTE_T* bb_ = \
        (CONSTANT const OZAKI_BYTE_T*)(BS) + (long)(KOFF) * (N_PAD) + (NJ) + (COL); \
      (B0) = as_uint((OZAKI_BYTE4_T)( \
        bb_[(long)((K0) + 0) * (N_PAD)], bb_[(long)((K0) + 1) * (N_PAD)], \
        bb_[(long)((K0) + 2) * (N_PAD)], bb_[(long)((K0) + 3) * (N_PAD)])); \
      (B1) = as_uint((OZAKI_BYTE4_T)( \
        bb_[(long)((K0) + 16) * (N_PAD)], bb_[(long)((K0) + 17) * (N_PAD)], \
        bb_[(long)((K0) + 18) * (N_PAD)], bb_[(long)((K0) + 19) * (N_PAD)])); \
    } while (0)
#endif

# if defined(OZAKI_BF16) && (OZAKI_BF16)
/**
 * bf16 on the warp-level MMA, which needs no splice: m16n8k16 is not an
 * architecture-specific shape the way wgmma is, so plain inline asm reaches it and the
 * path stays forward compatible instead of ending with one generation.
 *
 * The register counts match the integer form exactly - four A, two B, four D - because a
 * bf16 fragment holds half the K at two bytes per element, so only the k stride and the
 * types move. One BK step therefore issues TWO instructions, and they go in ONE asm
 * block: the second accumulates onto the first's result, and the compiler hoists all asm
 * inputs when it unrolls, so two separate blocks would let the second read a stale
 * accumulator. That is the same hazard KU=1 exists for on the integer path.
 */
#   define NV_MMA_16x8x16_2(D0,D1,D2,D3, A0,A1,A2,A3, A4,A5,A6,A7, B0,B1,B2,B3) \
      __asm__("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%12,%13}, {%0,%1,%2,%3};\n\t" \
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " \
        "{%0,%1,%2,%3}, {%8,%9,%10,%11}, {%14,%15}, {%0,%1,%2,%3};" \
        : "+r"(D0), "+r"(D1), "+r"(D2), "+r"(D3) \
        : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(A4), "r"(A5), "r"(A6), "r"(A7), \
          "r"(B0), "r"(B1), "r"(B2), "r"(B3))

/**
 * A is row-major and B K-major here, both in the fragment's carrier, so every operand
 * register is two adjacent K of one row or column: four bytes, one aligned load. The k
 * halves the fragment wants sit 8 elements apart and the second instruction 16, which is
 * 16 and 32 bytes at two bytes per element.
 */
#   define NV_MMA_STEP(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, LANE, D0, D1, D2, D3) \
    do { \
      const int grp_ = (LANE) / 4; \
      const int tid_ = (LANE) % 4; \
      CONSTANT const char* ap0_ = (CONSTANT const char*)(AS) \
        + ((long)((MI) + grp_) * (K_PAD) + (KOFF) + tid_ * 2) * OZAKI_AS_ESZ; \
      CONSTANT const char* ap1_ = ap0_ + (long)8 * (K_PAD) * OZAKI_AS_ESZ; \
      CONSTANT const char* bk_ = (CONSTANT const char*)(BS) \
        + OZAKI_IDX_BS((KOFF) + tid_ * 2, (NJ) + grp_, (N_PAD), (K_PAD)) * OZAKI_BS_ESZ; \
      NV_MMA_16x8x16_2(D0, D1, D2, D3, \
        *(CONSTANT const uint*)ap0_, *(CONSTANT const uint*)ap1_, \
        *(CONSTANT const uint*)(ap0_ + 16), *(CONSTANT const uint*)(ap1_ + 16), \
        *(CONSTANT const uint*)(ap0_ + 32), *(CONSTANT const uint*)(ap1_ + 32), \
        *(CONSTANT const uint*)(ap0_ + 48), *(CONSTANT const uint*)(ap1_ + 48), \
        *(CONSTANT const uint*)bk_, *(CONSTANT const uint*)(bk_ + 16), \
        *(CONSTANT const uint*)(bk_ + 32), *(CONSTANT const uint*)(bk_ + 48)); \
    } while (0)
# else
/**
 * One MMA step: 16x8x32 tile, accumulates into int4 fragment (D0..D3).
 * PTX ISA fragment: b[reg] byte j = B[k=threadID*4+j+reg*16, n=groupID]
 *                   a[reg] byte j = A[m=groupID+(reg%2)*8, k=threadID*4+j+(reg/2)*16]
 * The A registers alternate in m first and advance k only every second
 * register: a0=(m,k), a1=(m+8,k), a2=(m,k+16), a3=(m+8,k+16). Getting this
 * order wrong (advancing k first) still compiles and runs, but silently
 * computes a wrong product for any operand needing more than one k-half.
 * Host must set KU=1: NVIDIA OpenCL compiler evaluates all asm inputs upfront
 * when unrolling, so iteration N+1 reads stale C (not iteration N's D output).
 */
# define NV_MMA_STEP(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, LANE, D0, D1, D2, D3) \
    do { \
      const int grp_ = (LANE) / 4; \
      const int tid_ = (LANE) % 4; \
      CONSTANT const OZAKI_BYTE_T* ap0_ = \
        (CONSTANT const OZAKI_BYTE_T*)(AS) + (long)((MI) + grp_) * (K_PAD) + (KOFF) + tid_ * 4; \
      CONSTANT const OZAKI_BYTE_T* ap1_ = \
        (CONSTANT const OZAKI_BYTE_T*)(AS) + (long)((MI) + grp_ + 8) * (K_PAD) + (KOFF) + tid_ * 4; \
      uint a0_ = *(CONSTANT const uint*)ap0_; \
      uint a1_ = *(CONSTANT const uint*)ap1_; \
      uint a2_ = *(CONSTANT const uint*)(ap0_ + 16); \
      uint a3_ = *(CONSTANT const uint*)(ap1_ + 16); \
      const int k0_ = tid_ * 4; \
      uint b0_, b1_; \
      NV_MMA_LOAD_BFRAG(BS, N_PAD, K_PAD, NJ, KOFF, k0_, grp_, b0_, b1_); \
      NV_MMA_16x8x32(D0, D1, D2, D3, a0_, a1_, a2_, a3_, b0_, b1_); \
    } while (0)
/**
 * Operands staged in local memory (OZAKI_LDS in libxstream_ozaki2.cl): a lane's fragments of
 * one instruction are four registers of A and two of B, kept as one vector each, so a warp
 * reads a fragment as one contiguous run. Lane l holds rows l/4 and l/4+8 of A, column l/4
 * of B, and the K quarter l%4 of every 16 K; the loads are NV_MMA_STEP's.
 */
#   define OZAKI_LDS_FA_T uint4
#   define OZAKI_LDS_FB_T uint2
#   define OZAKI_LDS_KSTEP 32
#   define OZAKI_LDS_ROW(LANE) ((LANE) / 4)
#   define OZAKI_LDS_KQ(LANE) ((LANE) % 4)
#   define OZAKI_LDS_AOFF(ROW, K_PAD) ((long)(ROW) * (K_PAD))
#   define OZAKI_LDS_BOFF(COL, N_PAD, K_PAD) OZAKI_IDX_BS(0, COL, N_PAD, K_PAD)
#   define OZAKI_LDS_GETA(AS, K_PAD, ROW, K, R, KQ, FA) \
      do { \
        CONSTANT const OZAKI_BYTE_T* ag_ = \
          (CONSTANT const OZAKI_BYTE_T*)(AS) + (long)((ROW) + (R)) * (K_PAD) + (K) + (KQ) * 4; \
        (FA).s0 = *(CONSTANT const uint*)ag_; \
        (FA).s1 = *(CONSTANT const uint*)(ag_ + (long)8 * (K_PAD)); \
        (FA).s2 = *(CONSTANT const uint*)(ag_ + 16); \
        (FA).s3 = *(CONSTANT const uint*)(ag_ + (long)8 * (K_PAD) + 16); \
      } while (0)
#   define OZAKI_LDS_GETB(BS, N_PAD, K_PAD, COL, K, R, KQ, FB) \
      NV_MMA_LOAD_BFRAG(BS, N_PAD, K_PAD, COL, K, (KQ) * 4, R, (FB).s0, (FB).s1)
#   define OZAKI_LDS_ONE(FA, FB, ACC) \
      NV_MMA_16x8x32((ACC).s0, (ACC).s1, (ACC).s2, (ACC).s3, (FA).s0, (FA).s1, (FA).s2, (FA).s3, (FB).s0, (FB).s1)
# endif

/* ACC[rm * RTN + rn] holds one m16n8k32 fragment each (int4) */
# define OZAKI_DPAS_TILED(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
    do { \
      const int lane_ = (int)SGLID(); \
      int rm_l_, rn_l_; \
      for (rm_l_ = 0; rm_l_ < RTM; ++rm_l_) { \
        for (rn_l_ = 0; rn_l_ < RTN; ++rn_l_) { \
          const int idx_ = rm_l_ * RTN + rn_l_; \
          NV_MMA_STEP(AS, BS, K_PAD, N_PAD, \
            (MI) + rm_l_ * XMX_M, (NJ) + rn_l_ * XMX_N, KOFF, lane_, \
            (ACC)[idx_].s0, (ACC)[idx_].s1, (ACC)[idx_].s2, (ACC)[idx_].s3); \
        } \
      } \
    } while (0)

# define OZAKI_DPAS(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
    do { \
      const int lane_ = (int)SGLID(); \
      NV_MMA_STEP(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, lane_, \
        (ACC).s0, (ACC).s1, (ACC).s2, (ACC).s3); \
    } while (0)

/**
 * AMD matrix cores, int8, one sub-group per wave (probed on simulated CDNA and RDNA
 * GPUs, where pairing A and B otherwise is wrong). Lane l holds row (A) or column (B)
 * l%XMX_M and a run of K that A and B share, which is all the instructions require.
 * AMD_MFMA (CDNA, SG=64, 32x32): signed only - MFMA has no unsigned int8 - hence
 * symmetric residues; lane half l/32 holds the second run, 8 bytes (1: 32x32x16, CDNA3)
 * or 16 (2: 32x32x32, CDNA4). AMD_WMMA (RDNA, SG=32, 16x16x16): signedness per operand;
 * 2 (RDNA4) is like MFMA with 8 bytes per lane half, 1 (RDNA3) gives every lane the
 * whole K of its row, both halves alike, as the ISA asks (the simulator reads only the
 * lower half). A is row-major, which makes a run one load; B by columns (OZAKI_BKMAJOR)
 * does the same, any other layout gathers. The builtins are values, not asm, so
 * unrolling cannot read a stale accumulator.
 */
#elif (defined(AMD_MFMA) && (AMD_MFMA)) || (defined(AMD_WMMA) && (AMD_WMMA))

# if defined(OZAKI_BF16) && (OZAKI_BF16)
#   error AMD matrix cores carry int8 only.
# endif
# if defined(OZAKI_ABLOCK) && (OZAKI_ABLOCK)
#   error AMD matrix cores read A row-major.
# endif
# define OZAKI_PREFETCH_A(AS, K_PAD, M_HT, KOFF, MI)
# define OZAKI_PREFETCH_B(BS, N_PAD, K_PAD, KOFF, NJ)
# define OZAKI_PREFETCH_TILED(AS, BS, K_PAD, N_PAD, M_HT, KOFF, MI, NJ)
# if defined(AMD_MFMA) && (AMD_MFMA)
#   if defined(OZAKI_U8) && (OZAKI_U8)
#     error AMD_MFMA needs signed residues (OZAKI_SYMRES=1).
#   endif
#   define OZAKI_BYTE_T signed char
#   if (1 == AMD_MFMA)
#     define AMD_MM_FRAG_T long
#     define AMD_MM_KRUN 8
#     define AMD_MM_ONE(A, B, ACC) (ACC) = __builtin_amdgcn_mfma_i32_32x32x16_i8((A), (B), (ACC), 0, 0, 0)
#   else
#     define AMD_MM_FRAG_T int4
#     define AMD_MM_KRUN 16
#     define AMD_MM_ONE(A, B, ACC) (ACC) = __builtin_amdgcn_mfma_i32_32x32x32_i8((A), (B), (ACC), 0, 0, 0)
#   endif
/* K per instruction (and its logarithm), and where a lane's run starts in it */
#   define AMD_MM_KSTEP (2 * AMD_MM_KRUN)
#   define AMD_MM_KLOG ((16 == AMD_MM_KRUN) ? 5 : 4)
#   define AMD_MM_KLANE(LANE) (((LANE) / 32) * AMD_MM_KRUN)
# else
#   if defined(OZAKI_U8) && (OZAKI_U8)
#     define OZAKI_BYTE_T uchar
#     define AMD_MM_SIGNED false
#   else
#     define OZAKI_BYTE_T signed char
#     define AMD_MM_SIGNED true
#   endif
#   if (1 == AMD_WMMA)
#     define AMD_MM_FRAG_T int4
#     define AMD_MM_KRUN 16
#     define AMD_MM_KLANE(LANE) 0
#     define AMD_MM_ONE(A, B, ACC) \
        (ACC) = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(AMD_MM_SIGNED, (A), AMD_MM_SIGNED, (B), (ACC), false)
#   else
#     define AMD_MM_FRAG_T int2
#     define AMD_MM_KRUN 8
#     define AMD_MM_KLANE(LANE) (((LANE) / 16) * AMD_MM_KRUN)
#     define AMD_MM_ONE(A, B, ACC) \
        (ACC) = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(AMD_MM_SIGNED, (A), AMD_MM_SIGNED, (B), (ACC), false)
#   endif
#   define AMD_MM_KSTEP 16
# endif
# define AMD_MM_NSTEP (BK / AMD_MM_KSTEP)
/**
 * Byte offset of the fragment at K + KQ, for K a multiple of AMD_MM_KSTEP and KQ below it.
 * In blocks (AMD_FRAG) the next block of K is 32 bytes per K further, hence the offset is
 * written as linear in K: the layout's own index hides that behind its shifts and masks,
 * and every load of the K loop then pays for the whole expression.
 */
# if defined(AMD_FRAG) && (AMD_FRAG)
#   define AMD_MM_IDX_A(ROW, K, KQ, K_PAD) (OZAKI_IDX_AS(ROW, KQ, K_PAD) + ((long)(K) << 5))
#   define AMD_MM_IDX_B(K, KQ, COL, N_PAD, K_PAD) (OZAKI_IDX_BS(KQ, COL, N_PAD, K_PAD) + ((long)(K) << 5))
# else
#   define AMD_MM_IDX_A(ROW, K, KQ, K_PAD) OZAKI_IDX_AS(ROW, (K) + (KQ), K_PAD)
#   define AMD_MM_IDX_B(K, KQ, COL, N_PAD, K_PAD) OZAKI_IDX_BS((K) + (KQ), COL, N_PAD, K_PAD)
# endif

# if (defined(OZAKI_BKMAJOR) && (OZAKI_BKMAJOR)) || (defined(AMD_FRAG) && (AMD_FRAG))
#   define AMD_MM_LOAD_B(BS, N_PAD, K_PAD, K, KQ, COL, BF) \
      (BF) = *(CONSTANT const AMD_MM_FRAG_T*)((CONSTANT const OZAKI_BYTE_T*)(BS) \
        + AMD_MM_IDX_B(K, KQ, COL, N_PAD, K_PAD))
# else
#   define AMD_MM_LOAD_B(BS, N_PAD, K_PAD, K, KQ, COL, BF) \
      do { \
        union { \
          AMD_MM_FRAG_T v_; \
          OZAKI_BYTE_T b_[AMD_MM_KRUN]; \
        } bg_; \
        int jg_; \
        UNROLL_FORCE(AMD_MM_KRUN) for (jg_ = 0; jg_ < AMD_MM_KRUN; ++jg_) { \
          bg_.b_[jg_] = ((CONSTANT const OZAKI_BYTE_T*)(BS))[OZAKI_IDX_BS((K) + (KQ) + jg_, (COL), (N_PAD), (K_PAD))]; \
        } \
        (BF) = bg_.v_; \
      } while (0)
# endif

/* Operands staged in local memory (OZAKI_LDS in libxstream_ozaki2.cl): one fragment type for A and B. */
# define OZAKI_LDS_FA_T AMD_MM_FRAG_T
# define OZAKI_LDS_FB_T AMD_MM_FRAG_T
# define OZAKI_LDS_KSTEP AMD_MM_KSTEP
# define OZAKI_LDS_ROW(LANE) ((LANE) % XMX_M)
# define OZAKI_LDS_KQ(LANE) AMD_MM_KLANE(LANE)
# define OZAKI_LDS_AOFF(ROW, K_PAD) AMD_MM_IDX_A(ROW, 0, 0, K_PAD)
# define OZAKI_LDS_BOFF(COL, N_PAD, K_PAD) AMD_MM_IDX_B(0, 0, COL, N_PAD, K_PAD)
# define OZAKI_LDS_GETA(AS, K_PAD, ROW, K, R, KQ, FA) \
    (FA) = *(CONSTANT const AMD_MM_FRAG_T*)((CONSTANT const OZAKI_BYTE_T*)(AS) \
      + AMD_MM_IDX_A((ROW) + (R), K, KQ, (K_PAD)))
# define OZAKI_LDS_GETB(BS, N_PAD, K_PAD, COL, K, R, KQ, FB) AMD_MM_LOAD_B(BS, N_PAD, K_PAD, K, KQ, (COL) + (R), FB)
# define OZAKI_LDS_ONE(FA, FB, ACC) AMD_MM_ONE(FA, FB, ACC)

/* NM x NN tiles (ACC indexed [rm * NN + rn]): A and B fragments loaded once per step. */
# define AMD_MM_TILES(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, NM, NN, ACC) \
    do { \
      const int lane_m_ = (int)SGLID(); \
      const int r_m_ = lane_m_ % XMX_M, kq_m_ = AMD_MM_KLANE(lane_m_); \
      int s_m_, rm_m_, rn_m_; \
      UNROLL_FORCE(AMD_MM_NSTEP) for (s_m_ = 0; s_m_ < AMD_MM_NSTEP; ++s_m_) { \
        const int k_m_ = (KOFF) + s_m_ * AMD_MM_KSTEP; \
        AMD_MM_FRAG_T a_m_[NM], b_m_[NN]; \
        UNROLL_FORCE(NM) for (rm_m_ = 0; rm_m_ < (NM); ++rm_m_) { \
          a_m_[rm_m_] = *(CONSTANT const AMD_MM_FRAG_T*)((CONSTANT const OZAKI_BYTE_T*)(AS) \
            + AMD_MM_IDX_A((MI) + rm_m_ * XMX_M + r_m_, k_m_, kq_m_, (K_PAD))); \
        } \
        UNROLL_FORCE(NN) for (rn_m_ = 0; rn_m_ < (NN); ++rn_m_) { \
          AMD_MM_LOAD_B(BS, N_PAD, K_PAD, k_m_, kq_m_, (NJ) + rn_m_ * XMX_N + r_m_, b_m_[rn_m_]); \
        } \
        UNROLL_FORCE(NM) for (rm_m_ = 0; rm_m_ < (NM); ++rm_m_) { \
          UNROLL_FORCE(NN) for (rn_m_ = 0; rn_m_ < (NN); ++rn_m_) { \
            AMD_MM_ONE(a_m_[rm_m_], b_m_[rn_m_], (ACC)[rm_m_ * (NN) + rn_m_]); \
          } \
        } \
      } \
    } while (0)
# define OZAKI_DPAS_TILED(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
    AMD_MM_TILES(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, RTM, RTN, ACC)
# define OZAKI_DPAS(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
    AMD_MM_TILES(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, 1, 1, &(ACC))

/* NVIDIA PTX dp4a path (NV>=2, SG=16, no tensor cores) */
#elif defined(NV) && (2 <= NV)

# define OZAKI_PREFETCH_A(AS, K_PAD, M_HT, KOFF, MI)
# define OZAKI_PREFETCH_B(BS, N_PAD, K_PAD, KOFF, NJ)
# define OZAKI_PREFETCH_TILED(AS, BS, K_PAD, N_PAD, M_HT, KOFF, MI, NJ)

/* PTX dp4a: 4-element dot product of packed bytes with int32 accumulator. */
# if defined(OZAKI_U8) && (OZAKI_U8)
#   define NV_DP4A(D, A, B, C) __asm__("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(D) : "r"(A), "r"(B), "r"(C))
#   define OZAKI_BYTE_T uchar
#   define OZAKI_BYTE4_T  uchar4
# else
#   define NV_DP4A(D, A, B, C) __asm__("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(D) : "r"(A), "r"(B), "r"(C))
#   define OZAKI_BYTE_T signed char
#   define OZAKI_BYTE4_T  char4
# endif

/* The caller pre-loads the A rows and the B column (8 uints each, K=32) */
# define NV_DP4A_8x1(AROW, BCOL, ACC) \
    do { \
      int k4d_; \
      for (k4d_ = 0; k4d_ < 8; ++k4d_) { \
        NV_DP4A((ACC), (AROW)[k4d_], (BCOL)[k4d_], (ACC)); \
      } \
    } while (0)

/* Load one B column (8 packed uints covering K=32) into BDST. */
# if defined(OZAKI_BKMAJOR) && (OZAKI_BKMAJOR)
/* K-major: the whole column-slice is 8 consecutive uints. */
# define NV_LOAD_BCOL(BS, N_PAD, K_PAD, KOFF, COL, BDST) \
    do { \
      CONSTANT const uint* bcp_ = (CONSTANT const uint*)((CONSTANT const OZAKI_BYTE_T*)(BS) \
        + OZAKI_IDX_BS((KOFF), (COL), (N_PAD), (K_PAD))); \
      int kb_; \
      UNROLL_FORCE(8) for (kb_ = 0; kb_ < 8; ++kb_) { \
        (BDST)[kb_] = bcp_[kb_]; \
      } \
    } while (0)
# elif defined(OZAKI_BVNNI) && (OZAKI_BVNNI)
/**
 * VNNI-packed: each dp4a operand is one aligned uint at [k/4][col][0..3].
 * 8 loads instead of 32 scalar byte gathers, and lanes stay coalesced
 * because consecutive COL are 4 bytes apart.
 */
# define NV_LOAD_BCOL(BS, N_PAD, K_PAD, KOFF, COL, BDST) \
    do { \
      CONSTANT const uint* bcp_ = (CONSTANT const uint*)((CONSTANT const OZAKI_BYTE_T*)(BS) \
        + OZAKI_IDX_BS((KOFF), (COL), (N_PAD), (K_PAD))); \
      int kb_; \
      UNROLL_FORCE(8) for (kb_ = 0; kb_ < 8; ++kb_) { \
        (BDST)[kb_] = bcp_[kb_ * (N_PAD)]; \
      } \
    } while (0)
# else
# define NV_LOAD_BCOL(BS, N_PAD, K_PAD, KOFF, COL, BDST) \
    do { \
      CONSTANT const OZAKI_BYTE_T* bcp_ = \
        (CONSTANT const OZAKI_BYTE_T*)(BS) + (long)(KOFF) * (N_PAD) + (COL); \
      int kb_; \
      for (kb_ = 0; kb_ < 8; ++kb_) { \
        (BDST)[kb_] = as_uint((OZAKI_BYTE4_T)(bcp_[0], bcp_[(N_PAD)], bcp_[2*(N_PAD)], bcp_[3*(N_PAD)])); \
        bcp_ += 4 * (N_PAD); \
      } \
    } while (0)
# endif

/**
 * A row's 32 bytes are 16-byte aligned (K-contiguous, K_PAD a multiple of BK): two 128-bit
 * loads in PTX, since a uint4 assigned into a scalar array is scalarized back into four loads.
 */
# define NV_LOAD_AROW(AS, K_PAD, ROW, KOFF, ADST) \
    do { \
      CONSTANT const uint* arp_ = (CONSTANT const uint*)((CONSTANT const OZAKI_BYTE_T*)(AS) \
        + (long)(ROW) * (K_PAD) + (KOFF)); \
      __asm__(OZAKI_PTX_LD_V4 " {%0,%1,%2,%3}, [%4];" \
        : "=r"((ADST)[0]), "=r"((ADST)[1]), "=r"((ADST)[2]), "=r"((ADST)[3]) : "l"(arp_)); \
      __asm__(OZAKI_PTX_LD_V4 " {%0,%1,%2,%3}, [%4];" \
        : "=r"((ADST)[4]), "=r"((ADST)[5]), "=r"((ADST)[6]), "=r"((ADST)[7]) : "l"(arp_ + 4)); \
    } while (0)

/**
 * A is loaded row-identically by every lane of the sub-group (the row index carries no SGLID
 * term) and the hardware serves that from one broadcast, so the buffering costs registers
 * without saving traffic. Streaming A per row instead (footprint 8 rather than 64*RTM) is
 * slower at every RTM/RTN/KU combination, so the pre-loaded form is kept deliberately.
 */
# define OZAKI_DPAS_TILED(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
    do { \
      const int col0_ = (NJ) + (int)SGLID(); \
      uint b_reg_[RTN][8]; \
      uint a_reg_[RTM][8][8]; \
      int rn_l_, rm_l_; \
      for (rn_l_ = 0; rn_l_ < RTN; ++rn_l_) { \
        NV_LOAD_BCOL(BS, N_PAD, K_PAD, KOFF, col0_ + rn_l_ * XMX_N, b_reg_[rn_l_]); \
      } \
      for (rm_l_ = 0; rm_l_ < RTM; ++rm_l_) { \
        int m_l_; \
        for (m_l_ = 0; m_l_ < 8; ++m_l_) { \
          NV_LOAD_AROW(AS, K_PAD, (MI) + rm_l_ * XMX_M + m_l_, KOFF, a_reg_[rm_l_][m_l_]); \
        } \
      } \
      for (rm_l_ = 0; rm_l_ < RTM; ++rm_l_) { \
        for (rn_l_ = 0; rn_l_ < RTN; ++rn_l_) { \
          union { int8 v_; int a_[8]; } u_t_; \
          int m_c_; \
          u_t_.v_ = (ACC)[rm_l_ * RTN + rn_l_]; \
          for (m_c_ = 0; m_c_ < 8; ++m_c_) { \
            NV_DP4A_8x1(a_reg_[rm_l_][m_c_], b_reg_[rn_l_], u_t_.a_[m_c_]); \
          } \
          (ACC)[rm_l_ * RTN + rn_l_] = u_t_.v_; \
        } \
      } \
    } while (0)

# define OZAKI_DPAS(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
    do { \
      const int col_ = (NJ) + (int)SGLID(); \
      uint b_s_[8]; \
      union { int8 v_; int a_[8]; } u_s_; \
      int m_s_; \
      NV_LOAD_BCOL(BS, N_PAD, K_PAD, KOFF, col_, b_s_); \
      u_s_.v_ = (ACC); \
      for (m_s_ = 0; m_s_ < 8; ++m_s_) { \
        uint a_s_[8]; \
        NV_LOAD_AROW(AS, K_PAD, (MI) + m_s_, KOFF, a_s_); \
        NV_DP4A_8x1(a_s_, b_s_, u_s_.a_[m_s_]); \
      } \
      (ACC) = u_s_.v_; \
    } while (0)

/* Scalar fallback (no hardware acceleration) */
#else
# define OZAKI_PREFETCH_A(AS, K_PAD, M_HT, KOFF, MI)
# define OZAKI_PREFETCH_B(BS, N_PAD, K_PAD, KOFF, NJ)
# define OZAKI_PREFETCH_TILED(AS, BS, K_PAD, N_PAD, M_HT, KOFF, MI, NJ)
/* Spelled out: only OpenCL defines plain char as signed, and a host translation reads it too. */
# if defined(OZAKI_U8) && (OZAKI_U8)
# define OZAKI_BYTE_T uchar
# else
# define OZAKI_BYTE_T signed char
# endif
/**
 * Locals carry the macro's name: KOFF arrives as an expression over the caller's locals ("k_ +
 * ku_ * BK"), which a local k_ here would capture, reading A and B at the wrong offset.
 */
# define OZAKI_DPAS(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
    do { \
      const int dpas_col_ = (NJ) + (int)SGLID(); \
      union { \
        int8 v_; \
        int a_[8]; \
      } dpas_u_; \
      int dpas_m_; \
      dpas_u_.v_ = (ACC); \
      for (dpas_m_ = 0; dpas_m_ < 8; ++dpas_m_) { \
        int dpas_k_; \
        for (dpas_k_ = 0; dpas_k_ < 32; ++dpas_k_) { \
          dpas_u_.a_[dpas_m_] += \
            (int)((CONSTANT const OZAKI_BYTE_T*)(AS))[(long)((MI) + dpas_m_) * (K_PAD) + (KOFF) + dpas_k_] * \
            (int)((CONSTANT const OZAKI_BYTE_T*)(BS))[(long)((KOFF) + dpas_k_) * (N_PAD) + dpas_col_]; \
        } \
      } \
      (ACC) = dpas_u_.v_; \
    } while (0)

# define OZAKI_DPAS_TILED(AS, BS, K_PAD, N_PAD, MI, NJ, KOFF, M_HT, ACC) \
    do { \
      int rm_t_, rn_t_; \
      for (rm_t_ = 0; rm_t_ < RTM; ++rm_t_) { \
        for (rn_t_ = 0; rn_t_ < RTN; ++rn_t_) { \
          OZAKI_DPAS(AS, BS, K_PAD, N_PAD, (MI) + rm_t_ * XMX_M, (NJ) + rn_t_ * XMX_N, KOFF, M_HT, (ACC)[rm_t_ * RTN + rn_t_]); \
        } \
      } \
    } while (0)
#endif


/* Zero, subnormal, Inf and NaN yield exp=0 and mant=0 */
inline void ieee_decompose(real_t val, int* sign, short* exp, uint_repr_t* mant)
{
  const uint_repr_t bits = AS_UINT(val);
#if defined(USE_DOUBLE) && (1 == USE_DOUBLE)
  *sign = (int)(bits >> 63);
  *exp = (short)((bits >> 52) & EXP_MASK);
  *mant = (bits & 0x000FFFFFFFFFFFFFUL) | 0x0010000000000000UL;
#else
  *sign = (int)(bits >> 31);
  *exp = (short)((bits >> 23) & EXP_MASK);
  *mant = (bits & 0x007FFFFFU) | 0x00800000U;
#endif
  if (0 == *exp || *exp == (short)EXP_MASK) {
    *mant = 0;
    *exp = 0;
  }
}


/**
 * 7-bit signed digit of slice S from ALIGNED (already shifted by max_exp - elem_exp); MANT_BITS
 * comes from the including file.
 */
#if defined(MANT_BITS)
inline signed char ozaki_slice_digit(uint_repr_t aligned, int sign, int s)
{
  const int high = MANT_BITS - (7 * s);
  const int low = MAX(0, high - 6);
  const int width = high - low + 1;
  signed char digit = 0;
  if (width > 0 && high >= 0) {
    digit = (signed char)((aligned >> low) & ((1U << width) - 1U));
  }
  if (sign) digit = -digit;
  return digit;
}
#endif /*defined(MANT_BITS)*/


/**
 * scale_beta prescales C by beta before accumulation.
 *
 * Every kernel here takes each buffer as a (base, index) pair and opens by declaring the usable
 * pointer as base + index: with USM the offset already travels in the pointer and the index is
 * zero, but clSetKernelArg takes a cl_mem that cannot express an offset, so without USM the
 * host passes the registered base and the index carries the remainder. Resolving it on entry
 * makes both cases one code path and leaves each body addressing its operand from zero, which
 * is why panelling needs neither USM nor sub-buffers.
 */
#if defined(BM_PRE) && (OZAKI_PREP_KERNELS)
REQD_WG(BM_PRE, 1, 1) kernel void scale_beta(
  global real_t* restrict c_base, int c_index, int M, int N, int ldc, real_t beta)
{
  global real_t* restrict c = c_base + c_index;
  const int row = (int)get_global_id(0);
  const int col = (int)get_global_id(1);
  if (row < M && col < N) {
    c[(long)col * ldc + row] *= beta;
  }
}
#endif /*defined(BM_PRE) && (OZAKI_PREP_KERNELS)*/

#endif /*OZAKI_COMMON_CL*/
