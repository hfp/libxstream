/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include "../../libxstream/opencl/libxstream_common.h"

/**
 * Resolved before the include, because libxstream_ozaki_common.cl reads OZAKI_U8 to pick the
 * signed or unsigned datapath and that has to agree with the fold applied here. The
 * host always emits one of the two; the default keeps a build without one valid rather
 * than silently signed with residues that were never folded to fit.
 */
#if !defined(OZAKI_U8) && (!defined(OZAKI_SYMRES) || (0 == OZAKI_SYMRES))
# define OZAKI_U8 1
#endif

#include "libxstream_ozaki_common.cl"

/**
 * Ozaki Scheme 2: CRT residue GEMM.
 *
 * A and B are decomposed once over the full K into dense per-modulus residue
 * planes (preprocess_*_crt_dense), then one tiled GEMM accumulates every modulus
 * with full-K int8 MMA passes. Reconstruction is hierarchical: leaf groups of
 * HIER_GS moduli combine by explicit CRT (or Garner), the group values by
 * level-2 Garner, then Horner, scaling and the C update. It runs either fused
 * into the GEMM's epilogue or, the default on GPUs (OZAKI_UNFUSE), as a second
 * kernel over the residue bytes the GEMM stores.
 *
 * TWO residue representations over ONE moduli table (up to 256, fp64 16 moduli and
 * fp32 9). OZAKI_U8, the default, keeps them unsigned and folds a negative element
 * to the modular additive inverse. OZAKI_SYMRES folds them symmetrically instead, to
 * |r| <= m/2, which quarters the product magnitude and quadruples the exact
 * accumulation window; being signed it leaves OZAKI_U8 off, and the two are the only
 * valid states. KGROUPS > 0 inserts a Barrett reduction every KGROUPS * BK steps for
 * a K the accumulator cannot cover.
 *
 * OZAKI_MBITS=9 replaces the table by one of moduli up to 512 (fp64 14 moduli and fp32
 * 8), which only bf16 can carry: its significand holds a symmetric residue through 256,
 * the fp32 accumulator then folds every 256 of K where it folds every 1024, and a
 * residue of C takes two bytes. Only the selected table and its constants are compiled.
 */
#if (8 != OZAKI_MBITS) && (9 != OZAKI_MBITS)
# error OZAKI_MBITS is 8 or 9.
#endif
#if (8 < OZAKI_MBITS) && !(defined(OZAKI_BF16) && (OZAKI_BF16) && defined(OZAKI_SYMRES) && (OZAKI_SYMRES))
# error OZAKI_MBITS=9 implies OZAKI_BF16 and OZAKI_SYMRES.
#endif
#if (8 < OZAKI_MBITS)
# define OZ2G_NMODULI_MAX 15
#else
# define OZ2G_NMODULI_MAX 20
#endif

#if !defined(NMODULI)
# define NMODULI OZ2G_NMODULI_MAX
#endif
#if (OZ2G_NMODULI_MAX < NMODULI)
# error NMODULI exceeds the moduli table.
#endif
#if !defined(MANT_TRUNC)
# define MANT_TRUNC 0
#endif
#if !defined(KGROUPS)
# define KGROUPS 0
#endif
#if !defined(KU)
# define KU 1
#endif
#if !defined(OZ2_HORNER_GROUP)
/* Moduli per Horner group whose product fits a ulong: the 8 largest of 8 bits, 7 of 9 bits. */
# if (8 < OZAKI_MBITS)
#   define OZ2_HORNER_GROUP 7
# else
#   define OZ2_HORNER_GROUP 8
# endif
#endif
#if !defined(PB)
# define PB 1
#endif

/**
 * Hierarchical CRT: leaf groups of HIER_GS moduli reconstruct to a group value
 * (explicit CRT, or Garner), and level 2 combines the HIER_NGROUPS group values
 * by Garner, so the peak live state is max(HIER_GS, HIER_NGROUPS) rather than
 * NMODULI. Fractional-CRT mode 1 replaces the whole reconstruction and needs the
 * flat path; mode 2 reconstructs per group and keeps the hierarchy.
 */
#if defined(OZAKI_FRACCRT) && (1 == OZAKI_FRACCRT)
# undef OZAKI_HIER
# define OZAKI_HIER 0
#endif
#if defined(OZAKI_FRACCRT) && (2 == OZAKI_FRACCRT) && !defined(OZAKI_HIER)
# define OZAKI_HIER 1
#endif
#if !defined(OZAKI_HIER)
# define OZAKI_HIER 0
#endif
#if !defined(POW2_PIDX) /* the host emits it; this is the shipped table's position */
# if (8 < OZAKI_MBITS)
#   define POW2_PIDX 2
# else
#   define POW2_PIDX 3
# endif
#endif
#if OZAKI_HIER
/**
 * Leaf group size, at most 4, or 3 with moduli of 9 bits: the level-2 datapath is
 * 32-bit, so group products and group values must fit uint32. The host lowers it to
 * the largest divisor of NMODULI that still fits, since a group holding a single
 * modulus is pathological (NMODULI=9 takes 3,3,3 rather than 4,4,1).
 * The level-2 tables arrive from the host as brace lists sized to the group
 * count, which the build checks (see oz2g_hier_tables_check).
 */
# if !defined(HIER_GS)
#   if (8 < OZAKI_MBITS)
#     define HIER_GS 3
#   else
#     define HIER_GS 4
#   endif
# endif
# if (8 < OZAKI_MBITS) && (3 < HIER_GS)
#   error HIER_GS is at most 3 with OZAKI_MBITS=9: a group product must fit 31 bits.
# endif
# define HIER_NGROUPS ((NMODULI + HIER_GS - 1) / HIER_GS)
# define HIER_L2_HORNER_GROUP 2
# if !defined(OZAKI_HIER_L2)
#   define OZAKI_HIER_L2 0
# endif
#endif

/**
 * Extract the NMODULI residues of an aligned mantissa to DST[p * SS + index], sign folded in:
 * u8 as the modular additive inverse (p - r), i8 as negation. A and B go through their own
 * index so producer and consumer share one layout.
 *
 * A run of OZAKI_CRT_RUN elements is extracted together and stored as one aligned vector where
 * the per-lane byte store is what this pass costs: on DPAS devices the stores dominate the
 * kernel at a small fraction of peak write bandwidth, and widening them to a dword pays even at
 * FOUR times the bytes. A warp's byte stores already coalesce elsewhere, where the run only
 * adds registers, hence the width follows the device. The run walks the axis the plane makes
 * contiguous and every plane stride is a multiple of 32, so the vector is always aligned.
 *
 * The run index is taken modulo the width so that one pair of extraction macros serves both: at
 * width 1 the three extra sources collapse onto the first and the store drops them unevaluated,
 * which reproduces the scalar form exactly.
 *
 * OZAKI_CRT_RUN given at build time (1 or 4) overrides the device's width for the int8 carrier:
 * every layout of A and B keeps four consecutive K, or N in the plain layout of B, in one
 * aligned dword.
 */
#if defined(OZAKI_BF16) && (OZAKI_BF16) && !(defined(INTEL) && (0 != INTEL))
/**
 * A PAIR is what the bf16 layouts make contiguous, and the whole run there: the fragment
 * order puts two adjacent K next to each other and the following pair eight elements
 * away, so two residues are one aligned dword and four would not be one store at all.
 * The run starts even and steps by an even stride, so the dword is always aligned.
 */
# undef OZAKI_CRT_RUN
# define OZAKI_CRT_RUN 2
#elif defined(OZAKI_CRT_RUN)
# if (1 != OZAKI_CRT_RUN) && (4 != OZAKI_CRT_RUN)
#   error OZAKI_CRT_RUN is 1 or 4 (int8 carrier).
# endif
#elif defined(INTEL) && (0 != INTEL)
# define OZAKI_CRT_RUN 4
#else
# define OZAKI_CRT_RUN 1
#endif
#if defined(OZAKI_BF16) && (OZAKI_BF16)
/* A carries the fragment's own format, so its store widens where B's blocks do. */
# define OZAKI_CRT_STORE_RUN(DST, OFF, R0, R1, R2, R3) \
    ((void)(R2), (void)(R3), \
      (void)(*(global uint*)(((global ushort*)(DST)) + (OFF)) = OZAKI_BF16X2(R0, R1)))
#elif 1 < OZAKI_CRT_RUN
# define OZAKI_CRT_STORE_RUN(DST, OFF, R0, R1, R2, R3) \
    *(global uchar4*)((DST) + (OFF)) = \
      VEC_SET4(uchar4, (uchar)(R0), (uchar)(R1), (uchar)(R2), (uchar)(R3))
#else
/**
 * The dropped sources are still consumed, so a width of 1 leaves nothing unused. The
 * byte goes out as uchar like the wider run's, whose conversion is defined for every
 * residue, where a signed char takes one above 127 only by the implementation's leave.
 */
# define OZAKI_CRT_STORE_RUN(DST, OFF, R0, R1, R2, R3) \
    ((void)(R1), (void)(R2), (void)(R3), (void)(((global uchar*)(DST))[(OFF)] = (uchar)(R0)))
#endif
/**
 * One K-block of sixteen residues, collected in registers and written as 16-byte
 * blocks: int8 fits the whole block in one, bf16 needs two because a block stays 16
 * BYTES in either layout (OZAKI_BS_BLOG). The destination goes through OZAKI_IDX_BS
 * so that the producer cannot disagree with the staging about where a block lives.
 */
#if defined(OZAKI_BF16) && (OZAKI_BF16)
# define OZAKI_CRT_BLK_DECL(BLK) union { ushort b[16]; uint4 v[2]; } BLK
# define OZAKI_CRT_BLK_SET(BLK, I, R) ((BLK).b[I] = OZAKI_BF16_OF(R))
# define OZAKI_CRT_BLK_STORE(BLK, DST, ROW, COL, N_PAD, K_PAD) \
    do { \
      SINT hb_; \
      UNROLL_FORCE(2) for (hb_ = 0; hb_ < 2; ++hb_) { \
        *(global uint4*)((DST) + OZAKI_IDX_BS((ROW) + hb_ * OZAKI_BS_BLK, COL, N_PAD, K_PAD) \
          * OZAKI_BS_ESZ) = (BLK).v[hb_]; \
      } \
    } while (0)
#else
# define OZAKI_CRT_BLK_DECL(BLK) union { uchar b[16]; uint4 v; } BLK
# define OZAKI_CRT_BLK_SET(BLK, I, R) ((BLK).b[I] = (uchar)(R))
# define OZAKI_CRT_BLK_STORE(BLK, DST, ROW, COL, N_PAD, K_PAD) \
    (*(global uint4*)((DST) + OZAKI_IDX_BS(ROW, COL, N_PAD, K_PAD)) = (BLK).v)
#endif
#define OZAKI_CRT_RSRC(A, N) ((A)[(N) % OZAKI_CRT_RUN])
/* Local memory handed to a helper: a host build defines local as a storage class (team mode). */
#if defined(LIBXSTREAM_CPU)
# define OZAKI_LOCAL_PARAM
#else
# define OZAKI_LOCAL_PARAM local
#endif
/**
 * OZAKI_CRT_AHEAD: the elements of a run are read before any of them is decomposed, by
 * an index clamped to the last valid element in place of the bounds check. The loads of
 * a run are then issued together, where each is otherwise awaited behind its own branch.
 */
#if !defined(OZAKI_CRT_AHEAD)
# define OZAKI_CRT_AHEAD 0
#endif
#if OZAKI_CRT_AHEAD
# define OZAKI_CRT_READ(T, EXPR) real_t ahead_[OZAKI_CRT_RUN]; \
    UNROLL_FORCE(OZAKI_CRT_RUN) for ((T) = 0; (T) < OZAKI_CRT_RUN; ++(T)) ahead_[T] = (EXPR)
# define OZAKI_CRT_ELEM(T, EXPR) (ahead_[T])
#else
# define OZAKI_CRT_READ(T, EXPR) (void)0
# define OZAKI_CRT_ELEM(T, EXPR) (EXPR)
#endif
/**
 * OZAKI_BKLANE: the lanes of preprocess_b run along K instead of N, by a remapped rank
 * (same work-group, same launch). A sub-group then covers BK_PRE of K in few columns:
 * where the layout is contiguous along K (OZAKI_BS_KRUN), its stores are whole cache
 * lines instead of a few bytes in each of its columns, and so are its reads if B is not
 * transposed. The blocked layout stores 16 of K per lane and wants its lanes along N.
 */
#if !defined(OZAKI_BKLANE)
# define OZAKI_BKLANE 0
#endif
#if (OZAKI_BKLANE) && (!(OZAKI_BS_KRUN) || (defined(OZAKI_BBLOCK) && (OZAKI_BBLOCK)))
# error OZAKI_BKLANE needs a layout of B that is contiguous along K and not blocked (OZAKI_BBLOCK).
#endif
#if OZAKI_BKLANE
# define OZAKI_BLANE_N(L0, L1) (((L0) + BN_PRE * (L1)) / BK_PRE)
# define OZAKI_BLANE_K(L0, L1) (((L0) + BN_PRE * (L1)) % BK_PRE)
# define OZAKI_BEXP_RUN 1
#else
# define OZAKI_BLANE_N(L0, L1) (L0)
# define OZAKI_BLANE_K(L0, L1) (L1)
/* A lane of the exponent pass reads 16 consecutive K, the blocks the store pass writes. */
# define OZAKI_BEXP_RUN 16
#endif
#define OZAKI_CRT_GROUP(A, S, G, N) \
  oz2g_group((ulong)(OZAKI_CRT_RSRC(A, N)), OZAKI_CRT_RSRC(S, N), (int)(G))
#define OZAKI_CRT_RES64(A, P, S, N) \
  oz2g_res64((ulong)(OZAKI_CRT_RSRC(A, N)), P, OZAKI_CRT_RSRC(S, N))
#define OZAKI_EXTRACT_CRT_A(ALIGNED, SIGN, DST, SS, K_PAD, ROW, COL) \
  OZAKI_EXTRACT_CRT_AT(ALIGNED, SIGN, DST, SS, OZAKI_IDX_AS(ROW, COL, K_PAD))
#define OZAKI_EXTRACT_CRT_B(ALIGNED, SIGN, DST, SS, N_PAD, K_PAD, ROW, COL) \
  OZAKI_EXTRACT_CRT_AT(ALIGNED, SIGN, DST, SS, OZAKI_IDX_BS(ROW, COL, N_PAD, K_PAD))
/**
 * K-chunked residues: the planes of one chunk of K are adjacent ([chunk][modulus][plane]), so
 * a GEMM launch over a chunk reads a self-contained operand whose K extent is the chunk's, in
 * whichever layout OZAKI_IDX_AS/OZAKI_IDX_BS give. Chunks are K_CHUNK long and the last also
 * takes what remains below another K_CHUNK; K_CHUNK = K_PAD is the unchunked layout. For the
 * K index KI, K0 receives the first index of its chunk and KC the chunk's extent.
 *
 * Without OZAKI_KCHUNKED the host never chunks (K_CHUNK = K_PAD), and the constant extents
 * keep the divisions and the per-iteration plane addressing out of the preprocessing loops.
 */
#if defined(OZAKI_KCHUNKED) && (OZAKI_KCHUNKED)
# define OZAKI_KCHUNK(KI, K_CHUNK, K_PAD, K0, KC) \
    do { \
      (K0) = (KI) / (K_CHUNK); \
      if ((K_PAD) / (K_CHUNK) <= (K0)) (K0) = (K_PAD) / (K_CHUNK) - 1; \
      (K0) *= (K_CHUNK); \
      (KC) = ((K0) + 2 * (K_CHUNK) <= (K_PAD)) ? (K_CHUNK) : ((K_PAD) - (K0)); \
    } while (0)
#else
# define OZAKI_KCHUNK(KI, K_CHUNK, K_PAD, K0, KC) \
    do { \
      (void)(K_CHUNK); \
      (K0) = 0; \
      (KC) = (K_PAD); \
    } while (0)
#endif
/**
 * Hierarchical extraction, the dual of the hierarchical reconstruction: reduce the
 * aligned mantissa once per leaf group modulo the group product (one mul_hi, the
 * Barrett level 2 already uses), then take the group's residues from that 32-bit
 * value with the cheap Barrett, since m_i divides M_g. Exact, and it replaces
 * NMODULI two-step 64-bit reductions by HIER_NGROUPS one-step ones plus NMODULI
 * 32-bit ones. fp32 mantissas already fit 32 bits, so there it would only add the
 * group step. OZAKI_EXTRACT_FLAT=1 keeps the direct form for comparison.
 */
#if OZAKI_HIER && defined(USE_DOUBLE) && (1 == USE_DOUBLE) && defined(HIER_GPROD) \
  && (!defined(OZAKI_EXTRACT_FLAT) || (0 == OZAKI_EXTRACT_FLAT))
# define OZAKI_EXTRACT_HIER 1
#else
# define OZAKI_EXTRACT_HIER 0
#endif
#if OZAKI_EXTRACT_HIER
#define OZAKI_EXTRACT_CRT_AT(ALIGNED, SIGN, DST, SS, OFF) \
  do { \
    const long off_ = (OFF); \
    SINT g_; \
    UNROLL_FORCE(HIER_NGROUPS) for (g_ = 0; g_ < HIER_NGROUPS; ++g_) \
    { \
      const uint g0_ = OZAKI_CRT_GROUP(ALIGNED, SIGN, g_, 0); \
      const uint g1_ = OZAKI_CRT_GROUP(ALIGNED, SIGN, g_, 1); \
      const uint g2_ = OZAKI_CRT_GROUP(ALIGNED, SIGN, g_, 2); \
      const uint g3_ = OZAKI_CRT_GROUP(ALIGNED, SIGN, g_, 3); \
      SINT j_; \
      UNROLL_FORCE(HIER_GS) for (j_ = 0; j_ < HIER_GS; ++j_) \
      { \
        const SINT p_ = g_ * HIER_GS + j_; \
        if (p_ < NMODULI) { \
          OZAKI_CRT_STORE_RUN(DST, (long)(p_) * (SS) + off_, \
            oz2g_res_group(g0_, p_), oz2g_res_group(g1_, p_), \
            oz2g_res_group(g2_, p_), oz2g_res_group(g3_, p_)); \
        } \
      } \
    } \
  } while (0)
#else
#define OZAKI_EXTRACT_CRT_AT(ALIGNED, SIGN, DST, SS, OFF) \
  do { \
    const long off_ = (OFF); \
    SINT p_; \
    UNROLL_FORCE(NMODULI) for (p_ = 0; p_ < NMODULI; ++p_) \
    { \
      OZAKI_CRT_STORE_RUN(DST, (long)(p_) * (SS) + off_, \
        OZAKI_CRT_RES64(ALIGNED, p_, SIGN, 0), OZAKI_CRT_RES64(ALIGNED, p_, SIGN, 1), \
        OZAKI_CRT_RES64(ALIGNED, p_, SIGN, 2), OZAKI_CRT_RES64(ALIGNED, p_, SIGN, 3)); \
    } \
  } while (0)
#endif

/**
 * Trimmable low bits of an operand: how many low bits every aligned mantissa has to
 * spare, hence how far MANT_TRUNC could shift losslessly and, through the host's
 * cumulative-bits table, how many moduli the data actually needs.
 *
 * Counted on the aligned mantissas the extraction above forms, not derived from
 * (e + ctz(m)) - E: alignment shifts a small element's trailing zeros out, and an
 * element that aligns to zero constrains nothing, which the derived form cannot tell
 * apart. The minimum over the whole operand bounds the minimum over any one output's
 * K-sum from below, hence is safe. Reported as its complement, so a zeroed buffer and
 * atomic_max give a minimum without an initialization pass of its own.
 */
#if defined(USE_DOUBLE) && (1 == USE_DOUBLE)
# define OZAKI_TZ_WIDTH 64
#else
# define OZAKI_TZ_WIDTH 32
#endif
#define OZAKI_TZ_BIAS 64
#define OZAKI_TZ_NONE 0x7FFFFFFF
#define OZAKI_TZ_COUNT(VAL) \
  ((int)(OZAKI_TZ_WIDTH - 1 - (int)clz((uint_repr_t)((VAL) & (~(VAL) + (uint_repr_t)1)))))
#define OZAKI_TZ_TRACK(LMIN, ALIGNED) \
  do { \
    if (0 != (ALIGNED)) { \
      const int tzc_ = OZAKI_TZ_COUNT(ALIGNED); \
      if (tzc_ < (LMIN)) (LMIN) = tzc_; \
    } \
  } while (0)
#if defined(OZAKI_TZDETECT) && (OZAKI_TZDETECT)
# define OZAKI_TZ_ARG , global int* restrict tzmin_base, int tzmin_index
/* One arrival per work-item, once its share of the operand is aligned. */
# define OZAKI_TZ_EMIT(LMIN) \
    do { \
      if (OZAKI_TZ_NONE != (LMIN)) { \
        atomic_max(tzmin_base + tzmin_index, OZAKI_TZ_BIAS - (LMIN)); \
      } \
    } while (0)
#else
# define OZAKI_TZ_ARG
# define OZAKI_TZ_EMIT(LMIN) ((void)(LMIN))
#endif

/**
 * Certified modulus count (OZAKI_CERTIFY): the largest squared norm of A's rows and of B's
 * columns in aligned integers, from which the host derives the fewest moduli that hold every
 * K-sum (Cauchy-Schwarz). An element is rounded up to OZAKI_CERT_BITS bits below its vector's
 * alignment, so the sum is an upper bound formed in integers, immune to relaxed
 * floating-point math, and it fits 64 bits for K below 2^(64 - 2 * OZAKI_CERT_BITS).
 * The host mirrors both constants.
 */
#define OZAKI_CERT_BITS 22
#define OZAKI_CERT_SHIFT (MANT_BITS + 1 - MANT_TRUNC > OZAKI_CERT_BITS \
  ? MANT_BITS + 1 - MANT_TRUNC - OZAKI_CERT_BITS : 0)
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
# define OZAKI_CERT_ARG , global int* restrict cert_base, int cert_index
# define OZAKI_CERT_TRACK(SQ, ALIGNED) \
    do { \
      const ulong cert_u_ = ((ulong)(ALIGNED) + (((ulong)1 << OZAKI_CERT_SHIFT) - 1)) \
        >> OZAKI_CERT_SHIFT; \
      (SQ) += cert_u_ * cert_u_; \
    } while (0)
#else
# define OZAKI_CERT_ARG
# define OZAKI_CERT_TRACK(SQ, ALIGNED) ((void)(SQ))
#endif

/**
 * Exponent windows (LIBXSTREAM_OZAKI_WINDOWS): window w of a row of A, or of a column of B,
 * holds the bits that lie w * OZAKI_WIN_BITS to (w + 1) * OZAKI_WIN_BITS below its alignment,
 * as an integer of the width one aligned value carries. Window 0 is the aligned value itself,
 * and enough windows sum to the element exactly. A significand of a shift r below window w is
 * the bits that remain of it once shifted right by r (r >= 0), or the low bits a window above
 * could not take (r < 0).
 */
#define OZAKI_WIN_BITS (MANT_BITS + 1 - MANT_TRUNC)
#define OZAKI_WIN_MASK ((((uint_repr_t)1) << OZAKI_WIN_BITS) - 1)
#define OZAKI_WIN(M, R) \
  ((0 <= (R)) ? ((MANT_BITS >= (R)) ? (((M) >> (R)) & OZAKI_WIN_MASK) : 0) \
              : ((OZAKI_WIN_BITS > -(R)) ? (((M) << -(R)) & OZAKI_WIN_MASK) : 0))

/**
 * Accuracy certificate (LIBXSTREAM_OZAKI_GRADE, built with the count of thresholds): per row of
 * A, or column of B, the sum of its aligned magnitudes and how many of its K elements lie below
 * 2^-t of its alignment (zeros included), t = 1 to OZAKI_GRADE_NT. A sum rounds every element
 * down to OZAKI_GRADE_SHIFT bits fewer; nz counts the nonzero elements, which bounds the sum
 * from above (one unit each). The host bounds the truncation error against |A||B| by these,
 * see libxstream_ozaki_grade.
 */
#if defined(OZAKI_GRADE) && (0 < OZAKI_GRADE)
# define OZAKI_GRADE_NT OZAKI_GRADE /* the host's LIBXSTREAM_OZAKI_GRADE_NT */
#else
# define OZAKI_GRADE_NT 1
#endif
#define OZAKI_GRADE_SHIFT (OZAKI_WIN_BITS > 24 ? (OZAKI_WIN_BITS - 24) : 0)
#define OZAKI_GRADE_THR(T) \
  ((OZAKI_WIN_BITS > (T)) ? (((uint_repr_t)1) << (OZAKI_WIN_BITS - (T))) : (uint_repr_t)1)
/* Packed words of a reduction: the sum, then the counters two by two (nz first). */
#define OZAKI_GRADE_NWORDS (1 + (OZAKI_GRADE_NT + 2) / 2)
/* Bits of positive infinity (float): the complement of a minimum is raised like a maximum. */
#define OZAKI_GRADE_INF 0x7F800000
/* Outputs per side of a work-group of grade_elem: the host's LIBXSTREAM_OZAKI_GRADE_TB. */
#if !defined(OZAKI_GRADE_TB)
# define OZAKI_GRADE_TB 16
#endif
/**
 * Below OZAKI_GRADE_PMIN (2^-80), grade_elem certifies nothing, so that what float rounds in
 * absolute terms past the normal range stays far below its relative margins; S takes
 * OZAKI_GRADE_SMIN (2^-100) in addition for what flushes to zero. The exponent of the
 * comparison is capped at OZAKI_GRADE_EMAX, which keeps it finite, and P or S past
 * OZAKI_GRADE_XMAX (2^64) certify nothing either.
 */
#define OZAKI_GRADE_PMIN 8.2718061255302767487140869206996e-25f
#define OZAKI_GRADE_SMIN 7.8886090522101180541172856528279e-31f
#define OZAKI_GRADE_EMAX 80
#define OZAKI_GRADE_XMAX 1.8446744073709551616e19f
/* Zero elements grade_stack counts for bordered operands: from there on, any number of them. */
#define OZAKI_GRADE_ZMAX 4096
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
# define OZAKI_GRADE_ARG , global int* restrict grade_base, int grade_index
# define OZAKI_GRADE_TRACK(G, Q, NONZERO) \
    do { \
      SINT g_; \
      (G).s += (ulong)((Q) >> OZAKI_GRADE_SHIFT); \
      (G).nz += (NONZERO); \
      UNROLL_FORCE(OZAKI_GRADE_NT) for (g_ = 0; g_ < OZAKI_GRADE_NT; ++g_) { \
        (G).c[g_] += ((Q) < OZAKI_GRADE_THR(g_ + 1)) ? 1u : 0u; \
      } \
    } while (0)
#else
# define OZAKI_GRADE_ARG
# define OZAKI_GRADE_TRACK(G, Q, NONZERO) ((void)(G))
#endif

/**
 * Mod-reduce one accumulator fragment into the uint residues of modulus PIDX,
 * stored at slot LIDX (the modulus's index within the array, which is the global
 * index for the flat path and the index within the group for the hierarchical
 * one). u8 accumulators are non-negative, so the reduction is branchless; i8
 * accumulators need the sign-aware form.
 */
#define OZAKI_CRT_MOD_REDUCE(ACC, PIDX, LIDX, RESIDUES) \
  do { \
    OZAKI_ACC_UNION(du_); \
    int mr_; \
    du_.v_ = (ACC); \
    UNROLL_FORCE(XMX_FRAG) for (mr_ = 0; mr_ < XMX_FRAG; ++mr_) \
    { \
      uint r_; \
      OZAKI_MOD_REDUCE_ELEM(du_.a_[mr_], (PIDX), r_); \
      { \
        const uint prev_ = (RESIDUES)[(int)(LIDX) * XMX_FRAG + mr_]; \
        const uint sum_ = prev_ + r_; \
        (RESIDUES)[(int)(LIDX) * XMX_FRAG + mr_] = (sum_ >= oz2g_moduli[(PIDX)]) ? (sum_ - oz2g_moduli[(PIDX)]) : sum_; \
      } \
    } \
  } while (0)
/**
 * The accumulator as an integer, and back. A floating-point matrix engine accumulates
 * in fp32, where every partial sum this kernel forms is an exact integer as long as it
 * stays below 2^24 - which is what the periodic drain is for (OZAKI_ACC_KMAX) - so
 * both directions are a reinterpretation plus an exact conversion, never a rounding.
 * An integer engine needs neither and the macros vanish.
 */
#if defined(OZAKI_BF16) && (OZAKI_BF16)
# define OZAKI_ACC_INT(VAL) ((int)as_float((int)(VAL)))
# define OZAKI_ACC_OF(R) as_int((float)(R))
#else
# define OZAKI_ACC_INT(VAL) (VAL)
# define OZAKI_ACC_OF(R) ((int)(R))
#endif

/**
 * K the accumulator can absorb before it stops being exact: the largest residue
 * squared is the largest product one K contributes, and the accumulator holds
 * integers exactly up to its significand. Symmetric residues halve the residue and
 * so quadruple the budget for the very same moduli, the sign bit costing no
 * significand at all, which is why they matter more to a floating-point accumulator
 * than to an integer one.
 */
#if defined(OZAKI_SYMRES) && (OZAKI_SYMRES)
# define OZAKI_ACC_RMAX (1 << (OZAKI_MBITS - 1)) /* half the power-of-two modulus */
#elif defined(OZAKI_U8) && (OZAKI_U8)
# define OZAKI_ACC_RMAX 255
#else
# define OZAKI_ACC_RMAX 127
#endif
#if defined(OZAKI_BF16) && (OZAKI_BF16)
# define OZAKI_ACC_BITS 24 /* fp32 significand */
#else
# define OZAKI_ACC_BITS 31 /* int32 without the sign */
#endif
#define OZAKI_ACC_KMAX ((1L << OZAKI_ACC_BITS) / (OZAKI_ACC_RMAX * OZAKI_ACC_RMAX))
/**
 * The K between two folds of an fp32 accumulator: its exact range, unless OZAKI_FOLD_K
 * shortens it, which stays exact. Every engine rounds it down to its own step and takes at
 * least one.
 */
#if defined(OZAKI_FOLD_K) && (0 < (OZAKI_FOLD_K)) && ((OZAKI_FOLD_K) < OZAKI_ACC_KMAX)
# define OZAKI_ACC_KFOLD (OZAKI_FOLD_K)
#else
# define OZAKI_ACC_KFOLD OZAKI_ACC_KMAX
#endif
/**
 * A signed accumulator reduces through the MAGNITUDE and then corrects, rather than
 * through one Barrett per sign behind a branch: the two-branch form costs a second
 * Barrett and, because the sign varies per element of a fragment, it diverges, so a
 * warp pays both paths anyway. Reducing abs() once and selecting afterwards is one
 * Barrett and no branch at all, and it is what makes the signed representation
 * affordable enough for symmetric residues to pay for themselves. The select on zero
 * is not optional: m - 0 is m, which is not a residue.
 *
 * OZAKI_MOD_NEGATE is M - R where NEG holds (R nonzero and the value negative), else R.
 * NVIDIA's own compiler is fastest with a conditional expression (OZAKI_MOD_COND, set by
 * the host); select() and a bit mask both cost it. Elsewhere it is select(): LLVM's NVPTX
 * backend (PoCL) turns a conditional expression into a branch per element, which diverges
 * by sign, and the unfused GEMM then issues the next modulus's mma.sync right after it,
 * which a simulated GPU executed with part of the warp only.
 */
#if defined(OZAKI_MOD_COND) && (OZAKI_MOD_COND)
# define OZAKI_MOD_NEGATE(R, M, NEG) ((NEG) ? ((M) - (R)) : (R))
#else
# define OZAKI_MOD_NEGATE(R, M, NEG) select((R), (M) - (R), (uint)(NEG))
#endif
#if defined(OZAKI_U8) && (OZAKI_U8)
# define OZAKI_MOD_REDUCE_ELEM(VAL, PIDX, R) (R) = oz2g_mod((uint)OZAKI_ACC_INT(VAL), (PIDX))
#else
# define OZAKI_MOD_REDUCE_ELEM(VAL, PIDX, R) \
    { const int av_ = OZAKI_ACC_INT(VAL); \
      const uint ar_ = oz2g_mod(abs(av_), (PIDX)); \
      (R) = OZAKI_MOD_NEGATE(ar_, oz2g_moduli[(PIDX)], 0 != ar_ && 0 > av_); \
    }
#endif
/**
 * Fold an accumulator element in place (bf16 folds): a value of its residue class that the
 * next OZAKI_ACC_KMAX terms cannot push out of the exact range. OZAKI_ACC_FOLD_DECL declares
 * what a fold by the modulus PIDX needs, once per fold rather than per element.
 *
 * The fp32 accumulator carries symmetric residues only and folds in fp32, X - M * ceil(X / M):
 * three instructions against a Barrett reduction, a sign correction and two conversions. The
 * quotient is formed with the rounded reciprocal (oz2g_finv) and may come out one short,
 * so the result lies in [-M, 1] and not in (-M, 0]; for the power-of-two modulus (256, or
 * 512 with OZAKI_MBITS=9) the quotient is exact and the result never positive. That one
 * matters: its next terms alone reach 2^24 (-128 times -128 on every term, or -256 times
 * -256), so anything positive would leave the exact range, while the products only go down
 * to -128 times 127 and leave the negative side more room than a modulus. Every other
 * modulus stays below 2^24 by far more than its own size. M times the quotient is exact with
 * or without a fused multiply: it is a multiple of the power of two, or below 2^24 because
 * the accumulator is. The readout takes any value of the class (the signed branch of
 * OZAKI_MOD_REDUCE_ELEM).
 *
 * Two accumulators of a modulus are combined in registers (OZAKI_ACC_FOLD_INTO): one is
 * folded and the other takes it on top, which stays exact for the reason the fold does. They
 * are summed as integers, which no rewrite of the fp32 terms can reach.
 */
#if defined(OZAKI_BF16) && (OZAKI_BF16)
# if defined(OZAKI_U8) && (OZAKI_U8)
#   error OZAKI_BF16 implies OZAKI_SYMRES: an fp32 accumulator folds symmetric residues only.
# endif
# define OZAKI_ACC_FOLD_DECL(PIDX) const float fold_m_ = (float)oz2g_moduli[(PIDX)], fold_i_ = oz2g_finv[(PIDX)]
# define OZAKI_ACC_FOLD_ELEM(X) \
    do { \
      const float fx_ = as_float((int)(X)); \
      (X) = as_int(fma(-fold_m_, ceil(fx_ * fold_i_), fx_)); \
    } while (0)
# define OZAKI_ACC_FOLD_INTO(X, Y) \
    do { \
      const float fx_ = as_float((int)(X)); \
      (Y) = OZAKI_ACC_OF((int)fma(-fold_m_, ceil(fx_ * fold_i_), fx_) + OZAKI_ACC_INT(Y)); \
    } while (0)
#endif
/* As OZAKI_MOD_REDUCE_ELEM, by the modulus M and its Barrett constant INV (oz2g_mod_mi). */
#if defined(OZAKI_U8) && (OZAKI_U8)
# define OZAKI_MOD_REDUCE_MI(VAL, M, INV, R) (R) = oz2g_mod_mi((uint)OZAKI_ACC_INT(VAL), (M), (INV))
#else
# define OZAKI_MOD_REDUCE_MI(VAL, M, INV, R) \
    { const int av_ = OZAKI_ACC_INT(VAL); \
      const uint ar_ = oz2g_mod_mi(abs(av_), (M), (INV)); \
      (R) = OZAKI_MOD_NEGATE(ar_, (M), 0 != ar_ && 0 > av_); \
    }
#endif

/**
 * Mod-reduce the PB batched accumulators into RESIDUES, which holds NRES moduli
 * per sub-tile starting at modulus LO (0/NMODULI for the flat path, the group's
 * first modulus/HIER_GS for the hierarchical one). ZERO_ACC clears them afterwards.
 */
#define OZAKI_CRT_REDUCE_BATCH(ACC, PIDX_BASE, LO, NRES, RESIDUES, ZERO_ACC) \
  do { \
    SINT bi_r_; \
    UNROLL_FORCE(PB) for (bi_r_ = 0; bi_r_ < PB; ++bi_r_) \
    { \
      if ((PIDX_BASE) + bi_r_ < NMODULI) { \
        int rm_r_, rn_r_; \
        UNROLL_FORCE(RTM) for (rm_r_ = 0; rm_r_ < RTM; ++rm_r_) \
        { \
          UNROLL_FORCE(RTN) for (rn_r_ = 0; rn_r_ < RTN; ++rn_r_) \
          { \
            OZAKI_CRT_MOD_REDUCE((ACC)[bi_r_ * RTM * RTN + rm_r_ * RTN + rn_r_], (PIDX_BASE) + bi_r_, \
              (PIDX_BASE) + bi_r_ - (LO), (RESIDUES) + (rm_r_ * RTN + rn_r_) * (NRES) * XMX_FRAG); \
            if (ZERO_ACC) { \
              (ACC)[bi_r_ * RTM * RTN + rm_r_ * RTN + rn_r_] = OZAKI_ACC_ZERO; \
            } \
          } \
        } \
      } \
    } \
  } while (0)

/**
 * Cache the exponent scales a work-item needs for NMS fragment elements of a sub-tile
 * from MS0 on: one row exponent per element and OZAKI_FRAG_NCOL column exponents
 * (one per distinct column the fragment touches - 1 for DPAS/dp4a, 2 for MMA).
 */
#define OZAKI_CRT_EXP_CACHE(EXPA, EXPB, N, MI, NJ, LANE, MS0, NMS, EA_C, EB_C) \
  do { \
    int fe_; \
    UNROLL_FORCE(NMS) for (fe_ = 0; fe_ < (NMS); ++fe_) \
    { \
      (EA_C)[fe_] = (EXPA)[(MI) + OZAKI_FRAG_ROW((MS0) + fe_, (LANE))]; \
    } \
    UNROLL_FORCE(OZAKI_FRAG_NCOL) for (fe_ = 0; fe_ < OZAKI_FRAG_NCOL; ++fe_) \
    { \
      const int cc_ = (NJ) + OZAKI_FRAG_COL(fe_, (LANE)); \
      (EB_C)[fe_] = (cc_ < (N)) ? (EXPB)[cc_] : 0; \
    } \
  } while (0)

/**
 * The final reconstruction, one function per variant with one signature: from
 * OZAKI_CRT_NSRC values (per-modulus residues on the flat path, group values on the
 * hierarchical one) to the scaled update of a C element. Flat: Garner over all
 * moduli, or the fractional CRT of mode 1. Hierarchical: level-2 Garner, or the
 * tree merge (OZAKI_HIER_L2=1). All are exact except mode 1.
 */
#if !OZAKI_HIER
# define OZAKI_CRT_NSRC NMODULI
# if defined(OZAKI_FRACCRT) && (1 == OZAKI_FRACCRT)
#   define OZAKI_CRT_EPILOGUE oz2g_frac_accumulate
# else
#   define OZAKI_CRT_EPILOGUE oz2g_garner_accumulate
# endif
#else
# define OZAKI_CRT_NSRC HIER_NGROUPS
# if defined(OZAKI_HIER_L2) && (1 == OZAKI_HIER_L2)
#   define OZAKI_CRT_EPILOGUE oz2g_hier_tree_accumulate
# else
#   define OZAKI_CRT_EPILOGUE oz2g_hier_garner_accumulate
# endif
/**
 * Level-1 reconstruction of a group value: explicit CRT (the default, one dot
 * product and one reduction), exact per-group fractional CRT (OZAKI_FRACCRT=2), or
 * the sequential group Garner (OZAKI_L1_GARNER=1). All three are exact.
 */
# if defined(OZAKI_FRACCRT) && (2 == OZAKI_FRACCRT)
#   define OZAKI_L1_RECONSTRUCT(R, GIDX) oz2g_frac_l1((R), (GIDX))
# elif defined(HIER_L1W) && (!defined(OZAKI_L1_GARNER) || (0 == OZAKI_L1_GARNER))
#   define OZAKI_L1_RECONSTRUCT(R, GIDX) oz2g_hier_l1_crt((R), (GIDX))
# else
#   define OZAKI_L1_RECONSTRUCT(R, GIDX) oz2g_hier_l1_garner((R), (GIDX))
# endif
/* Level 1 for one sub-tile: group-local residues [HIER_GS * XMX_FRAG] to GVAL_ALL[GIDX]. */
# define OZAKI_CRT_L1_STORE(GROUP_RES, GVAL_ALL, GIDX) \
  do { \
    int ms_l1_; \
    UNROLL_FORCE(XMX_FRAG) for (ms_l1_ = 0; ms_l1_ < XMX_FRAG; ++ms_l1_) \
    { \
      uint r_[HIER_GS]; \
      SINT pg_l1_; \
      UNROLL_FORCE(HIER_GS) for (pg_l1_ = 0; pg_l1_ < HIER_GS; ++pg_l1_) \
      { \
        r_[pg_l1_] = (GROUP_RES)[(int)pg_l1_ * XMX_FRAG + ms_l1_]; \
      } \
      (GVAL_ALL)[(GIDX) * XMX_FRAG + ms_l1_] = OZAKI_L1_RECONSTRUCT(r_, (GIDX)); \
    } \
  } while (0)
#endif

/* Reconstruct, scale and store one sub-tile of C from SRC [OZAKI_CRT_NSRC * XMX_FRAG]. */
#define OZAKI_CRT_STORE(SRC, EXPA, EXPB, C_PTR, M, N, MI, NJ, LANE, LDC, ALPHA, FIRST) \
  OZAKI_CRT_STORE_FRAGS(SRC, 0, XMX_FRAG, EXPA, EXPB, C_PTR, M, N, MI, NJ, LANE, LDC, ALPHA, FIRST)
/* NMS (a constant) fragments of a sub-tile from MS0 on, from SRC [OZAKI_CRT_NSRC * NMS]. */
#define OZAKI_CRT_STORE_FRAGS(SRC, MS0, NMS, EXPA, EXPB, C_PTR, M, N, MI, NJ, LANE, LDC, ALPHA, FIRST) \
  do { \
    short ea_c_[NMS], eb_c_[OZAKI_FRAG_NCOL]; \
    int ms_; \
    OZAKI_CRT_EXP_CACHE(EXPA, EXPB, N, MI, NJ, LANE, MS0, NMS, ea_c_, eb_c_); \
    UNROLL_FORCE(NMS) for (ms_ = 0; ms_ < (NMS); ++ms_) \
    { \
      const int rm_ = (MI) + OZAKI_FRAG_ROW((MS0) + ms_, (LANE)); \
      const int col_ = (NJ) + OZAKI_FRAG_COL(OZAKI_FRAG_COLIDX((MS0) + ms_), (LANE)); \
      if (OZAKI_IN_BOUNDS(rm_, (M), col_, (N))) { \
        const int sh_ = (int)ea_c_[ms_] + (int)eb_c_[OZAKI_FRAG_COLIDX((MS0) + ms_)] - (2 * BIAS_PLUS_MANT); \
        real_t cv_ = OZAKI_IS_FIRST(FIRST) ? ZERO : (C_PTR)[(long)col_ * (LDC) + rm_]; \
        uint r_[OZAKI_CRT_NSRC]; \
        SINT pg_; \
        UNROLL_FORCE(OZAKI_CRT_NSRC) for (pg_ = 0; pg_ < OZAKI_CRT_NSRC; ++pg_) \
        { \
          r_[pg_] = (SRC)[(int)pg_ * (NMS) + ms_]; \
        } \
        OZAKI_CRT_EPILOGUE(r_, (ALPHA), sh_, &cv_); \
        (C_PTR)[(long)col_ * (LDC) + rm_] = cv_; \
      } \
    } \
  } while (0)

/**
 * Work-group rasterization. The launch order runs group_id(0) fastest, so the
 * work-groups resident at any moment form a column strip of the tile grid: they
 * share one B panel, which L2 then serves, and each reads its own A panel from
 * DRAM. That is why the A-term of the residue traffic is the one that
 * counts: halving it (BN 64 -> 128) pays while halving the B-term (BM 128 -> 256)
 * is worth nothing.
 *
 * OZAKI_SWIZZLE walks the grid in strips OZAKI_SWIZZLE tiles wide instead, so a
 * wave covers a block rather than a column and re-reads both panels a factor
 * fewer times. The blocked residues are laid out by tile, so the GEMM and
 * gemm_crt_reduce agree however each enumerates the tiles.
 */
#define OZAKI_TILES_M(M) (((M) + BM - 1) / BM)
#define OZAKI_TILES_N(N) (((N) + BN - 1) / BN)
/* The tile (IB, JB) of the LIN-th work-group in launch order, or the LIN-th of a unit loop. */
#if defined(OZAKI_SWIZZLE) && (0 < OZAKI_SWIZZLE)
# define OZAKI_TILE_IDX(LIN, M, N, IB, JB) \
    do { \
      const int tm_sw_ = OZAKI_TILES_M(M), lin_sw_ = (LIN); \
      const int gid_sw_ = lin_sw_ / (OZAKI_SWIZZLE * OZAKI_TILES_N(N)); \
      const int rem_sw_ = lin_sw_ % (OZAKI_SWIZZLE * OZAKI_TILES_N(N)); \
      const int lo_sw_ = gid_sw_ * (OZAKI_SWIZZLE); \
      const int wid_sw_ = ((tm_sw_ - lo_sw_) < (OZAKI_SWIZZLE)) ? (tm_sw_ - lo_sw_) : (OZAKI_SWIZZLE); \
      (IB) = lo_sw_ + rem_sw_ % wid_sw_; \
      (JB) = rem_sw_ / wid_sw_; \
    } while (0)
# define OZAKI_SWIZZLE_IDX(M, N, IB, JB) \
    OZAKI_TILE_IDX((int)get_group_id(0) + OZAKI_TILES_M(M) * (int)get_group_id(1), M, N, IB, JB)
#else
# define OZAKI_TILE_IDX(LIN, M, N, IB, JB) \
    do { \
      const int tm_ti_ = OZAKI_TILES_M(M), lin_ti_ = (LIN); \
      (IB) = lin_ti_ % tm_ti_; \
      (JB) = lin_ti_ / tm_ti_; \
    } while (0)
# define OZAKI_SWIZZLE_IDX(M, N, IB, JB) \
    do { \
      (IB) = (int)get_group_id(0); \
      (JB) = (int)get_group_id(1); \
    } while (0)
#endif

/**
 * Unfused reconstruction (OZAKI_UNFUSE): the GEMM writes one residue byte per modulus and
 * output, a second kernel reconstructs. The point is not the extra kernel but what it removes -
 * with the modulus loop outermost the fused kernel has to keep every output's group values live
 * across it, which is 2 KB per work-item of dynamically indexed arrays, more per work-group
 * than L1 holds. A separate pass can put the output loop outermost instead and keeps only
 * HIER_NGROUPS group values live, i.e. registers.
 *
 * Residues are bytes because a reduced residue is below its modulus (<=256), so the round trip
 * is nmoduli*M*N bytes each way; moduli of 9 bits take two bytes each (OZAKI_RES_BITS).
 *
 * The layout is tile-blocked and lane-contiguous rather than row/column major: consecutive
 * lanes hold columns two apart within a row of the MMA fragment, so a C-layout store would
 * scatter a warp over 32 sectors. Blocking by (tile, modulus, sub-group, fragment, lane) makes
 * both the store here and the read in gemm_crt_reduce fully coalesced, and the two kernels
 * agree on it by construction - same launch geometry, same compile-time tile. A tile's moduli
 * are adjacent, OZAKI_RES_TILE apart: the reduce reads them from one base at offsets the
 * compiler knows, where a run-time plane stride had it hold a pointer per modulus. A lane's
 * four consecutive fragment values share a word (OZAKI_RES_PACK), the first in its low bits,
 * so either side moves a word where it would move four residues.
 */
#define OZAKI_RES_PACK 4
#if (0 != (XMX_FRAG % OZAKI_RES_PACK))
# error the residue words need fragments of a multiple of OZAKI_RES_PACK values.
#endif
#if (8 < OZAKI_MBITS)
# define OZAKI_RES_BITS 16
typedef ulong oz2g_res_word_t;
#else
# define OZAKI_RES_BITS 8
typedef uint oz2g_res_word_t;
#endif
#define OZAKI_RES_ESZ (OZAKI_RES_BITS / 8)
#define OZAKI_RES_MASK ((1u << OZAKI_RES_BITS) - 1u)
#define OZAKI_RES_UPDIV(X, Y) (((X) + (Y) - 1) / (Y))
#define OZAKI_RES_TILE (BM * BN * OZAKI_RES_ESZ)
#define OZAKI_RES_BASE(IB, JB, N, SGI, LANE) \
  ((long)((IB) * OZAKI_RES_UPDIV(N, BN) + (JB)) * (NMODULI * OZAKI_RES_TILE) \
    + ((long)(SGI) * (RTM * RTN) * XMX_FRAG * SG + (long)(LANE) * OZAKI_RES_PACK) * OZAKI_RES_ESZ)
/* the word of fragment value MS (a multiple of OZAKI_RES_PACK) */
#define OZAKI_RES_OFF(RM, RN, MS) \
  ((long)(((RM) * RTN + (RN)) * (XMX_FRAG / OZAKI_RES_PACK) + (MS) / OZAKI_RES_PACK) \
    * SG * OZAKI_RES_PACK * OZAKI_RES_ESZ)

/**
 * Mod-reduce the whole register tile for one modulus and store its residues, a word at a time.
 * RACC adds the residues already stored (a previous K-chunk of the same product): residues of
 * a sum are the sums of residues, so the chunks need one reconstruction rather than one each.
 */
#define OZAKI_CRT_STORE_RESIDUES(ACC, PIDX, RES, RACC) \
  do { \
    const uint m_sr_ = oz2g_moduli[(PIDX)], inv_sr_ = oz2g_barrett_inv[(PIDX)]; \
    int rm_sr_, rn_sr_; \
    UNROLL_FORCE(RTM) for (rm_sr_ = 0; rm_sr_ < RTM; ++rm_sr_) \
    { \
      UNROLL_FORCE(RTN) for (rn_sr_ = 0; rn_sr_ < RTN; ++rn_sr_) \
      { \
        OZAKI_ACC_UNION(dsr_); \
        int ms_sr_; \
        dsr_.v_ = (ACC)[rm_sr_ * RTN + rn_sr_]; \
        UNROLL_FORCE(XMX_FRAG / OZAKI_RES_PACK) for (ms_sr_ = 0; ms_sr_ < XMX_FRAG; ms_sr_ += OZAKI_RES_PACK) \
        { \
          global oz2g_res_word_t* const psr_ = \
            (global oz2g_res_word_t*)((RES) + OZAKI_RES_OFF(rm_sr_, rn_sr_, ms_sr_)); \
          const oz2g_res_word_t osr_ = (0 != (RACC)) ? *psr_ : 0; \
          oz2g_res_word_t wsr_ = 0; \
          int bsr_; \
          UNROLL_FORCE(OZAKI_RES_PACK) for (bsr_ = 0; bsr_ < OZAKI_RES_PACK; ++bsr_) \
          { \
            uint rsr_; \
            OZAKI_MOD_REDUCE_MI(dsr_.a_[ms_sr_ + bsr_], m_sr_, inv_sr_, rsr_); \
            rsr_ += (uint)(osr_ >> (OZAKI_RES_BITS * bsr_)) & OZAKI_RES_MASK; \
            /* below twice the modulus: one wrapping subtraction */ \
            rsr_ = min(rsr_, rsr_ - m_sr_); \
            wsr_ |= (oz2g_res_word_t)rsr_ << (OZAKI_RES_BITS * bsr_); /* below its modulus */ \
          } \
          *psr_ = wsr_; \
        } \
      } \
    } \
  } while (0)

/* ACC holds PB*RTM*RTN accumulators, PIDX_BASE being the batch's first modulus */
#define OZAKI_CRT_KSTEP(AS_BASE, BS_BASE, A_PLANE, B_PLANE, K_PAD, N_PAD, M, MI, NJ, KOFF, PIDX_BASE, ACC) \
  do { \
    SINT bi_k_; \
    UNROLL_FORCE(PB) for (bi_k_ = 0; bi_k_ < PB; ++bi_k_) \
    { \
      if ((PIDX_BASE) + bi_k_ < NMODULI) { \
        CONSTANT const char* as_k_ = (AS_BASE) + (long)((PIDX_BASE) + bi_k_) * (A_PLANE); \
        CONSTANT const char* bs_k_ = (BS_BASE) + (long)((PIDX_BASE) + bi_k_) * (B_PLANE); \
        OZAKI_PREFETCH_TILED(as_k_, bs_k_, K_PAD, N_PAD, M, (KOFF) + BK, MI, NJ); \
        OZAKI_DPAS_TILED(as_k_, bs_k_, K_PAD, N_PAD, MI, NJ, KOFF, M, (ACC) + bi_k_ * RTM * RTN); \
      } \
    } \
  } while (0)

#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA)

/**
 * Warp-group MMA path (Hopper). A warp group is four warps computing 64 rows:
 * warp w owns rows w*16..w*16+15 across all BN columns, which is exactly what
 * NTM=BM/16, NTN=1, RTM=1, RTN=BN/8 make the shared mi_base/nj_base indexing
 * produce. The accumulator fragments therefore land where the existing epilogue
 * expects them and everything after the K-loop - mod-reduce, hierarchical
 * Garner, Horner, store - is reused unchanged.
 *
 * BM selects how many warp groups a work-group runs, BM/64 of them. Two of
 * them (BM=128, 256 work-items) halve the residue-plane traffic per output
 * because both read the same staged B tile, at no cost in accumulators per
 * thread: the rows are added by adding warps, not registers. Warp-group rank in
 * the CTA is warp rank / 4, and SGID() is the warp rank here (get_local_id(1)
 * with a work-group of (32, NTM*NTN, 1)), so sub-groups 0-3 form the first warp
 * group and 4-7 the second, each issuing its own wgmma over its own A tile half.
 *
 * wgmma cannot be written in OpenCL C: the front-end emits .target sm_90 while
 * the instruction needs sm_90a. OZAKI_WGMMA_ISSUE is therefore a comment-only asm
 * carrying the real operands, so the compiler allocates and names the registers,
 * and the host splices the instruction into the PTX by those names (see
 * libxstream_ozaki_wgmma_splice in libxstream_ozaki_wgmma.c). Operands: the 32 accumulators as "+r",
 * then the two shared-memory tile pointers. The descriptor's layout fields are
 * compile-time constants and are baked into the spliced text by the host.
 */
# if (1 != RTM) || ((8 != RTN) && (16 != RTN) && (32 != RTN))
#   error OZAKI_WGMMA implies RTM=1 and RTN=8, 16 or 32 (n64 / n128 / n128 twice).
# endif
/**
 * RTN=32 is a 256-column tile issued as two n128 instructions over the same A
 * fragments, not as m64n256k32: the second only shifts its B descriptor, so the
 * splice keeps the width it already handles and 64 operands still cover one
 * instruction's accumulators. It doubles the MMA work behind an A load, a barrier
 * and a drain, which is why columns pay where warp groups (BM=256) do not. A must
 * be in registers: staging it too would want 2*(BM+BN)*WBK and not fit.
 */
# if (64 != BM) && (128 != BM) && (256 != BM)
#   error OZAKI_WGMMA implies BM=64, 128 or 256 (one, two or four warp groups).
# endif
# if (1 != PB) || (KGROUPS > 0) || (0 == OZAKI_HIER)
#   error OZAKI_WGMMA implies PB=1, no K-grouping and hierarchical CRT.
# endif
# if (32 != SG)
#   error OZAKI_WGMMA implies SG=32 (one warp per sub-group).
# endif

/**
 * K staged per round, work-items per work-group, warp groups per CTA.
 *
 * The staging depth is tile-specialized rather than global (OZAKI_WGMMA_KU, set per
 * specialization like BM and BN): depth costs shared memory, and shared memory is
 * what decides how many work-groups stay resident, so the right depth depends on
 * whether the tile grid fills the device. KU is the fallback for a build that does
 * not specialize it.
 *
 * WBK counts ELEMENTS of K and WBSZ the 16-byte blocks a stage buffer holds, so a
 * two-byte carrier halves the former and leaves the latter - and with it the ring,
 * the copy count and the shared footprint - exactly where the one-byte carrier put
 * it. WBI is the K one instruction consumes, which is also halved, so a round issues
 * the same number of instructions over half the K.
 */
# if defined(OZAKI_WGMMA_KU) && (0 < OZAKI_WGMMA_KU)
#   define WKU OZAKI_WGMMA_KU
# else
#   define WKU KU
# endif
# define WBK ((WKU * BK) / OZAKI_BS_ESZ)
# define WBSZ ((BN * WBK * OZAKI_BS_ESZ) / 16)
# define WBI (BK / OZAKI_BS_ESZ)
# define WGS (SG * (BM / (XMX_M * RTM)) * (BN / (XMX_N * RTN)))

/**
 * The fence pair every issue needs: one orders the shared stores against the async
 * proxy the instruction reads them through, the other orders the accumulators against
 * the warp group. Both hold for a whole round, so they are issued once per round
 * instead of once per instruction.
 */
# define OZAKI_WGMMA_FENCE() __asm__ volatile("// WGMMA_FENCE" ::: "memory")
# define OZAKI_WGMMA_FENCE_ROUND() OZAKI_WGMMA_FENCE()

/**
 * Commit granularity, which is what decides whether a wait can keep anything in
 * flight: committing per instruction makes every issue its own group, so waiting for
 * "one group" leaves one instruction running and the MMAs cannot overlap the next
 * round's copies at all. One commit per round makes a round the unit, and then
 * OZAKI_WGMMA_NWAIT=1 keeps the previous round's MMAs running while this round stages.
 * Safe with two buffers: the buffer being written belongs to two rounds back, while
 * the group still in flight is one round back.
 */
# define OZAKI_WGMMA_COMMIT_ROUND() __asm__ volatile("// WGMMA_COMMIT" ::: "memory")
# if !defined(OZAKI_WGMMA_NWAIT)
#   define OZAKI_WGMMA_NWAIT 0
# endif

/**
 * The element type and the descriptor strides of the staged B tile in 16-byte units,
 * stated by the marker (OZAKI_WGMMA_DESC) because this is where the layout is written
 * (OZAKI_WGMMA_BSTAGE): a core matrix is 8 columns, hence 128 bytes contiguous, the
 * next column octet follows it (SBO), and a k-block spans the tile's whole width (LBO).
 */
# if defined(OZAKI_BF16) && (OZAKI_BF16)
#   define OZAKI_WGMMA_ETYPE "bf16"
# elif defined(OZAKI_U8) && (OZAKI_U8)
#   define OZAKI_WGMMA_ETYPE "u8"
# else
#   define OZAKI_WGMMA_ETYPE "s8"
# endif
# define OZAKI_WGMMA_SBO 8
# define OZAKI_WGMMA_LBO BN
# define OZAKI_WGMMA_DESC OZAKI_WGMMA_ETYPE " sbo=" OZAKI_WGMMA_STR(OZAKI_WGMMA_SBO) " lbo=" OZAKI_WGMMA_STR(OZAKI_WGMMA_LBO)

/**
 * One issue per K-chunk; the marker names the shape so the host need not assume it.
 * A arrives in registers and only B keeps a descriptor, so the marker always carries
 * "a={". The operand lists are built here once; the marker text they produce is what
 * the splice parses.
 */
# define OZAKI_WGMMA_ACC4(A, I) "+r"((A)[(I)]), "+r"((A)[(I) + 1]), "+r"((A)[(I) + 2]), "+r"((A)[(I) + 3])
# define OZAKI_WGMMA_ACC16(A, I) \
    OZAKI_WGMMA_ACC4(A, I), OZAKI_WGMMA_ACC4(A, (I) + 4), OZAKI_WGMMA_ACC4(A, (I) + 8), OZAKI_WGMMA_ACC4(A, (I) + 12)
# define OZAKI_WGMMA_ACC32(A) OZAKI_WGMMA_ACC16(A, 0), OZAKI_WGMMA_ACC16(A, 16)
# define OZAKI_WGMMA_ACC64(A) OZAKI_WGMMA_ACC32(A), OZAKI_WGMMA_ACC16(A, 32), OZAKI_WGMMA_ACC16(A, 48)
# define OZAKI_WGMMA_D32 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22," \
    "%23,%24,%25,%26,%27,%28,%29,%30,%31"
# define OZAKI_WGMMA_D64 OZAKI_WGMMA_D32 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43," \
    "%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
# if (16 == RTN) || (32 == RTN)
# define OZAKI_WGMMA_ISSUE_RS_N128(ACCS, A0, A1, A2, A3, BPTR) \
    do { \
      __asm__ volatile("// WGMMA_SLOT n128 " OZAKI_WGMMA_DESC " d={" OZAKI_WGMMA_D64 "} a={%64,%65,%66,%67} pb=%68" \
        : OZAKI_WGMMA_ACC64(ACCS) : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "l"(BPTR)); \
    } while (0)
# else
# define OZAKI_WGMMA_ISSUE_RS(ACCS, A0, A1, A2, A3, BPTR) \
    do { \
      __asm__ volatile("// WGMMA_SLOT n64 " OZAKI_WGMMA_DESC " d={" OZAKI_WGMMA_D32 "} a={%32,%33,%34,%35} pb=%36" \
        : OZAKI_WGMMA_ACC32(ACCS) : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "l"(BPTR)); \
    } while (0)
# endif
/**
 * Columns 128..255 begin halfway through the staged tile, which groups whole k-blocks
 * by column-block (OZAKI_WGMMA_BSTAGE); sharing A registers is a read-read.
 */
# if (32 == RTN)
# define OZAKI_WGMMA_BHALF ((BN) / 2)
# define OZAKI_WGMMA_ISSUE_RS(ACCS, A0, A1, A2, A3, BPTR) \
    do { \
      OZAKI_WGMMA_ISSUE_RS_N128(ACCS, A0, A1, A2, A3, BPTR); \
      OZAKI_WGMMA_ISSUE_RS_N128((ACCS) + 64, A0, A1, A2, A3, (BPTR) + OZAKI_WGMMA_BHALF); \
    } while (0)
# elif (16 == RTN)
# define OZAKI_WGMMA_ISSUE_RS(ACCS, A0, A1, A2, A3, BPTR) \
    OZAKI_WGMMA_ISSUE_RS_N128(ACCS, A0, A1, A2, A3, BPTR)
# endif

/**
 * Asynchronous staging. cp.async copies global to shared directly, without the
 * register round-trip that an ordinary load/store pair pays, and its completion is
 * tracked per group so the copies for the next K-round overlap the current round's
 * MMAs. It assembles on the plain target, unlike wgmma, so it needs no splice.
 */
# define OZAKI_WGMMA_COPY16(DST, SRC) \
    __asm__ volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"l"(DST), "l"(SRC) : "memory")
# define OZAKI_WGMMA_COMMIT() __asm__ volatile("cp.async.commit_group;" ::: "memory")
/**
 * The MMA group wait, hoisted out of the chunk loop: the issues of one round are
 * committed back to back and awaited once, so the MMA pipeline stays fed instead of
 * draining per instruction. Spliced like the issue marker (see libxstream_ozaki_wgmma_splice).
 *
 * Two levels of stringification, so the count reaches the marker as a number
 * and not as its own name.
 */
# define OZAKI_WGMMA_STR_(X) #X
# define OZAKI_WGMMA_STR(X) OZAKI_WGMMA_STR_(X)
/* An instruction newer than the OpenCL compiler's PTX, spliced in afterwards (libxstream_ozaki_wgmma.c). */
# define OZAKI_SPLICE(INSTR) "// SPLICE " INSTR
/* The warp-wide instructions need the warp converged, which a spin on an mbarrier does not leave. */
# define OZAKI_NV_SYNCWARP() __asm__ volatile("bar.warp.sync -1;" ::: "memory")
# define OZAKI_NV_INIT(BAR, COUNT) \
    __asm__ volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "l"(BAR), "r"((uint)(COUNT)) : "memory")
# define OZAKI_NV_ARRIVE(BAR) \
    __asm__ volatile("{ .reg .b64 %%s; mbarrier.arrive.shared::cta.b64 %%s, [%0]; }" :: "l"(BAR) : "memory")
/* Spin until the phase of BAR with the given parity completed. */
# define OZAKI_NV_WAIT(BAR, PARITY) \
    do { \
      uint dn_; \
      do { \
        __asm__ volatile("{ .reg .pred %%p; mbarrier.try_wait.parity.shared::cta.b64 %%p, [%1], %2;" \
          " selp.u32 %0, 1, 0, %%p; }" : "=r"(dn_) : "l"(BAR), "r"((uint)(PARITY)) : "memory"); \
      } while (0 == dn_); \
    } while (0)
/* Announce BYTES of copies completing on BAR (the arrival is separate). */
# define OZAKI_NV_EXPECT(BAR, BYTES) \
    __asm__ volatile(OZAKI_SPLICE("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;") \
      :: "l"(BAR), "r"((uint)(BYTES)) : "memory")
/* Copy BYTES from global SRC to shared DST; the copy completes on BAR by its bytes. */
# define OZAKI_NV_BULK(DST, SRC, BYTES, BAR) \
    __asm__ volatile(OZAKI_SPLICE("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];") \
      :: "l"(DST), "l"(SRC), "r"((uint)(BYTES)), "l"(BAR) : "memory")
/**
 * B's K block KB of the tile at column NB (bytes), and the K blocks one copy moves: a tile as
 * wide as the column block (OZAKI_BBLOCK=2) has its stage adjacent, a narrower one copies by
 * K block as in the plain blocked layout.
 */
# if defined(OZAKI_BBLOCK) && (2 == OZAKI_BBLOCK)
#   define OZAKI_NV_BSRC(BSW, N_PAD, K_PAD, NB, KB) \
      ((BSW) + ((((long)(NB) / OZAKI_BS_NB) * ((K_PAD) >> OZAKI_BS_BLOG) + (KB)) * OZAKI_BS_NB + (NB) % OZAKI_BS_NB) * 16)
#   if (BN == OZAKI_BS_NB)
#     define OZAKI_NV_BRUN (WBSZ / BN)
#   else
#     define OZAKI_NV_BRUN 1
#   endif
# else
#   define OZAKI_NV_BSRC(BSW, N_PAD, K_PAD, NB, KB) ((BSW) + ((long)(KB) * (N_PAD) + (NB)) * 16)
#   define OZAKI_NV_BRUN 1
# endif
/* Copy a stage of B (DST, WBSZ) from K block KB0 on, completing on BAR. */
# define OZAKI_NV_BSTAGE(DST, BSW, N_PAD, K_PAD, NB, KB0, BAR) \
    do { \
      int kb_; \
      UNROLL_FORCE(WBSZ / BN / OZAKI_NV_BRUN) for (kb_ = 0; kb_ < WBSZ / BN; kb_ += OZAKI_NV_BRUN) { \
        OZAKI_NV_BULK((DST) + kb_ * BN, OZAKI_NV_BSRC(BSW, N_PAD, K_PAD, NB, (KB0) + kb_), OZAKI_NV_BRUN * BN * 16, BAR); \
      } \
    } while (0)
# define OZAKI_WGMMA_MMAWAIT_N(N) __asm__ volatile("// WGMMA_WAIT " OZAKI_WGMMA_STR(N) ::: "memory")
# define OZAKI_WGMMA_MMAWAIT() OZAKI_WGMMA_MMAWAIT_N(OZAKI_WGMMA_NWAIT)
# define OZAKI_WGMMA_WAIT() __asm__ volatile("cp.async.wait_group 0;" ::: "memory")
/* Named so a probe can drop the rendezvous without touching the wait beside it. */
# define OZAKI_WGMMA_BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
# if !defined(OZAKI_WGMMA_STAGES)
#   define OZAKI_WGMMA_STAGES 2
# endif
/**
 * A group left in flight must not be reading the buffer this round is about to
 * stage into: round b stages into (b+1) and its own MMAs read b, so the buffer
 * overwritten two rounds later is the one a wait of depth STAGES-2 has drained.
 * Two buffers therefore admit no depth at all, which is why keeping MMAs in flight
 * is what the third buffer is for.
 *
 * Clamped rather than refused, because the depth arrives as one build flag while
 * OZAKI_WGMMA_STAGES is chosen per tile specialization: a flag that suits the deep
 * specialization must not break the programs compiled shallow.
 */
# if (OZAKI_WGMMA_NWAIT) > ((OZAKI_WGMMA_STAGES) - 3)
#   undef OZAKI_WGMMA_NWAIT
#   if 3 > (OZAKI_WGMMA_STAGES)
#     define OZAKI_WGMMA_NWAIT 0
#   else
#     define OZAKI_WGMMA_NWAIT ((OZAKI_WGMMA_STAGES) - 3)
#   endif
# endif

/**
 * A goes straight from global memory into registers: no staging, no shared memory and
 * no barrier on the A side, so the tile's shared footprint and its copy count halve
 * against staging both operands, which could not hold a 256-column tile at all.
 *
 * The layout the instruction expects is mma.sync's m16n8k32 A fragment repeated
 * per warp - a0=(r,k), a1=(r+8,k), a2=(r,k+16), a3=(r+8,k+16) with r = MI + lane/4
 * and k = 4*(lane%4) - derived empirically, not assumed. The
 * check that matters is not that it computes a correct product but that it agrees
 * with OZAKI_FRAG_ROW/COL: exchanging a0 with a1 also multiplies correctly and
 * merely relabels the rows, which would silently transpose halves of the tile past
 * an epilogue that reads the accumulators by convention.
 *
 * Four 4-byte loads rather than one 16-byte load, yet still one sector per row and
 * lane: lanes 0-3 cover bytes 0-15 of a row through a0 and bytes 16-31 through a2,
 * so a warp's two instructions together consume 16 whole 32-byte sectors. The
 * copy-count slope that governs cp.async does not apply here - that one is paid per
 * asynchronous transaction, this one coalesces.
 */
# if defined(OZAKI_ABLOCK) && (OZAKI_ABLOCK)
/**
 * One 512-byte run per warp, the lane's four registers contiguous, for either carrier:
 * a bf16 fragment holds half the K of an int8 one but two bytes per element, so the
 * lane's share is sixteen bytes and one vector load per instruction both ways. Which is
 * the point of storing A in the fragment's own format - see OZAKI_IDX_AS.
 */
# define OZAKI_WGMMA_ALOAD(AS_K, K_PAD, MI, KOFF, LANE, AF) \
    do { \
      const uint4 av_ = *(CONSTANT const uint4*)((AS_K) \
        + (((long)((MI) >> 4) * ((K_PAD) / (32 / OZAKI_AS_ESZ)) \
          + ((KOFF) / (32 / OZAKI_AS_ESZ))) << 9) + ((LANE) << 4)); \
      (AF)[0] = av_.x; (AF)[1] = av_.y; (AF)[2] = av_.z; (AF)[3] = av_.w; \
    } while (0)
# else
# define OZAKI_WGMMA_ALOAD(AS_K, K_PAD, MI, KOFF, LANE, AF) \
    do { \
      CONSTANT const char* ap_ = (AS_K) + (long)((MI) + ((LANE) >> 2)) * (K_PAD) + (KOFF) + ((LANE) & 3) * 4; \
      (AF)[0] = *(CONSTANT const uint*)ap_; \
      (AF)[1] = *(CONSTANT const uint*)(ap_ + (long)8 * (K_PAD)); \
      (AF)[2] = *(CONSTANT const uint*)(ap_ + 16); \
      (AF)[3] = *(CONSTANT const uint*)(ap_ + (long)8 * (K_PAD) + 16); \
    } while (0)
# endif

# if !defined(OZAKI_BBLOCK) || (0 == OZAKI_BBLOCK)
#   error warp-group MMA stages B from the blocked layout only (OZAKI_BBLOCK).
# elif (2 == OZAKI_BBLOCK) && !(defined(OZAKI_TCGEN05) && (OZAKI_TCGEN05))
#   error warp-group MMA stages B by K block (OZAKI_BBLOCK=1); column blocks are for tcgen05.
# endif
# if (0 != (WGS % BN)) && (0 != (BN % WGS))
#   error the B staging needs one of WGS and BN to divide the other.
# endif
/**
 * B blocked: 16 consecutive K-values of a column are contiguous, so one work-item
 * moves 16 bytes like it does for A, and consecutive work-items read consecutive
 * columns 16 bytes apart - a warp covers 512 contiguous bytes. This is the variant
 * that removes three quarters of the copies without giving up coalescing.
 *
 * The lane must walk columns, not k-blocks: it is the column index that the global
 * layout makes contiguous here, the opposite of OZAKI_BKMAJOR. Mapping lanes to
 * k-blocks instead reads 64 KB apart.
 *
 * The shared tile is k-block major, which makes the destination index the loop
 * counter itself and a whole k-block one contiguous run on both sides - the source
 * because the global layout already is, the destination because nothing reorders it.
 * The descriptor follows (OZAKI_WGMMA_SBO/LBO, stated by the marker) and a run that big is
 * what a single bulk copy would need.
 *
 * The loop counts from zero and WT is split by BN once: strided from WT, nothing
 * proves WT < WGS, so the copies would become a runtime loop that redoes the 64-bit
 * address per copy, and counting from zero alone still divides WT + i * WGS per copy,
 * both in series with the MMAs.
 */
# define OZAKI_WGMMA_BSTAGE(BS_K, N_PAD, K_PAD, NB, KOFF, SB, WT) \
    do { \
      const int wt_ = (WT); \
      CONSTANT const char* bsrc_ = (BS_K) \
        + ((long)(((KOFF) >> OZAKI_BS_BLOG) + wt_ / BN) * (N_PAD) + (NB) + wt_ % BN) * 16; \
      int ib_; \
      UNROLL_AUTO for (ib_ = 0; ib_ < DIVUP(WBSZ, WGS); ++ib_) { \
        if (0 == (WBSZ % WGS) || wt_ + ib_ * WGS < WBSZ) { \
          OZAKI_WGMMA_COPY16((SB) + wt_ + ib_ * WGS, \
            bsrc_ + ((long)((ib_ * WGS) / BN) * (N_PAD) + (ib_ * WGS) % BN) * 16); \
        } \
      } \
    } while (0)

/**
 * A in registers: only B is staged, so a round costs one cp.async group and one
 * barrier for half the shared memory. OZAKI_WGMMA_DEFER moves the MMA wait from
 * after the issues to before the next round's barrier, which is where the B buffer
 * and the A registers it protects are first overwritten; the A sets alternate by
 * round and are named, since a runtime index would put them in local memory. The
 * host selects it for the full tile only: every narrowed tile loses, since the
 * registers cost occupancy or spill.
 *
 * More than two buffers exist for where the staging is issued, not for the memory:
 * with two, the round being staged is the one the previous round's MMAs are still
 * reading, so the staging cannot start before the drain and its whole cost is exposed.
 * A spare buffer frees it, and the staging moves above
 * the drain to run under those MMAs.
 *
 * How many are needed is an ordering question, not a preference, once the staging is
 * early - two buffers stage below the MMA wait, where the drain orders it anyway:
 *
 *   OZAKI_WGMMA_STAGES >= 1 + OZAKI_WGMMA_NWAIT + 2
 *
 * because round r stages the buffer round r+1 will read, that buffer was last read by
 * round r+1-STAGES, and the newest MMA group drained when round r stages is the one from
 * round r-2-NWAIT (round r-1's wait left NWAIT alive, then round r-1 issued its own). With
 * NWAIT=1 that is four, and three buffers satisfy it only by timing: a two-round-old
 * wgmma has long consumed its operands before cp.async data lands, so the window is
 * empty in practice and every run is bit-identical, but nothing orders the write against
 * the read. Four buffers make the edge real, and the drain stays a full wait_group 0,
 * which is what proves the buffer being staged has no reader left.
 *
 * The buffer index is therefore carried at runtime and the loop unrolls by NWAIT+1, the
 * number of A register sets actually needed, rather than by the buffer count. That is
 * what makes the fourth buffer affordable: it costs shared memory, not registers, and it
 * retires one A set (16 registers per work-item) against unrolling by three. Depth is
 * halved once, at three buffers or more, to hold the two-buffer footprint at 96 KB; the
 * fourth takes it to 128 KB at no loss, unlike the 192 KB that equal depth would ask
 * for, which costs since A is fetched through L1.
 */
# if (2 > OZAKI_WGMMA_STAGES) || (4 < OZAKI_WGMMA_STAGES)
#   error OZAKI_WGMMA_STAGES must be 2, 3 or 4.
# endif
/**
 * The ring is static local memory, so its size is a build-time property and has to be
 * refused here rather than discovered: at 256 KB it still built and then computed
 * garbage, which is the one outcome worse than not building. 128 KB is what the
 * reachability probe validates (libxstream_ozaki_wgmma_probe), so that is the bound.
 */
# if ((OZAKI_WGMMA_STAGES) * (WBSZ) * 16) > 131072
#   error the staged ring exceeds the shared memory the reachability probe validates.
# endif
# if 2 < OZAKI_WGMMA_STAGES
#   if !defined(OZAKI_WGMMA_DEFER) || (0 == OZAKI_WGMMA_DEFER)
#     error a spare buffer implies the deferred wait (the host emits both).
#   endif
/* Only the early placement needs it; two buffers stage below the wait, where it holds. */
#   if (OZAKI_WGMMA_STAGES) < (1 + (OZAKI_WGMMA_NWAIT) + 2)
#     error OZAKI_WGMMA_STAGES does not order the staged buffer against the MMAs reading it.
#   endif
#   define OZAKI_WGMMA_STAGE_EARLY OZAKI_WGMMA_STAGE
#   define OZAKI_WGMMA_STAGE_LATE(BSW, N_PAD, K_PAD, NB, NEXT, SB, WT, NBUF, NBSZ) ((void)0)
# else
#   define OZAKI_WGMMA_STAGE_EARLY(BSW, N_PAD, K_PAD, NB, NEXT, SB, WT, NBUF, NBSZ) ((void)0)
#   define OZAKI_WGMMA_STAGE_LATE OZAKI_WGMMA_STAGE
# endif
# if defined(OZAKI_WGMMA_DEFER) && (OZAKI_WGMMA_DEFER)
#   define OZAKI_WGMMA_WAIT_PRE() OZAKI_WGMMA_MMAWAIT()
#   define OZAKI_WGMMA_WAIT_POST()
# else
#   define OZAKI_WGMMA_WAIT_PRE()
#   define OZAKI_WGMMA_WAIT_POST() OZAKI_WGMMA_MMAWAIT()
# endif
/* The epilogue reads the accumulators, so the tail drains whatever NWAIT kept alive. */
# define OZAKI_WGMMA_DRAIN() OZAKI_WGMMA_MMAWAIT_N(0)

/**
 * Fold the accumulators back into residues mid-K, in place, so accumulation continues
 * in the same registers: only the sum modulo the modulus is ever wanted, so replacing
 * a partial sum by its residue changes nothing and keeps the next OZAKI_ACC_KMAX of K
 * inside the accumulator's exact range. In place is what makes it affordable - a
 * separate residue array would want a second copy of every accumulator, and the tile
 * is register-bound already - but it is not free: it needs a full wait_group 0 first,
 * because the accumulators it rewrites are the ones the MMAs still in flight are
 * adding to, so the cost is issue slots rather than a bubble something else can fill,
 * and it falls as 1/OZAKI_ACC_KMAX.
 *
 * An integer accumulator reaches K in the tens of thousands (see the moduli table), so
 * the bounded-K budget already keeps it exact and the periodic form is bf16's alone.
 */
# if defined(OZAKI_BF16) && (OZAKI_BF16)
/**
 * The cadence is counted in INSTRUCTIONS rather than rounds, because the staging depth
 * is tuned for the ring and not for the accumulator: a round can be shorter than the
 * budget or longer than it, and counting the one unit both cases are made of removes
 * the distinction instead of branching on it. The count carries across rounds for the
 * same reason. Where the budget divides the round the compiler resolves the test
 * statically (the issue loop is fully unrolled and the bound is compile-time), and
 * where it does not, one integer compare per instruction is nothing beside the
 * instruction it guards.
 *
 * Overridable, so a probe can widen or retire the cadence and price the fold directly
 * rather than inferring it from two configurations that differ in more than the fold.
 */
#   if !defined(OZAKI_ACC_NISSUE)
#     define OZAKI_ACC_NISSUE ((OZAKI_ACC_KFOLD) < (WBI) ? 1 : (OZAKI_ACC_KFOLD) / (WBI))
#   endif
#   if (0 == (OZAKI_ACC_NISSUE)) || ((OZAKI_ACC_KMAX) < (WBI))
#     error a single instruction overruns the accumulator: no fold cadence can help.
#   endif
#   define OZAKI_WGMMA_ACC_STEP(ACCS, PIDX, CNT) \
      do { \
        if ((OZAKI_ACC_NISSUE) <= ++(CNT)) { \
          OZAKI_WGMMA_ACC_FOLD(ACCS, PIDX); \
          (CNT) = 0; \
        } \
      } while (0)
/**
 * The wait is what lets the fold touch the accumulators at all, and the fence at the
 * end is what lets the next instruction accumulate into them again: they have just been
 * written by something other than wgmma, which is exactly the case the fence orders.
 * A round boundary would get one from the round itself, mid-round there is none.
 */
#   define OZAKI_WGMMA_ACC_FOLD(ACCS, PIDX) \
      do { \
        int ad_; \
        OZAKI_ACC_FOLD_DECL(PIDX); \
        OZAKI_WGMMA_DRAIN(); \
        UNROLL_FORCE(RTM * RTN * XMX_FRAG) for (ad_ = 0; ad_ < RTM * RTN * XMX_FRAG; ++ad_) { \
          OZAKI_ACC_FOLD_ELEM((ACCS)[ad_]); \
        } \
        OZAKI_WGMMA_FENCE(); \
      } while (0)
# else
#   define OZAKI_WGMMA_ACC_STEP(ACCS, PIDX, CNT) ((void)(CNT))
# endif
# define OZAKI_WGMMA_NEXTBUF(B) (((OZAKI_WGMMA_STAGES) - 1) > (B) ? ((B) + 1) : 0)
# define OZAKI_WGMMA_STAGE(BSW, N_PAD, K_PAD, NB, NEXT, SB, WT, NBUF, NBSZ) \
    do { \
      if ((NEXT) < (K_PAD)) { \
        OZAKI_WGMMA_BSTAGE(BSW, N_PAD, K_PAD, NB, NEXT, (SB) + (NBUF) * (NBSZ), WT); \
        OZAKI_WGMMA_COMMIT(); \
      } \
    } while (0)
# define OZAKI_CRT_ROUND_WRS(ASW, BSW, K_PAD, N_PAD, MI, NB, PIDX, ACCS, SB, WT, LANE, KW, AF, BUF, NBUF, NBSZ, NI) \
    do { \
      const int next_ = (KW) + WBK; \
      int cw_; \
      UNROLL_FORCE(WBK / WBI) for (cw_ = 0; cw_ < WBK / WBI; ++cw_) { \
        OZAKI_WGMMA_ALOAD(ASW, K_PAD, MI, (KW) + cw_ * WBI, LANE, (AF) + cw_ * 4); \
      } \
      OZAKI_WGMMA_WAIT(); /* the buffer this round reads: this thread's copies of it (cp.async) */ \
      OZAKI_WGMMA_STAGE_EARLY(BSW, N_PAD, K_PAD, NB, next_, SB, WT, NBUF, NBSZ); \
      OZAKI_WGMMA_WAIT_PRE(); \
      OZAKI_WGMMA_BARRIER(); \
      OZAKI_WGMMA_STAGE_LATE(BSW, N_PAD, K_PAD, NB, next_, SB, WT, NBUF, NBSZ); \
      OZAKI_WGMMA_FENCE_ROUND(); \
      UNROLL_FORCE(WBK / WBI) for (cw_ = 0; cw_ < WBK / WBI; ++cw_) { \
        OZAKI_WGMMA_ISSUE_RS(ACCS, AF[cw_ * 4], AF[cw_ * 4 + 1], AF[cw_ * 4 + 2], AF[cw_ * 4 + 3], \
          (SB) + (BUF) * (NBSZ) + cw_ * 2 * BN); \
        OZAKI_WGMMA_ACC_STEP(ACCS, PIDX, NI); \
      } \
      OZAKI_WGMMA_COMMIT_ROUND(); \
      OZAKI_WGMMA_WAIT_POST(); \
    } while (0)
/**
 * The barrier before a modulus batch stages its first buffer is not optional: the drain
 * that ends the batch before is wgmma.wait_group.sync.aligned, which is warp-aligned, so
 * one warp can reach this store while another still has MMAs reading the same buffer. It
 * costs one barrier per batch, which is negligible.
 *
 * Hoisting this staging above the previous batch's epilogue, to cover the fill that
 * round 0 has no earlier MMAs to hide, buys nothing at any shape: the
 * epilogue is fire-and-forget global stores, so it offers no dependency to hide behind.
 */
# define OZAKI_CRT_KLOOP_WRS(AS_BASE, BS_BASE, A_PLANE, B_PLANE, K_PAD, N_PAD, MI, NB, PIDX, ACCS, SB, WT, LANE) \
    do { \
      CONSTANT const char* asw_ = (AS_BASE) + (long)(PIDX) * (A_PLANE); \
      CONSTANT const char* bsw_ = (BS_BASE) + (long)(PIDX) * (B_PLANE); \
      const int nbsz_ = WBSZ; \
      uint af0_[(WBK / WBI) * 4], af1_[(WBK / WBI) * 4]; \
      int kw_, buf_ = 0, ni_ = 0; \
      barrier(CLK_LOCAL_MEM_FENCE); \
      OZAKI_WGMMA_STAGE(bsw_, N_PAD, K_PAD, NB, 0, SB, WT, 0, nbsz_); \
      for (kw_ = 0; kw_ < (K_PAD); kw_ += 2 * WBK) { \
        const int nb1_ = OZAKI_WGMMA_NEXTBUF(buf_); \
        OZAKI_CRT_ROUND_WRS(asw_, bsw_, K_PAD, N_PAD, MI, NB, PIDX, ACCS, SB, WT, LANE, kw_, af0_, buf_, nb1_, nbsz_, ni_); \
        buf_ = nb1_; \
        if (kw_ + WBK < (K_PAD)) { \
          const int nb2_ = OZAKI_WGMMA_NEXTBUF(buf_); \
          OZAKI_CRT_ROUND_WRS(asw_, bsw_, K_PAD, N_PAD, MI, NB, PIDX, ACCS, SB, WT, LANE, kw_ + WBK, af1_, buf_, nb2_, nbsz_, ni_); \
          buf_ = nb2_; \
        } \
      } \
      OZAKI_WGMMA_DRAIN(); \
    } while (0)

# if defined(OZAKI_TCGEN05) && (OZAKI_TCGEN05)
/**
 * Tensor-core MMA of the fifth generation (Blackwell): the warp-group geometry, but the
 * accumulators live in tensor memory and one thread issues the MMAs, which run
 * asynchronously. The tile is one M=128 instruction over BN columns, and the work-group
 * keeps the warp-group dispatch (eight warps, warp w owning rows 16w..16w+15 across all
 * columns), so that everything after the K-loop is reused as it is.
 *
 * A warp reaches only its quarter of the 128 lanes (rows), 32(w%4) onwards, which the
 * warp-group rows do not respect. A is therefore stored with its rows permuted: row r of
 * the 16-row block b goes to lane 32(b%4) + 16(b/4) + r%16. The MMA writes output row r
 * to the lane that held A's row r, so warp w finds its rows at lane 32(w%4) + 16(w/4),
 * and tcgen05.ld.16x256b returns them in the m16n8 fragment the epilogue expects.
 *
 * A and B are staged into shared memory by bulk copies, A in the blocked layout of B
 * (OZAKI_ABLOCK=3, see OZAKI_IDX_AS) with its rows permuted into the lanes the readout
 * reaches, and the MMA reads both by descriptor. A stage is one A and one B buffer, with
 * two mbarriers: "full" once every byte landed, "empty" once the MMAs reading the stage
 * committed. One thread produces (it waits on "empty" before refilling a stage) and another
 * issues (it waits on "full"), so rounds stay queued while stages refill. Tensor memory
 * holds the accumulators only. Nothing else depends on the carrier: either one runs the
 * same loop, the bf16 fold included. The K-loop has no work-group barrier.
 *
 * tcgen05 is not expressible in OpenCL C, and the device compiler would refuse it on the
 * plain target: every such instruction is a marker (OZAKI_SPLICE) that the host turns into
 * the instruction (see libxstream_ozaki_wgmma_splice), its operands already named by the compiler.
 * So is everything beyond the PTX version the plain sm_90 target is emitted at (7.8): the
 * bulk copy and its byte count. The spliced program targets sm_100a, hence PTX 8.6 or later.
 */
#   if (128 != BM) || ((16 != RTN) && (32 != RTN))
#     error OZAKI_TCGEN05 implies BM=128 and BN=128 or 256 (one M=128 instruction).
#   endif
#   if !defined(OZAKI_ABLOCK) || (3 != OZAKI_ABLOCK)
#     error OZAKI_TCGEN05 reads A by bulk copy in the blocked layout (OZAKI_ABLOCK=3).
#   endif
/**
 * OZAKI_TC_WS (unfused): warp-specialized. Two warps more than the tile
 * takes, one to produce and one to issue, and two accumulators in tensor memory, so the
 * MMAs of one unit run while the tile's warps drain the previous one (see gemm_crt_fused).
 * The bf16 carrier takes OZAKI_TC_WS=2: the accumulators take turns within a unit instead,
 * one fold segment each, so the MMAs run while the tile's warps fold the other accumulator.
 * The int8 carrier takes turns by segments of OZAKI_TC_SEG of K as well (0: never) once K
 * reaches OZAKI_TC_SEG_KMIN: nothing folds, the tile's warps only hand each accumulator back,
 * and the readout adds the two. Below that K it takes turns by unit, since a short unit gains
 * more from its readout overlapping the next unit's MMAs. Both loops are compiled then, and
 * a call takes one of them by its K.
 */
#   if !defined(OZAKI_TC_SEG)
#     define OZAKI_TC_SEG 256
#   endif
#   if !defined(OZAKI_TC_SEG_KMIN)
#     define OZAKI_TC_SEG_KMIN 4096
#   endif
#   if defined(OZAKI_TC_WS) && (OZAKI_TC_WS) && defined(OZAKI_BF16) && (OZAKI_BF16)
#     undef OZAKI_TC_WS
#     define OZAKI_TC_WS 2 /* a fold overlaps the MMAs only by segment */
#   elif defined(OZAKI_TC_WS) && (OZAKI_TC_WS) && (0 < (OZAKI_TC_SEG))
#     undef OZAKI_TC_WS
#     define OZAKI_TC_WS 2 /* by segment without folds */
#     define OZAKI_TC_BYUNIT 1 /* and by unit, for a K below OZAKI_TC_SEG_KMIN */
#   elif defined(OZAKI_TC_WS) && (2 == OZAKI_TC_WS)
#     undef OZAKI_TC_WS
#     define OZAKI_TC_WS 1 /* no folds to overlap */
#   endif
#   if defined(OZAKI_TC_WS) && (OZAKI_TC_WS) && defined(OZAKI_UNFUSE) && (OZAKI_UNFUSE)
#     define OZAKI_TC_NACC 2
#   else
#     undef OZAKI_TC_WS
#     define OZAKI_TC_NACC 1
#   endif
/* A stage in BYTES (WBK counts elements), and the K of one instruction in elements: 32 bytes either way. */
#   define OZAKI_TC_WBB (WBK * OZAKI_AS_ESZ)
#   define OZAKI_TC_KSTEP (32 / OZAKI_AS_ESZ)
#   if (32 != OZAKI_TC_WBB) && (64 != OZAKI_TC_WBB) && (128 != OZAKI_TC_WBB) && (256 != OZAKI_TC_WBB) \
    && (512 != OZAKI_TC_WBB)
#     error OZAKI_TCGEN05 implies a stage of 1, 2, 4, 8 or 16 K steps (32 bytes each).
#   endif
/* A stage of A in shared memory, in 16-byte units as WBSZ counts B. */
#   define OZAKI_TC_WASZ ((BM * OZAKI_TC_WBB) / 16)
/* The accumulators' columns; the allocation is a power of two of at least 32. */
#   if (256 < OZAKI_TC_NACC * BN)
#     define OZAKI_TC_NCOLS 512
#   elif (128 < OZAKI_TC_NACC * BN)
#     define OZAKI_TC_NCOLS 256
#   else
#     define OZAKI_TC_NCOLS 128
#   endif
/* The instruction's kind, and its descriptor's accumulator (s32 2, f32 1) and element formats (u8 0, s8 1; bf16 1). */
#   if defined(OZAKI_BF16) && (OZAKI_BF16)
#     define OZAKI_TC_KIND "kind::f16"
#     define OZAKI_TC_DFMT 1
#     define OZAKI_TC_EFMT 1
#   elif defined(OZAKI_U8) && (OZAKI_U8)
#     define OZAKI_TC_KIND "kind::i8"
#     define OZAKI_TC_DFMT 2
#     define OZAKI_TC_EFMT 0
#   else
#     define OZAKI_TC_KIND "kind::i8"
#     define OZAKI_TC_DFMT 2
#     define OZAKI_TC_EFMT 1
#   endif
/* Instruction descriptor: accumulator and element formats, K-major, N/8 and M/16. */
#   define OZAKI_TC_IDESC \
      (((uint)OZAKI_TC_DFMT << 4) | ((uint)OZAKI_TC_EFMT << 7) | ((uint)OZAKI_TC_EFMT << 10) \
        | ((uint)(BN >> 3) << 17) | ((uint)(BM >> 4) << 24))
/**
 * Shared-memory descriptor as two 32-bit words: the low word holds the address (bits 4-17
 * in 0-13) and the SBO (BN or BM 16-byte rows), the high word the LBO and version bit 46.
 * Shared memory ends below 256 KB, so an address field plus an offset within it never
 * carries into the SBO, and the descriptor needs no 64-bit arithmetic.
 */
#   define OZAKI_TC_DESC_HI ((1u << 14) | 8u)
#   define OZAKI_TC_DESC_LO(ADDR, SBO) ((((uint)(size_t)(ADDR) >> 4) & 16383u) | ((uint)(SBO) << 16))
/* Arrivals that complete "full": the one producing thread (the copies complete it by their bytes). */
#   define OZAKI_TC_NFULL 1u
#   define OZAKI_TC_STR(X) OZAKI_WGMMA_STR(X)
#   define OZAKI_TC_FENCE_BEFORE() __asm__ volatile(OZAKI_SPLICE("tcgen05.fence::before_thread_sync;") ::: "memory")
#   define OZAKI_TC_FENCE_AFTER() __asm__ volatile(OZAKI_SPLICE("tcgen05.fence::after_thread_sync;") ::: "memory")
/* Arrive on BAR once every MMA this thread issued so far completed. */
#   define OZAKI_TC_COMMIT(BAR) \
      __asm__ volatile(OZAKI_SPLICE("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];") \
        :: "l"(BAR) : "memory")
/* Warp 0 allocates (a warp-wide instruction); every thread then reads the base. */
#   define OZAKI_TC_SETUP(SGI, WT, TADDR, TS, FULL, EMPTY) \
      do { \
        int st_; \
        if (0 == (SGI)) { \
          __asm__ volatile(OZAKI_SPLICE("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], ") \
            OZAKI_TC_STR(OZAKI_TC_NCOLS) ";" :: "l"(&(TS)) : "memory"); \
          __asm__ volatile(OZAKI_SPLICE("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;") ::: "memory"); \
        } \
        if (0 == (WT)) { \
          UNROLL_FORCE(OZAKI_WGMMA_STAGES) for (st_ = 0; st_ < OZAKI_WGMMA_STAGES; ++st_) { \
            OZAKI_NV_INIT((FULL) + st_, OZAKI_TC_NFULL); \
            OZAKI_NV_INIT((EMPTY) + st_, 1); \
          } \
        } \
        OZAKI_TC_FENCE_BEFORE(); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        OZAKI_TC_FENCE_AFTER(); \
        (TADDR) = (TS); \
      } while (0)
#   define OZAKI_TC_TEARDOWN(SGI, TADDR) \
      do { \
        OZAKI_TC_FENCE_BEFORE(); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        OZAKI_TC_FENCE_AFTER(); \
        if (0 == (SGI)) { \
          __asm__ volatile(OZAKI_SPLICE("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, ") \
            OZAKI_TC_STR(OZAKI_TC_NCOLS) ";" :: "r"(TADDR) : "memory"); \
        } \
      } while (0)
/**
 * Fill stage G%STAGES with round G from one thread: wait until the MMAs of round G-STAGES
 * released it, announce the stage's bytes on "full", copy B (OZAKI_NV_BSTAGE)
 * and A as one run (a band's K blocks are adjacent, see OZAKI_IDX_AS), and arrive. The copies
 * complete on "full" by their bytes, so it completes once every byte landed; no proxy fence is needed.
 */
#   define OZAKI_TC_PRODUCE(ASW, BSW, K_PAD, N_PAD, NB, KOFF, G, SB, SA, ROW0, FULL, EMPTY) \
      do { \
        const int sp_ = (G) % OZAKI_WGMMA_STAGES; \
        if ((G) >= OZAKI_WGMMA_STAGES) { \
          OZAKI_NV_WAIT((EMPTY) + sp_, (((G) / OZAKI_WGMMA_STAGES) - 1) & 1); \
        } \
        OZAKI_NV_EXPECT((FULL) + sp_, (WBSZ + OZAKI_TC_WASZ) * 16); \
        OZAKI_NV_BSTAGE((SB) + sp_ * WBSZ, BSW, N_PAD, K_PAD, NB, (KOFF) >> OZAKI_BS_BLOG, (FULL) + sp_); \
        OZAKI_NV_BULK((SA) + sp_ * OZAKI_TC_WASZ, \
          (ASW) + ((((long)(ROW0) >> 7) * ((K_PAD) >> OZAKI_BS_BLOG) + ((KOFF) >> OZAKI_BS_BLOG)) << 11), \
          OZAKI_TC_WASZ * 16, (FULL) + sp_); \
        OZAKI_NV_ARRIVE((FULL) + sp_); \
      } while (0)
/* Issue round G from one thread: WBB/32 instructions on both descriptors, then commit them to "empty". */
#   define OZAKI_TC_ISSUE(G, FIRST, SB, SA, TADDR, FULL, EMPTY) \
      do { \
        const int si_ = (G) % OZAKI_WGMMA_STAGES; \
        const uint al_ = OZAKI_TC_DESC_LO((SA) + si_ * OZAKI_TC_WASZ, BM); \
        const uint bl_ = OZAKI_TC_DESC_LO((SB) + si_ * WBSZ, BN); \
        int ci_; \
        OZAKI_NV_WAIT((FULL) + si_, ((G) / OZAKI_WGMMA_STAGES) & 1); \
        OZAKI_TC_FENCE_AFTER(); \
        UNROLL_FORCE(OZAKI_TC_WBB / 32) for (ci_ = 0; ci_ < OZAKI_TC_WBB / 32; ++ci_) { \
          __asm__ volatile(OZAKI_SPLICE("{ .reg .b64 %%a, %%d; .reg .pred %%p; mov.b64 %%a, {%1, %3}; mov.b64 %%d, {%2, %3};") \
            " setp.ne.u32 %%p, %4, 0; tcgen05.mma.cta_group::1." OZAKI_TC_KIND " [%0], %%a, %%d, %5, %%p; }" \
            :: "r"(TADDR), "r"(al_ + ci_ * 2 * BM), "r"(bl_ + ci_ * 2 * BN), "r"(OZAKI_TC_DESC_HI), \
               "r"((uint)(0 == (FIRST) || 0 != ci_)), "r"((uint)OZAKI_TC_IDESC) : "memory"); \
        } \
        OZAKI_TC_COMMIT((EMPTY) + si_); \
      } while (0)
/* The roles: thread 0 produces, the first thread of the second warp issues. */
#   define OZAKI_TC_PRODUCER(WT) (0 == (WT))
#   define OZAKI_TC_ISSUER(WT) (SG == (WT))
/**
 * The warps without a role follow the commits round by round. A wait matches a phase by its
 * parity only, so waiting straight for the last round's commit would pass while the phase two
 * back on that stage is still open (a refilled stage); in order, each wait finds the previous
 * one on its stage completed. The rest of the producer's and the issuer's warps do not spin
 * beside them (a warp whose lanes do not progress independently would hang): they wait once
 * converged with them (OZAKI_NV_SYNCWARP), which have waited in order.
 */
#   define OZAKI_TC_FOLLOW(WT, G, EMPTY) \
      do { \
        if (2 * SG <= (WT)) { \
          OZAKI_NV_WAIT((EMPTY) + (G) % OZAKI_WGMMA_STAGES, ((G) / OZAKI_WGMMA_STAGES) & 1); \
        } \
      } while (0)
/**
 * "full" counts the producer only, so it does not hold the next modulus's first MMA (which
 * overwrites the accumulators) until every warp read them: the work-group barrier does.
 */
#   define OZAKI_TC_DRAINED() \
      do { \
        OZAKI_TC_FENCE_BEFORE(); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        OZAKI_TC_FENCE_AFTER(); \
      } while (0)
/* Eight eight-column blocks per load (32 registers), waited for in the same statement. */
#   define OZAKI_TC_LOAD8(TA, ACC8) \
      do { \
        uint v_[32]; \
        int j_; \
        __asm__ volatile(OZAKI_SPLICE("tcgen05.ld.sync.aligned.16x256b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];") \
          " tcgen05.wait::ld.sync.aligned;" \
          : "=r"(v_[0]), "=r"(v_[1]), "=r"(v_[2]), "=r"(v_[3]), "=r"(v_[4]), "=r"(v_[5]), "=r"(v_[6]), "=r"(v_[7]), "=r"(v_[8]), "=r"(v_[9]), "=r"(v_[10]), "=r"(v_[11]), "=r"(v_[12]), "=r"(v_[13]), "=r"(v_[14]), "=r"(v_[15]), "=r"(v_[16]), "=r"(v_[17]), "=r"(v_[18]), "=r"(v_[19]), "=r"(v_[20]), "=r"(v_[21]), "=r"(v_[22]), "=r"(v_[23]), "=r"(v_[24]), "=r"(v_[25]), "=r"(v_[26]), "=r"(v_[27]), "=r"(v_[28]), "=r"(v_[29]), "=r"(v_[30]), "=r"(v_[31]) : "r"(TA) : "memory"); \
        UNROLL_FORCE(8) for (j_ = 0; j_ < 8; ++j_) { \
          (ACC8)[j_] = (int4)((int)v_[4 * j_], (int)v_[4 * j_ + 1], (int)v_[4 * j_ + 2], (int)v_[4 * j_ + 3]); \
        } \
      } while (0)
/**
 * The bf16 carrier accumulates in fp32, exact for OZAKI_ACC_KMAX of K, so the accumulators
 * are folded back into residues every OZAKI_TC_NFOLD rounds (as many as fit), in place in
 * tensor memory:
 * once the round's commit drained the MMAs, each warp reads its accumulators eight blocks at
 * a time, reduces them and stores them back, and the work-group barrier holds the next issue
 * until every warp stored. In place needs no second set of columns, which the 128x256 tile
 * does not have; the MMAs wait for the fold instead (a second set would let them continue,
 * at the columns' cost, which is a question of time). No fold follows the last round: the
 * epilogue reduces what the readout returns.
 */
#   if defined(OZAKI_BF16) && (OZAKI_BF16)
#     if !defined(OZAKI_TC_KSEG)
#       define OZAKI_TC_KSEG 256
#     endif
#     if (OZAKI_ACC_KMAX < WBK)
#       error a round overruns the fp32 accumulator.
#     endif
/* By segment, the accumulators take turns more often than the exact range asks: the MMAs run faster. */
#     if defined(OZAKI_TC_WS) && (2 == OZAKI_TC_WS) && !defined(OZAKI_FOLD_K) && (OZAKI_TC_KSEG < OZAKI_ACC_KMAX)
#       define OZAKI_TC_KFOLD OZAKI_TC_KSEG
#     else
#       define OZAKI_TC_KFOLD OZAKI_ACC_KFOLD
#     endif
#     define OZAKI_TC_NFOLD ((OZAKI_TC_KFOLD) < WBK ? 1 : (OZAKI_TC_KFOLD) / WBK)
/* The fold of one accumulator in place: read eight blocks at a time, reduce, store back. */
#     define OZAKI_TC_FOLD_BODY(RL, PIDX) \
        do { \
          int fb_, fj_; \
          OZAKI_ACC_FOLD_DECL(PIDX); \
          UNROLL_FORCE(RTN / 8) for (fb_ = 0; fb_ < RTN / 8; ++fb_) { \
            uint v_[32]; \
            __asm__ volatile(OZAKI_SPLICE("tcgen05.ld.sync.aligned.16x256b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];") \
              " tcgen05.wait::ld.sync.aligned;" \
              : "=r"(v_[0]), "=r"(v_[1]), "=r"(v_[2]), "=r"(v_[3]), "=r"(v_[4]), "=r"(v_[5]), "=r"(v_[6]), "=r"(v_[7]), "=r"(v_[8]), "=r"(v_[9]), "=r"(v_[10]), "=r"(v_[11]), "=r"(v_[12]), "=r"(v_[13]), "=r"(v_[14]), "=r"(v_[15]), "=r"(v_[16]), "=r"(v_[17]), "=r"(v_[18]), "=r"(v_[19]), "=r"(v_[20]), "=r"(v_[21]), "=r"(v_[22]), "=r"(v_[23]), "=r"(v_[24]), "=r"(v_[25]), "=r"(v_[26]), "=r"(v_[27]), "=r"(v_[28]), "=r"(v_[29]), "=r"(v_[30]), "=r"(v_[31]) : "r"((RL) + fb_ * 64) : "memory"); \
            UNROLL_FORCE(32) for (fj_ = 0; fj_ < 32; ++fj_) { \
              int fv_ = (int)v_[fj_]; \
              OZAKI_ACC_FOLD_ELEM(fv_); \
              v_[fj_] = (uint)fv_; \
            } \
            __asm__ volatile(OZAKI_SPLICE("tcgen05.st.sync.aligned.16x256b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};") \
              :: "r"((RL) + fb_ * 64), "r"(v_[0]), "r"(v_[1]), "r"(v_[2]), "r"(v_[3]), "r"(v_[4]), "r"(v_[5]), "r"(v_[6]), "r"(v_[7]), "r"(v_[8]), "r"(v_[9]), "r"(v_[10]), "r"(v_[11]), "r"(v_[12]), "r"(v_[13]), "r"(v_[14]), "r"(v_[15]), "r"(v_[16]), "r"(v_[17]), "r"(v_[18]), "r"(v_[19]), "r"(v_[20]), "r"(v_[21]), "r"(v_[22]), "r"(v_[23]), "r"(v_[24]), "r"(v_[25]), "r"(v_[26]), "r"(v_[27]), "r"(v_[28]), "r"(v_[29]), "r"(v_[30]), "r"(v_[31]) : "memory"); \
          } \
          __asm__ volatile(OZAKI_SPLICE("tcgen05.wait::st.sync.aligned;") ::: "memory"); \
        } while (0)
/* Fold accumulator RX into the registers ACC that hold the other one of the modulus. */
#     define OZAKI_TC_FOLD2_REGS(RX, PIDX, ACC) \
        do { \
          int fb_, fj_; \
          OZAKI_ACC_FOLD_DECL(PIDX); \
          UNROLL_FORCE(RTN / 8) for (fb_ = 0; fb_ < RTN / 8; ++fb_) { \
            int4 x_[8]; \
            OZAKI_TC_LOAD8((RX) + fb_ * 64, x_); \
            UNROLL_FORCE(8) for (fj_ = 0; fj_ < 8; ++fj_) { \
              OZAKI_ACC_FOLD_INTO(x_[fj_].x, (ACC)[fb_ * 8 + fj_].x); \
              OZAKI_ACC_FOLD_INTO(x_[fj_].y, (ACC)[fb_ * 8 + fj_].y); \
              OZAKI_ACC_FOLD_INTO(x_[fj_].z, (ACC)[fb_ * 8 + fj_].z); \
              OZAKI_ACC_FOLD_INTO(x_[fj_].w, (ACC)[fb_ * 8 + fj_].w); \
            } \
          } \
        } while (0)
#     define OZAKI_TC_FOLD(R, NR, RL, PIDX, G, EMPTY) \
        do { \
          if (0 == (((R) + 1) % OZAKI_TC_NFOLD) && ((R) + 1) < (NR)) { \
            OZAKI_NV_SYNCWARP(); \
            OZAKI_NV_WAIT((EMPTY) + (G) % OZAKI_WGMMA_STAGES, ((G) / OZAKI_WGMMA_STAGES) & 1); \
            OZAKI_NV_SYNCWARP(); \
            OZAKI_TC_FENCE_AFTER(); \
            OZAKI_TC_FOLD_BODY(RL, PIDX); \
            OZAKI_TC_FENCE_BEFORE(); \
            barrier(CLK_LOCAL_MEM_FENCE); \
            OZAKI_TC_FENCE_AFTER(); \
          } \
        } while (0)
#   elif !(defined(OZAKI_BF16) && (OZAKI_BF16)) && defined(OZAKI_TC_WS) && (2 == OZAKI_TC_WS)
/* The int32 accumulators of a modulus by segment: a segment in rounds, and RX added to the registers ACC. */
#     define OZAKI_TC_NFOLD ((OZAKI_TC_SEG) < WBK ? 1 : (OZAKI_TC_SEG) / WBK)
#     define OZAKI_TC_FOLD_BODY(RL, PIDX) ((void)(RL))
#     define OZAKI_TC_FOLD2_REGS(RX, PIDX, ACC) \
        do { \
          int fb_, fj_; \
          UNROLL_FORCE(RTN / 8) for (fb_ = 0; fb_ < RTN / 8; ++fb_) { \
            int4 x_[8]; \
            OZAKI_TC_LOAD8((RX) + fb_ * 64, x_); \
            UNROLL_FORCE(8) for (fj_ = 0; fj_ < 8; ++fj_) (ACC)[fb_ * 8 + fj_] += x_[fj_]; \
          } \
        } while (0)
#     define OZAKI_TC_FOLD(R, NR, RL, PIDX, G, EMPTY) ((void)0)
#   else
#     define OZAKI_TC_FOLD_BODY(RL, PIDX) ((void)(RL))
#     define OZAKI_TC_FOLD2_REGS(RX, PIDX, ACC) ((void)0)
#     define OZAKI_TC_FOLD(R, NR, RL, PIDX, G, EMPTY) ((void)0)
#   endif
/**
 * One modulus: the first STAGES rounds filled ahead, then per round the issue (one
 * thread) and the refill of the stage the round STAGES back released. G counts rounds
 * across moduli, which is what keeps the mbarrier parities right. The readout waits for
 * the last commit (it covers every MMA before it); each load waits for itself, so no
 * accumulator is read before it arrived.
 */
#   define OZAKI_CRT_KLOOP_TC(AS_BASE, BS_BASE, A_PLANE, B_PLANE, K_PAD, N_PAD, ROW0, NB, PIDX, ACCV, SB, SA, WT, SGI, LANE, \
      TADDR, FULL, EMPTY, G) \
      do { \
        CONSTANT const char* asw_ = (AS_BASE) + (long)(PIDX) * (A_PLANE); \
        CONSTANT const char* bsw_ = (BS_BASE) + (long)(PIDX) * (B_PLANE); \
        const int nr_ = DIVUP(K_PAD, WBK); \
        /* the warp's rows, 16(SGI) onwards, at the lanes it reaches: 32(SGI%4) + 16(SGI/4) */ \
        const uint rl_ = (TADDR) + ((uint)(32 * ((SGI) % 4) + 16 * ((SGI) / 4)) << 16); \
        int r_, rn_; \
        for (r_ = 0; r_ < OZAKI_WGMMA_STAGES && r_ < nr_; ++r_) { \
          if (OZAKI_TC_PRODUCER(WT)) { \
            OZAKI_TC_PRODUCE(asw_, bsw_, K_PAD, N_PAD, NB, r_ * WBK, (G) + r_, SB, SA, ROW0, FULL, EMPTY); \
          } \
        } \
        for (r_ = 0; r_ < nr_; ++r_) { \
          if (OZAKI_TC_ISSUER(WT)) { \
            OZAKI_TC_ISSUE((G) + r_, 0 == r_, SB, SA, TADDR, FULL, EMPTY); \
          } \
          if (r_ + OZAKI_WGMMA_STAGES < nr_ && OZAKI_TC_PRODUCER(WT)) { \
            OZAKI_TC_PRODUCE(asw_, bsw_, K_PAD, N_PAD, NB, (r_ + OZAKI_WGMMA_STAGES) * WBK, \
              (G) + r_ + OZAKI_WGMMA_STAGES, SB, SA, ROW0, FULL, EMPTY); \
          } \
          OZAKI_TC_FOLLOW(WT, (G) + r_, EMPTY); \
          OZAKI_TC_FOLD(r_, nr_, rl_, PIDX, (G) + r_, EMPTY); \
        } \
        OZAKI_NV_SYNCWARP(); \
        OZAKI_NV_WAIT((EMPTY) + ((G) + nr_ - 1) % OZAKI_WGMMA_STAGES, (((G) + nr_ - 1) / OZAKI_WGMMA_STAGES) & 1); \
        OZAKI_NV_SYNCWARP(); \
        OZAKI_TC_FENCE_AFTER(); \
        UNROLL_FORCE(RTN / 8) for (rn_ = 0; rn_ < RTN / 8; ++rn_) { \
          OZAKI_TC_LOAD8(rl_ + rn_ * 64, (ACCV) + rn_ * 8); \
        } \
        OZAKI_TC_DRAINED(); \
        (G) += nr_; \
      } while (0)
# endif /* OZAKI_TCGEN05 */

#endif /* OZAKI_WGMMA */

/**
 * The full K-loop for one modulus batch, whichever matrix engine is in use. Named
 * once so the fused and unfused modulus loops below cannot drift apart; it reads the
 * kernel's own operands (as, bs, the padded extents, the tile bases) by name.
 */
#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA) && defined(OZAKI_TCGEN05) && (OZAKI_TCGEN05)
# define OZAKI_CRT_KLOOP_RUN(ACC, PIDX) \
    OZAKI_CRT_KLOOP_TC(as, bs, a_plane, b_plane, K_pad, N_pad, ib_idx * BM, nb_base, PIDX, \
      (ACC).v_, wg_sb, wg_sa, wt, sg_id, sg_lid, tc_taddr, tc_full, tc_empty, tc_round)
#elif defined(OZAKI_WGMMA) && (OZAKI_WGMMA)
# define OZAKI_CRT_KLOOP_RUN(ACC, PIDX) \
    OZAKI_CRT_KLOOP_WRS(as, bs, a_plane, b_plane, K_pad, N_pad, mi_base, nb_base, PIDX, \
      (ACC).s_, wg_sb, wt, sg_lid)
#elif defined(OZAKI_LDS) && (OZAKI_LDS)
/**
 * Matrix instructions with the operands staged in local memory. A wave that loads its own
 * fragments streams every byte from global memory, whose bandwidth binds the GEMM; here
 * the waves of a work-group load the tile's fragments once and share them: wave
 * (tile_m, tile_n) loads every NTN-th fragment of its row band and every NTM-th of its
 * column band, and reads all of both from local memory. A lane writes and reads its own
 * slot of a fragment, so no slot has two writers. A round's fragments are loaded before
 * the round ahead of it is computed and stored afterwards, so the loads overlap the
 * matrix instructions; OZAKI_LDS_STAGES rounds are kept, and the barrier at the end of a round
 * separates the readers of one from its next writers. The loop body has no branch: the
 * compiler waits for every pending load where control flow joins, which would undo the
 * overlap. The rounds run on across the units of (modulus, tile) a work-group takes (G
 * counts them): the last rounds of one unit stage the first of the next, whose loads overlap
 * the epilogue between them, and OZAKI_LDS_PRIME stages the first rounds once. A unit is its
 * operands' bases and its rows and columns, in tables (OZAKI_CRT_UNITS) of the unit and the
 * OZAKI_LDS_STAGES - 1 after it. The fragments, their loads and the instruction on them are the
 * vendor's (OZAKI_LDS_* in libxstream_ozaki_common.cl); direct loads, the order of a round's
 * instructions and ping-pong are AMD's own (AMD_LDS_*).
 */
# if !defined(OZAKI_LDS_FA_T) || !defined(OZAKI_UNFUSE) || !(OZAKI_UNFUSE) || (1 != PB)
#   error OZAKI_LDS needs a fragment interface (OZAKI_LDS_FA_T: AMD_MFMA, int8 NV_MMA), OZAKI_UNFUSE, and PB=1.
# endif
# if (0 != (RTM % NTN)) || (0 != (RTN % NTM))
#   error OZAKI_LDS shares a band evenly: RTM a multiple of NTN, RTN a multiple of NTM.
# endif
/* Loads straight from global into local memory: the wave awaits them instead of a store */
# if !defined(AMD_LDS_DMA)
#   define AMD_LDS_DMA 0
# endif
# if (AMD_LDS_DMA) && ((2 > AMD_MFMA) || !defined(AMD_FRAG) || !(AMD_FRAG))
#   error AMD_LDS_DMA needs fragments of 16 bytes that are contiguous (AMD_MFMA=2, AMD_FRAG).
# endif
/* BK blocks of K per round: a longer round has fewer barriers and gives its loads more time */
# if !defined(OZAKI_LDS_KU)
#   if (AMD_LDS_DMA) && (0 == (KU % 4))
#     define OZAKI_LDS_KU 4
#   elif (0 == (KU % 2))
#     define OZAKI_LDS_KU 2
#   else
#     define OZAKI_LDS_KU 1
#   endif
# endif
# if (0 != (KU % OZAKI_LDS_KU))
#   error OZAKI_LDS_KU must divide KU: K is padded to KU blocks of BK.
# endif
# define OZAKI_LDS_BK (OZAKI_LDS_KU * BK)
# define OZAKI_LDS_NSTEP (OZAKI_LDS_KU * (BK / OZAKI_LDS_KSTEP))
# define OZAKI_LDS_NA (NTM * RTM)
# define OZAKI_LDS_NB (NTN * RTN)
/* A round in bytes: A's fragments, then B's (each type a lane's share of one instruction). */
# define OZAKI_LDS_ASZ (OZAKI_LDS_NSTEP * OZAKI_LDS_NA * SG * (int)sizeof(OZAKI_LDS_FA_T))
# define OZAKI_LDS_ROUND (OZAKI_LDS_ASZ + OZAKI_LDS_NSTEP * OZAKI_LDS_NB * SG * (int)sizeof(OZAKI_LDS_FB_T))
# define OZAKI_LDS_NFA DIVUP(RTM, NTN)
# define OZAKI_LDS_NFB DIVUP(RTN, NTM)
/**
 * Rounds in local memory: beyond two, the loads run further ahead, which only the direct loads
 * can (the wave awaits them itself). Three with direct loads in rounds of two blocks, else two:
 * two rounds of four blocks take the local memory of four rounds of two and beat three of two.
 */
# if !defined(OZAKI_LDS_STAGES)
#   if (AMD_LDS_DMA) && (4 > OZAKI_LDS_KU)
#     define OZAKI_LDS_STAGES 3
#   else
#     define OZAKI_LDS_STAGES 2
#   endif
# endif
# if (2 > OZAKI_LDS_STAGES) || ((2 < OZAKI_LDS_STAGES) && !(AMD_LDS_DMA))
#   error OZAKI_LDS_STAGES is 2, or more with AMD_LDS_DMA.
# endif
# define OZAKI_LDS_SLOT(LS, G) ((LS) + ((G) % OZAKI_LDS_STAGES) * OZAKI_LDS_ROUND)
/* A's and B's fragments of the round in slot LH. */
# define OZAKI_LDS_A(LH) ((local OZAKI_LDS_FA_T*)(LH))
# define OZAKI_LDS_B(LH) ((local OZAKI_LDS_FB_T*)((LH) + OZAKI_LDS_ASZ))
/**
 * K offset T, counted from the start of the current unit, lies DM units ahead at KA (T stays
 * below OZAKI_LDS_STAGES times K_PAD). Selects rather than branches, as everywhere in the loop.
 */
# define OZAKI_LDS_AHEAD(T, K_PAD, DM, KA) \
    do { \
      int j_a_; \
      (DM) = 0; \
      UNROLL_FORCE(OZAKI_LDS_STAGES - 1) for (j_a_ = 1; j_a_ < OZAKI_LDS_STAGES; ++j_a_) { \
        (DM) += ((T) >= j_a_ * (K_PAD)) ? 1 : 0; \
      } \
      (KA) = (T) - (DM) * (K_PAD); \
    } while (0)
/* Entry D of a unit table: indexed by constants only, so the table stays in registers. */
# define OZAKI_LDS_PICK(U, D, R) \
    do { \
      int j_k_; \
      (R) = (U)[0]; \
      UNROLL_FORCE(OZAKI_LDS_STAGES - 1) for (j_k_ = 1; j_k_ < OZAKI_LDS_STAGES; ++j_k_) { \
        (R) = (j_k_ == (D)) ? (U)[j_k_] : (R); \
      } \
    } while (0)
/* The share of the round at T (from the current unit on) into LH; MI and NJ within the tile. */
# define OZAKI_LDS_STAGE_AT(UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, R, KQ, T, LH, FA, FB) \
    do { \
      CONSTANT const char *ua_t_, *ub_t_; \
      int dm_t_, ka_t_; \
      OZAKI_LDS_AHEAD(T, K_PAD, dm_t_, ka_t_); \
      OZAKI_LDS_PICK(UA, dm_t_, ua_t_); \
      OZAKI_LDS_PICK(UB, dm_t_, ub_t_); \
      OZAKI_LDS_STAGE(ua_t_, ub_t_, K_PAD, N_PAD, MI, NJ, TMI, TNI, LANE, R, KQ, ka_t_, LH, FA, FB); \
    } while (0)
/* OZAKI_LDS_STAGE_AT for a round within the current unit (entry 0 of the tables), no picks. */
# define OZAKI_LDS_STAGE_CUR(UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, R, KQ, T, LH, FA, FB) \
    OZAKI_LDS_STAGE((UA)[0], (UB)[0], K_PAD, N_PAD, MI, NJ, TMI, TNI, LANE, R, KQ, T, LH, FA, FB)
# if (2 < OZAKI_LDS_STAGES)
/* The barrier without barrier()'s fence, whose release would await every load, those of the rounds ahead too */
#   define OZAKI_LDS_BARRIER() __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
# else
#   define OZAKI_LDS_BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
# endif
/* This wave's share of the round at KR, from global memory into FA and FB. */
# define OZAKI_LDS_GET(AS, BS, K_PAD, N_PAD, MI, NJ, TMI, TNI, R, KQ, KR, FA, FB) \
    do { \
      int s_g_, i_g_; \
      UNROLL_FORCE(OZAKI_LDS_NSTEP) for (s_g_ = 0; s_g_ < OZAKI_LDS_NSTEP; ++s_g_) { \
        const int k_g_ = (KR) + s_g_ * OZAKI_LDS_KSTEP; \
        UNROLL_FORCE(OZAKI_LDS_NFA) for (i_g_ = 0; i_g_ < OZAKI_LDS_NFA; ++i_g_) { \
          const int rm_g_ = (TNI) + i_g_ * NTN; \
          OZAKI_LDS_GETA(AS, K_PAD, (MI) + rm_g_ * XMX_M, k_g_, R, KQ, (FA)[s_g_ * OZAKI_LDS_NFA + i_g_]); \
        } \
        UNROLL_FORCE(OZAKI_LDS_NFB) for (i_g_ = 0; i_g_ < OZAKI_LDS_NFB; ++i_g_) { \
          const int rn_g_ = (TMI) + i_g_ * NTM; \
          OZAKI_LDS_GETB(BS, N_PAD, K_PAD, (NJ) + rn_g_ * XMX_N, k_g_, R, KQ, (FB)[s_g_ * OZAKI_LDS_NFB + i_g_]); \
        } \
      } \
    } while (0)
/* The same share from FA and FB into the slot LH of local memory. */
# define OZAKI_LDS_PUT(LH, TMI, TNI, LANE, FA, FB) \
    do { \
      local OZAKI_LDS_FA_T* const pa_ = OZAKI_LDS_A(LH); \
      local OZAKI_LDS_FB_T* const pb_ = OZAKI_LDS_B(LH); \
      int s_p_, i_p_; \
      UNROLL_FORCE(OZAKI_LDS_NSTEP) for (s_p_ = 0; s_p_ < OZAKI_LDS_NSTEP; ++s_p_) { \
        UNROLL_FORCE(OZAKI_LDS_NFA) for (i_p_ = 0; i_p_ < OZAKI_LDS_NFA; ++i_p_) { \
          const int rm_p_ = (TNI) + i_p_ * NTN; \
          pa_[((s_p_ * NTM + (TMI)) * RTM + rm_p_) * SG + (LANE)] = (FA)[s_p_ * OZAKI_LDS_NFA + i_p_]; \
        } \
        UNROLL_FORCE(OZAKI_LDS_NFB) for (i_p_ = 0; i_p_ < OZAKI_LDS_NFB; ++i_p_) { \
          const int rn_p_ = (TMI) + i_p_ * NTM; \
          pb_[((s_p_ * NTN + (TNI)) * RTN + rn_p_) * SG + (LANE)] = (FB)[s_p_ * OZAKI_LDS_NFB + i_p_]; \
        } \
      } \
    } while (0)
# if (AMD_LDS_DMA)
/**
 * This wave's share of the round at KR, from global memory straight into the slot LH. A lane's
 * fragment lands at its own slot behind the destination, which must not be a constant address
 * (the compiler fails on it). AMD_LDS_SYNC awaits the loads but those of the rounds ahead (loads
 * return in order): the barrier does not.
 */
#   define AMD_LDS_MOVE(AS, BS, K_PAD, N_PAD, MI, NJ, TMI, TNI, R, KQ, KR, LH) \
      do { \
        local OZAKI_LDS_FA_T* const pa_ = OZAKI_LDS_A(LH); \
        local OZAKI_LDS_FB_T* const pb_ = OZAKI_LDS_B(LH); \
        int s_d_, i_d_; \
        UNROLL_FORCE(OZAKI_LDS_NSTEP) for (s_d_ = 0; s_d_ < OZAKI_LDS_NSTEP; ++s_d_) { \
          const int k_d_ = (KR) + s_d_ * AMD_MM_KSTEP; \
          UNROLL_FORCE(OZAKI_LDS_NFA) for (i_d_ = 0; i_d_ < OZAKI_LDS_NFA; ++i_d_) { \
            const int rm_d_ = (TNI) + i_d_ * NTN; \
            __builtin_amdgcn_global_load_lds((global void*)((CONSTANT const OZAKI_BYTE_T*)(AS) \
              + AMD_MM_IDX_A((MI) + rm_d_ * XMX_M + (R), k_d_, KQ, (K_PAD))), \
              pa_ + ((s_d_ * NTM + (TMI)) * RTM + rm_d_) * SG, 16, 0, 0); \
          } \
          UNROLL_FORCE(OZAKI_LDS_NFB) for (i_d_ = 0; i_d_ < OZAKI_LDS_NFB; ++i_d_) { \
            const int rn_d_ = (TMI) + i_d_ * NTM; \
            __builtin_amdgcn_global_load_lds((global void*)((CONSTANT const OZAKI_BYTE_T*)(BS) \
              + AMD_MM_IDX_B(k_d_, KQ, (NJ) + rn_d_ * XMX_N + (R), N_PAD, K_PAD)), \
              pb_ + ((s_d_ * NTN + (TNI)) * RTN + rn_d_) * SG, 16, 0, 0); \
          } \
        } \
      } while (0)
#   define AMD_LDS_PEND ((OZAKI_LDS_STAGES - 2) * OZAKI_LDS_NSTEP * (OZAKI_LDS_NFA + OZAKI_LDS_NFB))
#   define AMD_LDS_SYNC() __asm__ volatile("s_waitcnt vmcnt(%0)" :: "i"(AMD_LDS_PEND) : "memory")
#   define OZAKI_LDS_FRAGS(FA, FB)
#   define OZAKI_LDS_STAGE(AS, BS, K_PAD, N_PAD, MI, NJ, TMI, TNI, LANE, R, KQ, KR, LH, FA, FB) \
      AMD_LDS_MOVE(AS, BS, K_PAD, N_PAD, MI, NJ, TMI, TNI, R, KQ, KR, LH)
#   define OZAKI_LDS_STORE(LH, TMI, TNI, LANE, FA, FB) AMD_LDS_SYNC()
# else
#   define OZAKI_LDS_FRAGS(FA, FB) \
      OZAKI_LDS_FA_T FA[OZAKI_LDS_NSTEP * OZAKI_LDS_NFA]; \
      OZAKI_LDS_FB_T FB[OZAKI_LDS_NSTEP * OZAKI_LDS_NFB]
#   define OZAKI_LDS_STAGE(AS, BS, K_PAD, N_PAD, MI, NJ, TMI, TNI, LANE, R, KQ, KR, LH, FA, FB) \
      OZAKI_LDS_GET(AS, BS, K_PAD, N_PAD, MI, NJ, TMI, TNI, R, KQ, KR, FA, FB)
#   define OZAKI_LDS_STORE(LH, TMI, TNI, LANE, FA, FB) OZAKI_LDS_PUT(LH, TMI, TNI, LANE, FA, FB)
# endif
/**
 * Order of a round's instructions: AMD_LDS_SCHED=1 (default with direct loads) issues the loads, the first step's
 * reads, then every later step's reads one by one between the matrix instructions of the step before; =2 also
 * places the loads between them; AMD_LDS_IGLP=N leaves the order to the compiler's strategy N.
 */
# if !defined(AMD_LDS_SCHED)
#   define AMD_LDS_SCHED AMD_LDS_DMA
# endif
# define AMD_LDS_NREAD (RTM + RTN)
# define AMD_LDS_NMM (RTM * RTN)
# define AMD_LDS_NLOAD (OZAKI_LDS_NSTEP * (OZAKI_LDS_NFA + OZAKI_LDS_NFB))
# if defined(AMD_LDS_IGLP)
#   define AMD_LDS_ORDER() __builtin_amdgcn_iglp_opt(AMD_LDS_IGLP)
# elif (AMD_LDS_SCHED)
#   define AMD_LDS_ORDER() \
      do { \
        int s_o_, i_o_; \
        if (1 == (AMD_LDS_SCHED)) __builtin_amdgcn_sched_group_barrier(0x020, AMD_LDS_NLOAD, 0); \
        __builtin_amdgcn_sched_group_barrier(0x100, AMD_LDS_NREAD, 0); \
        UNROLL_FORCE(OZAKI_LDS_NSTEP) for (s_o_ = 0; s_o_ < (OZAKI_LDS_NSTEP - 1); ++s_o_) { \
          UNROLL_FORCE(AMD_LDS_NREAD) for (i_o_ = 0; i_o_ < AMD_LDS_NREAD; ++i_o_) { \
            __builtin_amdgcn_sched_group_barrier(0x008, AMD_LDS_NMM / AMD_LDS_NREAD, 0); \
            __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); \
            if (2 == (AMD_LDS_SCHED) && (s_o_ * AMD_LDS_NREAD + i_o_) < AMD_LDS_NLOAD) { \
              __builtin_amdgcn_sched_group_barrier(0x020, 1, 0); \
            } \
          } \
          if (0 != (AMD_LDS_NMM % AMD_LDS_NREAD)) { \
            __builtin_amdgcn_sched_group_barrier(0x008, AMD_LDS_NMM % AMD_LDS_NREAD, 0); \
          } \
        } \
        if (2 == (AMD_LDS_SCHED) && (OZAKI_LDS_NSTEP - 1) * AMD_LDS_NREAD < AMD_LDS_NLOAD) { \
          __builtin_amdgcn_sched_group_barrier(0x020, AMD_LDS_NLOAD - (OZAKI_LDS_NSTEP - 1) * AMD_LDS_NREAD, 0); \
        } \
        __builtin_amdgcn_sched_group_barrier(0x008, AMD_LDS_NMM, 0); \
      } while (0)
# else
#   define AMD_LDS_ORDER()
# endif
/* The first OZAKI_LDS_STAGES - 1 rounds from the current unit on, the first in local memory. */
# define OZAKI_LDS_PRIME(UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, LS, G) \
    do { \
      const int r_p_ = OZAKI_LDS_ROW(LANE), kq_p_ = OZAKI_LDS_KQ(LANE); \
      OZAKI_LDS_FRAGS(fa_p_, fb_p_); \
      int st_p_; \
      UNROLL_FORCE(OZAKI_LDS_STAGES - 1) for (st_p_ = 0; st_p_ < OZAKI_LDS_STAGES - 1; ++st_p_) { \
        OZAKI_LDS_STAGE_AT(UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, r_p_, kq_p_, st_p_ * OZAKI_LDS_BK, \
          OZAKI_LDS_SLOT(LS, (G) + st_p_), fa_p_, fb_p_); \
      } \
      OZAKI_LDS_STORE(OZAKI_LDS_SLOT(LS, G), TMI, TNI, LANE, fa_p_, fb_p_); \
      OZAKI_LDS_BARRIER(); \
    } while (0)
/* Step S's fragments of the round at LA and LB into A and B (RTM and RTN of them). */
# define OZAKI_LDS_READ(LA, LB, S, TMI, TNI, LANE, A, B) \
    do { \
      int rm_r_, rn_r_; \
      UNROLL_FORCE(RTM) for (rm_r_ = 0; rm_r_ < RTM; ++rm_r_) { \
        (A)[rm_r_] = (LA)[(((S) * NTM + (TMI)) * RTM + rm_r_) * SG + (LANE)]; \
      } \
      UNROLL_FORCE(RTN) for (rn_r_ = 0; rn_r_ < RTN; ++rn_r_) { \
        (B)[rn_r_] = (LB)[(((S) * NTN + (TNI)) * RTN + rn_r_) * SG + (LANE)]; \
      } \
    } while (0)
/* The register tile's matrix instructions on A and B. */
# define OZAKI_LDS_MMA(A, B, ACC) \
    do { \
      int rm_m_, rn_m_; \
      UNROLL_FORCE(RTM) for (rm_m_ = 0; rm_m_ < RTM; ++rm_m_) { \
        UNROLL_FORCE(RTN) for (rn_m_ = 0; rn_m_ < RTN; ++rn_m_) { \
          OZAKI_LDS_ONE((A)[rm_m_], (B)[rn_m_], (ACC)[rm_m_ * RTN + rn_m_]); \
        } \
      } \
    } while (0)
# if !defined(AMD_LDS_PINGPONG)
#   define AMD_LDS_PINGPONG 0
# endif
# if !(AMD_LDS_PINGPONG)
/**
 * A round at KR. Its share OZAKI_LDS_STAGES - 1 rounds ahead is staged (STAGE) before the matrix
 * instructions and in local memory after them (OZAKI_LDS_STORE).
 */
#   define OZAKI_LDS_KROUND(STAGE, UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, R, KQ, KR, ACC, LS, G, FA, FB) \
      do { \
        local OZAKI_LDS_FA_T* const la_ = OZAKI_LDS_A(OZAKI_LDS_SLOT(LS, G)); \
        local OZAKI_LDS_FB_T* const lb_ = OZAKI_LDS_B(OZAKI_LDS_SLOT(LS, G)); \
        int s_l_; \
        STAGE(UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, R, KQ, (KR) + (OZAKI_LDS_STAGES - 1) * OZAKI_LDS_BK, \
          OZAKI_LDS_SLOT(LS, (G) + OZAKI_LDS_STAGES - 1), FA, FB); \
        UNROLL_FORCE(OZAKI_LDS_NSTEP) for (s_l_ = 0; s_l_ < OZAKI_LDS_NSTEP; ++s_l_) { \
          OZAKI_LDS_FA_T a_l_[RTM]; \
          OZAKI_LDS_FB_T b_l_[RTN]; \
          OZAKI_LDS_READ(la_, lb_, s_l_, TMI, TNI, LANE, a_l_, b_l_); \
          OZAKI_LDS_MMA(a_l_, b_l_, ACC); \
        } \
        AMD_LDS_ORDER(); \
        OZAKI_LDS_STORE(OZAKI_LDS_SLOT(LS, (G) + OZAKI_LDS_STAGES - 1), TMI, TNI, LANE, FA, FB); \
        OZAKI_LDS_BARRIER(); \
        ++(G); \
      } while (0)
#   define OZAKI_LDS_PP_ENTER(SGI)
#   define OZAKI_LDS_PP_LEAVE(SGI)
# else
#   if !(AMD_LDS_DMA) || (0 != (NTM * NTN) % 2)
#     error AMD_LDS_PINGPONG needs AMD_LDS_DMA and an even number of waves.
#   endif
/**
 * Ping-pong: a round is two phases, each closed by a barrier. In the first a wave stages its
 * share of a later round, reads the whole round into registers, and awaits its loads of the
 * next round; in the second it runs the matrix instructions at raised priority. The second
 * half of the waves runs one phase behind the first (OZAKI_LDS_PP_ENTER and OZAKI_LDS_PP_LEAVE),
 * so where a SIMD holds a wave of each half, one wave's matrix instructions overlap the
 * other's loads, reads and barrier. A round is complete before either half reads it, and read
 * by both before it is overwritten, with a barrier between each.
 */
#   define AMD_LDS_PHASE() \
      do { \
        __builtin_amdgcn_sched_barrier(0); \
        OZAKI_LDS_BARRIER(); \
        __builtin_amdgcn_sched_barrier(0); \
      } while (0)
#   define OZAKI_LDS_KROUND(STAGE, UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, R, KQ, KR, ACC, LS, G, FA, FB) \
      do { \
        local OZAKI_LDS_FA_T* const la_ = OZAKI_LDS_A(OZAKI_LDS_SLOT(LS, G)); \
        local OZAKI_LDS_FB_T* const lb_ = OZAKI_LDS_B(OZAKI_LDS_SLOT(LS, G)); \
        OZAKI_LDS_FA_T a_l_[OZAKI_LDS_NSTEP * RTM]; \
        OZAKI_LDS_FB_T b_l_[OZAKI_LDS_NSTEP * RTN]; \
        int s_l_; \
        STAGE(UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, R, KQ, (KR) + (OZAKI_LDS_STAGES - 1) * OZAKI_LDS_BK, \
          OZAKI_LDS_SLOT(LS, (G) + OZAKI_LDS_STAGES - 1), FA, FB); \
        UNROLL_FORCE(OZAKI_LDS_NSTEP) for (s_l_ = 0; s_l_ < OZAKI_LDS_NSTEP; ++s_l_) { \
          OZAKI_LDS_READ(la_, lb_, s_l_, TMI, TNI, LANE, a_l_ + s_l_ * RTM, b_l_ + s_l_ * RTN); \
        } \
        AMD_LDS_SYNC(); \
        AMD_LDS_PHASE(); \
        __builtin_amdgcn_s_setprio(1); \
        __builtin_amdgcn_sched_barrier(0); \
        UNROLL_FORCE(OZAKI_LDS_NSTEP) for (s_l_ = 0; s_l_ < OZAKI_LDS_NSTEP; ++s_l_) { \
          OZAKI_LDS_MMA(a_l_ + s_l_ * RTM, b_l_ + s_l_ * RTN, ACC); \
        } \
        __builtin_amdgcn_sched_barrier(0); \
        __builtin_amdgcn_s_setprio(0); \
        AMD_LDS_PHASE(); \
        ++(G); \
      } while (0)
#   define OZAKI_LDS_PP_ENTER(SGI) if ((NTM * NTN) / 2 <= (SGI)) OZAKI_LDS_BARRIER()
#   define OZAKI_LDS_PP_LEAVE(SGI) if ((NTM * NTN) / 2 > (SGI)) OZAKI_LDS_BARRIER()
# endif
/**
 * The rounds of the current unit. Those staging within it take its pointers; the last
 * OZAKI_LDS_STAGES - 1 stage the units after it. Two loops rather than a select per round, with
 * direct loads only: where the share passes through registers, the hoisted addresses spill.
 */
# if (AMD_LDS_DMA)
#   define OZAKI_LDS_KMAIN(K_PAD) MAX((K_PAD) - (OZAKI_LDS_STAGES - 1) * OZAKI_LDS_BK, 0)
# else
#   define OZAKI_LDS_KMAIN(K_PAD) 0
# endif
# define OZAKI_LDS_KLOOP(UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, ACC, LS, G) \
    do { \
      const int r_l_ = OZAKI_LDS_ROW(LANE), kq_l_ = OZAKI_LDS_KQ(LANE); \
      const int km_l_ = OZAKI_LDS_KMAIN(K_PAD); \
      OZAKI_LDS_FRAGS(fa_l_, fb_l_); \
      int kr_l_; \
      for (kr_l_ = 0; kr_l_ < km_l_; kr_l_ += OZAKI_LDS_BK) { \
        OZAKI_LDS_KROUND(OZAKI_LDS_STAGE_CUR, UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, r_l_, kq_l_, kr_l_, \
          ACC, LS, G, fa_l_, fb_l_); \
      } \
      for (; kr_l_ < (K_PAD); kr_l_ += OZAKI_LDS_BK) { \
        OZAKI_LDS_KROUND(OZAKI_LDS_STAGE_AT, UA, UB, MI, NJ, K_PAD, N_PAD, TMI, TNI, LANE, r_l_, kq_l_, kr_l_, \
          ACC, LS, G, fa_l_, fb_l_); \
      } \
    } while (0)
/**
 * The tables for unit U and the OZAKI_LDS_STAGES - 1 units after it (NGRP apart, NUNIT in all,
 * the tile fastest); past the last unit an entry repeats the one before (staged, never read).
 * PU, IB and JB receive the modulus and the tile of unit U. A tile's rows and columns start at
 * whole blocks of the layout, hence the tile is an offset of the pointers rather than a table.
 */
# define OZAKI_CRT_UNITS(U, NGRP, NUNIT, PU, IB, JB) \
    do { \
      const int ntl_u_ = OZAKI_TILES_M(M) * OZAKI_TILES_N(N); \
      int d_u_, v_u_ = (U); \
      UNROLL_FORCE(OZAKI_LDS_STAGES) for (d_u_ = 0; d_u_ < OZAKI_LDS_STAGES; ++d_u_) { \
        int p_u_, ib_u_, jb_u_; \
        v_u_ = (0 == d_u_ || (NUNIT) <= v_u_ + (NGRP)) ? v_u_ : (v_u_ + (NGRP)); \
        p_u_ = v_u_ / ntl_u_; \
        OZAKI_TILE_IDX(v_u_ - p_u_ * ntl_u_, M, N, ib_u_, jb_u_); \
        lds_ua[d_u_] = as + (long)p_u_ * a_plane + OZAKI_LDS_AOFF(ib_u_ * BM, K_pad); \
        lds_ub[d_u_] = bs + (long)p_u_ * b_plane + OZAKI_LDS_BOFF(jb_u_ * BN, N_pad, K_pad); \
        if (0 == d_u_) { (PU) = p_u_; (IB) = ib_u_; (JB) = jb_u_; } \
      } \
    } while (0)
# define OZAKI_CRT_KLOOP_PRIME() \
    OZAKI_LDS_PRIME(lds_ua, lds_ub, lds_mi, lds_nj, K_pad, N_pad, tile_m, tile_n, sg_lid, lds_ls, lds_lg)
# define OZAKI_CRT_KLOOP_RUN(ACC, PIDX) \
    OZAKI_LDS_KLOOP(lds_ua, lds_ub, lds_mi, lds_nj, K_pad, N_pad, tile_m, tile_n, sg_lid, ACC, lds_ls, lds_lg)
#else
/**
 * The same in-place fold the warp-group path needs, and simpler here: mma.sync is
 * synchronous, so there is nothing in flight to wait for and no fence to re-establish -
 * the accumulators are plain registers between two instructions. An integer accumulator
 * still never reaches the cadence, so the counter and the test fold away.
 */
# if defined(OZAKI_BF16) && (OZAKI_BF16)
#   if !defined(OZAKI_ACC_NKSTEP)
#     define OZAKI_ACC_NKSTEP ((OZAKI_ACC_KFOLD) < (KU * BK) ? 1 : (OZAKI_ACC_KFOLD) / (KU * BK))
#   endif
#   if (0 == (OZAKI_ACC_NKSTEP)) || ((OZAKI_ACC_KMAX) < (KU * BK))
#     error one K-loop step overruns the accumulator; lower KU.
#   endif
#   define OZAKI_MMA_ACC_FOLD(ACC, PIDX_BASE) \
      do { \
        SINT bf_; \
        UNROLL_FORCE(PB) for (bf_ = 0; bf_ < PB; ++bf_) { \
          if ((PIDX_BASE) + bf_ < NMODULI) { \
            int rf_; \
            OZAKI_ACC_FOLD_DECL((PIDX_BASE) + bf_); \
            UNROLL_FORCE(RTM * RTN) for (rf_ = 0; rf_ < RTM * RTN; ++rf_) { \
              OZAKI_ACC_UNION(df_); \
              int mf_; \
              df_.v_ = (ACC)[bf_ * RTM * RTN + rf_]; \
              UNROLL_FORCE(XMX_FRAG) for (mf_ = 0; mf_ < XMX_FRAG; ++mf_) { \
                OZAKI_ACC_FOLD_ELEM(df_.a_[mf_]); \
              } \
              (ACC)[bf_ * RTM * RTN + rf_] = df_.v_; \
            } \
          } \
        } \
      } while (0)
#   define OZAKI_MMA_ACC_KEEP(ACC, PIDX, CNT) \
      do { \
        if ((OZAKI_ACC_NKSTEP) <= ++(CNT)) { \
          OZAKI_MMA_ACC_FOLD(ACC, PIDX); \
          (CNT) = 0; \
        } \
      } while (0)
# else
#   define OZAKI_MMA_ACC_KEEP(ACC, PIDX, CNT) ((void)(CNT))
# endif
# define OZAKI_CRT_KLOOP_RUN(ACC, PIDX) \
    do { \
      int kr_, nk_ = 0; \
      for (kr_ = 0; kr_ < K_pad; kr_ += KU * BK) { \
        int kur_; \
        UNROLL_FORCE(KU) for (kur_ = 0; kur_ < KU; ++kur_) \
        { \
          OZAKI_CRT_KSTEP(as, bs, a_plane, b_plane, K_pad, N_pad, M, mi_base, nj_base, kr_ + kur_ * BK, PIDX, ACC); \
        } \
        OZAKI_MMA_ACC_KEEP(OZAKI_ACC_FRAGS(ACC), PIDX, nk_); \
      } \
    } while (0)
#endif

/**
 * Accumulator storage. The wgmma path needs the same registers addressable both
 * as a flat int array (the instruction takes one register vector) and as XMX_FRAG
 * fragments (what the epilogue consumes); a union provides that at no cost.
 */
#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA)
# define OZAKI_ACC_DECL(NAME) \
  union { \
    OZAKI_ACC_T v_[PB * RTM * RTN]; \
    int s_[PB * RTM * RTN * XMX_FRAG]; \
  } NAME
# define OZAKI_ACC_FRAGS(NAME) ((NAME).v_)
# define OZAKI_ACC_ZERO_ALL(NAME) \
  do { \
    int az_; \
    UNROLL_FORCE(PB * RTM * RTN * XMX_FRAG) \
    for (az_ = 0; az_ < PB * RTM * RTN * XMX_FRAG; ++az_) { \
      (NAME).s_[az_] = 0; \
    } \
  } while (0)
#else
# define OZAKI_ACC_DECL(NAME) OZAKI_ACC_T NAME[PB * RTM * RTN]
# define OZAKI_ACC_FRAGS(NAME) (NAME)
# define OZAKI_ACC_ZERO_ALL(NAME) \
  do { \
    int az_; \
    UNROLL_FORCE(PB * RTM * RTN) \
    for (az_ = 0; az_ < PB * RTM * RTN; ++az_) { \
      (NAME)[az_] = OZAKI_ACC_ZERO; \
    } \
  } while (0)
#endif

/**
 * One modulus batch of the fused kernel: the K-loop, then the mod-reduce into
 * RESIDUES (see OZAKI_CRT_REDUCE_BATCH for LO/NRES). With KGROUPS the reduction
 * also fires every KGROUPS steps, which is what keeps a long K inside int32.
 */
#if KGROUPS > 0
# define OZAKI_CRT_KLOOP_REDUCE(ACC, PIDX, LO, NRES, RESIDUES) \
    do { \
      int k_, steps_ = 0; \
      for (k_ = 0; k_ < K_pad; k_ += KU * BK) { \
        int ku_; \
        UNROLL_FORCE(KU) for (ku_ = 0; ku_ < KU; ++ku_) \
        { \
          OZAKI_CRT_KSTEP(as, bs, a_plane, b_plane, K_pad, N_pad, M, mi_base, nj_base, k_ + ku_ * BK, PIDX, \
            OZAKI_ACC_FRAGS(ACC)); \
        } \
        steps_ += KU; \
        if (steps_ >= KGROUPS) { \
          OZAKI_CRT_REDUCE_BATCH(OZAKI_ACC_FRAGS(ACC), PIDX, LO, NRES, RESIDUES, 1); \
          steps_ = 0; \
        } \
      } \
      if (0 != steps_) { \
        OZAKI_CRT_REDUCE_BATCH(OZAKI_ACC_FRAGS(ACC), PIDX, LO, NRES, RESIDUES, 0); \
      } \
    } while (0)
#else
# define OZAKI_CRT_KLOOP_REDUCE(ACC, PIDX, LO, NRES, RESIDUES) \
    do { \
      OZAKI_CRT_KLOOP_RUN(ACC, PIDX); \
      OZAKI_CRT_REDUCE_BATCH(OZAKI_ACC_FRAGS(ACC), PIDX, LO, NRES, RESIDUES, 0); \
    } while (0)
#endif

/* Fractional part of the sum over COUNT moduli from LO with residues R, as the double-double (FRH, FRL). */
#define OZAKI_FRAC_SUM(R, LO, COUNT, FRH, FRL) \
  do { \
    double sl_[OZ2G_FRAC_L], fh_ = 0.0, fl_ = 0.0, e_, s_; \
    SINT li_, l_; \
    UNROLL_FORCE(OZ2G_FRAC_L) for (l_ = 0; l_ < OZ2G_FRAC_L; ++l_) sl_[l_] = 0.0; \
    UNROLL_FORCE(COUNT) for (li_ = 0; li_ < (COUNT); ++li_) { \
      const int p_ = (LO) + (int)li_; \
      if (p_ < NMODULI) { \
        const uint a_ = oz2g_mod((R)[li_] * oz2g_frac_k[p_], p_); \
        UNROLL_FORCE(OZ2G_FRAC_L) for (l_ = 0; l_ < OZ2G_FRAC_L; ++l_) { \
          sl_[l_] += (double)(a_ * (uint)oz2g_frac_climb[p_][l_]); \
        } \
      } \
    } \
    UNROLL_FORCE(OZ2G_FRAC_L) for (l_ = 0; l_ < OZ2G_FRAC_L; ++l_) { \
      const double term_ = sl_[l_] * EXP2I(-8 * (l_ + 1)); \
      s_ = oz2g_two_sum(fh_, term_, &e_); \
      fh_ = oz2g_two_sum(s_, e_ + fl_, &e_); \
      fl_ = e_; \
    } \
    s_ = floor(fh_); \
    (FRH) = oz2g_two_sum(fh_, -s_, &e_); \
    (FRL) = e_ + fl_; \
    s_ = oz2g_two_sum((FRH), (FRL), &e_); \
    (FRH) = s_; \
    (FRL) = e_; \
  } while (0)

/**
 * Garner chain: mixed-radix digits V from N residues R at index offset OFF. The
 * flat, leaf and level-2 chains differ only in the modulus table, the reduction
 * of a digit (of the modulus it came from) to the current modulus and the product
 * reduction, which the hooks supply (OZ2G_FLAT_*, OZ2G_L2_*). The difference wraps
 * below zero and takes the modulus back by a minimum, which is exact while twice
 * the modulus fits uint, and which no comparison feeds.
 */
#define OZAKI_GARNER_CHAIN(R, V, N, OFF, MODULUS, REDUCE_DIGIT, REDUCE_PROD, INV) \
  do { \
    SINT i_, j_; \
    for (i_ = 0; i_ < (SINT)(N); ++i_) { \
      uint u_ = (R)[i_]; \
      const uint m_ = MODULUS((OFF) + i_); \
      for (j_ = 0; j_ < i_; ++j_) { \
        uint vj_ = (V)[j_]; \
        REDUCE_DIGIT(vj_, m_, (OFF) + i_, (OFF) + j_); \
        { \
          const uint t_ = u_ - vj_; \
          u_ = REDUCE_PROD(min(t_, t_ + m_), INV((OFF) + j_, (OFF) + i_), (OFF) + i_); \
        } \
      } \
      (V)[i_] = u_; \
    } \
  } while (0)

/**
 * Sign from the top digit, then two's complement with the +1 carry propagated in
 * integer space: added after the float conversion it would be inexact beyond
 * 2^MANT_BITS, so Horner already yields |x|. The carry runs through every digit
 * rather than stopping where it is absorbed: a digit that reaches its modulus
 * wraps to zero by a minimum, and the carry is what the wrap took, capped at one.
 */
#define OZAKI_GARNER_SIGN(V, N, MODULUS, IS_NEG) \
  do { \
    SINT i_; \
    uint c_; \
    (IS_NEG) = ((V)[(N) - 1] >= ((uint)MODULUS((N) - 1) + 1u) / 2u) ? 1 : 0; \
    c_ = (uint)(IS_NEG); \
    UNROLL_FORCE(N) for (i_ = 0; i_ < (N); ++i_) \
    { \
      const uint m_ = (uint)MODULUS(i_); \
      const uint t_ = ((0 != (IS_NEG)) ? (m_ - 1u - (V)[i_]) : (V)[i_]) + c_; \
      (V)[i_] = min(t_, t_ - m_); \
      c_ = min(t_ - (V)[i_], 1u); \
    } \
  } while (0)

/* Horner over N mixed-radix digits D, GROUP moduli at a time in ulong, into the real_t RESULT. */
#define OZAKI_HORNER(D, N, GROUP, MODULUS, RESULT) \
  do { \
    const int ngroups_ = ((N) + (GROUP) - 1) / (GROUP); \
    int g_, i_; \
    { \
      const int lo_ = (ngroups_ - 1) * (GROUP); \
      ulong r_ = (ulong)(D)[(N) - 1]; \
      for (i_ = (N) - 2; i_ >= lo_; --i_) r_ = r_ * (ulong)MODULUS(i_) + (ulong)(D)[i_]; \
      (RESULT) = (real_t)r_; \
    } \
    for (g_ = ngroups_ - 2; g_ >= 0; --g_) { \
      const int lo_ = g_ * (GROUP), hi_ = lo_ + (GROUP) - 1; \
      ulong gval_ = (ulong)(D)[hi_], gprod_ = 1; \
      for (i_ = lo_; i_ <= hi_; ++i_) gprod_ *= (ulong)MODULUS(i_); \
      for (i_ = hi_ - 1; i_ >= lo_; --i_) gval_ = gval_ * (ulong)MODULUS(i_) + (ulong)(D)[i_]; \
      (RESULT) = (RESULT) * (real_t)gprod_ + (real_t)gval_; \
    } \
  } while (0)

#define OZ2G_FLAT_MOD(I) oz2g_moduli[(I)]
#define OZ2G_FLAT_DIGIT(V, M, I, J) \
  do { \
    (V) = min((V), (V) - (M)); \
    (V) = min((V), (V) - (M)); \
  } while (0)
#define OZ2G_FLAT_PROD(D, INV, I) oz2g_mod((D) * (INV), (I))
#define OZ2G_FLAT_INV(J, I) oz2g_garner_inv[(J)][(I)]

#define OZ2G_L2_MOD(I) oz2g_hier_gprod[(I)]
/* A digit below twice the current group product needs one subtraction, else a reduction (no branch on V). */
#define OZ2G_L2_DIGIT(V, M, I, J) \
  do { \
    if ((ulong)oz2g_hier_gprod[(J)] <= 2ul * (ulong)(M)) (V) = min((V), (V) - (M)); \
    else (V) = oz2g_mod_l2((ulong)(V), (I)); \
  } while (0)
#define OZ2G_L2_PROD(D, INV, I) oz2g_mod_l2((ulong)(D) * (ulong)(INV), (I))
#define OZ2G_L2_INV(J, I) oz2g_hier_l2inv[(J) * HIER_NGROUPS + (I)]

/* The mask reduces by the power-of-two modulus at POW2_PIDX, 2^OZAKI_MBITS. */
#define OZ2G_BARRETT_SHIFT 32
#define OZ2G_POW2_MASK ((1u << OZAKI_MBITS) - 1u)
#define OZ2G_POW2_MASK64 ((1ul << OZAKI_MBITS) - 1ul)


/* Statistics of one vector for the accuracy certificate (see OZAKI_GRADE_NT). */
typedef struct oz2g_grade_t {
  ulong s;
  uint nz, c[OZAKI_GRADE_NT];
} oz2g_grade_t;


/**
 * CRT moduli, Barrett constants, pow32_mod, and Garner inverse table. Snake-draft interleaving
 * balances the HIER group products; the power-of-two modulus sits at POW2_PIDX (last in group
 * 0) for the bitmask fast path.
 *
 * ONE table, whatever the representation: 20 pairwise coprime integers <= 256, with 256=2^8,
 * 243=3^5 and 169=13^2 the prime powers among them. Safe K without KGROUPS is ~33K (255^2 * 32
 * per DPAS step). Symmetric residues sign these same moduli rather than moving to smaller ones:
 * signing the larger moduli carries the same bit budget in three fewer of them.
 *
 * The host keeps its own copy and derives the truncation, POW2_PIDX and the reconstruction
 * tables from it, so the two must agree and nothing checks that they do. The entries are 32
 * bits wide, so that a uniform index reads them by a scalar load: a 16-bit load goes through
 * the vector path, and awaiting it awaits every load staged before it.
 *
 * OZAKI_MBITS=9 selects the other table: 15 pairwise coprime integers <= 512 in descending
 * order but for 512=2^9, which closes group 0 of three; 507=3*13^2 is the prime power among
 * the composites (511, 505, 493, 473). Three of 9 bits fit a group product where four of 8
 * bits do, and no order of them comes near 31 bits, so nothing is there to balance.
 */
#if (8 < OZAKI_MBITS)
constant uint oz2g_moduli[] = {511, 509, 512, 507, 505, 503, 499, 493, 491, 487, 479, 473, 467, 463, 461};
/* Their reciprocals in fp32, rounded to nearest (OZAKI_ACC_FOLD_ELEM). */
constant float oz2g_finv[] = {
  0.00195694715f, 0.00196463661f, 0.001953125f, 0.00197238661f, 0.00198019808f,
  0.00198807148f, 0.00200400804f, 0.00202839752f, 0.00203665998f, 0.00205338816f,
  0.00208768272f, 0.00211416488f, 0.0021413276f, 0.00215982716f, 0.00216919743f
};

constant uint oz2g_barrett_inv[] = {8405024, 8438049, 8388608, 8471335, 8504885, 8538702, 8607148, 8711901, 8747387, 8819234,
  8966528, 9080269, 9196932, 9276387, 9316631};

constant ushort oz2g_pow32_mod[] = {32, 355, 0, 451, 371, 190, 444, 103, 279, 338, 384, 59, 52, 115, 405};

constant uint oz2g_garner_inv[][OZ2G_NMODULI_MAX] = {
  /* m 0=511 */ {0, 255, 511, 127, 421, 63, 208, 137, 221, 345, 15, 361, 138, 164, 83},
  /* m 1=509 */ {0, 0, 341, 254, 379, 84, 50, 339, 191, 155, 16, 92, 278, 151, 413},
  /* m 2=512 */ {0, 0, 0, 203, 433, 56, 192, 26, 304, 39, 450, 376, 384, 189, 226},
  /* m 3=507 */ {0, 0, 0, 0, 253, 126, 312, 317, 399, 414, 154, 320, 432, 221, 451},
  /* m 4=505 */ {0, 0, 0, 0, 0, 252, 416, 452, 456, 460, 129, 340, 381, 452, 241},
  /* m 5=503 */ {0, 0, 0, 0, 0, 0, 125, 148, 41, 274, 20, 205, 13, 382, 11},
  /* m 6=499 */ {0, 0, 0, 0, 0, 0, 0, 411, 307, 203, 24, 91, 73, 373, 182},
  /* m 7=493 */ {0, 0, 0, 0, 0, 0, 0, 0, 246, 406, 308, 71, 18, 355, 389},
  /* m 8=491 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 122, 40, 184, 253, 215, 292},
  /* m 9=487 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 60, 169, 397, 328, 266},
  /* m10=479 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 79, 39, 29, 333},
  /* m11=473 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 78, 139, 269},
  /* m12=467 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 116, 77},
  /* m13=463 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 231},
  /* m14=461 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
#else
constant uint oz2g_moduli[] = {211, 199, 163, 256, 251, 223, 197, 167, 243, 227, 193, 169, 241, 229, 191, 173, 239, 233, 181, 179};
#if defined(OZAKI_BF16) && (OZAKI_BF16)
/* Their reciprocals in fp32, rounded to nearest (OZAKI_ACC_FOLD_ELEM). */
constant float oz2g_finv[] = {
  0.00473933667f, 0.00502512557f, 0.00613496918f, 0.00390625f, 0.00398406386f,
  0.00448430516f, 0.00507614203f, 0.00598802418f, 0.00411522621f, 0.00440528616f,
  0.00518134702f, 0.00591715984f, 0.00414937781f, 0.0043668123f, 0.00523560215f,
  0.00578034669f, 0.00418410031f, 0.00429184549f, 0.00552486209f, 0.00558659201f
};
#endif

constant uint oz2g_barrett_inv[] = {20355295, 21582750, 26349492, 16777216, 17111423, 19259943, 21801864, 25718367, 17674762, 18920560,
  22253716, 25414007, 17821441, 18755315, 22486739, 24826400, 17970574, 18433336, 23729101, 23994230};

constant ushort oz2g_pow32_mod[] = {51, 46, 100, 0, 123, 7, 88, 7, 130, 176, 108, 113, 15, 161, 147, 96, 110, 8, 15, 126};

constant uint oz2g_garner_inv[][OZ2G_NMODULI_MAX] = {
  /* m 0=211 */ {0, 83, 17, 91, 69, 130, 183, 19, 205, 156, 118, 165, 8, 89, 86, 41, 128, 180, 175, 28},
  /* m 1=199 */ {0, 0, 77, 247, 111, 65, 99, 47, 127, 154, 161, 62, 109, 145, 24, 20, 233, 185, 171, 9},
  /* m 2=163 */ {0, 0, 0, 11, 77, 26, 168, 125, 82, 39, 45, 28, 207, 170, 75, 121, 22, 223, 10, 123},
  /* m 3=256 */ {0, 0, 0, 0, 201, 196, 187, 152, 187, 47, 144, 68, 225, 17, 144, 148, 225, 152, 70, 93},
  /* m 4=251 */ {0, 0, 0, 0, 0, 8, 135, 2, 152, 123, 10, 101, 217, 177, 156, 122, 20, 13, 75, 92},
  /* m 5=223 */ {0, 0, 0, 0, 0, 0, 144, 3, 85, 170, 148, 72, 174, 38, 6, 45, 224, 163, 125, 118},
  /* m 6=197 */ {0, 0, 0, 0, 0, 0, 0, 39, 206, 174, 145, 163, 115, 93, 32, 137, 165, 110, 34, 10},
  /* m 7=167 */ {0, 0, 0, 0, 0, 0, 0, 0, 227, 87, 141, 84, 127, 48, 183, 144, 156, 60, 168, 164},
  /* m 8=243 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 71, 166, 16, 121, 180, 180, 131, 60, 70, 73, 14},
  /* m 9=227 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 176, 102, 86, 114, 69, 157, 219, 194, 122, 138},
  /* m10=193 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 162, 5, 159, 96, 26, 213, 99, 166, 64},
  /* m11=169 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 164, 187, 26, 43, 99, 91, 15, 161},
  /* m12=241 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 210, 149, 28, 120, 204, 178, 26},
  /* m13=229 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 186, 34, 215, 58, 132, 111},
  /* m14=191 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 125, 234, 61, 163, 15},
  /* m15=173 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 105, 66, 113, 149},
  /* m16=239 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 39, 103, 3},
  /* m17=233 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 94, 63},
  /* m18=181 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 90},
  /* m19=179 */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
#endif /* OZAKI_MBITS */


/**
 * Barrett modular reduction by the modulus m and its constant inv, for a run of values
 * that share a modulus whose index is only known at runtime: the caller reads the tables
 * once, and no branch singles out the power-of-two modulus (its constant reduces it
 * exactly as well). With oz2g_mod, every value of such a run pays the branch and a load.
 */
inline uint oz2g_mod_mi(uint x, uint m, uint inv)
{
  const uint q = (uint)(((ulong)x * inv) >> OZ2G_BARRETT_SHIFT);
  const uint r = x - q * m;
  return min(r, r - m);
}


/**
 * Barrett modular reduction: x mod oz2g_moduli[pidx]. POW2_PIDX is the power-of-two
 * modulus, 256 = 2^8, which reduces by a bitmask instead.
 */
inline uint oz2g_mod(uint x, SINT pidx)
{
  uint result;
  if (POW2_PIDX == pidx) result = x & OZ2G_POW2_MASK;
  else result = oz2g_mod_mi(x, oz2g_moduli[pidx], oz2g_barrett_inv[pidx]);
  return result;
}


/**
 * x = hi * 2^32 + lo, each part reduced by 32-bit Barrett: no 64-bit division for the aligned
 * mantissa (53 bits in fp64, 24 in fp32)
 */
inline uint oz2g_mod64(ulong x, SINT pidx)
{
  uint result;
  if (POW2_PIDX == pidx) result = (uint)(x & OZ2G_POW2_MASK64);
  else {
#if defined(USE_DOUBLE) && (1 == USE_DOUBLE)
    const uint hi = (uint)(x >> 32);
    const uint lo = (uint)x;
    const uint partial = hi * oz2g_pow32_mod[pidx] + oz2g_mod(lo, pidx);
    result = oz2g_mod(partial, pidx);
#else
    /* FP32: aligned mantissa <= 24 bits, direct 32-bit Barrett. */
    result = oz2g_mod((uint)x, pidx);
#endif
  }
  return result;
}


/**
 * Residue of a group value (oz2g_group), whose sign is already folded in.
 *
 * Symmetric residues (OZAKI_SYMRES) carry |r| <= m/2 rather than r < m. The
 * representation is what the accumulator sees, so the product magnitude drops fourfold
 * and the exact accumulation window grows by the same factor, which is the point of it
 * on a 24-bit accumulator where the unsigned form only reaches K = 258 (see
 * OZAKI_ACC_KMAX). It costs nothing in storage: every value still lands in OZAKI_MBITS bits,
 * read back as two's complement. Below the epilogue nothing changes, because the signed
 * branch of OZAKI_MOD_REDUCE_ELEM maps the accumulator back to [0, m) before the
 * residues are stored. They come from an offset rather than a fold: with
 * o = m - m/2 - 1, the residue of g + o, less o, covers [-o, m - o), which is the
 * symmetric range. The result is a two's complement value whose low OZAKI_MBITS bits are
 * what the stores take.
 */
inline uint oz2g_res_group(uint g, SINT pidx)
{
#if defined(OZAKI_SYMRES) && (OZAKI_SYMRES)
  const uint o = oz2g_moduli[pidx] - (oz2g_moduli[pidx] >> 1) - 1;
  return oz2g_mod(g + o, pidx) - o;
#else
  return oz2g_mod(g, pidx);
#endif
}


/**
 * Residue of the aligned mantissa x with its sign. Symmetric residues take the offset of
 * oz2g_res_group and negate as two's complement; unsigned ones take m - r, which the
 * last step brings to zero where r was.
 */
inline uint oz2g_res64(ulong x, SINT pidx, int sign)
{
  const uint m = oz2g_moduli[pidx];
#if defined(OZAKI_SYMRES) && (OZAKI_SYMRES)
  const uint o = m - (m >> 1) - 1, t = oz2g_mod64(x + o, pidx) - o, sm = 0u - (uint)(0 != sign);
  return (t ^ sm) - sm;
#else
  const uint r = oz2g_mod64(x, pidx), v = (0 != sign) ? (m - r) : r;
  return min(v, v - m);
#endif
}


#if defined(OZAKI_FRACCRT) && (OZAKI_FRACCRT)
/**
 * Fractional CRT: x/M = frac(sum_i alpha_i / m_i) with alpha_i = (r_i * k_i) mod
 * m_i and 1/m_i expanded into OZ2G_FRAC_L base-256 limbs, so the sum is O(P*L)
 * independent MACs instead of Garner's O(P^2) chain, combined in double-double.
 * Mode 1 applies it over all P moduli with a centered lift for the sign (opt-in:
 * a magnitude-domain bound); mode 2 per hierarchical group, where M_g < 2^53
 * keeps it exact. Both need the error-free transformations intact, hence no
 * fast-relaxed-math on these builds. Tables come from ozaki_emit_fraccrt.
 */
constant uint oz2g_frac_k[NMODULI] = OZ2G_FRAC_K;
constant uchar oz2g_frac_climb[NMODULI][OZ2G_FRAC_L] = OZ2G_FRAC_CLIMB;

inline double oz2g_two_sum(double a, double b, double* err)
{
  const double s = a + b;
  const double bb = s - a;
  *err = (a - (s - bb)) + (b - bb);
  return s;
}


inline double oz2g_two_prod(double a, double b, double* err)
{
  const double p = a * b;
  *err = fma(a, b, -p);
  return p;
}


# if 1 == OZAKI_FRACCRT
inline void oz2g_frac_accumulate(const uint* restrict r, real_t alpha, int base_sh, real_t* cval)
{
  double frh, frl, e, eh, vh, vl;
  OZAKI_FRAC_SUM(r, 0, NMODULI, frh, frl);
  /* frac lies in [0,1) and the negative half above 1/2, so floor(frac + 0.5) folds the sign in. */
  vh = floor(frh + 0.5);
  frh = oz2g_two_sum(frh, -vh, &e);
  frl += e;
  vh = oz2g_two_sum(frh, frl, &e);
  frh = vh;
  frl = e;
  vh = oz2g_two_prod(frh, OZ2G_FRAC_MH, &eh);
  vl = frh * OZ2G_FRAC_ML + frl * OZ2G_FRAC_MH + eh;
  { const double val = vh + vl;
    if (0.0 != val && ZERO != alpha && base_sh >= -(BIAS_PLUS_MANT - MANT_BITS - 1)) {
      const real_t scale = OZAKI_ALPHA_MUL(alpha, EXP2I(base_sh));
      *cval += (real_t)(val * (double)scale);
    }
  }
}
# else
constant double oz2g_frac_gmh[HIER_NGROUPS] = OZ2G_FRAC_GMH;

/* Group value x mod M_g from the group's residues; M_g < 2^53, so exact for every value. */
inline uint oz2g_frac_l1(const uint* restrict group_residues, int g)
{
  double frh, frl, eh, vh, vl;
  OZAKI_FRAC_SUM(group_residues, g * HIER_GS, HIER_GS, frh, frl);
  vh = oz2g_two_prod(frh, oz2g_frac_gmh[g], &eh);
  vl = frl * oz2g_frac_gmh[g] + eh;
  return (uint)(vh + vl + 0.5);
}
# endif
#endif /* OZAKI_FRACCRT */


/**
 * Scale the reconstructed |x| by alpha * 2^base_sh, sign it and add it to C. Selected rather
 * than branched: the scale is formed for every value (its exponent clamped where the value is
 * not added), and C keeps its own bits where nothing is added, the sign of a zero included.
 */
inline void oz2g_accumulate(real_t result, int is_negative, real_t alpha, int base_sh, real_t* cval)
{
  const int sh_min = -(BIAS_PLUS_MANT - MANT_BITS - 1);
  const real_t scale = OZAKI_ALPHA_MUL(alpha, EXP2I((base_sh >= sh_min) ? base_sh : sh_min));
  const int add = (ZERO != result) & (ZERO != alpha) & (base_sh >= sh_min);
  result = (0 != is_negative) ? -result : result;
  *cval = (0 != add) ? (*cval + result * scale) : *cval;
}


/* Flat reconstruction: Garner over all NMODULI residues, Horner in groups that fit a ulong. */
inline void oz2g_garner_accumulate(const uint* restrict r, real_t alpha, int base_sh, real_t* cval)
{
  uint v[NMODULI];
  real_t result;
  int is_negative;
  OZAKI_GARNER_CHAIN(r, v, NMODULI, 0, OZ2G_FLAT_MOD, OZ2G_FLAT_DIGIT, OZ2G_FLAT_PROD, OZ2G_FLAT_INV);
  OZAKI_GARNER_SIGN(v, NMODULI, OZ2G_FLAT_MOD, is_negative);
  OZAKI_HORNER(v, NMODULI, OZ2_HORNER_GROUP, OZ2G_FLAT_MOD, result);
  oz2g_accumulate(result, is_negative, alpha, base_sh, cval);
}


#if OZAKI_HIER

/**
 * Level-2 tables from the host: group products, their Barrett constants
 * floor(2^64 / gprod), and gprod_j^-1 mod gprod_i at [j][i] above the diagonal.
 * A list shorter than the group count would be read past silently (17 moduli at
 * HIER_GS=3 once did), so the sizes are checked at build time.
 */
# if !defined(HIER_GPROD) && (8 < OZAKI_MBITS)
/* Standalone build (no host): the tables of the 15-modulus, three-per-group layout above. */
#   define HIER_GPROD {133170688u, 128785605u, 120789437u, 110338129u, 99677881u}
#   define HIER_L2B {138519552243ul, 143236071094ul, 152718189039ul, 167183767215ul, 185063565644ul}
#   define HIER_L2INV {0u, 17803267u, 21227262u, 99901423u, 53151866u, 0u, 0u, 26701503u, 101081204u, 90948152u, \
      0u, 0u, 0u, 90932060u, 52960073u, 0u, 0u, 0u, 0u, 25277788u, 0u, 0u, 0u, 0u, 0u}
# elif !defined(HIER_GPROD)
/* Standalone build (no host): the tables of the 20-modulus, four-per-group layout above. */
#   define HIER_GPROD {1752116992u, 1841455727u, 1799186337u, 1823610127u, 1804203113u}
#   define HIER_L2B {10528260474ul, 10017478999ul, 10252825788ul, 10115508682ul, 10224316730ul}
#   define HIER_L2INV {0u, 828768696u, 1255745875u, 96929798u, 430518282u, 0u, 0u, 1062200843u, 1479311133u, 742073819u, \
      0u, 0u, 0u, 1583419479u, 1296690879u, 0u, 0u, 0u, 0u, 1036097590u, 0u, 0u, 0u, 0u, 0u}
# endif
# if !defined(HIER_L2B) || !defined(HIER_L2INV)
#   error hierarchical CRT needs all three level-2 tables (HIER_GPROD, HIER_L2B, HIER_L2INV).
# endif
constant uint oz2g_hier_gprod[] = HIER_GPROD;
constant ulong oz2g_hier_l2b[] = HIER_L2B;
constant uint oz2g_hier_l2inv[] = HIER_L2INV;
typedef char oz2g_hier_tables_check[(sizeof(oz2g_hier_gprod) == HIER_NGROUPS * sizeof(uint)
  && sizeof(oz2g_hier_l2b) == HIER_NGROUPS * sizeof(ulong)
  && sizeof(oz2g_hier_l2inv) == HIER_NGROUPS * HIER_NGROUPS * sizeof(uint)) ? 1 : -1];

/**
 * Level-2 Barrett reduction: x mod gprod[gidx]. The 64-bit mul_hi fails on Intel's compiler
 * in two ways: it returns wrong values once an operand is a compile-time constant, which the
 * table entry becomes when the group loop is unrolled, and it crashes the build once the other
 * operand is a widened 32-bit value, as in the Garner chain. A crash cannot be probed, so the
 * host sets OZAKI_MULHI on Intel GPUs, and elsewhere only if libxstream_ozaki_mulhi_probe finds
 * wrong values; it takes the high half from 32-bit halves. Reading the constant through a
 * volatile is not an alternative: that is a run-time operand, which crashes the build as well.
 */
inline uint oz2g_mod_l2(ulong x, int gidx)
{
  const uint m = oz2g_hier_gprod[gidx];
#if defined(OZAKI_MULHI) && (0 != OZAKI_MULHI)
  const ulong b = oz2g_hier_l2b[gidx], xl = x & 0xFFFFFFFFul, xh = x >> 32, bl = b & 0xFFFFFFFFul, bh = b >> 32;
  const ulong lh = xl * bh, hl = xh * bl, mid = ((xl * bl) >> 32) + (lh & 0xFFFFFFFFul) + (hl & 0xFFFFFFFFul);
  const ulong q = xh * bh + (lh >> 32) + (hl >> 32) + (mid >> 32);
#else
  const ulong q = mul_hi(x, oz2g_hier_l2b[gidx]);
#endif
  const uint r = (uint)(x - q * (ulong)m);
  return min(r, r - m); /* r below 2m, which fits uint (host-checked) */
}


/**
 * oz2g_mod_l2 for x below 2^53, an aligned fp64 mantissa. The quotient's mul_hi(x, b)
 * splits into four 32-bit partial products; with x that narrow and b = 2^64/M below
 * 2^63, the middle three sum without a carry out of 64 bits, so no carry is tracked.
 * Still exact, and the halves are explicit as in the OZAKI_MULHI form.
 */
inline uint oz2g_mod_l2_53(ulong x, int gidx)
{
  const uint m = oz2g_hier_gprod[gidx];
  const ulong b = oz2g_hier_l2b[gidx], xl = x & 0xFFFFFFFFul, xh = x >> 32, bl = b & 0xFFFFFFFFul, bh = b >> 32;
  const ulong mid = xh * bl + xl * bh + ((xl * bl) >> 32);
  const ulong q = xh * bh + (mid >> 32);
  const uint r = (uint)(x - q * (ulong)m);
  return min(r, r - m); /* r below 2m, which fits uint (host-checked) */
}


/**
 * Value of the signed aligned mantissa modulo the group product M: the residue of -x is
 * M - (x mod M), or M itself where x mod M is zero, which every modulus of the group
 * divides. The sign is then taken once per group instead of once per modulus.
 */
inline uint oz2g_group(ulong x, int sign, int gidx)
{
  const uint g = oz2g_mod_l2_53(x, gidx);
  return (0 != sign) ? (oz2g_hier_gprod[gidx] - g) : g;
}


#if defined(HIER_L1W)
constant uint oz2g_hier_l1w[] = HIER_L1W;
/**
 * Level-1 explicit CRT: the group value is (sum_i r_i * w_i) mod gprod, which is one
 * dot product and the same Barrett level 2 already uses. Residues are below 512 and
 * the weights below gprod, so HIER_GS terms stay under 2^11 * gprod and the sum fits
 * a ulong for any group product that fits uint32 - which is exactly the leaf's
 * property, and the reason Garner's chain of dependent reductions is only needed
 * where the modulus is the full product.
 */
inline uint oz2g_hier_l1_crt(const uint* restrict group_residues, int g)
{
  ulong s = 0;
  SINT li;
  UNROLL_FORCE(HIER_GS) for (li = 0; li < HIER_GS; ++li) {
    s += (ulong)group_residues[li] * (ulong)oz2g_hier_l1w[g * HIER_GS + (int)li];
  }
  return oz2g_mod_l2(s, g);
}
#endif


/* Level-1 Garner for group g (OZAKI_L1_GARNER=1): the flat chain at the group's offset. */
inline uint oz2g_hier_l1_garner(const uint* restrict group_residues, int g)
{
  const int lo = g * HIER_GS;
  const int gsz = ((lo + HIER_GS <= NMODULI) ? (lo + HIER_GS) : NMODULI) - lo;
  uint v[HIER_GS];
  ulong hval;
  SINT li;
  OZAKI_GARNER_CHAIN(group_residues, v, gsz, lo, OZ2G_FLAT_MOD, OZ2G_FLAT_DIGIT, OZ2G_FLAT_PROD, OZ2G_FLAT_INV);
  hval = (ulong)v[gsz - 1];
  for (li = gsz - 2; li >= 0; --li) hval = hval * (ulong)oz2g_moduli[lo + li] + (ulong)v[li];
  return (uint)hval;
}


#if !defined(OZAKI_HIER_L2) || (0 == OZAKI_HIER_L2)
/* Level 2: Garner over the group values, Horner over its digits two groups at a time. */
inline void oz2g_hier_garner_accumulate(const uint* restrict gval, real_t alpha, int base_sh, real_t* cval)
{
  uint d[HIER_NGROUPS];
  real_t result;
  int is_negative;
  OZAKI_GARNER_CHAIN(gval, d, HIER_NGROUPS, 0, OZ2G_L2_MOD, OZ2G_L2_DIGIT, OZ2G_L2_PROD, OZ2G_L2_INV);
  OZAKI_GARNER_SIGN(d, HIER_NGROUPS, OZ2G_L2_MOD, is_negative);
  OZAKI_HORNER(d, HIER_NGROUPS, HIER_L2_HORNER_GROUP, OZ2G_L2_MOD, result);
  oz2g_accumulate(result, is_negative, alpha, base_sh, cval);
}
#endif /* OZAKI_HIER_L2 == 0 */


#if defined(OZAKI_HIER_L2) && (1 == OZAKI_HIER_L2)
/**
 * Tree merge for one or two groups: a single pairwise merge instead of the Garner
 * chain, yielding |x| directly rather than complemented digits. More groups would
 * compile with no branch taken and leave the value unassigned.
 */
# if 2 < HIER_NGROUPS
#   error OZAKI_HIER_L2 (tree merge) supports at most 2 groups; use OZAKI_HIER_L2=0.
# endif
inline void oz2g_hier_tree_accumulate(const uint* restrict gval, real_t alpha, int base_sh, real_t* cval)
{
  ulong combined = (ulong)gval[0], modulus = (ulong)oz2g_hier_gprod[0];
# if 2 == HIER_NGROUPS
  { const uint gp1 = oz2g_hier_gprod[1];
    const uint v0 = oz2g_mod_l2(combined, 1);
    const uint diff = (gval[1] >= v0) ? (gval[1] - v0) : (gp1 + gval[1] - v0);
    const uint t = oz2g_mod_l2((ulong)diff * (ulong)OZ2G_L2_INV(0, 1), 1);
    combined += modulus * (ulong)t;
    modulus *= (ulong)gp1;
  }
# endif
  { const int is_negative = (combined > modulus / 2) ? 1 : 0;
    oz2g_accumulate((real_t)((0 != is_negative) ? (modulus - combined) : combined), is_negative, alpha, base_sh, cval);
  }
}
#endif /* OZAKI_HIER_L2 == 1 */

#endif /* OZAKI_HIER */


/* An empty certificate share. */
INLINE_FORCE void oz2g_grade_zero(oz2g_grade_t* restrict g)
{
  SINT t;
  g->s = 0;
  g->nz = 0;
  UNROLL_FORCE(OZAKI_GRADE_NT) for (t = 0; t < OZAKI_GRADE_NT; ++t) g->c[t] = 0;
}


#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
/* Word w of a share: the sum, then the counters two by two (nz first), each total below 2^32. */
INLINE_FORCE ulong oz2g_grade_word(const oz2g_grade_t* restrict g, int w)
{
  const int lo = 2 * w - 3, hi = lo + 1; /* counter indexes, -1 being nz */
  ulong word;
  if (0 == w) word = g->s;
  else {
    const uint l = (0 > lo) ? g->nz : g->c[lo];
    const uint h = (OZAKI_GRADE_NT > hi) ? g->c[hi] : 0u;
    word = (ulong)l | ((ulong)h << 32);
  }
  return word;
}


/* Inverse of oz2g_grade_word into total. */
INLINE_FORCE void oz2g_grade_unword(oz2g_grade_t* restrict total, int w, ulong word)
{
  const int lo = 2 * w - 3, hi = lo + 1;
  if (0 == w) total->s = word;
  else {
    if (0 > lo) total->nz = (uint)word;
    else total->c[lo] = (uint)word;
    if (OZAKI_GRADE_NT > hi) total->c[hi] = (uint)(word >> 32);
  }
}


/**
 * Sums the shares of every vector (row of A, column of B) in local memory: ng shares per
 * work-item, share t in plane t of red (plane entries apart), the work-item's entry e being
 * number i of the count entries, istride apart, that one vector has. Halving trees leave a
 * vector's total in its first entry, which the work-item with i == 0 takes (total[t]). red is
 * not restrict: the other work-items write it between the barriers, which a compiler holding
 * it to that promise may read past.
 */
INLINE_FORCE void oz2g_grade_reduce(const oz2g_grade_t* restrict g, int ng, OZAKI_LOCAL_PARAM ulong* red,
  int plane, int e, int i, int istride, int count, oz2g_grade_t* restrict total)
{
  SINT w;
  UNROLL_FORCE(OZAKI_GRADE_NWORDS) for (w = 0; w < OZAKI_GRADE_NWORDS; ++w) {
    int t, n, h;
    for (t = 0; t < ng; ++t) red[t * plane + e] = oz2g_grade_word(g + t, w);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (n = count; 1 < n; n = h) {
      h = (n + 1) >> 1;
      if (i < n - h) {
        for (t = 0; t < ng; ++t) red[t * plane + e] += red[t * plane + e + h * istride];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (0 == i) {
      for (t = 0; t < ng; ++t) oz2g_grade_unword(total + t, w, red[t * plane + e]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}


/**
 * Raises the certificate by one vector's totals: the largest sum rounded up (with one unit per
 * nonzero element), the smallest sum rounded down (as its complement), and the largest counts.
 * Non-negative floats order as their bits do. A vector of zeros has no product to certify.
 */
INLINE_FORCE void oz2g_grade_store(const oz2g_grade_t* restrict total, global int* restrict out)
{
  if (0 != total->nz) {
    int t;
    atomic_max(out, as_int(convert_float_rtp(total->s + total->nz)));
    atomic_max(out + 1, OZAKI_GRADE_INF - as_int(convert_float_rtn(total->s)));
    for (t = 0; t < OZAKI_GRADE_NT; ++t) atomic_max(out + 2 + t, (int)total->c[t]);
  }
}


/**
 * An element's magnitude in units of its vector's alignment emax at window 0, as the
 * preprocessing aligns it (below one, a subnormal being zero there too), and whether it is
 * nonzero.
 */
INLINE_FORCE float oz2g_grade_mag(real_t x, int emax, float* restrict nonzero)
{
  float result = 0;
  int sign;
  short e;
  uint_repr_t m;
  ieee_decompose(x, &sign, &e, &m);
  *nonzero = 0;
  if (0 != m) {
    result = (float)ldexp((float)m, (int)e - emax - (MANT_BITS + 1));
    *nonzero = 1;
  }
  return result;
}


/**
 * The fewest windows, at most nmax, that meet the target for one output with a product of two
 * nonzero factors, else nmax + 1: P from below, S and N from above, in units of the alignments
 * of its row and column (see grade_elem). shrink and grow bound what rounded P and S, which
 * are at most 2K unless something was not finite.
 */
INLINE_FORCE int oz2g_grade_need(float p, float s, float n, int wbits, int nmax, float target,
  float rstep, float grow, float shrink)
{
  int result = nmax + 1;
  if (OZAKI_GRADE_PMIN <= p && p <= OZAKI_GRADE_XMAX && s <= OZAKI_GRADE_XMAX) {
    const float plo = p * shrink;
    int w;
    for (w = 1; w <= nmax && nmax < result; ++w) {
      const float t = target - rstep * (float)(w * (w + 1) / 2);
      const int e = min(w * wbits - (MANT_BITS + 1), OZAKI_GRADE_EMAX);
      const float loss = (s + (float)(2 * (w - 1)) * n) * grow + OZAKI_GRADE_SMIN;
      if (0 < t && loss <= ldexp(plo * t, e)) result = w;
    }
  }
  return result;
}
#endif


/**
 * preprocess_a_crt_dense:A into dense per-modulus residue planes As[p][M_pad][K_pad], sign
 * folded in. Work-group (BK_PRE, BM_PRE, 1), one per row block, looping over K.
 *
 * Lanes walk columns in the store pass, which is the axis the NMODULI stores are contiguous
 * along, and rows in the exponent pass through a remapped rank, which is the axis A is
 * contiguous along. Handing the block from one mapping to the other through shared memory does
 * not pay, so the read is direct. Every column below K_pad is stored, zeros included, so the
 * host zeroes only the row padding.
 *
 * OZAKI_APROBE (and OZAKI_BPROBE for preprocess_b_crt_dense) price the phases by compiling one
 * out: 1 the exponent pass, i.e. the first read of the operand, 2 the extraction and the
 * NMODULI plane stores, 4 the store pass's own read. EVERY BIT MAKES THE RESULT WRONG,
 * deliberately: a probe that leaves rsq at 1 did not reach the kernel. Under bit 2 the reads
 * fold into one store per work-item rather than being deleted, and under bit 4 the aligned
 * value is seeded from the indices, so the modular chain is not constant folded and charged to
 * the reads instead.
 *
 * One body for the real and the complex (3M) operand: npart is 1, or 2 for interleaved complex
 * values whose parts go to two sets set_stride apart, the imaginary part conjugated where conj
 * asks. The kernels pass constants and the body is inlined, so a real operand compiles as if
 * written alone. Returns the trailing-zero minimum, and the lane's share of its row's squared
 * norm in sq (OZAKI_CERT_TRACK).
 */
INLINE_FORCE int oz2g_prep_a(CONSTANT const real_t* restrict x, int npart, int conj,
  int M, int K, int lda, int transa, global char* restrict as, long set_stride, global int* restrict expa,
  int K_pad, int M_pad, int K_chunk, int window, OZAKI_LOCAL_PARAM int* restrict row_max_exp, ulong* restrict sq,
  oz2g_grade_t* restrict grade)
{
  const int kk = (int)get_local_id(0);
  const int mi = (int)get_local_id(1);
  const int row_base = (int)get_group_id(1) * BM_PRE;
  const int row = row_base + mi;
  const int rt = kk + BK_PRE * mi;
  const int rrow = rt % BM_PRE;
  const int rcol = rt / BM_PRE;
  const int rrow_ok = (row_base + rrow < M);
  int col, part, emax = 0, lmin = OZAKI_TZ_NONE;
  ulong sqsum = 0;
  oz2g_grade_zero(grade);

#if defined(OZAKI_APROBE) && (0 != ((OZAKI_APROBE) & 1))
  if (0 == kk) row_max_exp[mi] = MANT_BITS;
#else
  if (0 == kk) row_max_exp[mi] = 0;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

#if !defined(OZAKI_APROBE) || (0 == ((OZAKI_APROBE) & 1))
  /* The lanes sharing a row would serialize on one SLM address, so the maximum contributes once. */
  for (col = rcol; col < K; col += BK_PRE) {
    if (rrow_ok) {
      for (part = 0; part < npart; ++part) {
        int s0;
        short e0;
        uint_repr_t m0;
        ieee_decompose(x[npart * (long)OZAKI_IDX_A(row_base + rrow, col, lda) + part], &s0, &e0, &m0);
        if (e0 > emax) emax = (int)e0;
      }
    }
  }
  if (rrow_ok && 0 < emax) atomic_max(&row_max_exp[rrow], emax);
#else
  (void)rcol;
  (void)rrow;
  (void)rrow_ok;
  (void)emax;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  /* A window's values are an alignment of the row lower, which its exponent states. */
  if (0 == kk && row < M) expa[row] = row_max_exp[mi] - window * OZAKI_WIN_BITS;

  /* K_pad is a multiple of BK, so a run never straddles the end of a row. */
  if (row < M) {
    const short max_exp = (short)row_max_exp[mi];
#if defined(OZAKI_APROBE) && (0 != ((OZAKI_APROBE) & 2))
    uint_repr_t sink = 0;
#endif
    for (part = 0; part < npart; ++part) {
      global char* const dst = as + part * set_stride;
      for (col = OZAKI_CRT_RUN * kk; col < K_pad; col += OZAKI_CRT_RUN * BK_PRE) {
        uint_repr_t aligned[OZAKI_CRT_RUN];
        int s1[OZAKI_CRT_RUN];
        SINT t_;
        OZAKI_CRT_READ(t_, x[npart * (long)OZAKI_IDX_A(row, min(col + t_, K - 1), lda) + part]);
        UNROLL_FORCE(OZAKI_CRT_RUN) for (t_ = 0; t_ < OZAKI_CRT_RUN; ++t_) {
#if defined(OZAKI_APROBE) && (0 != ((OZAKI_APROBE) & 4))
          aligned[t_] = (uint_repr_t)(col + t_ + row + 1);
          s1[t_] = 0;
          (void)max_exp;
#else
          aligned[t_] = 0;
          s1[t_] = 0;
          if (col + t_ < K) {
            short e1;
            uint_repr_t m1;
            ieee_decompose(OZAKI_CRT_ELEM(t_, x[npart * (long)OZAKI_IDX_A(row, col + t_, lda) + part]), &s1[t_], &e1, &m1);
            if (m1 != 0) {
              const int shift = (int)(max_exp - e1) + MANT_TRUNC - window * OZAKI_WIN_BITS;
              aligned[t_] = OZAKI_WIN(m1, shift);
              OZAKI_TZ_TRACK(lmin, aligned[t_]);
              OZAKI_CERT_TRACK(sqsum, aligned[t_]);
              s1[t_] ^= (part & conj);
            }
            OZAKI_GRADE_TRACK(*grade, aligned[t_], (0 != m1) ? 1u : 0u);
          }
#endif
        }
#if defined(OZAKI_APROBE) && (0 != ((OZAKI_APROBE) & 2))
        UNROLL_FORCE(OZAKI_CRT_RUN) for (t_ = 0; t_ < OZAKI_CRT_RUN; ++t_) {
          sink ^= aligned[t_] + (uint_repr_t)s1[t_];
        }
#else
        { int k0, kc;
          OZAKI_KCHUNK(col, K_chunk, K_pad, k0, kc);
          OZAKI_EXTRACT_CRT_A(aligned, s1, dst + (long)k0 * M_pad * NMODULI * OZAKI_AS_ESZ, (long)M_pad * kc, kc,
            row, col - k0);
        }
#endif
      }
    }
#if defined(OZAKI_APROBE) && (0 != ((OZAKI_APROBE) & 2))
    if (0 != sink) as[(long)row * K_pad] = (char)sink;
#endif
  }
  *sq = sqsum;
  return lmin;
}


#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
/* Sums the lanes' shares per row and raises the certificate to the largest, rounded up. */
INLINE_FORCE void oz2g_cert_emit(ulong sq,
  OZAKI_LOCAL_PARAM ulong* restrict row_sq, global int* restrict cert)
{
  const int kk = (int)get_local_id(0);
  const int mi = (int)get_local_id(1);
  row_sq[BK_PRE * mi + kk] = sq;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (0 == kk) {
    ulong rsum = 0;
    int i;
    for (i = 0; i < BK_PRE; ++i) rsum += row_sq[BK_PRE * mi + i];
    /* Non-negative floats order as their bits do, so a 32-bit integer atomic suffices. */
    if (0 != rsum) atomic_max(cert, as_int(convert_float_rtp(rsum)));
  }
}
#endif


#if (OZAKI_PREP_KERNELS)
/* The real operand: one part, no conjugation, one set. */
REQD_WG(BK_PRE, BM_PRE, 1) REQD_SG
kernel void preprocess_a_crt_dense(CONSTANT const real_t* restrict a_base, int a_index, int M, int K, int lda,
  int transa, global char* restrict as_base, /* [NMODULI * M_pad * K_pad] by K_chunk */ long as_index,
  global int* restrict expa_base, /* [M] per-row max exponent (int for atomic_max) */ int expa_index,
  int K_pad, int M_pad, int K_chunk, int window OZAKI_TZ_ARG OZAKI_CERT_ARG OZAKI_GRADE_ARG)
{
  local int row_max_exp[BM_PRE];
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
  local ulong row_sq[BM_PRE * BK_PRE];
#endif
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
  local ulong row_red[BM_PRE * BK_PRE];
#endif
  oz2g_grade_t grade;
  ulong sq = 0;
  const int lmin = oz2g_prep_a(a_base + a_index, 1, 0, M, K, lda, transa, as_base + as_index, 0,
    expa_base + expa_index, K_pad, M_pad, K_chunk, window, row_max_exp, &sq, &grade);
  OZAKI_TZ_EMIT(lmin);
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
  oz2g_cert_emit(sq, row_sq, cert_base + cert_index);
#else
  (void)sq;
#endif
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
  /* Window 0 is the aligned operand the certificate speaks of (uniform per launch). */
  if (0 == window) {
    const int kk = (int)get_local_id(0), mi = (int)get_local_id(1);
    oz2g_grade_t total;
    oz2g_grade_reduce(&grade, 1, row_red, 0, BK_PRE * mi + kk, kk, 1, BK_PRE, &total);
    if (0 == kk && (int)get_group_id(1) * BM_PRE + mi < M) oz2g_grade_store(&total, grade_base + grade_index);
  }
#else
  (void)grade;
#endif
}
#endif /* OZAKI_PREP_KERNELS */


/**
 * The B side of oz2g_prep_a (same parts, same return); the residue layout follows OZAKI_IDX_BS.
 * The squared-norm shares go to sq[0] where a lane walks one column, and to sq[t] for the
 * columns of its run where the rank is remapped (oz2g_cert_emit_b).
 */
INLINE_FORCE int oz2g_prep_b(CONSTANT const real_t* restrict x, int npart, int conj,
  int N, int K, int ldb, int transb, global char* restrict bs, long set_stride, global int* restrict expb,
  int K_pad, int N_pad, int K_chunk, int window, OZAKI_LOCAL_PARAM int* restrict col_max_exp, ulong sq[OZAKI_CRT_RUN],
  oz2g_grade_t grade[OZAKI_CRT_RUN])
{
  const int nj = OZAKI_BLANE_N((int)get_local_id(0), (int)get_local_id(1));
  const int kk = OZAKI_BLANE_K((int)get_local_id(0), (int)get_local_id(1));
  const int col = (int)get_group_id(0) * BN_PRE + nj;
  int row, part, emax = 0, lmin = OZAKI_TZ_NONE;
  { SINT t;
    UNROLL_FORCE(OZAKI_CRT_RUN) for (t = 0; t < OZAKI_CRT_RUN; ++t) {
      sq[t] = 0;
      oz2g_grade_zero(grade + t);
    }
  }

#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 1))
  if (0 == kk) col_max_exp[nj] = MANT_BITS;
#else
  if (0 == kk) col_max_exp[nj] = 0;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  /**
   * Pass 1: max exponent over all of K, in the same 16-K blocks pass 2 stores, so a
   * lane reads 128 contiguous bytes instead of one element per 32-byte sector (runs
   * of one K with the lanes along K, OZAKI_BEXP_RUN).
   */
#if !defined(OZAKI_BPROBE) || (0 == ((OZAKI_BPROBE) & 1))
  for (row = kk * OZAKI_BEXP_RUN; row < K; row += BK_PRE * OZAKI_BEXP_RUN) {
    int i;
    UNROLL_FORCE(OZAKI_BEXP_RUN) for (i = 0; i < OZAKI_BEXP_RUN; ++i) {
      const int krow = row + i;
      if (krow < K && col < N) {
        for (part = 0; part < npart; ++part) {
          int s0;
          short e0;
          uint_repr_t m0;
          ieee_decompose(x[npart * (long)OZAKI_IDX_B(krow, col, ldb) + part], &s0, &e0, &m0);
          if (e0 > emax) emax = (int)e0;
        }
      }
    }
  }
  if (col < N && 0 < emax) atomic_max(&col_max_exp[nj], emax);
#else
  (void)emax;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  if (0 == kk && col < N) expb[col] = col_max_exp[nj] - window * OZAKI_WIN_BITS;

  /* Pass 2: compute and store CRT residues using the true max exponent */
#if defined(OZAKI_BBLOCK) && (OZAKI_BBLOCK)
  /**
   * Blocked layout: a work-item owns whole 16-K blocks of its column, so the
   * NMODULI stores per block are one 16-byte store each instead of 16 scattered
   * bytes, and consecutive work-items still write consecutive columns. Emitting the
   * padding as zeros is what the tail of a partial block needs anyway.
   */
  if (col < N) {
    const short max_exp = (short)col_max_exp[nj];
    int kb;
#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 2))
    ulong bsink = 0;
#endif
    for (part = 0; part < npart; ++part) {
      global char* const dst = bs + part * set_stride;
      for (kb = kk; kb < (K_pad >> 4); kb += BK_PRE) {
        ulong aligned[16];
        int sign[16];
        int i, k0, kc;
        SINT p;
        OZAKI_KCHUNK(kb << 4, K_chunk, K_pad, k0, kc);
        UNROLL_FORCE(16) for (i = 0; i < 16; ++i) {
#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 4))
          aligned[i] = (ulong)((kb << 4) + i + col + 1);
          sign[i] = 0;
          (void)max_exp;
#else
          const int krow = (kb << 4) + i;
          aligned[i] = 0;
          sign[i] = 0;
          if (krow < K) {
            int s1;
            short e1;
            uint_repr_t m1;
            ieee_decompose(x[npart * (long)OZAKI_IDX_B(krow, col, ldb) + part], &s1, &e1, &m1);
            if (m1 != 0) {
              const int shift = (int)(max_exp - e1) + MANT_TRUNC - window * OZAKI_WIN_BITS;
              aligned[i] = (ulong)OZAKI_WIN(m1, shift);
              OZAKI_TZ_TRACK(lmin, aligned[i]);
              OZAKI_CERT_TRACK(sq[0], aligned[i]);
              sign[i] = s1 ^ (part & conj);
            }
            OZAKI_GRADE_TRACK(grade[0], aligned[i], (0 != m1) ? 1u : 0u);
          }
#endif
        }
#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 2))
        UNROLL_FORCE(16) for (i = 0; i < 16; ++i) {
          bsink ^= aligned[i] + (ulong)sign[i];
        }
        (void)p;
#elif OZAKI_EXTRACT_HIER
        /* Group-outer, so the 64-bit reduction runs once per group and block. */
        { SINT g;
          UNROLL_FORCE(HIER_NGROUPS) for (g = 0; g < HIER_NGROUPS; ++g) {
            uint gr[16];
            SINT j;
            UNROLL_FORCE(16) for (i = 0; i < 16; ++i) {
              gr[i] = oz2g_group(aligned[i], sign[i], (int)g);
            }
            UNROLL_FORCE(HIER_GS) for (j = 0; j < HIER_GS; ++j) {
              p = g * HIER_GS + j;
              if (p < NMODULI) {
                OZAKI_CRT_BLK_DECL(blk);
                UNROLL_FORCE(16) for (i = 0; i < 16; ++i) {
                  OZAKI_CRT_BLK_SET(blk, i, oz2g_res_group(gr[i], p));
                }
                OZAKI_CRT_BLK_STORE(blk, dst + ((long)k0 * NMODULI + (long)p * kc) * N_pad * OZAKI_BS_ESZ,
                  (kb << 4) - k0, col, N_pad, kc);
              }
            }
          }
        }
#else
        UNROLL_FORCE(NMODULI) for (p = 0; p < NMODULI; ++p) {
          OZAKI_CRT_BLK_DECL(blk);
          UNROLL_FORCE(16) for (i = 0; i < 16; ++i) {
            OZAKI_CRT_BLK_SET(blk, i, oz2g_res64(aligned[i], p, sign[i]));
          }
          OZAKI_CRT_BLK_STORE(blk, dst + ((long)k0 * NMODULI + (long)p * kc) * N_pad * OZAKI_BS_ESZ,
            (kb << 4) - k0, col, N_pad, kc);
        }
#endif
      }
    }
#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 2))
    if (0 != bsink) bs[(long)col] = (char)bsink;
#endif
  }
#elif OZAKI_BS_KRUN
  /* K is contiguous here and it is also the loop axis, so a run needs no remap. */
  if (col < N) {
    const short max_exp = (short)col_max_exp[nj];
#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 2))
    uint_repr_t sink = 0;
#endif
    for (part = 0; part < npart; ++part) {
      global char* const dst = bs + part * set_stride;
      for (row = OZAKI_CRT_RUN * kk; row < K_pad; row += OZAKI_CRT_RUN * BK_PRE) {
        uint_repr_t aligned[OZAKI_CRT_RUN];
        int s1[OZAKI_CRT_RUN];
        SINT t;
        OZAKI_CRT_READ(t, x[npart * (long)OZAKI_IDX_B(min(row + t, K - 1), col, ldb) + part]);
        UNROLL_FORCE(OZAKI_CRT_RUN) for (t = 0; t < OZAKI_CRT_RUN; ++t) {
#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 4))
          aligned[t] = (uint_repr_t)(row + t + col + 1);
          s1[t] = 0;
          (void)max_exp;
#else
          aligned[t] = 0;
          s1[t] = 0;
          if (row + t < K) {
            short e1;
            uint_repr_t m1;
            ieee_decompose(OZAKI_CRT_ELEM(t, x[npart * (long)OZAKI_IDX_B(row + t, col, ldb) + part]), &s1[t], &e1, &m1);
            if (m1 != 0) {
              const int shift = (int)(max_exp - e1) + MANT_TRUNC - window * OZAKI_WIN_BITS;
              aligned[t] = OZAKI_WIN(m1, shift);
              OZAKI_TZ_TRACK(lmin, aligned[t]);
              OZAKI_CERT_TRACK(sq[0], aligned[t]);
              s1[t] ^= (part & conj);
            }
            OZAKI_GRADE_TRACK(grade[0], aligned[t], (0 != m1) ? 1u : 0u);
          }
#endif
        }
#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 2))
        UNROLL_FORCE(OZAKI_CRT_RUN) for (t = 0; t < OZAKI_CRT_RUN; ++t) {
          sink ^= aligned[t] + (uint_repr_t)s1[t];
        }
#else
        { int k0, kc;
          OZAKI_KCHUNK(row, K_chunk, K_pad, k0, kc);
          OZAKI_EXTRACT_CRT_B(aligned, s1, dst + (long)k0 * N_pad * NMODULI * OZAKI_BS_ESZ, (long)kc * N_pad, N_pad, kc,
            row - k0, col);
        }
#endif
      }
    }
#if defined(OZAKI_BPROBE) && (0 != ((OZAKI_BPROBE) & 2))
    if (0 != sink) bs[(long)col * K_pad] = (char)sink;
#endif
  }
#else
  /**
   * Every row below K_pad is stored, zeros included, so the host zeroes only the
   * column padding. N is the contiguous axis here but it is also a launch
   * dimension, so a work-item cannot simply take four of it: the rank is remapped
   * instead, as pass 1 does, and a lane quad then covers the group's whole row.
   */
# if 0 != (BN_PRE % OZAKI_CRT_RUN)
#   error preprocess_b needs BN_PRE divisible by the residue store width.
# endif
  { const int nrun = BN_PRE / OZAKI_CRT_RUN;
    const int rt = nj + BN_PRE * kk;
    const int rn = (rt % nrun) * OZAKI_CRT_RUN;
    const int col0 = (int)get_group_id(0) * BN_PRE + rn;
    for (part = 0; part < npart; ++part) {
      global char* const dst = bs + part * set_stride;
      for (row = rt / nrun; row < K_pad; row += OZAKI_CRT_RUN * BK_PRE) {
        uint_repr_t aligned[OZAKI_CRT_RUN];
        int s1[OZAKI_CRT_RUN];
        SINT t;
        OZAKI_CRT_READ(t, x[npart * (long)OZAKI_IDX_B(min(row, K - 1), min(col0 + t, N - 1), ldb) + part]);
        UNROLL_FORCE(OZAKI_CRT_RUN) for (t = 0; t < OZAKI_CRT_RUN; ++t) {
          aligned[t] = 0;
          s1[t] = 0;
          if (row < K && col0 + t < N) {
            const short max_exp = (short)col_max_exp[rn + t];
            short e1;
            uint_repr_t m1;
            ieee_decompose(OZAKI_CRT_ELEM(t, x[npart * (long)OZAKI_IDX_B(row, col0 + t, ldb) + part]), &s1[t], &e1, &m1);
            if (m1 != 0) {
              const int shift = (int)(max_exp - e1) + MANT_TRUNC - window * OZAKI_WIN_BITS;
              aligned[t] = OZAKI_WIN(m1, shift);
              OZAKI_TZ_TRACK(lmin, aligned[t]);
              OZAKI_CERT_TRACK(sq[t], aligned[t]);
              s1[t] ^= (part & conj);
            }
            OZAKI_GRADE_TRACK(grade[t], aligned[t], (0 != m1) ? 1u : 0u);
          }
        }
        { int k0, kc;
          OZAKI_KCHUNK(row, K_chunk, K_pad, k0, kc);
          OZAKI_EXTRACT_CRT_B(aligned, s1, dst + (long)k0 * N_pad * NMODULI * OZAKI_BS_ESZ, (long)kc * N_pad, N_pad, kc,
            row - k0, col0);
        }
      }
    }
  }
#endif
  return lmin;
}


#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
/**
 * The B side of oz2g_cert_emit. Where a lane walks one column, its share is summed like a
 * row's; where the rank is remapped, a lane holds shares of the OZAKI_CRT_RUN columns of its
 * run, which go through local memory one run position at a time.
 */
INLINE_FORCE void oz2g_cert_emit_b(const ulong sq[OZAKI_CRT_RUN],
  OZAKI_LOCAL_PARAM ulong* restrict col_sq, global int* restrict cert)
{
  const int nj = OZAKI_BLANE_N((int)get_local_id(0), (int)get_local_id(1));
  const int kk = OZAKI_BLANE_K((int)get_local_id(0), (int)get_local_id(1));
  ulong csum = 0;
  int i;
#if (defined(OZAKI_BBLOCK) && (OZAKI_BBLOCK)) || OZAKI_BS_KRUN
  col_sq[BN_PRE * kk + nj] = sq[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (0 == kk) {
    for (i = 0; i < BK_PRE; ++i) csum += col_sq[BN_PRE * i + nj];
  }
#else
  const int nrun = BN_PRE / OZAKI_CRT_RUN;
  int t;
  for (t = 0; t < OZAKI_CRT_RUN; ++t) {
    col_sq[nj + BN_PRE * kk] = sq[t];
    barrier(CLK_LOCAL_MEM_FENCE);
    /* column nj is position nj % RUN of the runs at rank nj / RUN (modulo nrun) */
    if (0 == kk && t == nj % OZAKI_CRT_RUN) {
      for (i = nj / OZAKI_CRT_RUN; i < BN_PRE * BK_PRE; i += nrun) csum += col_sq[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#endif
  if (0 != csum) atomic_max(cert, as_int(convert_float_rtp(csum)));
}
#endif


#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
/**
 * The B side of the certificate: where a lane walks one column, its share is summed like a
 * row's; where the rank is remapped, a lane holds shares of the RUN columns of its run, which
 * are summed side by side, one plane per run position.
 */
INLINE_FORCE void oz2g_grade_emit_b(const oz2g_grade_t grade[OZAKI_CRT_RUN],
  OZAKI_LOCAL_PARAM ulong* red, int N, global int* restrict out)
{
  const int nj = OZAKI_BLANE_N((int)get_local_id(0), (int)get_local_id(1));
  const int kk = OZAKI_BLANE_K((int)get_local_id(0), (int)get_local_id(1));
  const int col_base = (int)get_group_id(0) * BN_PRE;
#if (defined(OZAKI_BBLOCK) && (OZAKI_BBLOCK)) || OZAKI_BS_KRUN
  oz2g_grade_t total;
  oz2g_grade_reduce(grade, 1, red, 0, BN_PRE * kk + nj, kk, BN_PRE, BK_PRE, &total);
  if (0 == kk && col_base + nj < N) oz2g_grade_store(&total, out);
#else
  /* rank rt holds the run of columns (rt % nrun) * RUN, hence ranks nrun apart one column each */
  const int nrun = BN_PRE / OZAKI_CRT_RUN, rt = nj + BN_PRE * kk;
  oz2g_grade_t total[OZAKI_CRT_RUN];
  oz2g_grade_reduce(grade, OZAKI_CRT_RUN, red, BN_PRE * BK_PRE, rt, rt / nrun, nrun, (BN_PRE * BK_PRE) / nrun, total);
  if (rt < nrun) {
    SINT t;
    UNROLL_FORCE(OZAKI_CRT_RUN) for (t = 0; t < OZAKI_CRT_RUN; ++t) {
      if (col_base + rt * OZAKI_CRT_RUN + t < N) oz2g_grade_store(total + t, out);
    }
  }
#endif
}
#endif


#if (OZAKI_PREP_KERNELS)
/* The real operand: one part, no conjugation, one set. */
REQD_WG(BN_PRE, BK_PRE, 1) REQD_SG
kernel void preprocess_b_crt_dense(CONSTANT const real_t* restrict b_base, int b_index, int N, int K, int ldb,
  int transb, global char* restrict bs_base, /* [NMODULI * K_pad * N_pad] by K_chunk */ long bs_index,
  global int* restrict expb_base, /* [N] per-column max exponent (int for atomic_max) */ int expb_index,
  int K_pad, int N_pad, int K_chunk, int window OZAKI_TZ_ARG OZAKI_CERT_ARG OZAKI_GRADE_ARG)
{
  local int col_max_exp[BN_PRE];
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
  local ulong col_sq[BN_PRE * BK_PRE];
#endif
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
# if (defined(OZAKI_BBLOCK) && (OZAKI_BBLOCK)) || OZAKI_BS_KRUN
  local ulong col_red[BN_PRE * BK_PRE];
# else
  local ulong col_red[OZAKI_CRT_RUN * BN_PRE * BK_PRE]; /* a plane per run position */
# endif
#endif
  oz2g_grade_t grade[OZAKI_CRT_RUN];
  ulong sq[OZAKI_CRT_RUN];
  const int lmin = oz2g_prep_b(b_base + b_index, 1, 0, N, K, ldb, transb, bs_base + bs_index, 0,
    expb_base + expb_index, K_pad, N_pad, K_chunk, window, col_max_exp, sq, grade);
  OZAKI_TZ_EMIT(lmin);
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
  oz2g_cert_emit_b(sq, col_sq, cert_base + cert_index);
#else
  (void)sq;
#endif
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
  if (0 == window) oz2g_grade_emit_b(grade, col_red, N, grade_base + grade_index);
#else
  (void)grade;
#endif
}
#endif /* OZAKI_PREP_KERNELS */


#if defined(OZAKI_GRADE) && (OZAKI_GRADE) && (OZAKI_GRADE_KERNELS)
/**
 * Per-element accuracy certificate of one K-group and panel, where the statistics of rows and
 * columns do not suffice (libxstream_ozaki_grade_elem). Per output and in units of the
 * alignments of its row and column (expa and expb at window 0): P = sum |a||b| from below, and
 * over the products whose factors are both nonzero, S = sum |a| + |b| and their count N from
 * above. n windows of wbits lose less than 2^-(n * wbits) * (S + 2 * (n - 1) * N), see
 * libxstream_ozaki_grade, which meets the target where it is at most
 * (target - rstep * n * (n + 1) / 2) * u * P. An output without such a product is exact.
 * Raises out to the fewest windows any output needs, nmax + 1 for none. grow and shrink bound
 * what float rounds over K terms. Work-group TB x TB outputs, K in steps of TB.
 */
REQD_WG(OZAKI_GRADE_TB, OZAKI_GRADE_TB, 1)
kernel void grade_elem(CONSTANT const real_t* restrict a_base, int a_index, int M, int K, int lda,
  int transa, CONSTANT const real_t* restrict b_base, int b_index, int N, int ldb, int transb,
  global const int* restrict expa_base, int expa_index, global const int* restrict expb_base,
  int expb_index, global int* restrict out_base, int out_index, int wbits, int nmax, float target,
  float rstep, float grow, float shrink)
{
  local float xa[OZAKI_GRADE_TB][OZAKI_GRADE_TB], fa[OZAKI_GRADE_TB][OZAKI_GRADE_TB];
  local float xb[OZAKI_GRADE_TB][OZAKI_GRADE_TB], fb[OZAKI_GRADE_TB][OZAKI_GRADE_TB];
  local int wg_need;
  CONSTANT const real_t* const a = a_base + a_index;
  CONSTANT const real_t* const b = b_base + b_index;
  const int li = (int)get_local_id(0), lj = (int)get_local_id(1);
  const int i = (int)get_group_id(0) * OZAKI_GRADE_TB + li;
  const int j = (int)get_group_id(1) * OZAKI_GRADE_TB + lj;
  const int ea = (i < M) ? expa_base[expa_index + i] : 0;
  const int eb = (j < N) ? expb_base[expb_index + j] : 0;
  float p = 0, s = 0, n = 0;
  int k0, need = 0;
  if (0 == li && 0 == lj) wg_need = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  /* lane (li, lj) stages A(i, k0 + lj) and B(k0 + li, j) */
  for (k0 = 0; k0 < K; k0 += OZAKI_GRADE_TB) {
    float va = 0, vb = 0, za = 0, zb = 0;
    int kk;
    if (i < M && k0 + lj < K) va = oz2g_grade_mag(a[OZAKI_IDX_A(i, k0 + lj, lda)], ea, &za);
    if (j < N && k0 + li < K) vb = oz2g_grade_mag(b[OZAKI_IDX_B(k0 + li, j, ldb)], eb, &zb);
    xa[li][lj] = va;
    fa[li][lj] = za;
    xb[li][lj] = vb;
    fb[li][lj] = zb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (kk = 0; kk < OZAKI_GRADE_TB; ++kk) {
      const float x = xa[li][kk], y = xb[kk][lj], fx = fa[li][kk], fy = fb[kk][lj];
      p += x * y;
      s += fy * x + fx * y;
      n += fx * fy;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (i < M && j < N && 0 < n) need = oz2g_grade_need(p, s, n, wbits, nmax, target, rstep, grow, shrink);
  atomic_max(&wg_need, need);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (0 == li && 0 == lj && 0 < wg_need) atomic_max(out_base + out_index, wg_need);
}


/**
 * Operands of the per-element certificate on the matrix engines (libxstream_ozaki_grade_mm):
 * the R x K matrix X (row v at x[v * ldx + k] if vrow, else at x[k * ldx + v]) in units of the
 * alignment of its row (exp at window 0) above its nonzero indicator, element (v, k) of the
 * two at y[v * sv + k * sk] and R * sv further. With [|A|; F_A] (sv=1, sk=2M) and
 * [|B|^T; F_B^T] stored as [|B|, F_B] (sv=K, sk=1), one GEMM yields P, both halves of S, and N
 * of grade_elem in its four blocks. A subnormal is zero as in the preprocessing. Dimension 0 of
 * the launch walks k where vrow (the contiguous axis), else v. With border, a single vector of
 * ones takes the place of the indicator, which makes the product's last row and column the sums
 * of B's columns and of A's rows, and the zero elements are counted at zero (up to
 * OZAKI_GRADE_ZMAX): without one, those sums are S and K is N.
 */
kernel void grade_stack(CONSTANT const real_t* restrict x_base, int x_index, int R, int K, int ldx,
  int vrow, global const int* restrict exp_base, int exp_index, global real_t* restrict y_base,
  int y_index, int sv, int sk, global int* zero_base, int zero_index, int border)
{
  const int v = (int)get_global_id(0 != vrow ? 1 : 0), k = (int)get_global_id(0 != vrow ? 0 : 1);
  if (v < R && k < K) {
    CONSTANT const real_t* const x = x_base + x_index;
    global real_t* const y = y_base + y_index + (long)v * sv + (long)k * sk;
    const real_t xv = x[0 != vrow ? ((long)v * ldx + k) : ((long)k * ldx + v)];
    real_t mag = 0, nonzero = 0;
    int sign;
    short e;
    uint_repr_t m;
    ieee_decompose(xv, &sign, &e, &m);
    if (0 != m) {
      mag = ldexp((real_t)m, (int)e - exp_base[exp_index + v] - (MANT_BITS + 1));
      nonzero = 1;
    }
    y[0] = mag;
    if (0 == border) y[(long)R * sv] = nonzero;
    else {
      if (0 == v) y[(long)R * sv] = 1;
      if (0 == m && OZAKI_GRADE_ZMAX > zero_base[zero_index]) atomic_inc(zero_base + zero_index);
    }
  }
}


/**
 * The decision of grade_elem from the product C (2M x 2N, ldc) of grade_stack's operands:
 * P, S = X + Y, and N in the blocks (0, 0), (0, 1) + (1, 0), and (1, 1). Every stacked element
 * of a row or column lies below one, so the product's operands lose less than tail = 2^-wbits
 * per element, which only lowers what C holds: S gains 2 * tail per product counted by N, and
 * P stays a lower bound. grow and shrink bound the product's reconstruction and the rounding
 * here. With border, C is (M + 1) x (N + 1): P, the sums of A's rows in column N and of B's
 * columns in row M, which bound S from above, and K in the corner, which bounds N. Each zero
 * element (out[1], counted by grade_stack) takes less than one off S and at most one off N,
 * hence out[2] is the decision from what the stacked operands hold at least: where it equals
 * out[0], they decide the same. Work-group TB x TB outputs.
 */
REQD_WG(OZAKI_GRADE_TB, OZAKI_GRADE_TB, 1)
kernel void grade_check(global const real_t* restrict c_base, int c_index, int M, int N, int ldc,
  global int* restrict out_base, int out_index, int wbits, int nmax, float target, float rstep,
  float grow, float shrink, float tail, int border)
{
  local int wg_need, wg_least;
  const int li = (int)get_local_id(0), lj = (int)get_local_id(1);
  const int i = (int)get_group_id(0) * OZAKI_GRADE_TB + li;
  const int j = (int)get_group_id(1) * OZAKI_GRADE_TB + lj;
  int need = 0, least = 0;
  if (0 == li && 0 == lj) {
    wg_need = 0;
    wg_least = 0;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i < M && j < N) {
    global const real_t* const c = c_base + c_index;
    const float p = (float)c[(long)j * ldc + i];
    if (0 != border) {
      const int nzero = out_base[out_index + 1];
      const float n = (float)c[(long)N * ldc + M];
      const float sums = (float)c[(long)N * ldc + i] + (float)c[(long)j * ldc + M];
      need = oz2g_grade_need(p, sums + 2 * n * tail, n, wbits, nmax, target, rstep, grow, shrink);
      least = need;
      if (0 < nzero) {
        const float z = (float)nzero, nlo = (OZAKI_GRADE_ZMAX > nzero) ? (n - z) : 0;
        const float slo = (z < sums) ? (sums - z) : 0;
        least = (0.5f <= nlo) ? oz2g_grade_need(p, slo + 2 * nlo * tail, nlo, wbits, nmax, target, rstep, grow, shrink) : 0;
      }
    }
    else {
      const float n = (float)c[(long)(N + j) * ldc + M + i];
      if (0.5f <= n) {
        const float s = (float)c[(long)(N + j) * ldc + i] + (float)c[(long)j * ldc + M + i] + 2 * n * tail;
        need = oz2g_grade_need(p, s, n, wbits, nmax, target, rstep, grow, shrink);
      }
    }
  }
  atomic_max(&wg_need, need);
  atomic_max(&wg_least, least);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (0 == li && 0 == lj && 0 < wg_need) atomic_max(out_base + out_index, wg_need);
  if (0 == li && 0 == lj && 0 < wg_least) atomic_max(out_base + out_index + 2, wg_least);
}
#endif


#if (OZAKI_3M_KERNELS)
/**
 * Complex 3M on residues (OZAKI_COMPLEX_3M): the preprocessing reads op(X) from the
 * interleaved complex operand, conjugated where asked, and writes the residues of its real
 * and imaginary parts as two sets, set_stride apart, each laid out like a real operand of
 * the same K. One exponent pass over both parts gives them one exponent per row (A) or
 * column (B), which is what makes the residues of their sum the residues of an exact
 * integer sum. The sum set is a separate pass (zgemm3m_sum): taking it from the aligned
 * mantissas would widen them by a bit the extraction's reductions are not sized for.
 */
REQD_WG(BK_PRE, BM_PRE, 1) REQD_SG
kernel void preprocess_a_crt3m(CONSTANT const real_t* restrict z_base, int z_index, int M, int K, int lda, int transa,
  int conj, global char* restrict as_base, /* 2 sets of [NMODULI * M_pad * K_pad] */ long as_index, long set_stride,
  global int* restrict expa_base, int expa_index, int K_pad, int M_pad)
{
  local int row_max_exp[BM_PRE];
  oz2g_grade_t grade; /* no certificate of the 3M operands */
  ulong sq = 0;
  (void)oz2g_prep_a(z_base + z_index, 2, conj, M, K, lda, transa, as_base + as_index, set_stride,
    expa_base + expa_index, K_pad, M_pad, K_pad /*one chunk*/, 0 /*window*/, row_max_exp, &sq, &grade);
  (void)sq;
  (void)grade;
}


/* The B side of preprocess_a_crt3m, over the same three residue layouts preprocess_b_crt_dense stores. */
REQD_WG(BN_PRE, BK_PRE, 1) REQD_SG
kernel void preprocess_b_crt3m(CONSTANT const real_t* restrict z_base, int z_index, int N, int K, int ldb, int transb,
  int conj, global char* restrict bs_base, /* 2 sets of [NMODULI * K_pad * N_pad] */ long bs_index, long set_stride,
  global int* restrict expb_base, int expb_index, int K_pad, int N_pad)
{
  local int col_max_exp[BN_PRE];
  oz2g_grade_t grade[OZAKI_CRT_RUN]; /* no certificate of the 3M operands */
  ulong sq[OZAKI_CRT_RUN];
  (void)oz2g_prep_b(z_base + z_index, 2, conj, N, K, ldb, transb, bs_base + bs_index, set_stride,
    expb_base + expb_index, K_pad, N_pad, K_pad /*one chunk*/, 0 /*window*/, col_max_exp, sq, grade);
  (void)sq;
  (void)grade;
}


/* Set 2 = set 0 + set 1 mod p, element by element over NMODULI planes of plane bytes each. */
kernel void zgemm3m_sum(global uchar* restrict x_base, long x_index, long set_stride, long plane)
{
  global uchar* restrict x = x_base + x_index;
  const long v = (long)get_global_id(0) * 16;
  if (v < plane) {
    int p;
    for (p = 0; p < NMODULI; ++p) {
      const int m = (int)oz2g_moduli[p];
      const long o = (long)p * plane + v;
      /* one 16-byte access per set: a vload16 of bytes may be split into byte loads */
      union { uchar b[16]; uint4 v; } re, im, sum;
      int i;
      re.v = *(global const uint4*)(x + o);
      im.v = *(global const uint4*)(x + set_stride + o);
      UNROLL_FORCE(16) for (i = 0; i < 16; ++i) {
#if defined(OZAKI_SYMRES) && (OZAKI_SYMRES)
        int s = (int)(signed char)re.b[i] + (int)(signed char)im.b[i];
        if (s > (m >> 1)) s -= m;
        if (s < -(m >> 1)) s += m;
        sum.b[i] = (uchar)(signed char)s;
#else
        /* A stored residue may equal m (the sign fold of a zero), so the sum reaches 2m. */
        int s = (int)re.b[i] + (int)im.b[i];
        if (s >= m) s -= m;
        if (s >= m) s -= m;
        sum.b[i] = (uchar)s;
#endif
      }
      *(global uint4*)(x + 2 * set_stride + o) = sum.v;
    }
  }
}


/**
 * Product residues T1 = re*re, T2 = im*im, T3 = sum*sum into Re = T1-T2 (in T1) and Im = T3-T1-T2
 * (in T3). A work-item takes 16 outputs of one tile and walks the tile's moduli, which are tile
 * bytes apart (OZAKI_RES_BASE); the tile comes from the host since this program has none.
 */
kernel void zgemm3m_combine(global uchar* restrict res_base, long res_index, long set_stride, long rplane, long tile)
{
  global uchar* restrict t1 = res_base + res_index;
  global const uchar* restrict t2 = t1 + set_stride;
  global uchar* restrict t3 = t1 + 2 * set_stride;
  const long v = (long)get_global_id(0) * 16;
  if (v < rplane) {
    const long vbase = (v / tile) * NMODULI * tile + v % tile;
    int p;
    for (p = 0; p < NMODULI; ++p) {
      const uint m = oz2g_moduli[p];
      const long o = vbase + (long)p * tile;
      union { uchar b[16]; uint4 v; } r1, r2, r3;
      int i;
      r1.v = *(global const uint4*)(t1 + o);
      r2.v = *(global const uint4*)(t2 + o);
      r3.v = *(global const uint4*)(t3 + o);
      UNROLL_FORCE(16) for (i = 0; i < 16; ++i) {
        /* re below 2m and im below 3m: a subtraction of m that wraps yields the larger value */
        uint re = (uint)r1.b[i] + m - (uint)r2.b[i];
        uint im = (uint)r3.b[i] + 2u * m - (uint)r1.b[i] - (uint)r2.b[i];
        re = min(re, re - m);
        im = min(im, im - m);
        im = min(im, im - m);
        r1.b[i] = (uchar)re;
        r3.b[i] = (uchar)im;
      }
      *(global uint4*)(t1 + o) = r1.v;
      *(global uint4*)(t3 + o) = r3.v;
    }
  }
}
#endif /* OZAKI_3M_KERNELS */


#if (OZAKI_GEMM_KERNELS)
/**
 * gemm_crt_fused: one launch over all moduli, full-K accumulation per modulus, then
 * either the residue store (OZAKI_UNFUSE, reconstructed by gemm_crt_reduce) or the
 * fused reconstruction. Work-group (SG, NTM * NTN, 1), one per output tile.
 */
#if defined(OZAKI_TC_WS) && (OZAKI_TC_WS)
# define OZAKI_GEMM_NSG (NTM * NTN + 2) /* the tile's warps, then the producer's and the issuer's */
#else
# define OZAKI_GEMM_NSG (NTM * NTN)
#endif
REQD_WG(SG, OZAKI_GEMM_NSG, 1) REQD_SG
kernel void gemm_crt_fused(
  CONSTANT const char* restrict as_base, /* As: [NMODULI * M_pad * K_pad] */ long as_index,
  CONSTANT const char* restrict bs_base, /* Bs: [NMODULI * K_pad * N_pad] */ long bs_index,
  CONSTANT const int* restrict expa_base, /* [M] per-row max exponent */ int expa_index,
  CONSTANT const int* restrict expb_base, /* [N] per-col max exponent */ int expb_index,
  global real_t* restrict c_base, int c_index, int M, int N, int K_pad, int N_pad, int ldc, int M_pad, real_t alpha,
  int first
#if defined(OZAKI_UNFUSE) && (OZAKI_UNFUSE)
  /* Residue planes, last so the preceding arguments keep their indices; racc adds to them. */
  , global uchar* restrict res_base, long res_index, int racc
#endif
)
{
  CONSTANT const char* restrict as = as_base + as_index;
  CONSTANT const char* restrict bs = bs_base + bs_index;
  CONSTANT const int* restrict expa = expa_base + expa_index;
  CONSTANT const int* restrict expb = expb_base + expb_index;
  global real_t* restrict c = c_base + c_index;
  const int sg_lid = (int)SGLID();
  const int sg_id = (int)SGID();
  const int tile_m = sg_id / NTN;
  const int tile_n = sg_id % NTN;
  const long a_plane = (long)M_pad * K_pad * OZAKI_AS_ESZ;
  int ib_idx, jb_idx, mi_base, nj_base;
  OZAKI_SWIZZLE_IDX(M, N, ib_idx, jb_idx);
  mi_base = ib_idx * BM + tile_m * XMX_M * RTM;
  nj_base = jb_idx * BN + tile_n * XMX_N * RTN;
#if defined(OZAKI_UNFUSE) && (OZAKI_UNFUSE)
  /* The residue store needs none of these; gemm_crt_reduce reads them instead. */
  (void)expa;
  (void)expb;
  (void)c;
#endif
#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA)
  (void)nj_base; /* the staging tile base is nb_base, per work-group rather than sub-group */
#endif
#if defined(OZAKI_LDS) && (OZAKI_LDS)
  (void)mi_base; /* a unit's rows and columns come from OZAKI_CRT_UNITS */
  (void)nj_base;
#endif
#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA) && defined(OZAKI_TCGEN05) && (OZAKI_TCGEN05)
  (void)mi_base; /* the rows are the work-group's (A by rows into tensor memory), not the sub-group's */
#endif
  /* Bytes, so the carrier's width is in the stride rather than in every use of it. */
  const long b_plane = (long)K_pad * N_pad * OZAKI_BS_ESZ;
#if defined(OZAKI_LDS) && (OZAKI_LDS)
  /* The staged fragments of the rounds kept, and the rounds so far (which slot a round takes). */
  local OZAKI_LDS_FA_T lds_lm[OZAKI_LDS_STAGES * OZAKI_LDS_ROUND / sizeof(OZAKI_LDS_FA_T)];
  local char* const lds_ls = (local char*)lds_lm;
  uint lds_lg = 0;
  /* The unit and those staged after it (OZAKI_CRT_UNITS), and the wave's offset in a tile. */
  CONSTANT const char* lds_ua[OZAKI_LDS_STAGES];
  CONSTANT const char* lds_ub[OZAKI_LDS_STAGES];
  const int lds_mi = tile_m * XMX_M * RTM, lds_nj = tile_n * XMX_N * RTN;
#endif
#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA)
  /* Work-group tile base (staging is cooperative, unlike the per-sub-group MI/NJ). */
  int nb_base = jb_idx * BN;
  const int wt = sg_id * SG + sg_lid;
  local uint4 wg_sb[OZAKI_WGMMA_STAGES * WBSZ]; /* staged B only; A needs none */
#endif
#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA) && defined(OZAKI_TCGEN05) && (OZAKI_TCGEN05)
  /* The stages' mbarriers, where the allocation leaves the tensor-memory base, and the rounds so far. */
  local ulong tc_full[OZAKI_WGMMA_STAGES], tc_empty[OZAKI_WGMMA_STAGES];
  local uint4 wg_sa[OZAKI_WGMMA_STAGES * OZAKI_TC_WASZ]; /* staged A */
  local uint tc_ts;
  uint tc_taddr;
  int tc_round = 0;
#if defined(OZAKI_TC_WS) && (OZAKI_TC_WS)
  /* Per accumulator: its MMAs handed to the tile's warps, and the warps handing it back. */
  local ulong tc_accf[OZAKI_TC_NACC], tc_acce[OZAKI_TC_NACC];
  if (0 == wt) {
    int ac;
    for (ac = 0; ac < OZAKI_TC_NACC; ++ac) {
      OZAKI_NV_INIT(tc_accf + ac, 1);
      OZAKI_NV_INIT(tc_acce + ac, NTM * NTN);
    }
  }
  (void)tc_round;
#endif
  OZAKI_TC_SETUP(sg_id, wt, tc_taddr, tc_ts, tc_full, tc_empty);
#endif
#if defined(OZAKI_UNFUSE) && (OZAKI_UNFUSE)
  /**
   * Unfused: accumulate one modulus, reduce it to a byte per output, store, move on.
   * No group values are kept, so the 2 KB per-work-item frame the fused epilogue
   * needs never exists - which is the whole reason for the second kernel.
   *
   * Units of (modulus, tile), the tile running fastest: a work-group takes every NGRP-th unit
   * from its own on. A grid of one work-group per tile makes that its tile's moduli in order; a
   * smaller grid (persistent) spreads the units over fewer work-groups.
   */
#if defined(OZAKI_LDS) && (OZAKI_LDS)
  { const int ngrp = (int)(get_num_groups(0) * get_num_groups(1));
    const int nunit = NMODULI * OZAKI_TILES_M(M) * OZAKI_TILES_N(N);
    int u = (int)get_group_id(0) + (int)get_num_groups(0) * (int)get_group_id(1), pu, ibu, jbu;
    OZAKI_CRT_UNITS(u, ngrp, nunit, pu, ibu, jbu);
    OZAKI_CRT_KLOOP_PRIME();
    OZAKI_LDS_PP_ENTER(sg_id);
    for (; u < nunit; u += ngrp) {
      OZAKI_ACC_DECL(acc);
      OZAKI_CRT_UNITS(u, ngrp, nunit, pu, ibu, jbu);
      OZAKI_ACC_ZERO_ALL(acc);
      OZAKI_CRT_KLOOP_RUN(acc, pu);
      OZAKI_CRT_STORE_RESIDUES(OZAKI_ACC_FRAGS(acc), pu,
        res_base + res_index + OZAKI_RES_BASE(ibu, jbu, N, sg_id, sg_lid) + (long)pu * OZAKI_RES_TILE, racc);
    }
    OZAKI_LDS_PP_LEAVE(sg_id);
#if (2 < OZAKI_LDS_STAGES)
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory"); /* the rounds staged past the last */
#endif
  }
#elif defined(OZAKI_TC_WS) && (OZAKI_TC_WS)
  /**
   * Warp-specialized: the warp after the tile's produces every unit's rounds in turn (one thread,
   * on "empty"), the next one issues them (one thread, on "full") into the two accumulators by
   * turns, and the tile's warps drain one accumulator (readout, residue store) while the other
   * fills. A handoff of accumulator X: the issuer commits its MMAs so far to tc_accf[X], and the
   * tile's warps arrive on tc_acce[X] once they read it. Unit LU of the work-group goes into
   * accumulator LU%2, so each role waits on its mbarriers in order. OZAKI_TC_WS=2 (bf16) hands
   * over by fold segment instead: segment S of a unit goes into accumulator S%2, the tile's warps
   * fold one while the other fills, and the readout folds the last two into one; both roles
   * count each accumulator's handoffs as they go. The int8 carrier has both loops (OZAKI_TC_BYUNIT)
   * and takes turns by segment only for a K of OZAKI_TC_SEG_KMIN or more.
   */
  (void)nb_base; /* every role derives its tile from the unit */
  { const int ngrp = (int)(get_num_groups(0) * get_num_groups(1));
    const int ntile = OZAKI_TILES_M(M) * OZAKI_TILES_N(N);
    const int nunit = NMODULI * ntile;
    const int nr = DIVUP(K_pad, WBK);
#if (2 == OZAKI_TC_WS)
    const int nfold = OZAKI_TC_NFOLD;
    const int nh = 1 + (nr - 1) / nfold;
#endif
#if (2 != OZAKI_TC_WS) || defined(OZAKI_TC_BYUNIT)
    int lu;
#endif
    const int u0 = (int)get_group_id(0) + (int)get_num_groups(0) * (int)get_group_id(1);
    int u, pu, r;
    if (NTM * NTN == sg_id) { /* the producer */
      if (0 == sg_lid) {
        int g = 0;
        for (u = u0; u < nunit; u += ngrp) {
          pu = u / ntile;
          OZAKI_TILE_IDX(u - pu * ntile, M, N, ib_idx, jb_idx);
          for (r = 0; r < nr; ++r) {
            OZAKI_TC_PRODUCE(as + (long)pu * a_plane, bs + (long)pu * b_plane, K_pad, N_pad, jb_idx * BN, r * WBK,
              g + r, wg_sb, wg_sa, ib_idx * BM, tc_full, tc_empty);
          }
          g += nr;
        }
      }
    }
    else if (NTM * NTN + 1 == sg_id) { /* the issuer */
      if (0 == sg_lid) {
#if (2 == OZAKI_TC_WS)
# if defined(OZAKI_TC_BYUNIT)
        if (OZAKI_TC_SEG_KMIN <= K_pad)
# endif
        { /* segment S of a unit (NFOLD rounds) into accumulator S%2 */
          int g = 0, hs[OZAKI_TC_NACC] = {0}; /* handoffs of every accumulator so far */
          for (u = u0; u < nunit; u += ngrp) {
            int s;
            for (s = 0; s < nh; ++s) {
              const int ac = (s & 1), r1 = min((s + 1) * nfold, nr);
              const int hc = hs[ac];
              const uint ta = tc_taddr + (uint)(ac * BN);
              if (0 < hc) { /* the tile's warps folded or read what it held */
                OZAKI_NV_WAIT(tc_acce + ac, (hc - 1) & 1);
                OZAKI_TC_FENCE_AFTER();
              }
              for (r = s * nfold; r < r1; ++r) { /* a unit's first two segments start their accumulators */
                OZAKI_TC_ISSUE(g + r, 2 > s && s * nfold == r, wg_sb, wg_sa, ta, tc_full, tc_empty);
              }
              OZAKI_TC_COMMIT(tc_accf + ac);
              ++hs[ac];
            }
            g += nr;
          }
        }
#endif
#if (2 != OZAKI_TC_WS) || defined(OZAKI_TC_BYUNIT)
# if (2 == OZAKI_TC_WS)
        else
# endif
        { /* unit LU into accumulator LU%2 */
          int g = 0;
          for (u = u0, lu = 0; u < nunit; u += ngrp, ++lu) {
            const int ac = lu & 1;
            const uint ta = tc_taddr + (uint)(ac * BN);
            if (2 <= lu) { /* the tile's warps read what it held two units back */
              OZAKI_NV_WAIT(tc_acce + ac, ((lu >> 1) - 1) & 1);
              OZAKI_TC_FENCE_AFTER();
            }
            for (r = 0; r < nr; ++r) {
              OZAKI_TC_ISSUE(g + r, 0 == r, wg_sb, wg_sa, ta, tc_full, tc_empty);
            }
            OZAKI_TC_COMMIT(tc_accf + ac);
            g += nr;
          }
        }
#endif
      }
    }
    else { /* the tile's warps, each on its 16 rows of the accumulators */
      const uint rl = tc_taddr + ((uint)(32 * (sg_id % 4) + 16 * (sg_id / 4)) << 16);
#if (2 == OZAKI_TC_WS)
# if defined(OZAKI_TC_BYUNIT)
      if (OZAKI_TC_SEG_KMIN <= K_pad)
# endif
      { /* fold every segment but the last two, which the readout combines */
        int hs[OZAKI_TC_NACC] = {0};
        for (u = u0; u < nunit; u += ngrp) {
          int s;
          pu = u / ntile;
          OZAKI_TILE_IDX(u - pu * ntile, M, N, ib_idx, jb_idx);
          for (s = 0; s < nh - 2; ++s) {
            const int ac = (s & 1);
            const uint ra = rl + (uint)(ac * BN);
            OZAKI_NV_WAIT(tc_accf + ac, hs[ac] & 1);
            OZAKI_NV_SYNCWARP();
            OZAKI_TC_FENCE_AFTER();
            OZAKI_TC_FOLD_BODY(ra, pu);
            OZAKI_TC_FENCE_BEFORE();
            OZAKI_NV_SYNCWARP();
            if (0 == sg_lid) OZAKI_NV_ARRIVE(tc_acce + ac);
            ++hs[ac];
          }
          { /* the readout: the last segment's accumulator folded into the other one's, if two */
            const int ay = (1 < nh ? ((nh - 2) & 1) : 0), ax = (1 < nh ? ((nh - 1) & 1) : 1);
            const uint ry = rl + (uint)(ay * BN);
            OZAKI_ACC_DECL(acc);
            int rn;
            OZAKI_NV_WAIT(tc_accf + ay, hs[ay] & 1);
            if (1 < nh) OZAKI_NV_WAIT(tc_accf + ax, hs[ax] & 1);
            OZAKI_NV_SYNCWARP();
            OZAKI_TC_FENCE_AFTER();
            UNROLL_FORCE(RTN / 8) for (rn = 0; rn < RTN / 8; ++rn) {
              OZAKI_TC_LOAD8(ry + rn * 64, OZAKI_ACC_FRAGS(acc) + rn * 8);
            }
            if (1 < nh) OZAKI_TC_FOLD2_REGS(rl + (uint)(ax * BN), pu, OZAKI_ACC_FRAGS(acc));
            OZAKI_TC_FENCE_BEFORE();
            OZAKI_NV_SYNCWARP();
            if (0 == sg_lid) {
              OZAKI_NV_ARRIVE(tc_acce + ay);
              if (1 < nh) OZAKI_NV_ARRIVE(tc_acce + ax);
            }
            ++hs[ay];
            if (1 < nh) ++hs[ax];
            OZAKI_CRT_STORE_RESIDUES(OZAKI_ACC_FRAGS(acc), pu,
              res_base + res_index + OZAKI_RES_BASE(ib_idx, jb_idx, N, sg_id, sg_lid) + (long)pu * OZAKI_RES_TILE,
              racc);
          }
        }
      }
#endif
#if (2 != OZAKI_TC_WS) || defined(OZAKI_TC_BYUNIT)
# if (2 == OZAKI_TC_WS)
      else
# endif
      { /* a unit's accumulator is read while the next unit fills the other one */
        for (u = u0, lu = 0; u < nunit; u += ngrp, ++lu) {
          const int ac = lu & 1;
          const uint ra = rl + (uint)(ac * BN);
          pu = u / ntile;
          OZAKI_TILE_IDX(u - pu * ntile, M, N, ib_idx, jb_idx);
          { /* the readout fills every accumulator register, which live only from here */
            OZAKI_ACC_DECL(acc);
            int rn;
            OZAKI_NV_WAIT(tc_accf + ac, (lu >> 1) & 1);
            OZAKI_NV_SYNCWARP();
            OZAKI_TC_FENCE_AFTER();
            UNROLL_FORCE(RTN / 8) for (rn = 0; rn < RTN / 8; ++rn) {
              OZAKI_TC_LOAD8(ra + rn * 64, OZAKI_ACC_FRAGS(acc) + rn * 8);
            }
            OZAKI_TC_FENCE_BEFORE();
            OZAKI_NV_SYNCWARP();
            if (0 == sg_lid) OZAKI_NV_ARRIVE(tc_acce + ac);
            OZAKI_CRT_STORE_RESIDUES(OZAKI_ACC_FRAGS(acc), pu,
              res_base + res_index + OZAKI_RES_BASE(ib_idx, jb_idx, N, sg_id, sg_lid) + (long)pu * OZAKI_RES_TILE,
              racc);
          }
        }
      }
#endif
    }
  }
#else
  /* the tile's bases are the unit's, which the K-loop reads by name */
  { const int ngrp = (int)(get_num_groups(0) * get_num_groups(1));
    const int ntile = OZAKI_TILES_M(M) * OZAKI_TILES_N(N);
    const int nunit = NMODULI * ntile;
    int u = (int)get_group_id(0) + (int)get_num_groups(0) * (int)get_group_id(1);
    UNROLL_OUTER(1) for (; u < nunit; u += ngrp) {
      const int pu = u / ntile;
      OZAKI_ACC_DECL(acc);
      OZAKI_TILE_IDX(u - pu * ntile, M, N, ib_idx, jb_idx);
      mi_base = ib_idx * BM + tile_m * XMX_M * RTM;
      nj_base = jb_idx * BN + tile_n * XMX_N * RTN;
#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA)
      nb_base = jb_idx * BN;
#endif
      OZAKI_ACC_ZERO_ALL(acc);
      OZAKI_CRT_KLOOP_RUN(acc, pu);
      OZAKI_CRT_STORE_RESIDUES(OZAKI_ACC_FRAGS(acc), pu,
        res_base + res_index + OZAKI_RES_BASE(ib_idx, jb_idx, N, sg_id, sg_lid) + (long)pu * OZAKI_RES_TILE, racc);
    }
  }
#endif
#elif OZAKI_HIER
  /* One group of HIER_GS moduli at a time into group_res; level 1 folds each into gval_all. */
#define GRP_RES_STRIDE (RTM * RTN * HIER_GS * XMX_FRAG)
#define GVAL_ALL_STRIDE (RTM * RTN * HIER_NGROUPS * XMX_FRAG)
  uint group_res[GRP_RES_STRIDE];
  uint gval_all[GVAL_ALL_STRIDE];
  { SINT gidx;
    for (gidx = 0; gidx < HIER_NGROUPS; ++gidx) {
      const int group_lo = gidx * HIER_GS;
      int pidx_base, ri;
      for (ri = 0; ri < GRP_RES_STRIDE; ++ri) group_res[ri] = 0;
      UNROLL_OUTER(1) for (pidx_base = group_lo; pidx_base < group_lo + HIER_GS && pidx_base < NMODULI; pidx_base += PB) {
        OZAKI_ACC_DECL(acc);
        OZAKI_ACC_ZERO_ALL(acc);
        OZAKI_CRT_KLOOP_REDUCE(acc, pidx_base, group_lo, HIER_GS, group_res);
      }
#if !defined(SKIP_GARNER) || (0 == SKIP_GARNER)
      { int rm, rn;
        UNROLL_FORCE(RTM) for (rm = 0; rm < RTM; ++rm) {
          UNROLL_FORCE(RTN) for (rn = 0; rn < RTN; ++rn) {
            OZAKI_CRT_L1_STORE(group_res + (rm * RTN + rn) * HIER_GS * XMX_FRAG,
              gval_all + (rm * RTN + rn) * HIER_NGROUPS * XMX_FRAG, gidx);
          }
        }
      }
#endif
    }
  }
#if !defined(SKIP_GARNER) || (0 == SKIP_GARNER)
  { int rm, rn;
    UNROLL_FORCE(RTM) for (rm = 0; rm < RTM; ++rm) {
      UNROLL_FORCE(RTN) for (rn = 0; rn < RTN; ++rn) {
        OZAKI_CRT_STORE(gval_all + (rm * RTN + rn) * HIER_NGROUPS * XMX_FRAG, expa, expb, c, M, N,
          mi_base + rm * XMX_M, nj_base + rn * XMX_N, sg_lid, ldc, alpha, first);
      }
    }
  }
#endif
#else /* !OZAKI_HIER */
  /**
   * Per-modulus residues stay private: lanes accumulate different columns, so SLM
   * would need a lane dimension and NTM*NTN*SG*RES_STRIDE exceeds it. Private lets
   * the compiler spill by liveness (cold in the K-loop, hot in the epilogue).
   */
#define RES_STRIDE (RTM * RTN * NMODULI * XMX_FRAG)
  uint residues[RES_STRIDE];
  { SINT pidx_base;
    int ri;
    for (ri = 0; ri < RES_STRIDE; ++ri) residues[ri] = 0;
    UNROLL_OUTER(1) for (pidx_base = 0; pidx_base < NMODULI; pidx_base += PB) {
      OZAKI_ACC_DECL(acc);
      OZAKI_ACC_ZERO_ALL(acc);
      OZAKI_CRT_KLOOP_REDUCE(acc, pidx_base, 0, NMODULI, residues);
    }
  }
#if !defined(SKIP_GARNER) || (0 == SKIP_GARNER)
  { int rm, rn;
    UNROLL_FORCE(RTM) for (rm = 0; rm < RTM; ++rm) {
      UNROLL_FORCE(RTN) for (rn = 0; rn < RTN; ++rn) {
        OZAKI_CRT_STORE(residues + (rm * RTN + rn) * NMODULI * XMX_FRAG, expa, expb, c, M, N,
          mi_base + rm * XMX_M, nj_base + rn * XMX_N, sg_lid, ldc, alpha, first);
      }
    }
  }
#endif
#endif /* OZAKI_HIER */
#if defined(OZAKI_WGMMA) && (OZAKI_WGMMA) && defined(OZAKI_TCGEN05) && (OZAKI_TCGEN05)
  OZAKI_TC_TEARDOWN(sg_id, tc_taddr);
#endif
}


#if defined(OZAKI_UNFUSE) && (OZAKI_UNFUSE) && OZAKI_HIER
/**
 * Reconstruct C from the residue planes gemm_crt_fused wrote. Launched with the
 * GEMM's geometry, so a work-item reconstructs the outputs it accumulated and the
 * blocked residue layout needs no index translation. The register tile's sub-tiles
 * are strided over a third dimension the host sizes to the tile count: a memory-bound
 * pass wants the work-groups a 4x4 register tile takes from a small problem, while
 * a large one already has them and pays per work-group.
 *
 * Outputs outside, moduli inside, so only HIER_NGROUPS group values are live and
 * the reconstruction stays in registers. Moduli past NMODULI in a partial group
 * contribute zero, as the fused path's cleared group_res does, which keeps the two
 * bit-identical and keeps this from reading past the last plane.
 *
 * A tile's sub-groups may span several work-groups (OZAKI_RED_NWG): with MFMA at most four
 * share one, since a larger work-group lowers the registers a wave may hold and the
 * reconstruction then spills. libxstream_ozaki_launch_reduce applies the same rule.
 *
 * A sub-tile's fragment elements are reconstructed OZAKI_RED_RUN at a time: with MFMA the
 * four rows a lane holds in one column, so a quarter of the residues is live at once and
 * more waves fit a SIMD, else all of them.
 */
#if defined(AMD_MFMA) && (AMD_MFMA) && (4 < (NTM * NTN)) && (0 == ((NTM * NTN) % 4))
# define OZAKI_RED_NSG 4
#else
# define OZAKI_RED_NSG (NTM * NTN)
#endif
#if defined(AMD_MFMA) && (AMD_MFMA)
# define OZAKI_RED_RUN 4
#else
# define OZAKI_RED_RUN XMX_FRAG
#endif
#define OZAKI_RED_NWG ((NTM * NTN) / OZAKI_RED_NSG)
REQD_WG(SG, OZAKI_RED_NSG, 1) REQD_SG
kernel void gemm_crt_reduce(CONSTANT const uchar* restrict res_base, /* [tiles * NMODULI * OZAKI_RES_TILE] */ long res_index,
  CONSTANT const int* restrict expa_base, int expa_index, CONSTANT const int* restrict expb_base, int expb_index,
  global real_t* restrict c_base, int c_index, int M, int N, int ldc, real_t alpha, int first)
{
  CONSTANT const uchar* restrict res = res_base + res_index;
  CONSTANT const int* restrict expa = expa_base + expa_index;
  CONSTANT const int* restrict expb = expb_base + expb_index;
  global real_t* restrict c = c_base + c_index;
  const int sg_lid = (int)SGLID();
  const int sg_id = ((int)get_group_id(1) % OZAKI_RED_NWG) * OZAKI_RED_NSG + (int)SGID();
  const int tile_m = sg_id / NTN;
  const int tile_n = sg_id % NTN;
  const int nsplit = (int)get_global_size(2);
  int ib_idx, jb_idx, s;
#if (1 < OZAKI_RED_NWG)
  OZAKI_TILE_IDX((int)get_group_id(0) + OZAKI_TILES_M(M) * ((int)get_group_id(1) / OZAKI_RED_NWG), M, N, ib_idx, jb_idx);
#else
  OZAKI_SWIZZLE_IDX(M, N, ib_idx, jb_idx);
#endif
  for (s = (int)get_global_id(2); s < RTM * RTN; s += nsplit) {
    const int rm = s / RTN, rn = s % RTN;
    const long rbase = OZAKI_RES_BASE(ib_idx, jb_idx, N, sg_id, sg_lid);
    const int mi = ib_idx * BM + (tile_m * RTM + rm) * XMX_M, nj = jb_idx * BN + (tile_n * RTN + rn) * XMX_N;
    int ms0;
    /* Not unrolled: a chunk's loads are not to be issued ahead with the next chunk's. */
    UNROLL_FORCE(1) for (ms0 = 0; ms0 < XMX_FRAG; ms0 += OZAKI_RED_RUN) {
      uint gval_all[HIER_NGROUPS * OZAKI_RED_RUN];
      int gidx;
      UNROLL_FORCE(HIER_NGROUPS) for (gidx = 0; gidx < HIER_NGROUPS; ++gidx) {
        oz2g_res_word_t w[HIER_GS * (OZAKI_RED_RUN / OZAKI_RES_PACK)];
        int ms, pg;
        UNROLL_FORCE(HIER_GS) for (pg = 0; pg < HIER_GS; ++pg) {
          const int pidx = gidx * HIER_GS + pg;
          UNROLL_FORCE(OZAKI_RED_RUN / OZAKI_RES_PACK) for (ms = 0; ms < OZAKI_RED_RUN; ms += OZAKI_RES_PACK) {
            const long off = rbase + OZAKI_RES_OFF(rm, rn, ms0 + ms) + (long)pidx * OZAKI_RES_TILE;
            w[pg * (OZAKI_RED_RUN / OZAKI_RES_PACK) + ms / OZAKI_RES_PACK] = (pidx < NMODULI)
              ? *(CONSTANT const oz2g_res_word_t*)(res + off) : 0u;
          }
        }
        UNROLL_FORCE(OZAKI_RED_RUN) for (ms = 0; ms < OZAKI_RED_RUN; ++ms) {
          uint r[HIER_GS];
          UNROLL_FORCE(HIER_GS) for (pg = 0; pg < HIER_GS; ++pg) {
            r[pg] = (uint)(w[pg * (OZAKI_RED_RUN / OZAKI_RES_PACK) + ms / OZAKI_RES_PACK]
              >> (OZAKI_RES_BITS * (ms % OZAKI_RES_PACK))) & OZAKI_RES_MASK;
          }
          gval_all[gidx * OZAKI_RED_RUN + ms] = OZAKI_L1_RECONSTRUCT(r, gidx);
        }
      }
      OZAKI_CRT_STORE_FRAGS(gval_all, ms0, OZAKI_RED_RUN, expa, expb, c, M, N, mi, nj, sg_lid, ldc, alpha, first);
    }
  }
}
#endif /* OZAKI_UNFUSE */
#endif /* OZAKI_GEMM_KERNELS */
