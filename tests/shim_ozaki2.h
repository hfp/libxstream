/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef SHIM_OZAKI2_H
#define SHIM_OZAKI2_H

/**
 * Ozaki scheme 2 on the host through libxstream_cpu_begin.h: the shipped kernels,
 * driven the way src/libxstream_ozaki_gemm.c drives them. A flavor is one translation
 * unit that states the build parameters before including this header, because the
 * precision and the reconstruction tables are compile-time and one unit holds one
 * of each.
 *
 * The generic path only (INTEL=0, NV=0), which is the one a device-less machine can
 * reach: the preprocessing, the scalar residue GEMM, the reconstruction as a pass
 * of its own, and the host's own tables.
 * The work-group models follow from the kernels rather than from a choice.
 * Preprocessing shares a row's exponent across lanes through local memory,
 * so it runs as 1x1 work-groups (the flavor compiles BM_PRE, BN_PRE and BK_PRE as 1,
 * which only these kernels read); the GEMM and the reduction give every lane its
 * own column and share nothing, so their lanes run one after the other within
 * the work-group shape the host launches.
 *
 * Two kinds of operand, both held to a bound in the significand the flavor keeps.
 * The reconstruction rounds even where nothing else does: alignment scales every
 * element to the full significand, so the CRT recovers an integer of about twice
 * that width, and Horner forms it in floating point a group at a time. The device
 * does the same (one unit of 49 on a GPU for 3-bit operands), hence a result is not
 * bit-exact, and the bound is a few units of it. Small integers lose nothing in the
 * alignment, which leaves that rounding alone and makes their bound the tight one;
 * operands with spread exponents add what alignment truncates. A wrong index, sign,
 * or table entry is off by far more than either.
 *
 * Buffers the host leaves to the kernels to write in full are poisoned rather than
 * zeroed, so a byte a kernel fails to write corrupts the result instead of passing
 * as the zero it happens to be.
 */

#include <libxs/libxs_macros.h>

/**
 * The device part, which every flavor shares: the generic path with the tile
 * tests/kernels.c takes from the host's build strings. The preprocessing extents
 * are 1 because only a 1x1 work-group can run those kernels here; the padding
 * keeps the host's (SHIM_OZ2_BM_PRE, SHIM_OZ2_BK_PRE). A flavor states the rest:
 * precision, the tables for its modulus count, and the reconstruction mode.
 */
#define BK 32
#define KU 2
#define RC 8
#define SG 16
#define INTEL 0
#define NV 0
#define BM_PRE 1
#define BN_PRE 1
#define BK_PRE 1
/* The per-element certificate shares its tile through local memory as well. */
#define OZAKI_GRADE_TB 1
#define OZAKI_GRADE_KERNELS 1
#define CONSTANT global
#define LU 0
#define BM 64
#define BN 64
#define RTM 2
#define RTN 2
#define OZAKI_BOUNDS 1
/* The flavors run K-chunks, built as under LIBXSTREAM_OZAKI_KCHUNK. */
#if !defined(OZAKI_KCHUNKED)
# define OZAKI_KCHUNKED 1
#endif

#include <libxstream/opencl/libxstream_cpu_begin.h>
#include "../src/kernels/libxstream_ozaki2.cl"
#include <libxstream/opencl/libxstream_cpu_end.h>

/**
 * The host's own preprocessing extents, from which it derives the padding. Not the
 * kernel's BM_PRE and BK_PRE, which the flavor compiles as 1: the padding belongs
 * to the layout both producer and consumer agree on, not to a work-group shape.
 */
#define SHIM_OZ2_BM_PRE 16
#define SHIM_OZ2_BK_PRE 32
/* the shortest K-chunk the host allows */
#define SHIM_OZ2_KCMIN LIBXS_MAX(KU * SHIM_OZ2_BK_PRE, 64)
#define SHIM_OZ2_POISON 0xA5
#define SHIM_OZ2_UPDIV(N, UP) (((N) + (UP) - 1) / (UP))
#define SHIM_OZ2_UP(N, UP) (SHIM_OZ2_UPDIV(N, UP) * (UP))
/* Lanes of the work-group shape the host launches the GEMM and the reduction with. */
#define SHIM_OZ2_NTM (BM / (XMX_M * RTM))
#define SHIM_OZ2_NTN (BN / (XMX_N * RTN))
/* The certificates, where the flavor builds the kernels for them (OZAKI_CERTIFY). */
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
# define SHIM_OZ2_CERT_ARGS(CERT) , CERT, 0
#else
# define SHIM_OZ2_CERT_ARGS(CERT)
#endif
/* The accuracy certificate's statistics, where the flavor builds the kernels for them (OZAKI_GRADE). */
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
# define SHIM_OZ2_GRADE_ARGS(GRADE) , GRADE, 0
#else
# define SHIM_OZ2_GRADE_ARGS(GRADE)
#endif

/**
 * Work-groups in turn and, within each, its lanes in turn: only right for a
 * kernel whose lanes share nothing, which is what the header comment establishes
 * for each kernel launched this way.
 */
#define SHIM_OZ2_LAUNCH(G0, G1, G2, L0, L1, CALL) do { \
  int shim_oz2_g0_, shim_oz2_g1_, shim_oz2_g2_, shim_oz2_l0_, shim_oz2_l1_; \
  LIBXSTREAM_CPU_GRID(G0, G1, G2); \
  for (shim_oz2_g2_ = 0; shim_oz2_g2_ < (G2); ++shim_oz2_g2_) { \
    for (shim_oz2_g1_ = 0; shim_oz2_g1_ < (G1); ++shim_oz2_g1_) { \
      for (shim_oz2_g0_ = 0; shim_oz2_g0_ < (G0); ++shim_oz2_g0_) { \
        for (shim_oz2_l1_ = 0; shim_oz2_l1_ < (L1); ++shim_oz2_l1_) { \
          for (shim_oz2_l0_ = 0; shim_oz2_l0_ < (L0); ++shim_oz2_l0_) { \
            LIBXSTREAM_CPU_WORKITEM(shim_oz2_g0_, shim_oz2_g1_, shim_oz2_g2_, \
              shim_oz2_l0_, shim_oz2_l1_, L0, L1); \
            CALL; \
          } \
        } \
      } \
    } \
  } \
} while (0)


typedef struct {
  int m, n, k;
  char transa, transb;
  real_t alpha, beta;
  /* work-groups along the reduction's third dimension, as the host spreads them */
  int nsplit;
  /* K-chunk of the residues and of the GEMM launches (0: one chunk) */
  int kchunk;
  /* 0: small integers (lossless alignment), 1: spread exponents */
  int kind;
} shim_oz2_case_t;


static unsigned int shim_oz2_next(unsigned int* seed);
static void shim_oz2_fill(real_t z[], size_t n, int kind, unsigned int* seed);
static int shim_oz2_kpad(const char as[], const char bs[], int M, int N, int K, int k_pad, int k_chunk, int m_pad, int n_pad);
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
static int shim_oz2_cert(const real_t x[], int n, int K, int ld, int trans, int cert);
#endif
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
static int shim_oz2_grade(const real_t x[], int n, int K, int ld, int trans, const int stats[]);
#endif
static int shim_oz2_run(const shim_oz2_case_t* cs, unsigned int seed);
static int shim_ozaki2(const char flavor[]);


static unsigned int shim_oz2_next(unsigned int* seed)
{
  *seed = *seed * 1103515245U + 12345U;
  return *seed >> 16;
}


/**
 * Small integers in [-3, 3], or values in (-1, 1) at exponents 2^-4 to 2^4, both
 * exact in either precision: whatever the kernels lose is theirs.
 */
static void shim_oz2_fill(real_t z[], size_t n, int kind, unsigned int* seed)
{
  size_t i;
  for (i = 0; i < n; ++i) {
    if (0 == kind) {
      z[i] = (real_t)((int)(shim_oz2_next(seed) % 7) - 3);
    }
    else {
      const int mant = (int)(shim_oz2_next(seed) % 2001) - 1000;
      const int e = (int)(shim_oz2_next(seed) % 9) - 4;
      z[i] = (real_t)ldexp((double)mant / 1024.0, e);
    }
  }
}


/**
 * The preprocessing's contract for the padding: every residue past K, and of a row from M
 * or a column from N, is zero, which is what lets the host zero no plane at all. The
 * product cannot show a breach on one side while the other still holds its zeros there (a
 * residue times zero is zero), so the planes are read directly, through the kernels' own
 * indexing so that the layout is theirs.
 */
static int shim_oz2_kpad(const char as[], const char bs[], int M, int N, int K, int k_pad, int k_chunk, int m_pad, int n_pad)
{
  int result = EXIT_SUCCESS, p, r, k, e;
  for (p = 0; p < NMODULI && EXIT_SUCCESS == result; ++p) {
    for (k = 0; k < k_pad && EXIT_SUCCESS == result; ++k) {
      int k0, kc;
      OZAKI_KCHUNK(k, k_chunk, k_pad, k0, kc);
      for (r = (K <= k ? 0 : M); r < m_pad && EXIT_SUCCESS == result; ++r) {
        const long ia = (long)k0 * m_pad * NMODULI + (long)p * m_pad * kc + OZAKI_IDX_AS(r, k - k0, kc);
        for (e = 0; e < OZAKI_AS_ESZ && EXIT_SUCCESS == result; ++e) {
          if (0 != as[ia * OZAKI_AS_ESZ + e]) {
            fprintf(stderr, "shim: ozaki2 A residue %d of row %d is not zero at k=%d (M=%d K=%d)\n", p, r, k, M, K);
            result = EXIT_FAILURE;
          }
        }
      }
      for (r = (K <= k ? 0 : N); r < n_pad && EXIT_SUCCESS == result; ++r) {
        const long ib = (long)k0 * n_pad * NMODULI + (long)p * kc * n_pad + OZAKI_IDX_BS(k - k0, r, n_pad, kc);
        for (e = 0; e < OZAKI_BS_ESZ && EXIT_SUCCESS == result; ++e) {
          if (0 != bs[ib * OZAKI_BS_ESZ + e]) {
            fprintf(stderr, "shim: ozaki2 B residue %d of column %d is not zero at k=%d (N=%d K=%d)\n", p, r, k, N, K);
            result = EXIT_FAILURE;
          }
        }
      }
    }
  }
  return result;
}


#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
/**
 * A certificate against the norms formed here from the same alignment, over n vectors of K
 * elements, element k of vector i at x[k + i * ld] if trans, else at x[i + k * ld] (A's rows,
 * or B's columns with trans inverted): never below the largest squared norm of the aligned
 * integers, which is what it bounds, and above it by no more than rounding every element up
 * to OZAKI_CERT_BITS bits and the sum up to a float adds. The low side is what keeps the
 * moduli exact; the high side is what makes them few.
 */
static int shim_oz2_cert(const real_t x[], int n, int K, int ld, int trans, int cert)
{
  const long double unit = (long double)ldexp(1.0, OZAKI_CERT_SHIFT);
  long double lo = 0, hi = 0, got;
  float value;
  int result = EXIT_SUCCESS, i, k;
  for (i = 0; i < n; ++i) {
    long double t = 0, s = 0;
    int emax = 0, nz = 0, e;
    for (k = 0; k < K; ++k) {
      const double v = (double)(trans ? x[k + (size_t)i * ld] : x[i + (size_t)k * ld]);
      if (0 != v) {
        (void)frexp(v, &e);
        if (0 == nz || emax < e) emax = e;
        nz = 1;
      }
    }
    for (k = 0; k < K && 0 != nz; ++k) {
      const double v = (double)(trans ? x[k + (size_t)i * ld] : x[i + (size_t)k * ld]);
      const long double u = (long double)floor(ldexp(fabs(v), MANT_BITS + 1 - MANT_TRUNC - emax));
      t += u * u;
      s += u;
    }
    if (lo < t) lo = t;
    if (hi < t + 2 * unit * s + K * unit * unit) hi = t + 2 * unit * s + K * unit * unit;
  }
  memcpy(&value, &cert, sizeof(value));
  got = (long double)value * unit * unit;
  if (got < lo * (1 - (long double)ldexp(1.0, -40)) || hi * (1 + (long double)ldexp(1.0, -22)) < got) {
    fprintf(stderr, "shim: ozaki2 %dx%d certificate %.17Lg outside [%.17Lg, %.17Lg]\n", n, K, got, lo, hi);
    result = EXIT_FAILURE;
  }
  return result;
}
#endif


#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
static int shim_oz2_need(const real_t a[], int lda, int ta, const real_t b[], int ldb, int tb, int i, int j, int K,
  double target, int nmax, long double* pabs);
static int shim_oz2_stacked(const real_t a[], int lda, int ta, const real_t b[], int ldb, int tb, int M, int N, int K,
  const int expa[], const int expb[], double target, int nmax, int border, int* settled);
static int shim_oz2_elem(const real_t a[], int lda, int ta, const real_t b[], int ldb, int tb, int M, int N, int K,
  const int expa[], const int expb[]);
static int shim_oz2_sound(const real_t a[], int lda, int ta, const real_t b[], int ldb, int tb, int M, int N, int K,
  const real_t c[], const real_t c0[], int ldc, int first, real_t alpha, real_t beta);
#endif
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
/**
 * The certificate's statistics against those formed here from the same alignment, over n
 * vectors as shim_oz2_cert takes them: the largest sum of the aligned magnitudes, rounded
 * down OZAKI_GRADE_SHIFT bits per element, with one unit per nonzero element (rounded up to a
 * float), the smallest sum without (rounded down, as its complement), and the largest counts
 * of elements below 2^-t of the alignment. Vectors of zeros take no part. All exact.
 */
static int shim_oz2_grade(const real_t x[], int n, int K, int ld, int trans, const int stats[])
{
  const int width = MANT_BITS + 1 - MANT_TRUNC;
  int expect[2 + OZAKI_GRADE_NT], result = EXIT_SUCCESS, i, k, t;
  memset(expect, 0, sizeof(expect));
  for (i = 0; i < n; ++i) {
    double s = 0;
    int emax = 0, nz = 0, e, c[OZAKI_GRADE_NT];
    memset(c, 0, sizeof(c));
    for (k = 0; k < K; ++k) {
      const double v = (double)(trans ? x[k + (size_t)i * ld] : x[i + (size_t)k * ld]);
      if (0 != v) {
        (void)frexp(v, &e);
        if (0 == nz || emax < e) emax = e;
        ++nz;
      }
    }
    for (k = 0; k < K && 0 != nz; ++k) {
      const double v = (double)(trans ? x[k + (size_t)i * ld] : x[i + (size_t)k * ld]);
      const double q = floor(ldexp(fabs(v), width - emax));
      s += floor(ldexp(q, -OZAKI_GRADE_SHIFT));
      for (t = 0; t < OZAKI_GRADE_NT; ++t) {
        if (q < ((width > t + 1) ? ldexp(1.0, width - t - 1) : 1.0)) ++c[t];
      }
    }
    if (0 != nz) {
      const int hi = libxstream_cpu_as_int(libxstream_cpu_float_rtp((libxstream_cpu_ulong_t)(s + nz)));
      const int lo = OZAKI_GRADE_INF - libxstream_cpu_as_int(libxstream_cpu_float_rtn((libxstream_cpu_ulong_t)s));
      if (expect[0] < hi) expect[0] = hi;
      if (expect[1] < lo) expect[1] = lo;
      for (t = 0; t < OZAKI_GRADE_NT; ++t) {
        if (expect[2 + t] < c[t]) expect[2 + t] = c[t];
      }
    }
  }
  for (t = 0; t < 2 + OZAKI_GRADE_NT && EXIT_SUCCESS == result; ++t) {
    if (expect[t] != stats[t]) {
      fprintf(stderr, "shim: ozaki2 %dx%d statistic %d is %d instead of %d\n", n, K, t, stats[t], expect[t]);
      result = EXIT_FAILURE;
    }
  }
  return result;
}
#endif


#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
/**
 * Windows output (i, j) needs by the per-element certificate (grade_elem), formed here in long
 * double from its row of A and column of B, each in units of its own alignment, with one K-group
 * (rstep 2): 0 without a product of two nonzero factors, nmax + 1 for none. pabs receives the
 * sum of |a||b| itself.
 */
static int shim_oz2_need(const real_t a[], int lda, int ta, const real_t b[], int ldb, int tb, int i, int j, int K,
  double target, int nmax, long double* pabs)
{
  const int width = MANT_BITS + 1 - MANT_TRUNC, sig = MANT_BITS + 1;
  long double p = 0, s = 0;
  int ea = 0, eb = 0, ha = 0, hb = 0, e, k, n = 0, w, need = 0;
  *pabs = 0;
  for (k = 0; k < K; ++k) {
    const double x = (double)(ta ? a[k + (size_t)i * lda] : a[i + (size_t)k * lda]);
    const double y = (double)(tb ? b[j + (size_t)k * ldb] : b[k + (size_t)j * ldb]);
    if (0 != x) {
      (void)frexp(x, &e);
      if (0 == ha++ || ea < e) ea = e;
    }
    if (0 != y) {
      (void)frexp(y, &e);
      if (0 == hb++ || eb < e) eb = e;
    }
  }
  for (k = 0; k < K; ++k) {
    const double x = (double)(ta ? a[k + (size_t)i * lda] : a[i + (size_t)k * lda]);
    const double y = (double)(tb ? b[j + (size_t)k * ldb] : b[k + (size_t)j * ldb]);
    if (0 != x && 0 != y) {
      const long double xa = ldexp(fabs(x), -ea), yb = ldexp(fabs(y), -eb);
      p += xa * yb;
      s += xa + yb;
      *pabs += (long double)fabs(x) * fabs(y);
      ++n;
    }
  }
  if (0 != n) {
    need = nmax + 1;
    for (w = 1; w <= nmax && nmax < need; ++w) {
      const long double t = target - w * (w + 1);
      if (0 < t && ldexp(1.0, -w * width) * (s + 2 * (w - 1) * n) <= t * ldexp(1.0, -sig) * p) need = w;
    }
  }
  return need;
}


/**
 * The per-element certificate as one more GEMM (grade_stack, grade_check), with the product of
 * the stacked or bordered operands formed here in long double where the host has the emulation
 * form it: the windows it certifies, nmax + 1 for none, -1 if out of memory. Bordered operands
 * are settled where the zero elements cannot leave the stacked ones a lower count.
 */
static int shim_oz2_stacked(const real_t a[], int lda, int ta, const real_t b[], int ldb, int tb, int M, int N, int K,
  const int expa[], const int expb[], double target, int nmax, int border, int* settled)
{
  const int width = MANT_BITS + 1 - MANT_TRUNC, vrow_b = (0 == tb ? 1 : 0);
  const int m2 = (0 != border) ? (M + 1) : (2 * M), n2 = (0 != border) ? (N + 1) : (2 * N);
  const double margin = ldexp((double)K + 1024, -(MANT_BITS + 1)) + ldexp(1.0, -20);
  const float ftarget = (float)(target * (1.0 - ldexp(1.0, -20)));
  real_t *const ys = (real_t*)malloc(sizeof(real_t) * m2 * K), *const zs = (real_t*)malloc(sizeof(real_t) * K * n2);
  real_t *const cs = (real_t*)malloc(sizeof(real_t) * m2 * n2);
  int out[3] = { 0, 0, 0 }; /* the windows, the zero elements, the windows at least */
  int result = -1, i, j, k;
  if (NULL != ys && NULL != zs && NULL != cs) {
    SHIM_OZ2_LAUNCH(0 != ta ? K : M, 0 != ta ? M : K, 1, 1, 1,
      grade_stack(a, 0, M, K, lda, ta, expa, 0, ys, 0, 1, m2, out, 1, border));
    SHIM_OZ2_LAUNCH(0 != vrow_b ? K : N, 0 != vrow_b ? N : K, 1, 1, 1,
      grade_stack(b, 0, N, K, ldb, vrow_b, expb, 0, zs, 0, K, 1, out, 1, border));
    for (j = 0; j < n2; ++j) {
      for (i = 0; i < m2; ++i) {
        long double c = 0;
        for (k = 0; k < K; ++k) c += (long double)ys[i + (size_t)k * m2] * zs[k + (size_t)j * K];
        cs[i + (size_t)j * m2] = (real_t)c;
      }
    }
    SHIM_OZ2_LAUNCH(M, N, 1, 1, 1, grade_check(cs, 0, M, N, m2, out, 0, width, nmax, ftarget, 2.f,
      (float)(1.0 + margin), (float)(1.0 - margin), (float)ldexp(1.0, -width), border));
    result = out[0];
    if (NULL != settled) *settled = (out[0] == out[2]) ? 1 : 0;
  }
  free(ys);
  free(zs);
  free(cs);
  return result;
}


/**
 * The per-element certificate against the windows formed here (shim_oz2_need), at the native
 * target K and at targets tight enough to need more windows or none: never fewer than the
 * largest need (sound), and no more than at a target smaller by 2^-10 (its margins are small).
 * Bordered operands may ask for more, but where they are settled.
 */
static int shim_oz2_elem(const real_t a[], int lda, int ta, const real_t b[], int ldb, int tb, int M, int N, int K,
  const int expa[], const int expb[])
{
  const double targets[] = { 0, 8, 2.5 };
  const int nmax = 3, width = MANT_BITS + 1 - MANT_TRUNC;
  const double margin = ldexp((double)K + 9, -23);
  int result = EXIT_SUCCESS, t, i, j;
  for (t = 0; t < (int)(sizeof(targets) / sizeof(*targets)) && EXIT_SUCCESS == result; ++t) {
    const double target = (0 != targets[t]) ? targets[t] : (double)K;
    const float ftarget = (float)(target * (1.0 - ldexp(1.0, -20)));
    int got = 0, lo = 0, hi = 0, stacked, bordered, settled = 0;
    SHIM_OZ2_LAUNCH(M, N, 1, 1, 1, grade_elem(a, 0, M, K, lda, ta, b, 0, N, ldb, tb, expa, 0, expb, 0, &got, 0, width,
      nmax, ftarget, 2.f, (float)(1.0 + margin), (float)(1.0 - margin)));
    for (j = 0; j < N; ++j) {
      for (i = 0; i < M; ++i) {
        long double pabs;
        const int nlo = shim_oz2_need(a, lda, ta, b, ldb, tb, i, j, K, target, nmax, &pabs);
        const int nhi = shim_oz2_need(a, lda, ta, b, ldb, tb, i, j, K, target * (1.0 - ldexp(1.0, -10)), nmax, &pabs);
        if (lo < nlo) lo = nlo;
        if (hi < nhi) hi = nhi;
      }
    }
    if (got < lo || hi < got) {
      fprintf(stderr, "shim: ozaki2 %dx%dx%d target %g: %d windows certified per element instead of %d to %d\n", M, N, K,
        target, got, lo, hi);
      result = EXIT_FAILURE;
    }
    stacked = shim_oz2_stacked(a, lda, ta, b, ldb, tb, M, N, K, expa, expb, target, nmax, 0, NULL);
    if (EXIT_SUCCESS == result && 0 <= stacked && (stacked < lo || hi < stacked)) {
      fprintf(stderr, "shim: ozaki2 %dx%dx%d target %g: %d windows certified by GEMM instead of %d to %d\n", M, N, K,
        target, stacked, lo, hi);
      result = EXIT_FAILURE;
    }
    bordered = shim_oz2_stacked(a, lda, ta, b, ldb, tb, M, N, K, expa, expb, target, nmax, 1, &settled);
    if (EXIT_SUCCESS == result && 0 <= bordered && (bordered < lo || (0 != settled && hi < bordered))) {
      fprintf(stderr, "shim: ozaki2 %dx%dx%d target %g: %d windows certified by bordered GEMM (%s) instead of %d to %d\n",
        M, N, K, target, bordered, 0 != settled ? "settled" : "not settled", lo, hi);
      result = EXIT_FAILURE;
    }
  }
  return result;
}


/**
 * What the certificate promises, against the result of one window: where an output needs no
 * more at the native target (shim_oz2_need), its error stays below K * u * |alpha| * |a||b|, and
 * the rounding of the update by beta.
 */
static int shim_oz2_sound(const real_t a[], int lda, int ta, const real_t b[], int ldb, int tb, int M, int N, int K,
  const real_t c[], const real_t c0[], int ldc, int first, real_t alpha, real_t beta)
{
  const long double u = ldexp(1.0, -(MANT_BITS + 1));
  int result = EXIT_SUCCESS, i, j, k;
  for (j = 0; j < N && EXIT_SUCCESS == result; ++j) {
    for (i = 0; i < M && EXIT_SUCCESS == result; ++i) {
      long double pabs, s = 0;
      if (1 >= shim_oz2_need(a, lda, ta, b, ldb, tb, i, j, K, (double)K, 1, &pabs)) {
        const long double cij = (0 == first ? (long double)beta * c0[i + (size_t)j * ldc] : 0);
        long double ref, err, bound;
        for (k = 0; k < K; ++k) {
          s += (long double)(ta ? a[k + (size_t)i * lda] : a[i + (size_t)k * lda])
             * (tb ? b[j + (size_t)k * ldb] : b[k + (size_t)j * ldb]);
        }
        ref = (long double)alpha * s + cij;
        err = (long double)c[i + (size_t)j * ldc] - ref;
        bound = K * u * (alpha < 0 ? -alpha : alpha) * pabs + 2 * u * (cij < 0 ? -cij : cij);
        if (bound < (err < 0 ? -err : err)) {
          fprintf(stderr, "shim: ozaki2 %dx%dx%d c(%d,%d) is off by %.3Lg, certified %.3Lg\n", M, N, K, i, j, err, bound);
          result = EXIT_FAILURE;
        }
      }
    }
  }
  return result;
}
#endif


/**
 * One call of libxstream_ozaki_enqueue's scheme-2 path for a single K-group and panel: the
 * padding, the zeroing, and the launch geometry are the host's.
 */
static int shim_oz2_run(const shim_oz2_case_t* cs, unsigned int seed)
{
  const int M = cs->m, N = cs->n, K = cs->k;
  const int ta = ('N' != cs->transa), tb = ('N' != cs->transb);
  const int lda = (ta ? K : M) + 3, ldb = (tb ? N : K) + 3, ldc = M + 2;
  const int nblk_gm = SHIM_OZ2_UPDIV(M, BM), nblk_gn = SHIM_OZ2_UPDIV(N, BN);
  const int ku_bk = KU * SHIM_OZ2_BK_PRE;
  const int k_pad = LIBXS_MAX(SHIM_OZ2_UP(K, ku_bk), 64);
  /* as the host chunks: the last chunk also takes the remainder */
  const int kc = (0 < cs->kchunk && cs->kchunk < k_pad) ? cs->kchunk : k_pad;
  const int nchunks = k_pad / kc;
  const int m_pad = LIBXS_MAX(SHIM_OZ2_UP(M, SHIM_OZ2_BM_PRE), nblk_gm * BM);
  const int n_pad = LIBXS_MAX(LIBXS_MAX(SHIM_OZ2_UP(N, SHIM_OZ2_BM_PRE), 64), nblk_gn * BN);
  const int first = (0 == cs->beta);
  const size_t na = (size_t)lda * (ta ? M : K), nb = (size_t)ldb * (tb ? K : N), nc = (size_t)ldc * N;
  const size_t nas = (size_t)NMODULI * m_pad * k_pad, nbs = (size_t)NMODULI * k_pad * n_pad;
  const size_t nres = (size_t)NMODULI * nblk_gm * BM * nblk_gn * BN;
  real_t *const a = (real_t*)malloc(sizeof(real_t) * na), *const b = (real_t*)malloc(sizeof(real_t) * nb);
  real_t *const c = (real_t*)malloc(sizeof(real_t) * nc), *const c0 = (real_t*)malloc(sizeof(real_t) * nc);
  char *const as = (char*)malloc(nas), *const bs = (char*)malloc(nbs);
  unsigned char* const res = (unsigned char*)malloc(nres);
  int *const expa = (int*)calloc((size_t)nblk_gm * BM, sizeof(int));
  int *const expb = (int*)calloc((size_t)nblk_gn * BN, sizeof(int));
  int result = EXIT_SUCCESS, i, j, k, ck;
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
  int cert_a = 0, cert_b = 0;
#endif
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
  int grade_a[2 + OZAKI_GRADE_NT], grade_b[2 + OZAKI_GRADE_NT];
  memset(grade_a, 0, sizeof(grade_a));
  memset(grade_b, 0, sizeof(grade_b));
#endif
  if (NULL == a || NULL == b || NULL == c || NULL == c0 || NULL == as || NULL == bs || NULL == res
    || NULL == expa || NULL == expb)
  {
    fprintf(stderr, "shim: ozaki2 out of memory\n");
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    shim_oz2_fill(a, na, cs->kind, &seed);
    shim_oz2_fill(b, nb, cs->kind, &seed);
    shim_oz2_fill(c0, nc, cs->kind, &seed);
    memcpy(c, c0, sizeof(real_t) * nc);
    /* the host zeroes no plane: the preprocessing stores the padding with the rest */
    memset(as, SHIM_OZ2_POISON, nas);
    memset(bs, SHIM_OZ2_POISON, nbs);
    memset(res, SHIM_OZ2_POISON, nres);

    if (0 == first && 1 != cs->beta) {
      SHIM_OZ2_LAUNCH(M, N, 1, 1, 1, scale_beta(c, 0, M, N, ldc, cs->beta));
    }
    SHIM_OZ2_LAUNCH(1, m_pad, 1, 1, 1,
      preprocess_a_crt_dense(a, 0, M, K, lda, ta, as, 0, expa, 0, k_pad, m_pad, kc, 0 /*window*/
        SHIM_OZ2_CERT_ARGS(&cert_a) SHIM_OZ2_GRADE_ARGS(grade_a)));
    SHIM_OZ2_LAUNCH(n_pad, 1, 1, 1, 1,
      preprocess_b_crt_dense(b, 0, N, K, ldb, tb, bs, 0, expb, 0, k_pad, n_pad, kc, 0 /*window*/
        SHIM_OZ2_CERT_ARGS(&cert_b) SHIM_OZ2_GRADE_ARGS(grade_b)));
    result = shim_oz2_kpad(as, bs, M, N, K, k_pad, kc, m_pad, n_pad);
#if defined(OZAKI_CERTIFY) && (OZAKI_CERTIFY)
    if (EXIT_SUCCESS == result) result = shim_oz2_cert(a, M, K, lda, ta, cert_a);
    if (EXIT_SUCCESS == result) result = shim_oz2_cert(b, N, K, ldb, !tb, cert_b);
#endif
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
    if (EXIT_SUCCESS == result) result = shim_oz2_grade(a, M, K, lda, ta, grade_a);
    if (EXIT_SUCCESS == result) result = shim_oz2_grade(b, N, K, ldb, !tb, grade_b);
    if (EXIT_SUCCESS == result) result = shim_oz2_elem(a, lda, ta, b, ldb, tb, M, N, K, expa, expb);
#endif
  }
  if (EXIT_SUCCESS == result) {
    for (ck = 0; ck < nchunks; ++ck) { /* each chunk adds to the residues of the ones before */
      const int k0 = ck * kc, kcc = (ck + 1 < nchunks) ? kc : (k_pad - k0);
      SHIM_OZ2_LAUNCH(nblk_gm, nblk_gn, 1, SG, SHIM_OZ2_NTM * SHIM_OZ2_NTN,
        gemm_crt_fused(as, (long)k0 * m_pad * NMODULI * OZAKI_AS_ESZ, bs,
          (long)k0 * n_pad * NMODULI * OZAKI_BS_ESZ, expa, 0, expb, 0, c, 0, M, N, kcc, n_pad,
          ldc, m_pad, cs->alpha, first, res, 0, 0 < ck));
    }
    SHIM_OZ2_LAUNCH(nblk_gm, nblk_gn, cs->nsplit, SG, SHIM_OZ2_NTM * SHIM_OZ2_NTN,
      gemm_crt_reduce(res, 0, expa, 0, expb, 0, c, 0, M, N, ldc, cs->alpha, first));

    for (j = 0; j < N && EXIT_SUCCESS == result; ++j) {
      for (i = 0; i < ldc && EXIT_SUCCESS == result; ++i) {
        const real_t got = c[i + (size_t)j * ldc];
        long double ref = 0, bound = 0;
        if (i < M) { /* a padding row must come back unchanged */
          long double s = 0, amax = 0, bmax = 0;
          for (k = 0; k < K; ++k) {
            const real_t x = ta ? a[k + (size_t)i * lda] : a[i + (size_t)k * lda];
            const real_t y = tb ? b[j + (size_t)k * ldb] : b[k + (size_t)j * ldb];
            s += (long double)x * y;
            if (amax < (x < 0 ? -x : x)) amax = (x < 0 ? -x : x);
            if (bmax < (y < 0 ? -y : y)) bmax = (y < 0 ? -y : y);
          }
          { const long double cij = (0 == first ? (long double)cs->beta * c0[i + (size_t)j * ldc] : 0);
            const long double aab = (cs->alpha < 0 ? -cs->alpha : cs->alpha);
            ref = (long double)cs->alpha * s + cij;
            /**
             * The reconstruction and the update round a few units of the terms
             * they combine; alignment keeps MANT_BITS below each row's and
             * column's largest exponent, so with spread exponents a product
             * loses up to a unit there too, K of them in a sum.
             */
            bound = (aab * (s < 0 ? -s : s) + (cij < 0 ? -cij : cij)) * (long double)ldexp(1.0, 2 - MANT_BITS);
            if (0 != cs->kind) bound += 4 * K * aab * amax * bmax * (long double)ldexp(1.0, -MANT_BITS);
          }
        }
        else ref = c0[i + (size_t)j * ldc];
        if ((M <= i) ? ((long double)got != ref)
          : (bound < ((long double)got - ref < 0 ? ref - (long double)got : (long double)got - ref)))
        {
          fprintf(stderr,
            "shim: ozaki2 %dx%dx%d %c%c kind=%d alpha=%g beta=%g nsplit=%d kchunk=%d: c(%d,%d) = %.17g, expected %.17g\n",
            M, N, K, cs->transa, cs->transb, cs->kind, (double)cs->alpha, (double)cs->beta, cs->nsplit, kc, i, j,
            (double)got, (double)ref);
          result = EXIT_FAILURE;
        }
      }
    }
#if defined(OZAKI_GRADE) && (OZAKI_GRADE)
    if (EXIT_SUCCESS == result) result = shim_oz2_sound(a, lda, ta, b, ldb, tb, M, N, K, c, c0, ldc, first, cs->alpha, cs->beta);
#endif
  }
  free(a);
  free(b);
  free(c);
  free(c0);
  free(as);
  free(bs);
  free(res);
  free(expa);
  free(expb);
  return result;
}


/**
 * Partial tiles in every dimension; exact tiles, where the planes are poisoned,
 * once with K a padding multiple and once not, so that the kernel alone has to
 * write the zero columns; and a K past one padding step. All four transposes,
 * each alpha/beta form the host distinguishes (overwrite, accumulate, scale
 * first), and the reduction spread over one, all, and an uneven count of its
 * sub-tiles. Also K in one chunk, in the shortest chunks, and in chunks whose last
 * takes a remainder.
 */
static int shim_ozaki2(const char flavor[])
{
  static const int shapes[][3] = { { 70, 90, 100 }, { BM, BN, 64 }, { BM, BN, 100 }, { 17, 33, 300 } };
  static const char trans[][2] = { { 'N', 'N' }, { 'N', 'T' }, { 'T', 'N' }, { 'T', 'T' } };
  static const real_t ab[][2] = { { 1, 0 }, { 0.5, 1 }, { 2, -0.5 } };
  const int nsub = RTM * RTN, nsplits[] = { 1, RTM * RTN, (1 < RTM * RTN) ? (RTM * RTN - 1) : 1 };
  /* one chunk, the shortest the host allows, and twice that (a remainder past K=300) */
  const int kchunks[] = { 0, SHIM_OZ2_KCMIN, 2 * SHIM_OZ2_KCMIN };
  const int nshapes = (int)(sizeof(shapes) / sizeof(*shapes)), ntrans = (int)(sizeof(trans) / sizeof(*trans));
  int result = EXIT_SUCCESS, s, t, kind, n = 0;
  for (s = 0; s < nshapes && EXIT_SUCCESS == result; ++s) {
    for (t = 0; t < ntrans && EXIT_SUCCESS == result; ++t) {
      for (kind = 0; kind < 2 && EXIT_SUCCESS == result; ++kind) {
        shim_oz2_case_t cs;
        cs.m = shapes[s][0];
        cs.n = shapes[s][1];
        cs.k = shapes[s][2];
        cs.transa = trans[t][0];
        cs.transb = trans[t][1];
        cs.alpha = ab[(s + t) % 3][0];
        cs.beta = ab[(s + t) % 3][1];
        cs.nsplit = nsplits[(s + t + kind) % 3];
        cs.kchunk = kchunks[(s + 2 * t + kind) % 3];
        cs.kind = kind;
        result = shim_oz2_run(&cs, (unsigned int)(1 + n));
        if (EXIT_SUCCESS == result) ++n;
      }
    }
  }
  if (EXIT_SUCCESS == result) {
    printf("shim: ozaki2 %s, %d moduli, %d sub-tiles: %d cases within bound\n", flavor, NMODULI, nsub, n);
  }
  return result;
}

#endif /*SHIM_OZAKI2_H*/
