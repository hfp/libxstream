/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* LIBXS' Ozaki on the device registered by libxstream_init (libxs_ozaki_register): a handle created
 * without a device gets it if there is one, serves F64, F32, and C64 with it (a call the device
 * declines is computed on the host, and says why), whereas config.device < 0, no device at all, or
 * a handle created after libxstream_finalize keeps the host. Every result is checked either way. */
#include <libxstream/libxstream_ozaki.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define M 37
#define N 29
#define K 53


/* Reproducible values in [-1/3, 1/3), not dyadic: sums round as with real data. */
static double value(int which, int i);
static double value(int which, int i)
{
  unsigned int h = (unsigned int)which * 7919U + (unsigned int)i * 104729U + 1U;
  h ^= h >> 13;
  h *= 0x5bd1e995U;
  h ^= h >> 15;
  return ((double)(h & 0xFFFF) / 32768.0 - 1.0) / 3.0;
}


/**
 * C := A*B (column-major) for F64, F32, and C64 (interleaved), checked against the plain product
 * relative to the sum of magnitudes, which is the bound an Ozaki GEMM promises. The info of the
 * handle after the three calls is returned.
 */
static int check(libxs_ozaki_t* ozaki, libxs_ozaki_info_t* info);
static int check(libxs_ozaki_t* ozaki, libxs_ozaki_info_t* info)
{
  static double a[2 * M * K], b[2 * K * N], c[2 * M * N];
  static float as[M * K], bs[K * N], cs[M * N];
  const double alpha[] = {1, 0}, beta[] = {0, 0};
  const float alphas = 1, betas = 0;
  int result = EXIT_SUCCESS, i, j, p;
  for (i = 0; i < 2 * M * K; ++i) a[i] = value(1, i);
  for (i = 0; i < 2 * K * N; ++i) b[i] = value(2, i);
  for (i = 0; i < M * K; ++i) as[i] = (float)a[i];
  for (i = 0; i < K * N; ++i) bs[i] = (float)b[i];
  if (EXIT_SUCCESS != libxs_ozaki_gemm(ozaki, LIBXS_DATATYPE_F64, 'N', 'N', M, N, K, alpha, a, M, b, K, beta, c, M)
    || EXIT_SUCCESS != libxs_ozaki_gemm(ozaki, LIBXS_DATATYPE_F32, 'N', 'N', M, N, K, &alphas, as, M, bs, K, &betas, cs, M))
  {
    result = EXIT_FAILURE;
  }
  for (j = 0; j < N && EXIT_SUCCESS == result; ++j) {
    for (i = 0; i < M && EXIT_SUCCESS == result; ++i) {
      double ref = 0, refs = 0, mag = 0, mags = 0;
      for (p = 0; p < K; ++p) {
        ref += a[i + p * M] * b[p + j * K];
        mag += fabs(a[i + p * M] * b[p + j * K]);
        refs += (double)as[i + p * M] * bs[p + j * K];
        mags += fabs((double)as[i + p * M] * bs[p + j * K]);
      }
      if (1E-14 * mag < fabs(c[i + j * M] - ref) || 1E-6 * mags < fabs(cs[i + j * M] - refs)) result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result
    && EXIT_SUCCESS != libxs_ozaki_gemm(ozaki, LIBXS_DATATYPE_C64, 'N', 'N', M, N, K, alpha, a, M, b, K, beta, c, M))
  {
    result = EXIT_FAILURE;
  }
  for (j = 0; j < N && EXIT_SUCCESS == result; ++j) {
    for (i = 0; i < M && EXIT_SUCCESS == result; ++i) {
      double re = 0, im = 0, mag = 0;
      for (p = 0; p < K; ++p) {
        const double ar = a[2 * (i + p * M)], ai = a[2 * (i + p * M) + 1];
        const double br = b[2 * (p + j * K)], bi = b[2 * (p + j * K) + 1];
        re += ar * br - ai * bi;
        im += ar * bi + ai * br;
        mag += (fabs(ar) + fabs(ai)) * (fabs(br) + fabs(bi));
      }
      if (1E-14 * mag < fabs(c[2 * (i + j * M)] - re) || 1E-14 * mag < fabs(c[2 * (i + j * M) + 1] - im)) {
        result = EXIT_FAILURE;
      }
    }
  }
  libxs_ozaki_info(ozaki, info);
  return result;
}


/* A handle created without a device: the host computes, and no device is named. */
static int check_host(const libxs_ozaki_config_t* config, const char* what);
static int check_host(const libxs_ozaki_config_t* config, const char* what)
{
  libxs_ozaki_t* const ozaki = libxs_ozaki_create(config, NULL);
  libxs_ozaki_info_t info;
  int result = (NULL != ozaki ? check(ozaki, &info) : EXIT_FAILURE);
  if (EXIT_SUCCESS == result && (NULL != info.device || 0 != info.ndevice || 0 != info.ndeclined)) result = EXIT_FAILURE;
  printf("LIBXS Ozaki %s: host %s\n", what, EXIT_SUCCESS == result ? "OK" : "FAILED");
  libxs_ozaki_release(ozaki);
  return result;
}


int main(void)
{
  libxs_ozaki_config_t config;
  int result = libxstream_init(), ndevices = 0;
  memset(&config, 0, sizeof(config));
  if (EXIT_SUCCESS == result) result = libxstream_device_count(&ndevices);
  if (EXIT_SUCCESS == result && 0 < ndevices) {
    libxs_ozaki_t* const ozaki = libxs_ozaki_create(&config, NULL);
    libxs_ozaki_info_t info;
    result = (NULL != ozaki ? check(ozaki, &info) : EXIT_FAILURE);
    /* registered: every call went to the device, which served it or said why not */
    if (EXIT_SUCCESS == result && (NULL == info.device || info.ncalls != info.ndevice + info.ndeclined
      || (0 != info.ndeclined && NULL == info.declined)))
    {
      result = EXIT_FAILURE;
    }
    printf("LIBXS Ozaki: %s served=%lu declined=%lu%s%s%s\n", EXIT_SUCCESS == result ? "OK" : "FAILED",
      (unsigned long)info.ndevice, (unsigned long)info.ndeclined, NULL != info.declined ? " (" : "",
      NULL != info.declined ? info.declined : "", NULL != info.declined ? ")" : "");
    libxs_ozaki_release(ozaki);
    if (EXIT_SUCCESS == result) {
      config.device = -1;
      result = check_host(&config, "device < 0");
      config.device = 0;
    }
  }
  else if (EXIT_SUCCESS == result) result = check_host(&config, "no device");
  libxstream_finalize();
  if (EXIT_SUCCESS == result) result = check_host(&config, "after finalize");
  return result;
}
