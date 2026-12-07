/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#include <opencl/libxstream_common.h>
#include <opencl/libxstream_pack.h>
#include "../grid_opencl.h"
#include "grid_prepare_pab.h"
#include "grid_cab_cxyz.h"
#include "grid_blocks.h"

/* Whether the local point X is one of the task's: [XL, XE), the lower end only with border masks (BORDER) */
#if BORDER
#  define GRID_LOCAL(X, XL, XE) ((XL) <= (X) && (X) < (XE))
#else
#  define GRID_LOCAL(X, XL, XE) ((void)(XL), (X) < (XE))
#endif


static inline void cab_add(cab_store* cab, const orbital a, const orbital b, const double value)
{
  cab->data[idx(b) * cab->n1 + idx(a)] += value;
}


/* C_xyz of a task about the center of the product, triangular (lx, ly, lz ascending) */
kernel REQD_SG void grid_collocate_coef(const int ntasks, global const double* restrict pab_blocks,
  const int pab_offset, global const double* restrict sphi, global const int* restrict tint,
  global const double* restrict tdbl, global int* restrict cinfo,
  global double* restrict coef, global const double16* restrict ldh)
{
  const int itask = (int)get_global_id(0);
  if (itask < ntasks) {
    global const int* const ti = tint + GRID_OPENCL_NI * itask;
    global const double* const td = tdbl + GRID_OPENCL_ND * itask;
    const int la_max = ti[0], la_min = ti[1], lb_max = ti[2], lb_min = ti[3];
    const prepare_ldiffs ld = prepare_get_ldiffs((enum grid_func)GRID_FUNC);
    const int la_max_cab = la_max + ld.la_max_diff, lb_max_cab = lb_max + ld.lb_max_diff;
    const int la_min_cab = imax(la_min + ld.la_min_diff, 0);
    const int lb_min_cab = imax(lb_min + ld.lb_min_diff, 0);
    const int ncoa = ncoset(la_max);
    const int n1 = ncoset(la_max_cab), ncab = n1 * ncoset(lb_max_cab);
    const int lp = la_max_cab + lb_max_cab, lp1 = lp + 1;
    const double zeta = td[9], zetb = td[10];
    double pab[NPAB * NPAB], w[NPAB], cabd[NCAB * NCAB];
    double alpha[3 * LMAX1 * LMAX1 * LP1], cxyz[LP1 * LP1 * LP1], tx[LP1], txy[LP1 * LP1];
    double ra[3], rb[3], rp[3];
    global double* const c = coef + cinfo[2 * itask];
    cab_store cab;
    int i, lxa, lxb, lya, lyb, lza, lzb, lx, ly, lz, n = 0, nonzero = 0;
    grid_load_pab(pab_blocks + pab_offset, sphi, ti, pab, w);
    for (i = 0; i < ncab; ++i) cabd[i] = 0.0;
    cab.n1 = n1;
    cab.data = cabd;
    for (lxa = 0; lxa <= la_max; ++lxa) {
      for (lxb = 0; lxb <= lb_max; ++lxb) {
        for (lya = 0; lya <= la_max - lxa; ++lya) {
          for (lyb = 0; lyb <= lb_max - lxb; ++lyb) {
            for (lza = imax(la_min - lxa - lya, 0); lza <= la_max - lxa - lya; ++lza) {
              for (lzb = imax(lb_min - lxb - lyb, 0); lzb <= lb_max - lxb - lyb; ++lzb) {
                const orbital a = {{lxa, lya, lza}}, b = {{lxb, lyb, lzb}};
                const double pab_val = pab[idx(b) * ncoa + idx(a)];
                prepare_pab((enum grid_func)GRID_FUNC, a, b, zeta, zetb, pab_val, &cab);
              }
            }
          }
        }
      }
    }
    for (i = 0; i < 3; ++i) {
      ra[i] = td[i];
      rb[i] = td[3 + i];
      rp[i] = td[6 + i];
    }
    for (i = 0; i < lp1 * lp1 * lp1; ++i) cxyz[i] = 0.0;
    grid_cab_alpha(la_max_cab, lb_max_cab, ra, rb, rp, alpha);
    grid_cab_to_cxyz(la_max_cab, la_min_cab, lb_max_cab, lb_min_cab, td[11], alpha, cabd, cxyz, tx, txy);
#if GRID_ORTHO
#  if PRUNE
    double asum[LP1];
    for (i = 0; i <= lp; ++i) asum[i] = 0.0;
#  endif
    for (lx = 0; lx <= lp; ++lx) {
      for (ly = 0; ly <= lp - lx; ++ly) {
        for (lz = 0; lz <= lp - lx - ly; ++lz) {
          const double v = cxyz[(lz * lp1 + ly) * lp1 + lx];
          nonzero |= (0.0 != v);
          c[n++] = v;
#  if PRUNE
          asum[lx + ly + lz] += fabs(v);
#  endif
        }
      }
    }
#  if PRUNE
    { /* after the coefficients: A_n (sum of |C_xyz| of degree n), then A_n times the peak of r^n exp(-zetp r^2) */
      const double zetp = zeta + zetb;
      for (i = 0; i <= lp; ++i) {
        c[n + i] = asum[i];
        c[n + lp1 + i] = (0 < i ? asum[i] * pow(0.5 * i / (zetp * M_E), 0.5 * i) : asum[i]);
      }
    }
#  endif
#else
    { /* general cells: in lattice coordinates, the rows take the orthorhombic form */
      double latt[LP1 * LP1 * LP1], px[LP1 * LP1], pxy[LP1 * LP1], pxyz[LP1 * LP1], tmp[LP1 * LP1];
      grid_lattice(lp, lp1, ldh[ti[14]], cxyz, latt, 1, px, pxy, pxyz, tmp);
      for (lx = 0; lx <= lp; ++lx) {
        for (ly = 0; ly <= lp - lx; ++ly) {
          for (lz = 0; lz <= lp - lx - ly; ++lz) {
            const double v = latt[(lx * LP1 + ly) * LP1 + lz];
            nonzero |= (0.0 != v);
            c[n++] = v;
          }
        }
      }
    }
#endif
    /* zero coefficients in this call (e.g., the block-diagonal atomic guess): the tiles skip the task */
    cinfo[2 * itask + 1] = (0 != nonzero ? lp : -1); /* every call: the layout is kept across calls */
  }
}


/* Polynomial in dz of a run of coefficients (Horner) */
static inline double grid_run(CONSTANT const double* restrict c, const int m, const double dz)
{
  double s = c[m];
  int lz;
  UNROLL_AUTO for (lz = m - 1; 0 <= lz; --lz) s = s * dz + c[lz];
  return s;
}


/* As grid_run, in single precision (a row of the tail) */
static inline float grid_run_f32(CONSTANT const double* restrict c, const int m, const float dz)
{
  float s = (float)c[m];
  int lz;
  UNROLL_AUTO for (lz = m - 1; 0 <= lz; --lz) s = s * dz + (float)c[lz];
  return s;
}


static inline double grid_point(CONSTANT const double* restrict c, const int lp, const double zetp,
  const double r2, const double dx, const double dy, const double dz)
{
  double sum = 0.0, px = 1.0;
  int lx, ly, k = 0;
  for (lx = 0; lx <= lp; ++lx) {
    double sy = 0.0, py = 1.0;
    for (ly = 0; ly <= lp - lx; ++ly) {
      sy += grid_run(c + k, lp - lx - ly, dz) * py;
      k += lp - lx - ly + 1;
      py *= dy;
    }
    sum += sy * px;
    px *= dx;
  }
  return exp(-zetp * r2) * sum;
}


/* A row: C_xyz contracted into C_x (y and z), then the points by Horner in x times the Gaussian along x
 * (table). Inlined with a constant lp (switch), the loops unroll: the runtime loops cost more than the math.
 * The row starts at the local point x0, whose index in the periodic grid is xg (period p0); the task's local
 * points are [xl, xe) (local extent, less a border). */
static inline void grid_row64(const int lp, CONSTANT const double* restrict c, const double eyz, const int2 rg,
  const double dy, const double dz, const double h0, CONSTANT const double* restrict gx, const int c0,
  const double o0, const int x0, const int xl, const int xe, const int xg, const int p0,
  CONSTANT const int* restrict bt, const double rmax2, const double winv, double* acc)
{
  double cx[LP1], dx;
  int lx, ly, j, u0, k = 0;
#if WINDOW
  const float wc = (float)((rmax2 - dy * dy - dz * dz) * winv), wv = (float)winv; /* t = wc - dx^2 wv */
#endif
  UNROLL_AUTO for (lx = 0; lx <= lp; ++lx) {
    double sy = 0.0, py = eyz;
    UNROLL_AUTO for (ly = 0; ly <= lp - lx; ++ly) {
      sy += grid_run(c + k, lp - lx - ly, dz) * py;
      k += lp - lx - ly + 1;
      py *= dy;
    }
    cx[lx] = sy;
  }
  u0 = grid_image(xg, bt[0], p0);
  UNROLL_AUTO for (j = 0; j < TX; ++j) {
    if (0 != j && ++u0 == bt[0] + p0) u0 = bt[0];
    dx = grid_dist(u0, c0, h0, o0); /* not incremental: summed steps err, and cancellation amplifies it */
    if (GRID_LOCAL(x0 + j, xl, xe) && rg.x <= u0 && u0 <= rg.y) {
      double p = cx[lp];
      UNROLL_AUTO for (lx = lp - 1; 0 <= lx; --lx) p = p * dx + cx[lx];
#if WINDOW
      { const float dxf = (float)dx;
        p *= (double)grid_window(wc - dxf * dxf * wv);
      }
#endif
      acc[j] += gx[u0 - bt[0]] * p;
    }
  }
}


/* As grid_row64 in single precision (tail): the error of single precision is below the truncation */
static inline void grid_row32(const int lp, CONSTANT const double* restrict c, const double eyz, const int2 rg,
  const double dy, const double dz, const double h0, CONSTANT const double* restrict gx, const int c0,
  const double o0, const int x0, const int xl, const int xe, const int xg, const int p0,
  CONSTANT const int* restrict bt, const double rmax2, const double winv, double* acc)
{
  const float dyf = (float)dy, dzf = (float)dz;
  float cx[LP1];
  double dx;
  int lx, ly, j, u0, k = 0;
#if WINDOW
  const float wc = (float)((rmax2 - dy * dy - dz * dz) * winv), wv = (float)winv; /* t = wc - dx^2 wv */
#endif
  UNROLL_AUTO for (lx = 0; lx <= lp; ++lx) {
    float sy = 0.0f, py = (float)eyz;
    UNROLL_AUTO for (ly = 0; ly <= lp - lx; ++ly) {
      sy += grid_run_f32(c + k, lp - lx - ly, dzf) * py;
      k += lp - lx - ly + 1;
      py *= dyf;
    }
    cx[lx] = sy;
  }
  u0 = grid_image(xg, bt[0], p0);
  UNROLL_AUTO for (j = 0; j < TX; ++j) {
    if (0 != j && ++u0 == bt[0] + p0) u0 = bt[0];
    dx = grid_dist(u0, c0, h0, o0); /* as grid_row64 */
    if (GRID_LOCAL(x0 + j, xl, xe) && rg.x <= u0 && u0 <= rg.y) {
      const float dxf = (float)dx;
      float p = cx[lp];
      UNROLL_AUTO for (lx = lp - 1; 0 <= lx; --lx) p = p * dxf + cx[lx];
#if WINDOW
      p *= grid_window(wc - dxf * dxf * wv);
#endif
      acc[j] += (double)((float)gx[u0 - bt[0]] * p);
    }
  }
}


/* A row of a general cell: coefficients in lattice coordinates (f = u - s), contracted with f1, f2, then Horner in
 * f0 times the Gaussian along the row by recurrence (|d|^2 is quadratic in u0), restarted where the row wraps. */
static inline void grid_row_gen(const int lp, CONSTANT const double* restrict c, const int2 rg, const double f1,
  const double f2, const double s0, const double zetp, const double16 dh, const int x0, const int xl, const int xe,
  const int xg, const int p0, const double rmax2, const double winv, double* acc)
{
  const double a00 = dh.s0 * dh.s0 + dh.s1 * dh.s1 + dh.s2 * dh.s2, q = exp(-2.0 * zetp * a00);
  const double wx = f1 * dh.s3 + f2 * dh.s6, wy = f1 * dh.s4 + f2 * dh.s7, wz = f1 * dh.s5 + f2 * dh.s8;
#if WINDOW
  const float w2 = (float)(2.0 * a00 * winv); /* second difference of t along the row */
#endif
  double cx[LP1], ex = 0.0, rx = 0.0;
#if WINDOW
  float wt = 0.0f, wd = 0.0f; /* window: t along the row and its difference (quadratic in u0) */
#endif
  int lx, ly, j, u0, k = 0, have = 0;
  UNROLL_AUTO for (lx = 0; lx <= lp; ++lx) {
    double sy = 0.0, py = 1.0;
    UNROLL_AUTO for (ly = 0; ly <= lp - lx; ++ly) {
      sy += grid_run(c + k, lp - lx - ly, f2) * py;
      k += lp - lx - ly + 1;
      py *= f1;
    }
    cx[lx] = sy;
  }
  if (rg.y - rg.x < p0) { /* a point has at most one image in the range */
    u0 = grid_image(xg, rg.x, p0);
    UNROLL_AUTO for (j = 0; j < TX; ++j) {
      if (0 != j && ++u0 == rg.x + p0) {
        u0 = rg.x;
        have = 0;
      }
      if (GRID_LOCAL(x0 + j, xl, xe) && u0 <= rg.y) {
        const double f0 = u0 - s0;
        double p = cx[lp];
        if (0 == have) {
          const double dx = f0 * dh.s0 + wx, dy = f0 * dh.s1 + wy, dz = f0 * dh.s2 + wz;
          const double r2 = dx * dx + dy * dy + dz * dz, dr2 = 2.0 * (dx * dh.s0 + dy * dh.s1 + dz * dh.s2) + a00;
          ex = exp(-zetp * r2);
          rx = exp(-zetp * dr2);
#if WINDOW
          wt = (float)((rmax2 - r2) * winv);
          wd = (float)(-dr2 * winv);
#endif
          have = 1;
        }
        else {
          ex *= rx;
          rx *= q;
#if WINDOW
          wt += wd;
          wd -= w2;
#endif
        }
        UNROLL_AUTO for (lx = lp - 1; 0 <= lx; --lx) p = p * f0 + cx[lx];
#if WINDOW
        p *= (double)grid_window(wt);
#endif
        acc[j] += ex * p;
      }
      else have = 0;
    }
  }
  else { /* several images per point: the Gaussian per image */
    UNROLL_AUTO for (j = 0; j < TX; ++j) {
      if (GRID_LOCAL(x0 + j, xl, xe)) {
        for (u0 = grid_image(xg + j, rg.x, p0); u0 <= rg.y; u0 += p0) {
          const double f0 = u0 - s0, dx = f0 * dh.s0 + wx, dy = f0 * dh.s1 + wy, dz = f0 * dh.s2 + wz;
          const double d2 = dx * dx + dy * dy + dz * dz;
          double p = cx[lp];
          UNROLL_AUTO for (lx = lp - 1; 0 <= lx; --lx) p = p * f0 + cx[lx];
#if WINDOW
          p *= (double)grid_window((float)((rmax2 - d2) * winv));
#endif
          acc[j] += exp(-zetp * d2) * p;
        }
      }
    }
  }
}


#if 0 == GRID_ORTHO
#  define GRID_CASE(N) \
    case N: \
      grid_row_gen(N, c, rg, u1 - s1, u2 - s2, s0, zetp, dh, x0, xl, xe, x0 + sh.x, per.x, rmax2, winv, acc); \
      break;
#elif FP32
#  define GRID_CASE(N) \
    case N: \
      if (0 == tail) { \
        grid_row64(N, c, eyz, rg, dy, dz, h0, gx, bt[6], gt[8], x0, xl, xe, x0 + sh.x, per.x, bt, rmax2, winv, acc); \
      } \
      else { \
        grid_row32(N, c, eyz, rg, dy, dz, h0, gx, bt[6], gt[8], x0, xl, xe, x0 + sh.x, per.x, bt, rmax2, winv, acc); \
      } \
      break;
#else
#  define GRID_CASE(N) \
    case N: \
      grid_row64(N, c, eyz, rg, dy, dz, h0, gx, bt[6], gt[8], x0, xl, xe, x0 + sh.x, per.x, bt, rmax2, winv, acc); \
      break;
#endif


#if GRID_ORTHO && PRUNE
/**
 * Smallest |u - s| over the images u (within the box [lo, hi]) of the tile's local points [a, b] along an axis
 * (<0: none); the local point 0 has the index o in the periodic grid (period n).
 */
static inline double grid_tile_reach(
  const int a, const int b, const int o, const int lo, const int hi, const int n, const double s)
{
  double d = -1.0;
  int u;
  for (u = grid_image(a + o, lo - (b - a), n); u <= hi; u += n) {
    const int l = max(u, lo), r = min(u + b - a, hi);
    if (l <= r) {
      const double x = (s < l ? (l - s) : (r < s ? (s - r) : 0.0));
      d = ((0 > d || x < d) ? x : d);
    }
  }
  return d;
}


/**
 * Whether a task's contribution to every point of the tile stays below thr: with r >= rmin the distance to rp,
 * |sum c_abc dx^a dy^b dz^c| exp(-zetp r^2) <= sum_n A_n r^n exp(-zetp r^2) <= sum_n A_n max_{r >= rmin} r^n
 * exp(-zetp r^2), the maximum at rmin or at the peak r^2 = n / (2 zetp) (A_n times the peak, a). Uniform per
 * work-group: every work-item evaluates the same bound.
 */
static inline int grid_prune(const int lp, CONSTANT const double* restrict a, const double zetp, const double r2,
  const double thr)
{
  int result = 0;
  if (0.0 < thr) {
    const double e = exp(-zetp * r2), r = sqrt(r2), z2 = 2.0 * zetp * r2;
    double sum = 0.0, rn = e;
    int i;
    for (i = 0; i <= lp; ++i) {
      sum += (i <= z2 ? a[i] * rn : a[lp + 1 + i]);
      rn *= r;
    }
    result = (sum < thr);
  }
  return result;
}
#endif


/* Position of a tile of the level (tiles ordered x fastest) */
static inline void grid_tile_origin(const int tile, const int n0, const int n1, int* x0, int* y0, int* z0)
{
  const int ntx = DIVUP(n0, TX), nty = DIVUP(n1, TY);
  *x0 = (tile % ntx) * TX;
  *y0 = ((tile / ntx) % nty) * TY;
  *z0 = (tile / (ntx * nty)) * TZ;
}


/**
 * A work-group takes a unit: a tile and a chunk of its tasks. A work-item owns a row of TX points (no atomics),
 * and the order of the chunk fixes the sum. A tile of a single chunk writes the grid, else its chunks write
 * partial tiles which grid_collocate_reduce sums in chunk order (deterministic). Tiles cover the local grid
 * (n0, n1, n2), whose point 0 has the index sh in the periodic grid (period per, npts_global): a work-item
 * visits only images of its own points, hence a task contributes only where the local grid holds its points.
 * A task with a border mask leaves out the border (bw) of each flagged side (BORDER: the list has such tasks).
 */
kernel REQD_WG(1, TY, TZ) REQD_SG void grid_collocate_tile(
  const int n0, const int n1, const int n2, const double16 dh, const double16 dhi, const int unit_base,
  global const int* restrict unit_tile, global const int* restrict unit_start,
  global const int* restrict unit_slot, global const ulong* restrict tile_pack,
  CONSTANT const double* restrict geo, CONSTANT const int* restrict box,
  CONSTANT const int* restrict cinfo, CONSTANT const double* restrict coef,
  global double* restrict grid, const int grid_offset, CONSTANT const double* restrict gauss,
  CONSTANT const int* restrict gofs, global double* restrict partial, global const ulong* restrict unit_pos,
  global const int* restrict unit_prev, const int nhead, const int4 per, const int4 sh, const int4 bw)
{
  const int unit = unit_base + (int)get_group_id(0), ly = (int)get_local_id(1), lz = (int)get_local_id(2);
  const int slot = unit_slot[unit];
  int x0, y0, z0, g1, g2;
  double acc[TX];
  int i, j;
  grid_tile_origin(unit_tile[unit], n0, n1, &x0, &y0, &z0);
  g1 = y0 + ly;
  g2 = z0 + lz;
  for (j = 0; j < TX; ++j) acc[j] = 0.0;
  if (g1 < n1 && g2 < n2) {
    const int begin = unit_start[unit], end = unit_start[unit + 1];
    global const uchar* const head = (global const uchar*)tile_pack; /* the tile list, packed (level 1) */
    global const ulong* const payload = tile_pack + nhead;
    ulong pos = unit_pos[unit];
    vunpack_group_t group = vunpack_group(payload, pos, 0);
    int entry = unit_prev[unit];
    for (i = begin; i < end; ++i) { /* all work-items decode the same entries */
      if (i == begin || 0 == (i & 7)) { /* a group: its width and words, once per group */
        if (i != begin) pos += (ulong)group.width;
        group = vunpack_group(payload, pos, vunpack_width(head, i >> 3));
      }
      entry += (int)vunpack_lane(&group, i & 7); /* gaps of 2 * task + tail */
      const int t = (entry >> 1);
#if FP32
      const int tail = (entry & 1); /* uniform per work-group: the whole tile is in the tail */
#endif
      CONSTANT const double* const gt = geo + GRID_OPENCL_NG * t;
      CONSTANT const int* const bt = box + GRID_OPENCL_NB * t;
      CONSTANT const double* const c = coef + cinfo[2 * t];
#if GRID_ORTHO && PRUNE
      int lp = cinfo[2 * t + 1]; /* -1: zero coefficients in this call, or the pair is pruned */
#else
      const int lp = cinfo[2 * t + 1]; /* -1: zero coefficients in this call */
#endif
      const double s0 = gt[0], s1 = gt[1], s2 = gt[2], zetp = gt[3], rmax = gt[6];
      const double rmax2 = rmax * rmax, winv = gt[7];
#if BORDER /* the task's local points: a border mask excludes the border (width bw) of a flagged side */
      const int mask = bt[9], xl = grid_border_lo(mask, 0, bw.x), xe = grid_border_end(mask, 0, n0, bw.x);
      const int inrow = (grid_border_lo(mask, 1, bw.y) <= g1 && g1 < grid_border_end(mask, 1, n1, bw.y) &&
                         grid_border_lo(mask, 2, bw.z) <= g2 && g2 < grid_border_end(mask, 2, n2, bw.z));
#else
      const int xl = 0, xe = n0, inrow = 1;
#endif
      int u0, u1, u2;
#if GRID_ORTHO && PRUNE
      if (0 <= lp && 0.0 < gt[11]) { /* the tile's nearest point to rp over the task's images */
        const double rx = grid_tile_reach(x0, min(x0 + TX, n0) - 1, sh.x, bt[0], bt[3], per.x, s0) * fabs(dh.s0);
        const double ry = grid_tile_reach(y0, min(y0 + TY, n1) - 1, sh.y, bt[1], bt[4], per.y, s1) * fabs(dh.s4);
        const double rz = grid_tile_reach(z0, min(z0 + TZ, n2) - 1, sh.z, bt[2], bt[5], per.z, s2) * fabs(dh.s8);
        if (0 <= rx && 0 <= ry && 0 <= rz &&
            0 != grid_prune(lp, c + ncoset(lp), zetp, rx * rx + ry * ry + rz * rz, gt[11]))
        {
          lp = -1;
        }
      }
#endif
      if (0 <= lp && 0 != inrow && (0 == GRID_ORTHO || bt[3] - bt[0] < per.x)) { /* rows (ortho: one image along x) */
#if GRID_ORTHO
        CONSTANT const double* const gx = gauss + gofs[t]; /* table of the Gaussian */
        CONSTANT const double* const gy = gx + (bt[3] - bt[0] + 1);
        CONSTANT const double* const gz = gy + (bt[4] - bt[1] + 1);
        const double h0 = dh.s0;
#endif
        for (u2 = grid_image(g2 + sh.z, bt[2], per.z); u2 <= bt[5]; u2 += per.z) {
          for (u1 = grid_image(g1 + sh.y, bt[1], per.y); u1 <= bt[4]; u1 += per.y) {
            const int2 rg = grid_row_range(u1, u2, s0, s1, s2, rmax, bt[6], bt[7], bt[8], bt[9], dh, dhi);
            if (rg.x <= rg.y) { /* lp is uniform per task: a case per lp unrolls the row */
#if GRID_ORTHO
              const double dz = grid_dist(u2, bt[8], dh.s8, gt[10]), dy = grid_dist(u1, bt[7], dh.s4, gt[9]);
              const double eyz = gy[u1 - bt[1]] * gz[u2 - bt[2]];
#endif
              switch (lp) {
                GRID_CASES(GRID_CASE)
              }
            }
          }
        }
      }
      else if (0 <= lp && 0 != inrow) {
        UNROLL_AUTO for (j = 0; j < TX; ++j) {
          const int g0 = x0 + j;
          if (GRID_LOCAL(g0, xl, xe)) {
            for (u2 = grid_image(g2 + sh.z, bt[2], per.z); u2 <= bt[5]; u2 += per.z) {
              const double dz = grid_dist(u2, bt[8], dh.s8, gt[10]); /* orthorhombic */
              for (u1 = grid_image(g1 + sh.y, bt[1], per.y); u1 <= bt[4]; u1 += per.y) {
                const double dy = grid_dist(u1, bt[7], dh.s4, gt[9]);
                const int2 rg = grid_row_range(u1, u2, s0, s1, s2, rmax, bt[6], bt[7], bt[8], bt[9], dh, dhi);
                for (u0 = grid_image(g0 + sh.x, bt[0], per.x); u0 <= bt[3]; u0 += per.x) {
                  const double dx = grid_dist(u0, bt[6], dh.s0, gt[8]);
                  const double r2 = dx * dx + dy * dy + dz * dz;
#if WINDOW
                  if (rg.x <= u0 && u0 <= rg.y) {
                    const float wt = (float)((rmax2 - r2) * winv);
                    acc[j] += grid_point(c, lp, zetp, r2, dx, dy, dz) * (double)grid_window(wt);
                  }
#else
                  if (rg.x <= u0 && u0 <= rg.y) acc[j] += grid_point(c, lp, zetp, r2, dx, dy, dz);
#endif
                }
              }
            }
          }
        }
      }
    }
    if (0 > slot) {
      UNROLL_AUTO for (j = 0; j < TX; ++j) {
        if (x0 + j < n0) grid[grid_offset + ((size_t)g2 * n1 + g1) * n0 + x0 + j] = acc[j];
      }
    }
    else {
      global double* const p = partial + ((size_t)slot * TZ + lz) * TY * TX + ly * TX;
      UNROLL_AUTO for (j = 0; j < TX; ++j) p[j] = acc[j];
    }
  }
}


/* Sums the partial tiles of a tile in chunk order */
kernel REQD_WG(1, TY, TZ) void grid_collocate_reduce(
  const int n0, const int n1, const int n2, const int red_base, global const int* restrict red_tile,
  global const int* restrict red_slot, global const int* restrict red_n, global const double* restrict partial,
  global double* restrict grid, const int grid_offset)
{
  const int r = red_base + (int)get_group_id(0), ly = (int)get_local_id(1), lz = (int)get_local_id(2);
  const int first = red_slot[r], n = red_n[r];
  int x0, y0, z0, j, c;
  grid_tile_origin(red_tile[r], n0, n1, &x0, &y0, &z0);
  if (y0 + ly < n1 && z0 + lz < n2) {
    UNROLL_AUTO for (j = 0; j < TX; ++j) {
      if (x0 + j < n0) {
        double sum = 0.0;
        for (c = 0; c < n; ++c) sum += partial[((size_t)(first + c) * TZ + lz) * TY * TX + ly * TX + j];
        grid[grid_offset + ((size_t)(z0 + lz) * n1 + y0 + ly) * n0 + x0 + j] = sum;
      }
    }
  }
}
