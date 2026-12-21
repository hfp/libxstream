/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXSTREAM_OPENCL_TREE_H
#define LIBXSTREAM_OPENCL_TREE_H

#include "libxstream_common.h"

/**
 * Tree of bounding boxes as LIBXS builds it (libxs_kdtree_bvh), on the device: nodes in preorder,
 * TREE_NODE ints each (per octant of ray directions the node after its subtree, first and number
 * of items, axis of the split and right child), and a box of TREE_BOX floats per node (least x,
 * y, z, then largest x, y, z). A ray walks it without a stack, nearest first.
 */
#if !defined(TREE_NODE)
# define TREE_NODE 12
#endif
#if !defined(TREE_BOX)
# define TREE_BOX 6
#endif
/* words of the header of a packed tree (libxs_kdtree_bvh_pack) */
#if !defined(TREE_PACK)
# define TREE_PACK 8
#endif


/* A walk: the node next (negative: none), the items left of the current leaf, and the octant of the ray (signs of x, y, z as bits). */
typedef struct tree_walk_t {
  int node, k, end, octant;
} tree_walk_t;


/* Where the ray (inverse direction) enters a box before tmax, or a negative value where it does not. */
inline float tree_enter(global const float* restrict box, const float eye[3], const float inv[3], float tmax)
{
  float t0 = 0.0f, t1 = tmax;
  int k;
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) {
    const float a = (box[k] - eye[k]) * inv[k], b = (box[3 + k] - eye[k]) * inv[k];
    const float lo = (a < b ? a : b), hi = (a < b ? b : a);
    t0 = (lo > t0 ? lo : t0);
    t1 = (hi < t1 ? hi : t1);
  }
  return (t0 <= t1 ? t0 : -1.0f);
}


/* Walk of the tree from node root (negative: none) for a ray of direction dir; items k to end - 1 first (e.g., a list without a tree). */
inline void tree_begin(tree_walk_t* walk, int root, int k, int end, const float dir[3])
{
  walk->node = (0 > root ? -1 : root);
  walk->k = k;
  walk->end = end;
  walk->octant = ((0.0f > dir[0]) ? 1 : 0) | ((0.0f > dir[1]) ? 2 : 0) | ((0.0f > dir[2]) ? 4 : 0);
}


/**
 * Next item (negative: none) of the walk: the items of the leaves the ray enters before tmax,
 * nearest leaf first; a subtree whose box the ray misses is skipped. The items of a leaf are
 * given in turn, i.e., tmax may shrink between the calls (e.g., the nearest hit so far).
 */
inline int tree_next(tree_walk_t* walk, global const float* restrict box, global const int* restrict node,
  global const int* restrict items, const float eye[3], const float inv[3], float tmax)
{
  int result = -1;
  while (walk->k >= walk->end && 0 <= walk->node) { /* the next leaf the ray reaches */
    global const int* restrict const x = node + TREE_NODE * walk->node;
    if (0.0f <= tree_enter(box + TREE_BOX * walk->node, eye, inv, tmax)) {
      if (0 < x[9]) { /* leaf */
        walk->k = x[8];
        walk->end = x[8] + x[9];
        walk->node = x[walk->octant];
      }
      else walk->node = (((walk->octant >> x[10]) & 1) ? x[11] : (walk->node + 1)); /* nearer child along the axis */
    }
    else walk->node = x[walk->octant]; /* missed: past the subtree */
  }
  if (walk->k < walk->end) result = items[walk->k++];
  return result;
}


/* Field of w bits (1 to 32) at bit pos of the words, from the least significant bit on (it may continue in the next word). */
inline uint tree_field(global const uint* restrict words, uint pos, int w)
{
  const ulong v = (((ulong)words[(pos >> 5) + 1] << 32) | words[pos >> 5]) >> (pos & 31);
  return (uint)(v & (((ulong)1 << w) - 1));
}


/* Where the ray (inverse direction) enters node i's box of a packed tree before tmax, or a negative value where it does not. */
inline float tree_penter(global const uint* restrict tree, global const ushort* restrict qbox, int i, const float eye[3],
  const float inv[3], float tmax)
{
  float t0 = 0.0f, t1 = tmax;
  int k;
  UNROLL_FORCE(3) for (k = 0; k < 3; ++k) {
    const float origin = as_float(tree[2 + k]), cell = as_float(tree[5 + k]);
    const float a = (origin + (float)qbox[TREE_BOX * i + k] * cell - eye[k]) * inv[k];
    const float b = (origin + (float)qbox[TREE_BOX * i + 3 + k] * cell - eye[k]) * inv[k];
    const float lo = (a < b ? a : b), hi = (a < b ? b : a);
    t0 = (lo > t0 ? lo : t0);
    t1 = (hi < t1 ? hi : t1);
  }
  return (t0 <= t1 ? t0 : -1.0f);
}


/**
 * Next item of the walk as tree_next, in a packed tree (libxs_kdtree_bvh_pack): TREE_PACK words of
 * header, then the nodes as bit fields, and the boxes in qbox (16 bits on the header's grid). The
 * widths of the fields are read from the header, i.e., one kernel walks any tree (of fewer than 2^32
 * bits). Several trees packed as one (a forest) are walked from their roots.
 */
inline int tree_pnext(tree_walk_t* walk, global const uint* restrict tree, global const ushort* restrict qbox,
  global const int* restrict items, const float eye[3], const float inv[3], float tmax)
{
  int result = -1;
  while (walk->k >= walk->end && 0 <= walk->node) { /* the next leaf the ray reaches */
    const int wn = (int)(tree[1] & 255), wc = (int)((tree[1] >> 8) & 255), ws = (int)((tree[1] >> 16) & 255);
    const uint nb = 8 * (uint)wn + (uint)wc + (uint)ws, pos = nb * (uint)walk->node;
    global const uint* restrict const bits = tree + TREE_PACK;
    int next = (int)tree_field(bits, pos + (uint)(wn * walk->octant), wn);
    if (0.0f <= tree_penter(tree, qbox, walk->node, eye, inv, tmax)) {
      const int count = (int)tree_field(bits, pos + 8 * (uint)wn, wc);
      const int slot = (int)tree_field(bits, pos + 8 * (uint)wn + (uint)wc, ws);
      if (0 < count) { /* leaf */
        walk->k = slot;
        walk->end = slot + count;
      }
      else if ((walk->octant >> slot) & 1) next = (int)tree_field(bits, pos + nb, wn); /* right child: left child's next */
      else next = walk->node + 1; /* left child */
    }
    walk->node = (next < (int)tree[0] ? next : -1);
  }
  if (walk->k < walk->end) result = items[walk->k++];
  return result;
}

#endif /*LIBXSTREAM_OPENCL_TREE_H*/
