/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef RAYCASTING_H
#define RAYCASTING_H

#include <libxs/libxs_macros.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

/* highest degree of a Bezier patch in either direction */
#if !defined(RAYCASTING_MAXDEG)
# define RAYCASTING_MAXDEG 7
#endif
/* ints per patch: offset of the control points, degree in u, degree in v, material */
#define RAYCASTING_PATCH 4
/* floats per material: ambient, diffuse, and specular color, shininess */
#define RAYCASTING_MATERIAL 10
/* floats per frame: eye, right, up, forward (right and up span the image), tolerance, t_min */
#define RAYCASTING_FRAME 16
/* floats per candidate: u0, u1, v0, v1 */
#define RAYCASTING_DOMAIN 4


/* Bezier patches: control points stored row by row (u varies fastest), xyz each. */
typedef struct raycasting_scene_t {
  float* points;
  int* patches;
  float* materials;
  int npoints, npatches, nmaterials;
  int maxpoints, maxpatches, maxmaterials;
  float lo[3], hi[3];
} raycasting_scene_t;

/* Candidates (sub-patches) and their assignment to screen tiles (CSR). */
typedef struct raycasting_bins_t {
  float* domain;
  int* patch;
  float* hull; /* control points of every candidate, for its screen bounds */
  int* offset; /* first item of each tile, ntiles + 1 entries */
  int* items;
  int ncandidates, nitems, maxitems, nhull, ntiles_x, ntiles_y, tile;
} raycasting_bins_t;


/* Reads the NURBS surfaces of an Open Inventor (ASCII) file as Bezier patches. */
int raycasting_scene_load(raycasting_scene_t* scene, const char filename[]);
void raycasting_scene_release(raycasting_scene_t* scene);

/* Camera orbiting the scene: the angle (radians) turns about the up axis (0, 1, 2). */
void raycasting_camera(float frame[], const raycasting_scene_t* scene, double angle, int up, int width, int height);

/* Splits every patch into nsub x nsub candidates; tiles are tile x tile pixels. */
int raycasting_bins_init(
  raycasting_bins_t* bins, const raycasting_scene_t* scene, int nsub, int width, int height, int tile);
/* Assigns the candidates to the tiles their projected control points cover. */
int raycasting_bins_update(raycasting_bins_t* bins, const float frame[], int width, int height);
void raycasting_bins_release(raycasting_bins_t* bins);

/* Renders a frame on the host with the device kernel (reference). */
int raycasting_cpu_render(unsigned char image[], const raycasting_scene_t* scene, const raycasting_bins_t* bins,
  const float frame[], int width, int height);

#endif /*RAYCASTING_H*/
