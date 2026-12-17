# Ray Casting

Renders the NURBS surfaces of an Open Inventor (ASCII) scene by ray casting:
one work-item per pixel intersects its ray with the surface patches. The
surfaces become Bezier patches by knot insertion; every patch splits into
sub-patches (candidates), which a tree of bounding volumes (boxes of their
control points) arranges once per scene: a pixel visits the nearer boxes first
and skips a box its ray misses or enters beyond the nearest intersection found
so far (or the candidates are binned into screen tiles per frame). A
candidate is a starting point for Newton iteration unless its control points
lie on one side of a plane through the ray, and a certified solver checks
Newton's result (`RAYCASTING_SOLVER`). The kernel is built for the degrees of
the patches (versions), launched once per version, and the nearest intersection
is shaded (Phong) by a last launch. Trim curves cut the surfaces: an
intersection counts only where its parameters lie within an odd number of trim
loops (crossings of a ray in the parameter plane), and a candidate the loops cut
away entirely is dropped. Rational surfaces are exact: the control
points are homogeneous. The host compiles the same kernel as a reference, and
subdivision of every patch gives the exact intersections (`RAYCASTING_CHECK`).

## Build

```bash
cd samples/raycasting
make
```

Produces `raycasting.x` and `raycasting_replay.x`. `MAXDEG=n` sets the highest degree of a patch
(default: 7). Requires an OpenCL runtime and LIBXS in a sibling directory.

## Run

```bash
./raycasting.x [scene [width [height [frames [sub-patches]]]]]
```

Defaults: `data/utah_teapot.iv`, 320x240 pixels, one frame, and 3x3 sub-patches
per patch. Several frames orbit the scene, and the first of them is not timed
(warm-up). Of more than two frames, the next frame is started while the
device renders the current one (double buffering; with tiles, the host bins
meanwhile), and a frame is shown when the next one was started. Milliseconds
and frames per second include the binning on the host, which is reported as
well. The last frame is written to
`raycasting.png`. `data/sphere.iv` and
`data/torus.iv` are exact rational surfaces.

- `RAYCASTING_PNG`: file name of the image, where `%i` (any `printf` format)
  writes every frame (empty: no image).
- `RAYCASTING_PREVIEW`: columns of a preview printed in 24-bit color (0: none;
  default: `COLUMNS` or 80 if the output is a terminal). `LIBXS_TERM=sixel`
  shows it at full resolution where the terminal supports Sixel graphics.
- `RAYCASTING_VIDEO`: writes every frame as raw RGBA to a file or named pipe,
  or to the standard output (`-`), for a video player, e.g.:

  ```bash
  RAYCASTING_VIDEO=- ./raycasting.x data/nrbduck.iv 1280 720 1000 | \
    ffplay -f rawvideo -pixel_format rgba -video_size 1280x720 -i -
  ```

  With `-`, the text goes to the standard error and there is no preview.
- `RAYCASTING_PALETTE`: 1 colors every surface from a palette, 0 keeps the
  materials as given. By default, a scene whose materials are all black is
  shown in gray (noted), and others as given.
- `RAYCASTING_UP`: axis that points up, 0 (x), 1 (y, default), or 2 (z).
- `RAYCASTING_SOLVER`: 2 (default) runs Newton, and checks it by the certified
  solver; 0 runs Newton only (baseline), which can miss the nearest
  intersection where it starts off; 1 runs the certified solver only. Two
  planes through the ray reduce the intersection to two equations. A candidate
  is excluded where one of them has no root, split where neither certificate
  holds, and otherwise solved along a curve of one equation (monotone graph),
  where the other is monotone as well (Jacobian of one sign). Every candidate
  is solved, hence there is no starting point. Solver 2 certifies every
  candidate that may hold an intersection nearer than Newton's nearest one
  (away from trim curves and patch edges, else Newton only starts). Both are
  exact.
- `RAYCASTING_ROOTS=k`: keeps the first k intersections of every pixel in
  order (up to 8, certified solver), and blends them front to back with an
  opacity of one half (transparency). Intersections closer than 1E-4 of their
  distance are one. With `RAYCASTING_CHECK=2`, the intersections are compared
  against a subdivision of every patch (differing and complete pixels).
- `RAYCASTING_QUEUE=n`: solver 2 queues the candidates to be certified (n per
  pixel, 2 by default) after Newton, and work-items take the next one when done
  with the last (`RAYCASTING_PERSIST` work-items, 32768 by default). A frame
  that asked for more tasks renders again with a larger queue (reported).
- `RAYCASTING_CONTINUE=1`: Newton (solvers 0 and 2) solves the pixels of even x
  and y first; the other pixels start from their neighbours' roots where these
  hit one patch, and skip the candidates then (continuation). Off by default:
  slower, and not more accurate.
- `RAYCASTING_BVH=0`: finds the candidates of a pixel by the tiles of the
  frame (binned on the host, nearest first) instead of trees of bounding
  volumes (default). The trees are built once (a tree per version): boxes of
  the candidates' control points, split at the middle of the largest extent of
  their centers (k-d tree of LIBXS) down to leaves of a few candidates. A pixel
  visits the nearer child along the split axis first, without a stack (the
  node after a subtree is stored for each octant of ray directions), and skips
  a subtree whose box the ray misses, or enters behind the nearest root so
  far. Nothing is binned per frame then. Harvesting uses the tiles.
- `RAYCASTING_PIPELINE=0`: renders frame by frame instead (no double buffering).
  Checks (`RAYCASTING_CHECK`) render frame by frame anyway.
- `RAYCASTING_VERSIONS`: versions of the kernel (default and at most 16), one
  per pair of degrees with the most patches first, and one for any degrees if
  pairs remain (1: any degrees only).
- `RAYCASTING_DEFINES`: further flags to build the kernel, e.g., `-DRAYCASTING_SPLITS=n`
- `RAYCASTING_GRF=0`: leaves the registers per thread to the compiler; by default, Intel GPUs build the kernel with
  128 registers (twice the threads), unless `LIBXSTREAM_BIGGRF` asks for more
  (levels of subdivision, default 16; at the last level a piece is solved without
  certificate of det J), or `-DRAYCASTING_FOLD` (a piece with a fold, i.e., det J
  changes sign at most once along the curve, is solved instead of halved).
- `RAYCASTING_NORMALIZE=0`: keeps the parameters of the patches. By default,
  every patch is reparametrized such that its end weights agree on average
  (weights times cu^i cv^j), which spreads the candidates of the binning
  evenly over the surface.
- `RAYCASTING_REPAIR=0`: skips a surface with an invalid knot vector, and does
  not trim a surface whose trim loops have gaps. By default, a knot vector
  without numbers (NaN) becomes clamped and uniform, a descending one is
  mirrored, and a gap of a trim loop is closed: along the boundary of the
  domain if both ends lie on it, else by a line.
- `RAYCASTING_TRIM=0`: ignores the trim curves.
- `RAYCASTING_REPARAM=rho[,sigma]`: reparametrizes every patch by weights
  times rho^i sigma^j (default: 1; sigma = rho). The surfaces stay the same,
  but the parameters of their points change, hence Newton's starting points.
  The normalization undoes this, i.e., it needs `RAYCASTING_NORMALIZE=0`.
- `RAYCASTING_CHECK=1`: renders every frame on the host as well, and fails if
  more than 1% of the pixels differ. `RAYCASTING_CHECK=2` also compares with
  the exact intersections: it reports the surface pixels Newton missed, the
  false ones, and the ones not at the nearest intersection (other), and marks
  them in the image (red, blue, yellow).
- `RAYCASTING_HARVEST=file`: writes the failing pixels of `RAYCASTING_CHECK=2`
  (implied) as cases: the ray, the reference and the device result, the patch
  of the expected result, and the candidates the kernel tried on it. The exact
  solvers fail no pixel: harvest Newton's failures (`RAYCASTING_SOLVER=0`).
- `RAYCASTING_HARVEST_ALL=1`: harvests every pixel instead, a case per patch
  among the candidates of the pixel's tile (to measure the work per pixel).
  The replay skips the cases that agree.

## Bench

```bash
make bench
```

Renders 64 frames at 1280x720 pixels with each solver, and reports the frames
per second. The scene is `models/bench.iv` if present (a scene of one's own;
`models` is not tracked), else `data/nrbduck.iv`. `BENCHARG` sets the arguments
of `raycasting.x`.

## Replay

```bash
./raycasting_replay.x [cases [h [solvers]]]
```

Replays harvested cases (default: `raycasting.cases`) on the host, without a
device or an image: every solver intersects the ray of a pixel with the patches
of its cases. Reports the pixels solved per kind (missed, false, other), and the
work and time per pixel (with percentiles of the work) of: (0) the kernel's
Newton from the candidates it tried, (1) subdivision, (2) Newton from the exact
parameters of the intersection, (3) Branin's method (steps of length `h`,
default 0.05) along its own plane, (4) along the best of eight other planes
around the ray, and (5) the certified solver. `solvers` selects some of them,
e.g., `0,5` (default: all). Cases of several scenes or settings can be
concatenated into one file.

Supported are `Separator`, `Coordinate3`, `Coordinate4` (positive weights),
`Material`, `DEF`/`USE`, `NurbsSurface` with clamped knot vectors, and its trim
curves: `ProfileCoordinate2`, `ProfileCoordinate3` (homogeneous, positive
weights), `NurbsProfile` (clamped), and `LinearProfile`. The profiles of a loop
(linkage) are chained by their ends in either direction, and the orientation of
a loop does not matter. The replay ignores trim curves.

## Reference

H. Pabst, J. P. Springer, A. Schollmeyer, R. Lenhardt, C. Lessig, and
B. Froehlich: Ray Casting of Trimmed NURBS Surfaces on the GPU. 2006 IEEE
Symposium on Interactive Ray Tracing, pp. 151-160.
[doi:10.1109/RT.2006.280226](https://doi.org/10.1109/RT.2006.280226)
