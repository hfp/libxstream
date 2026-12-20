# Ray Casting

Renders the surfaces of an Open Inventor (ASCII) scene by ray casting:
one work-item per pixel intersects its ray with the surface patches. The
surfaces become Bezier patches by knot insertion; every patch splits into
sub-patches (candidates), which a tree of bounding volumes (boxes of their
control points) arranges once per scene: a pixel visits the nearer boxes first
and skips a box its ray misses or enters beyond the nearest intersection found
so far (or the candidates are binned into screen tiles per frame). Newton's
method starts from the candidates, and a certified solver checks its result
(`RAYCASTING_SOLVER`). The degrees of a patch are raised to 1, 3, 7, or 15 up
to the highest degree (`RAYCASTING_MAXDEG`, higher degrees are lowered to it),
the kernel is built for each pair of them (versions), launched
once per version, and the nearest intersection is shaded (Phong) by a last
launch. Trim curves cut the surfaces: an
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

Produces `raycasting.x` and `raycasting_replay.x`. `DEGLIMIT=n` sets the highest degree of a patch
the build supports (default: 15). Requires an OpenCL runtime and LIBXS in a sibling directory.

## Run

```bash
./raycasting.x [scene [width [height [frames [sub-patches]]]]]
```

Defaults: `data/utah_teapot.iv`, 320x240 pixels, one frame, and up to 3x3
sub-patches per patch: a patch is split only as far as it is large on the
screen, so small patches stay whole. Several frames orbit the scene, and the first of them is not timed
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
  default: `COLUMNS` or 80 if the output is a terminal). Where the terminal
  supports kitty or Sixel graphics, the preview shows at full resolution
  instead (`LIBXS_TERM=rgb24`: colored cells).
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
- `RAYCASTING_UP`: axis that points up, 0 (x), 1 (y), or 2 (z). By default, z
  for files converted from IGES (CAD, noted), otherwise y (Open Inventor).
- `RAYCASTING_SOLVER`: 2 (default) runs Newton's method, and checks its
  result by the certified solver; 1 runs the certified solver only; 0 runs
  Newton's method only (baseline), which can miss the nearest intersection
  where it starts off. Solvers 1 and 2 find the nearest intersection, and so
  does 3 (nearest only), which trades memory for work per pixel.
- `RAYCASTING_SHELLS`: memory of solver 3 as a multiple of the patches'
  (default: 4); more memory means less work per pixel.
- `RAYCASTING_ROOTS=k`: keeps the first k intersections of every pixel in
  order (up to 8, certified solver), and blends them front to back, each as
  opaque as its material (transparency), or of opacity `RAYCASTING_ALPHA` (e.g.,
  0.5) if given. A scene with transparent materials is noted when only the
  nearest intersection is shown. Intersections closer than 1E-4 of their
  distance are one. With `RAYCASTING_CHECK=2`, the intersections are compared
  against a subdivision of every patch (differing and complete pixels).
- `RAYCASTING_QUEUE=n`: solver 2 queues its work after Newton's method (n
  tasks per pixel, 2 by default), which `RAYCASTING_PERSIST` work-items (32768
  by default) take one after another. A frame that asked for more tasks
  renders again with a larger queue (reported).
- `RAYCASTING_CONTINUE=1`: Newton (solvers 0 and 2) solves the pixels of even x
  and y first; the other pixels start from their neighbours' roots where these
  hit one patch, and skip the candidates then (continuation). Off by default:
  slower, and not more accurate.
- `RAYCASTING_BVH=0`: finds the candidates of a pixel by the tiles of the
  frame (binned on the host, nearest first) instead of trees of bounding
  volumes (default), which are built once per scene (k-d tree of LIBXS), and
  nothing is binned per frame. Harvesting uses the tiles.
- `RAYCASTING_PIPELINE=0`: renders frame by frame instead (no double buffering).
  Checks (`RAYCASTING_CHECK`) render frame by frame anyway.
- `RAYCASTING_VERSIONS`: versions of the kernel (default and at most 16), one
  per pair of degrees with the most patches first, and one for any degrees if
  pairs remain (1: any degrees only).
- `RAYCASTING_MAXDEG`: highest degree of a patch (default: 3, at most
  `DEGLIMIT`). A patch of a higher degree is lowered to it, and halved where the
  error exceeds the tolerance; the number of such surfaces and the largest
  error are noted.
- `RAYCASTING_TOLERANCE`: error of lowering a patch, relative to the extent of
  its surface (default: 1e-4).
- `RAYCASTING_ELEVATE=0`: keeps the degrees of the patches. By default, they
  are raised to 1, 3, 7, or 15 up to `RAYCASTING_MAXDEG`: the same surface,
  and few versions of the kernel (four by default), the same for every scene
  (built once, then taken from the driver's cache).
- `RAYCASTING_DEFINES`: further flags to build the kernel, e.g.,
  `-DRAYCASTING_SPLITS=n` (levels of subdivision of the certified solver,
  default 16), `-DRAYCASTING_RIGOROUS` (the certified solvers decide only
  beyond bounds of their rounding errors, which needs no particular compiler
  flags; slower, and off by default), or `-DRAYCASTING_SLM=0` (keeps the state
  of a ray in registers instead of local memory, which GPUs use by default).
- `RAYCASTING_GRF=0`: leaves the registers per thread to the compiler; by
  default, Intel GPUs build the kernel with 128 registers (twice the threads),
  unless `LIBXSTREAM_BIGGRF` asks for more.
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
  more than 1% of the pixels differ. With solvers 1 and 2, it also reports how
  the certified solver decided on the host (candidates, levels of halving).
  `RAYCASTING_CHECK=2` also compares with
  the exact intersections: it reports the surface pixels Newton missed, the
  false ones, and the ones not at the nearest intersection (other), and marks
  them in the image (red, blue, yellow). `RAYCASTING_CHECK=3` also takes a
  census of the surfaces over the frames: the ones the device shows, and the
  ones the exact intersections show (coincident surfaces count for both). It
  names a surface the exact intersections show on two pixels or more but the
  device never (lost; counted in the order of the file, from zero), and fails
  then. To screen many files, e.g., `for f in *.iv; do RAYCASTING_CHECK=3
  ./raycasting.x $f 320 240 16 || echo $f; done`.
- `RAYCASTING_HARVEST=file`: writes the failing pixels of `RAYCASTING_CHECK=2`
  (implied) as cases: the ray, the reference and the device result, the patch
  of the expected result, and the candidates the kernel tried on it. The exact
  solvers fail no pixel: harvest Newton's failures (`RAYCASTING_SOLVER=0`).
- `RAYCASTING_HARVEST_ALL=1`: harvests every pixel instead, a case per patch
  among the candidates of the pixel's tile (to measure the work per pixel).
  The replay skips the cases that agree.
- `RAYCASTING_TRIANGLES="0.1% 0.5px"`: the triangles a tessellation within
  each tolerance needs, an upper bound from uniform grids per patch (Filip et
  al., rational patches included), with their vertices and memory (positions,
  normals, 32-bit indices). A tolerance is in the scene's units, in percent of
  its diagonal (`%`), or in pixels of the image at a patch's least distance to
  the camera over the frames (`px`). The patches are counted untrimmed. The
  memory the scene takes on the device is printed in any case.
- `RAYCASTING_MESH="1 16"`: with `RAYCASTING_CHECK=2`, also renders watertight
  triangle meshes (one grid per patch, edges shared with neighbouring patches)
  within each multiple (up to eight) of the memory the scene takes on the device, and
  compares it against the reference like the solver (missed, false, other),
  with the mean relative depth deviation. Trimming applies at the hit.
  Without `RAYCASTING_CHECK`, the meshes are only built.
- `RAYCASTING_MESHDUMP=prefix`: writes every mesh of `RAYCASTING_MESH` for
  another renderer (`<prefix>x<factor>.mesh`), the depth of its first frame as
  the host sees it untrimmed (`.depth`), and the cameras of all frames
  (`<prefix>frames`). The formats are described in `raycasting.h` and
  `raycasting.c` (`raycasting_meshdump`).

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

Supported are `Separator`, `Group`, `Switch`, `LOD` (its first child),
`Array`, `MultipleCopy`, `File` (relative to the file that names it),
`DEF`/`USE` (the node is read again), `Coordinate3`, `Coordinate4` (positive
weights), `VertexProperty` (vertices, normals, colors, and bindings),
`Material` (also several of them, with emissive color and transparency),
`BaseColor`, `Normal`, `MaterialBinding` and `NormalBinding` (meshes: a material
per part or face, or colors and normals per vertex, interpolated), `Units`,
transforms (`Rotation`, `RotationXYZ`, `Translation`, `Scale`, `Transform`,
`MatrixTransform`, `ResetTransform`, and `TransformSeparator`), the shapes
`Sphere`, `Cube`, `Cylinder`, and `Cone` (exact patches, `parts` included; a
sphere's are of degree 4, i.e., lowered unless `RAYCASTING_MAXDEG` is 4 or more),
meshes (`FaceSet`, `IndexedFaceSet`, `TriangleStripSet`,
`IndexedTriangleStripSet`, and `QuadMesh`: a convex quad is a bilinear patch,
other polygons become triangles), `NurbsSurface` and `IndexedNurbsSurface`
(knot vectors clamped or not), and their trim curves: `ProfileCoordinate2`,
`ProfileCoordinate3` (homogeneous, positive weights), `NurbsProfile`, and
`LinearProfile`. The profiles of a loop (linkage) are chained by their ends in
either direction, and the orientation of a loop does not matter. A ledger
accounts for every surface of the file (read, lowered, skipped, or without
patches), and names the shape nodes not read, e.g., curves or text. Binary
Open Inventor can be converted, e.g., by `ivcat` of the Inventor clients, and
the NURBS surfaces of an OpenGL Performer ASCII file (`.pfa`) with their trim
curves by `pfa2iv.py file.pfa file.iv`. The replay ignores trim curves.

## Reference

H. Pabst, J. P. Springer, A. Schollmeyer, R. Lenhardt, C. Lessig, and
B. Froehlich: Ray Casting of Trimmed NURBS Surfaces on the GPU. 2006 IEEE
Symposium on Interactive Ray Tracing, pp. 151-160.
[doi:10.1109/RT.2006.280226](https://doi.org/10.1109/RT.2006.280226)
