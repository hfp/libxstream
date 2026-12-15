# Ray Casting — OpenCL

Renders the NURBS surfaces of an Open Inventor (ASCII) scene by ray casting:
one work-item per pixel intersects its ray with the surface patches by Newton
iteration. The surfaces become Bezier patches by knot insertion; every patch
splits into sub-patches (candidates), each a starting point for Newton, and the
candidates are binned into screen tiles by their projected control points. The
nearest intersection is shaded (Phong). The host compiles the same kernel as a
reference (`RAYCASTING_CHECK`).

## Build

```bash
cd samples/raycasting
make
```

Produces `raycasting.x`. `MAXDEG=n` sets the highest degree of a patch
(default: 7). Requires an OpenCL runtime and LIBXS in a sibling directory.

## Run

```bash
./raycasting.x [scene [width [height [frames [sub-patches]]]]]
```

Defaults: `data/utah_teapot.iv`, 320x240 pixels, one frame, and 3x3 sub-patches
per patch. Several frames orbit the scene. The last frame is written to
`raycasting.png`.

- `RAYCASTING_PNG`: file name of the image, where `%i` (any `printf` format)
  writes every frame (empty: no image).
- `RAYCASTING_PREVIEW`: columns of a preview printed in 24-bit color (0: none;
  default: `COLUMNS` or 80 if the output is a terminal).
- `RAYCASTING_UP`: axis that points up, 0 (x), 1 (y, default), or 2 (z).
- `RAYCASTING_CHECK=1`: renders every frame on the host as well, and fails if
  more than 1% of the pixels differ.

Supported are `Separator`, `Coordinate3`, `Coordinate4` (rational surfaces are
approximated), `Material`, `DEF`/`USE`, and `NurbsSurface` with clamped knot
vectors; trimming curves are ignored.

## Reference

H. Pabst, J. P. Springer, A. Schollmeyer, R. Lenhardt, C. Lessig, and
B. Froehlich: Ray Casting of Trimmed NURBS Surfaces on the GPU. 2006 IEEE
Symposium on Interactive Ray Tracing, pp. 151-160.
[doi:10.1109/RT.2006.280226](https://doi.org/10.1109/RT.2006.280226)
