# Ozaki Scheme — OpenCL

High-precision GEMM on OpenCL devices via mantissa slicing (Scheme 1)
or Chinese Remainder Theorem (Scheme 2). Both schemes decompose FP
matrices into int8/u8 tiles and use the DPAS/XMX matrix engines (Intel),
dp4a, `mma.sync` and warp-group MMA (NVIDIA), or the matrix cores MFMA
and WMMA (AMD) when available; Scheme 2 can also carry its residues in
bf16 (`OZAKI_BF16`). The schemes are
LIBXSTREAM's Ozaki (`libxstream/libxstream_ozaki.h`, see
`documentation/libxstream_ozaki.md`), and this sample is its benchmark:
the `OZAKI_*` variables configure it (`libxs_ozaki_config_t`), the
`LIBXSTREAM_OZAKI_*` variables tune the implementation. It is an OpenCL
counterpart of the CPU-based Ozaki in
[LIBXS](https://github.com/hfp/libxs/blob/main/samples/ozaki/README.md).

## Build

```bash
cd samples/ozaki
make [DBG=1]
```

Requires an OpenCL runtime and headers, a LIBXS checkout next to this
repository (`../libxs`, which provides `Makefile.inc`), and a host BLAS
for the reference GEMM (linked via `BLAS=2`). `make test` runs
`./ozaki.x 64 64 64`. Compile-time defines go into ECFLAGS, e.g.
`make ECFLAGS="-DOZAKI_CUBLAS_WORKSPACE=0"`.

## Run

```bash
./ozaki.x [M [N [K [transa [transb [alpha [beta [lda [ldb [ldc]]]]]]]]]]
```

All arguments are positional and optional:

| Pos. | Argument | Default | Description                |
|------|----------|---------|----------------------------|
| 1    | M        | 257     | Rows of C and op(A)        |
| 2    | N        | M       | Columns of C and op(B)     |
| 3    | K        | M       | Inner dimension            |
| 4    | transa   | 0       | 0=N, 1=T for A             |
| 5    | transb   | 0       | 0=N, 1=T for B             |
| 6    | alpha    | 1       | Scalar multiplier for A\*B |
| 7    | beta     | 1       | Scalar multiplier for C    |
| 8    | lda      | auto    | Leading dimension of A     |
| 9    | ldb      | auto    | Leading dimension of B     |
| 10   | ldc      | M       | Leading dimension of C     |

```bash
./ozaki.x 256                      # adaptive scheme (default)
OZAKI=2 ./ozaki.x 4096             # Scheme 2
LIBXSTREAM_OZAKI_CACHE=3 ./ozaki.x 4096       # adaptive, with preprocessing cache
```

## Environment Variables

### Scheme Selection

| Variable               | Default | Description                                                                                              |
|------------------------|---------|----------------------------------------------------------------------------------------------------------|
| OZAKI                  | 3       | 1=mantissa slicing, 2=CRT, 3=adaptive                                                                    |
| OZAKI_FP               | 64      | 64=fp64 (double), 32=fp32 (float)                                                                        |
| OZAKI_N                | (auto)  | Slices (Sch.1: fp64=8, fp32=4) or moduli (Sch.2: 2–20, see below). Under OZAKI=3 it sets the moduli only |
| LIBXSTREAM_OZAKI_XOVER | 27      | Sch.1/2 crossover weight used by OZAKI=3 (fp64, non-NVIDIA)                                              |

The default modulus count is the smallest that carries the exact
product for K up to `OZAKI_MAXK`: 16 (fp64) and 9 (fp32) at the default
`OZAKI_MAXK`, more for a larger one.

OZAKI=3 picks a scheme per call from that call alone, so mixed matrix
sizes in one process do not influence each other. On NVIDIA it selects
Scheme 2, and in fp32 on other devices Scheme 1.

### Accuracy

| Variable                  | Default | Description                                                                                                             |
|---------------------------|---------|-------------------------------------------------------------------------------------------------------------------------|
| OZAKI_FLAGS               | 3       | Sch.1 bitmask: 1=Triangular, 2=Symmetrize, 0=full S^2. No Sch.2 (OZAKI=2 defaults to 0)                                 |
| OZAKI_TRIM                | 0       | Levels to trim (0=default). ~7 bits (Sch.1), ~4 bits (Sch.2); negative buys Sch.1 precision back                        |
| OZAKI_MAXK                | 32768   | Largest K one preprocessing pass covers; sizes the moduli and the K-grouping. 0 or negative=default                     |
| LIBXSTREAM_OZAKI_FRACCRT  | (auto)  | Sch.2: 0=Garner, 1=flat fractional (not exact), 2=fractional CRT. Auto: 0 if unfused, on NV MMA or without fp64, else 2 |
| LIBXSTREAM_OZAKI_TZDETECT | 0       | Sch.2: report the largest `OZAKI_TRIM` that stays exact for the data (reporting only)                                   |
| LIBXSTREAM_OZAKI_CERTIFY  | 1       | Sch.2: run the GEMM on the fewest moduli that hold the product, 1=by K, 2=by norms, 0=as configured                     |
| LIBXSTREAM_OZAKI_WINDOWS  | (auto)  | Sch.2: most exponent windows per row of A and column of B, one GEMM per pair into the same C; see below                 |
| LIBXSTREAM_OZAKI_GRADE    | (K)     | Sch.2: accuracy target, the error below GRADE x u x \|A\|\|B\| (u the unit roundoff), 0=off; see below                  |
| LIBXSTREAM_OZAKI_GRADE_ELEM | 3     | Sch.2: per-element certificate where the statistics fail: 0=none, 1=vector units, 2=one more GEMM (matrix engines), 3=bordered first |

Under OZAKI=3, a positive `OZAKI_TRIM` applies to Scheme 1 only; a
negative one applies to both schemes. There is no unbounded
`OZAKI_MAXK`.

Only `OZAKI_FLAGS` 0 and 3 compute the full product; 1 and 2 are for
symmetric operands only. The LIBXS interceptor accepts only 0 and 3.

`LIBXSTREAM_OZAKI_FRACCRT` 0 and 2 are exact; 1 is magnitude-bounded. Without fp64
only Garner (0) is available.

`LIBXSTREAM_OZAKI_TZDETECT=1` prints per call how many moduli the data needs and
the matching `OZAKI_TRIM`; it adds a device-to-host readback per call.

`LIBXSTREAM_OZAKI_CERTIFY` runs the GEMM on the fewest moduli that hold the
product, never more than configured. The configured count covers K up to
`OZAKI_MAXK`; by default (1), a K-group shorter than that runs on what its
length bounds, which costs nothing. With 2, the row norms of A and the column
norms of B bound the product, which helps operands with a wide exponent range
and adds a device-to-host readback per panel; a cached operand is bounded by
its width alone. All reconstruct the same exact integer, hence the accuracy is
the configured count's. `OZAKI_BF16` and warp-group MMA keep the configured
count.

Scheme 2 aligns each row of A and each column of B to its largest exponent
and keeps one significand width below it, so a row or column spanning more
binades than that loses its small entries, whatever the modulus count: a
negative `OZAKI_TRIM` adds moduli but no bits. `LIBXSTREAM_OZAKI_WINDOWS=n`
takes each as n windows of that width, one below the other, and runs the GEMM
once per pair of windows (p of A, q of B) with p + q below n, into the same C:
n(n+1)/2 GEMMs, 3 for n=2. A pair contributes 2^-(p+q) widths of the aligned
product, which is why the deeper pairs are left out.

`LIBXSTREAM_OZAKI_GRADE` certifies the result per K-group and N-panel: the
preprocessing also counts how far each row of A and each column of B lies
below its alignment, which bounds the error of the truncation from above and
\|A\|\|B\| from below. Data the bound admits takes one window, and the
certificate costs nothing measurable. Otherwise the panel takes the fewest
windows that meet the target (up to `LIBXSTREAM_OZAKI_WINDOWS`, 3 by default),
else the device's BLAS computes it (`LIBXSTREAM_BLAS`), else the call declines,
and the caller's native GEMM computes C (LIBXS counts these as `native`). The
default target, K, is the bound of a native GEMM; 0 disables the certificate,
and then `LIBXSTREAM_OZAKI_WINDOWS` is the count (1 by default). A bound from
row and column statistics cannot see which entries meet, which is why a panel
they fail is checked per element before anything else
(`LIBXSTREAM_OZAKI_GRADE_ELEM`). By default, \|A\| and \|B\| bordered by a row
and a column of ones come first, which costs about one GEMM on the matrix
engines and settles the panel unless zero elements could leave the stacked
operands a lower count. Those are [\|A\|; F_A] and [\|B\|, F_B] (F the nonzero
pattern), one more GEMM at four times the cost at one window (2), else the
vector units decide (1). With beta, a panel that fails after an earlier panel
has updated host C, and without a device BLAS, takes the most windows and
warns that it is not certified. With `OZAKI_VERBOSE`, the context reports at
teardown how the certificate settled its parts (statistics, per element, BLAS,
native, none) and the most windows a part took.

### Scheme 2 (CRT)

| Variable                        | Default | Description                                                                                                                          |
|---------------------------------|---------|--------------------------------------------------------------------------------------------------------------------------------------|
| LIBXSTREAM_OZAKI_HIER           | (auto)  | Hierarchical (two-level) CRT reconstruction (default on)                                                                             |
| LIBXSTREAM_OZAKI_HIER_L2        | (auto)  | Level-2 combine: 1=tree merge, 0=Garner. Auto: tree merge for at most 2 groups (more fall back to Garner)                            |
| LIBXSTREAM_OZAKI_L1_GARNER      | 0       | 1=Garner at level 1 instead of the explicit CRT (not with LIBXSTREAM_OZAKI_FRACCRT=2)                                                |
| LIBXSTREAM_OZAKI_EXTRACT_FLAT   | 0       | fp64: 1=extract the residues per modulus instead of per group                                                                        |
| LIBXSTREAM_OZAKI_MULHI          | (auto)  | 64-bit `mul_hi` at level 2: 0=built-in, 1=from 32-bit halves. Auto: 1 on Intel GPUs, else probed (see below)                         |
| LIBXSTREAM_OZAKI_UNFUSE         | (auto)  | Reconstruct in a 2nd kernel (`gemm_crt_reduce`). On for GPUs                                                                         |
| OZAKI_GROUPS                    | (auto)  | K-grouping factor (1=off). Consecutive K panels share the reconstruction                                                             |
| LIBXSTREAM_OZAKI_SYMRES         | (auto)  | Symmetric residues (magnitude m/2 at most). Always with bf16; on with MFMA or `OZAKI_MAXK` past 32768                                |
| LIBXSTREAM_OZAKI_MBITS          | 8       | Width of the moduli. 9 (bf16 only): moduli up to 512, fp64 takes 14 of them and folds every 256 of K (see below)                     |
| LIBXSTREAM_OZAKI_PB             | 1       | CRT modulus batching factor                                                                                                          |
| OZAKI_BF16                      | 0       | Carry the residues in bf16 rather than int8 (see below)                                                                              |
| OZAKI_COMPLEX_3M                | (auto)  | Complex: 1=3M on residues, 0=4M; auto: 3M from _MIN on. Needs LIBXSTREAM_OZAKI_UNFUSE, not with OZAKI_BF16/LIBXSTREAM_OZAKI_TZDETECT |
| LIBXSTREAM_OZAKI_COMPLEX_3M_MIN | (auto)  | Cube root of M*N*K from which auto takes 3M (1024 coherent, 4096 discrete)                                                           |
| LIBXSTREAM_OZAKI_SWIZZLE        | (auto)  | Work-group rasterization width (0=launch order); auto: 8 on compute capability 12.x and Hopper (int8), 16 on tcgen05 (int8), else 0  |
| LIBXSTREAM_OZAKI_KCHUNK         | 0       | Unfused GEMM in launches of this many K (0=all of K at once), rounded up to the K-step; see below                                    |
| LIBXSTREAM_OZAKI_PERSIST        | (auto)  | Unfused GEMM: work-groups per CU taking (modulus, tile) units in turn; <0: in all, 0: one per tile; auto: 2 on compute capability 12.x, 1 on other NVIDIA and for the shared-load MFMA GEMM with direct loads, else 0 |
| LIBXSTREAM_OZAKI_PINGPONG       | 0       | Shared-load MFMA GEMM with direct loads: half the waves run a phase behind, matrix instructions against loads                        |
| LIBXSTREAM_OZAKI_LDS            | 0       | mma.sync, int8, unfused: the warps share their operands in local memory, on a tile whose bands split evenly (e.g., RTM=RTN=4) |
| LIBXSTREAM_OZAKI_NOBOUNDS       | 0       | Drop output range checks (whole-tile shapes only)                                                                                    |
| LIBXSTREAM_OZAKI_ALPHA_ONE      | 0       | Specialize the GEMM for alpha=1                                                                                                      |
| LIBXSTREAM_OZAKI_FIRST          | 0       | Specialize the GEMM for C=0+AB (first accumulation)                                                                                  |
| LIBXSTREAM_OZAKI_SKIP_GARNER    | 0       | Fused epilogue only (LIBXSTREAM_OZAKI_UNFUSE=0): skip reconstruction (timing only, result is not a GEMM)                             |

`LIBXSTREAM_OZAKI_UNFUSE` gives the same results as the fused epilogue
(`LIBXSTREAM_OZAKI_UNFUSE=0`). It needs `LIBXSTREAM_OZAKI_HIER`, `LIBXSTREAM_OZAKI_PB=1` and no
K-grouping, and one byte of scratch per modulus and output element,
twice the size of C in fp64 at 16 moduli. In the `LIBXSTREAM_PROFILE`
report the two kernel rows add up to the total; the FLOP rate is
attributed to the GEMM row.

`LIBXSTREAM_OZAKI_KCHUNK` lays the residues out by chunk of K and launches the
GEMM once per chunk, each adding to the previous chunk's residues; one
reconstruction follows. The result is the single launch's, bit for bit.
Work-groups sharing an operand panel drift apart over a long K-loop and stop
meeting in the cache; a launch per chunk realigns them. It needs
`LIBXSTREAM_OZAKI_UNFUSE`; the last chunk takes the remainder.

An `OZAKI_MAXK` past what an integer accumulator holds exactly (32768
unsigned, 131072 symmetric) needs a reduction on the way.
`LIBXSTREAM_OZAKI_SYMRES` turns on by itself past 32768, so that is past 131072
(or past 32768 with `LIBXSTREAM_OZAKI_SYMRES=0`). The unfused GEMM then runs a
longer K in chunks the accumulator holds, which also bound
`LIBXSTREAM_OZAKI_KCHUNK`. The bf16 carrier never needs it.

`OZAKI_GROUPS` reduces inside the GEMM instead. It disables the unfused
epilogue and is slower for it (reported under `OZAKI_VERBOSE`); set it only
when the per-pass buffers do not fit. Left unset, it is derived only where the
reconstruction is fused and `OZAKI_MAXK` is past the accumulator.
`OZAKI_GROUPS=1` declines either reduction and warns where that leaves K
unreduced; `OZAKI_GROUPS=0` means unset.

`LIBXSTREAM_OZAKI_MULHI` defaults to 1 on Intel GPUs, whose compiler may crash
building the 64-bit `mul_hi` or get it wrong for a constant operand. Elsewhere it is
settled at initialization by running a small kernel, since a wrong `mul_hi` makes
every hierarchical reconstruction wrong. Setting it skips the probe; 0 on such a
device gives wrong results or a crash at initialization.

Flat reconstruction takes `LIBXSTREAM_OZAKI_HIER=0 LIBXSTREAM_OZAKI_FRACCRT=0` with
`OZAKI=2`; otherwise `LIBXSTREAM_OZAKI_HIER=0` warns and the reconstruction stays
hierarchical.

`OZAKI_BF16=1` runs Scheme 2 on a floating-point matrix engine, for a
device whose bf16 matrix throughput is much higher than its integer
throughput. Moduli, accuracy and results are unchanged (bit-identical to
int8). It needs warp-group MMA with the default A and B layouts, or
warp-level MMA (`mma.sync`), where it selects `LIBXSTREAM_OZAKI_BKMAJOR` by itself;
otherwise it disables itself with a message.

`LIBXSTREAM_OZAKI_MBITS=9` gives the bf16 carrier moduli up to 512, whose
symmetric residues (256 at most) bf16 still holds exactly: fp64 takes 14
moduli where it takes 16 (`OZAKI_N` up to 15), the fp32 accumulators fold
every 256 of K where they fold every 1024, and a residue of C takes two
bytes. The product is the same exact one, converted to fp64 from five
groups of moduli where the default converts four, so the last bit or two
can differ from the default's. Ignored without bf16, and
`LIBXSTREAM_OZAKI_FRACCRT` is off with it.

The complex variables take effect through the LIBXS interceptor
(ZGEMM/CGEMM); `ozaki.x` issues real GEMMs only.

### NVIDIA

| Variable                          | Default | Description                                                                                                     |
|-----------------------------------|---------|-----------------------------------------------------------------------------------------------------------------|
| LIBXSTREAM_OZAKI_WGMMA            | (auto)  | Sch.2: warp-group MMA. On where reachable (see below)                                                           |
| LIBXSTREAM_OZAKI_TCGEN05          | NV=5    | Sch.2: tensor-memory MMA (Blackwell, Rubin), 1 or 2 as for LIBXSTREAM_OZAKI_WGMMA (see below)                   |
| LIBXSTREAM_OZAKI_WGMMA_N          | 256     | Warp-group tile width, 64, 128 or 256                                                                           |
| LIBXSTREAM_OZAKI_WGMMA_M          | 128     | Warp-group tile rows: 64 = one warp group, 128 = two, 256 = four (with LIBXSTREAM_OZAKI_WGMMA_N of 128 or less) |
| LIBXSTREAM_OZAKI_WGMMA_KU         | 0       | Staging depth per tile, overriding the derived one (0=derived; still capped to the shared-memory budget)        |
| LIBXSTREAM_OZAKI_WGMMA_DEFER      | (auto)  | Deferred wait: 1=on, 0=off. Auto: on for the 128x256 tile                                                       |
| LIBXSTREAM_OZAKI_WGMMA_STAGES     | (auto)  | Staging buffers with the deferred wait, 2 to 4. Auto: 4, 2 with OZAKI_BF16                                      |
| LIBXSTREAM_OZAKI_WGMMA_RESIDE     | (auto)  | Sch.2: tiles per SM below which 128x128 runs two per SM (0=off)                                                 |
| LIBXSTREAM_OZAKI_WGMMA_RESIDE_MKT | 2.5E8   | Sch.2: bound on M*K*tiles per SM for 128x128 (0=no bound)                                                       |
| LIBXSTREAM_OZAKI_MAXNREG          | 0       | Sch.2 wgmma: registers per thread of the GEMM (0=derived)                                                       |
| LIBXSTREAM_OZAKI_ABLOCK           | 1       | wgmma: A in the fragment layout (0=plain layout; OZAKI_BF16 needs 1); tcgen05 ignores it (A by bulk copy into shared memory) |
| LIBXSTREAM_OZAKI_TC_WS            | (auto)  | tcgen05: a producer and an issuer warp of their own, and two accumulators. int8 takes turns by unit, so a unit's MMAs overlap the previous unit's readout, and from K=4096 by segments of 256 of K; bf16 takes turns by fold segment, so the MMAs run while the other one is folded. 0=off   |
| LIBXSTREAM_OZAKI_BVNNI            | 1       | Sch.2: pre-interleave B so each operand is one aligned uint. Not with wgmma or LIBXSTREAM_OZAKI_BKMAJOR         |
| LIBXSTREAM_OZAKI_BKMAJOR          | 0       | Sch.2 without wgmma: transpose B to [N][K] instead (see below)                                                  |
| LIBXSTREAM_OZAKI_BKLANE           | (auto)  | Sch.2: lanes of the B preparation along K, where B's layout runs along K (not plain, not blocked); auto: MFMA   |
| LIBXSTREAM_OZAKI_CRT_RUN          | (auto)  | Sch.2 int8: residues per store of the operand preparation, 1 or 4 (auto: 4 on Intel and MFMA, otherwise 1)      |
| LIBXSTREAM_OZAKI_CRT_AHEAD        | 0       | Sch.2: the operand preparation reads a run's elements before it decomposes them                                 |
| LIBXSTREAM_OZAKI_DMA              | 1       | Sch.2 MFMA on CDNA4: operands shared in local memory load straight into it (0=through registers)                |

Warp-group MMA (`wgmma`) is the default wherever initialization finds it
usable; otherwise `mma.sync` is used and `OZAKI_VERBOSE=1` says so.
`LIBXSTREAM_OZAKI_WGMMA=0` selects `mma.sync`, and `LIBXSTREAM_OZAKI_WGMMA=2` uses the
program as the device compiler built it, without the patch (only for
a program that already carries the instructions). It needs `LIBXSTREAM_OZAKI_HIER`, no
K-grouping, `LIBXSTREAM_OZAKI_PB=1` and `LIBXSTREAM_OZAKI_FRACCRT` other than 1, and it fixes
the tile to `LIBXSTREAM_OZAKI_WGMMA_M`x`LIBXSTREAM_OZAKI_WGMMA_N` regardless of
`OZAKI_TM`/`OZAKI_TN`. The first JIT per shape takes longer; a failed
patch refuses the kernel, see `OZAKI_VERBOSE=1`.

Under warp-group MMA, `LIBXSTREAM_OZAKI_KU` sets the base staging depth (8 at the
default width, 16 with `LIBXSTREAM_OZAKI_WGMMA_N` of 64 or 128). The depth per
tile is derived from it within 128 KB of shared memory, so lower it if
a device refuses that.

Below `LIBXSTREAM_OZAKI_WGMMA_RESIDE` tiles per SM the tile narrows to 128x128 and
two work-groups share an SM. The default is 8 on a part with a coherent
host link and 2 otherwise; `LIBXSTREAM_OZAKI_WGMMA_RESIDE=0` keeps the wide tile.
The wide tile is also kept once M\*K\*(tiles per SM) exceeds
`LIBXSTREAM_OZAKI_WGMMA_RESIDE_MKT`, and `LIBXSTREAM_OZAKI_WGMMA_RESIDE_MKT=0` lifts that
bound.

`LIBXSTREAM_OZAKI_TCGEN05=1` takes the warp-group tile with the fifth-generation
instructions (`tcgen05`, accumulators in tensor memory, A and B by bulk
copies into shared memory, one thread issuing). int8 needs `sm_100a` (not
`sm_103a`), `OZAKI_BF16=1` runs on every part with tensor memory. It is on
by default from `LIBXSTREAM_NV=5` (compute capability 10.x and 11.x, e.g.,
B200, GB200, B300) and a request below; it is not probed: a failed patch
refuses the kernel. `LIBXSTREAM_NV=4` or `LIBXSTREAM_OZAKI_WGMMA=0` turns the default
off. At level 5, a probe times int8 against bf16 matrix instructions and
raises the level to 6 where bf16 is the faster carrier (e.g., B300);
level 6 makes `OZAKI_BF16=1` the default. `LIBXSTREAM_NV` or `OZAKI_BF16` set explicitly skips the probe.
`LIBXSTREAM_OZAKI_TCGEN05=2` uses the program as built, like `LIBXSTREAM_OZAKI_WGMMA=2`.

`LIBXSTREAM_OZAKI_BKMAJOR=1` applies to the `mma.sync` and dp4a paths, not to
warp-group MMA, and is exact like the default layout.

`LIBXSTREAM_DUMP=2` (or a negative value) also writes the patched PTX of
a warp-group kernel as `<name>.ptx`. `make splice` builds
`ozaki_splice.x PTX [OUT [ENTRY [MAXNREG]]]`, which applies the same
patch to PTX the sample did not obtain itself, e.g., from a runtime's
kernel cache, for a later run with `LIBXSTREAM_OZAKI_WGMMA=2`.

### AMD

The matrix cores are used where the device compiler accepts them: MFMA
on CDNA3 (32x32x16) and CDNA4 (32x32x32), WMMA on RDNA3 and RDNA4.
`LIBXSTREAM_AMD` sets the level instead (see LIBXSTREAM's OpenCL
documentation), and `OZAKI_VERBOSE=3` reports it. The carrier is int8.

MFMA is signed, hence symmetric residues are the default with it, and
`LIBXSTREAM_OZAKI_SYMRES=0` runs the generic kernels. WMMA takes either.

In Scheme 2, MFMA uses a 2x2 register tiling in tiles of up to 128x128,
and 4x4 in tiles of up to 256x256 once the problem holds two 128x128
tiles per compute unit; the sub-groups of such a tile load its operands
once and share them through local memory; on CDNA4 the loads go straight
into it, two rounds of four blocks of K kept, and the tile takes 4x2 on
eight waves (two per SIMD) with the local reads placed between the matrix
instructions (`LIBXSTREAM_OZAKI_DMA=0` loads through registers, two rounds
of two blocks kept, 4x4).
The eight waves need ROCm's work-group bound above 256, which
`GPU_MAX_WORKGROUP_SIZE=1024` gives (set unless already in the
environment). WMMA starts from 4x2 and takes
4x4 once the tile grid fills the device. With MFMA, A and B are stored
in blocks that match the instruction's operands: `LIBXSTREAM_OZAKI_ABLOCK`,
`LIBXSTREAM_OZAKI_BVNNI` and `LIBXSTREAM_OZAKI_BKMAJOR` do not apply.
The preparation of A and B stores four residues at a time and runs B's
lanes along K (`LIBXSTREAM_OZAKI_CRT_RUN=1` stores one at a time,
`LIBXSTREAM_OZAKI_BKLANE=0` runs the lanes along N).

### Hardware Control

| Variable                    | Default | Description                                                                                                                             |
|-----------------------------|---------|-----------------------------------------------------------------------------------------------------------------------------------------|
| OZAKI_TM                    | (auto)  | Output tile M (BM), with OZAKI_TN. Not under wgmma                                                                                      |
| OZAKI_TN                    | (auto)  | Output tile N (BN), with OZAKI_TM. Not under wgmma                                                                                      |
| LIBXSTREAM_OZAKI_RTM        | (auto)  | Register tiling M (power of two). Auto: 2 (matrix engines; 4 on compute capability 12.x), 4 (WMMA; Intel 256-GRF, OZAKI_FLAGS bit 2 unset), else 1 |
| LIBXSTREAM_OZAKI_RTN        | (auto)  | Register tiling N. Auto: 8 (NV MMA Sch.2), 2 (Intel, NVIDIA, AMD matrix cores), 1 (other)                                               |
| LIBXSTREAM_OZAKI_SB         | 1       | Sch.1: slice-block width for the pair loop; must divide the slice count                                                                 |
| LIBXSTREAM_OZAKI_WGS_MAX    | (auto)  | Work-group size ceiling for tile selection (0=hardware bound). Auto: 4 sub-groups on non-Intel GPUs (8 waves: CDNA4's 4x2 pair), else 0 |
| LIBXSTREAM_OZAKI_TILE_SAT   | (auto)  | Tile selection keeps at least compute units / LIBXSTREAM_OZAKI_TILE_SAT work-groups. Auto: 16, 1 on non-Intel GPUs                      |
| LIBXSTREAM_OZAKI_KU         | 2       | K-loop unroll factor. Auto: 2, 4 (Sch.2: NVIDIA dp4a, CDNA4 direct loads), 1 (mma.sync, not adjustable); wgmma: see NVIDIA              |
| LIBXSTREAM_OZAKI_RC         | 8       | DPAS repeat count (8 or 4)                                                                                                              |
| LIBXSTREAM_OZAKI_BIGGRF     | (auto)  | Override 256-GRF detection (0=off, 1=on). HIER defaults to 128; LIBXSTREAM_BIGGRF applies if this is unset                              |
| LIBXSTREAM_OZAKI_LU         | 0       | Loop-unroll hints: -2=all loops, -1=none, 0=inner loops, 1=inner loops and outer loops not unrolled                                     |
| LIBXSTREAM_OZAKI_PREFETCH   | 0       | Sch.1: enable prefetching                                                                                                               |
| LIBXSTREAM_OZAKI_SCALAR_ACC | 0       | Sch.1: force scalar accumulation                                                                                                        |
| LIBXSTREAM_OZAKI_DEFINES    | (unset) | Extra build options (e.g. -DNAME=value) for the Scheme-1 and Scheme-2 kernel programs                                                   |
| LIBXSTREAM_OZAKI_WG         | 0       | Read but has no effect                                                                                                                  |
| LIBXSTREAM_OZAKI_SG         | (auto)  | Has no effect: the sub-group size is 16, 32 with NV MMA or WMMA, 64 with MFMA                                                           |

`OZAKI_TM` and `OZAKI_TN` take effect only together and not under
warp-group MMA (reported at `OZAKI_VERBOSE=1`); otherwise the output
tile is chosen per call from M and N, keeping enough work-groups to fill
the compute units (`LIBXSTREAM_OZAKI_TILE_SAT`).

On Intel GPUs and with AMD matrix cores (Scheme 2) the register tiling
is chosen per call as well: `OZAKI_VERBOSE=3` prints the range (e.g.
`rtm=2..4`) and the `JIT` line the value used (`rt=`). Setting
`LIBXSTREAM_OZAKI_RTM` or `LIBXSTREAM_OZAKI_RTN` disables this for both;
the one not set keeps its base value.

Kernels are compiled on first use per tile, register tiling and
bounds-checking variant (Scheme 1 also per cutoff, Scheme 2 per modulus
count) and kept for later calls.

### Memory and Caching

| Variable                | Default | Description                                                     |
|-------------------------|---------|-----------------------------------------------------------------|
| LIBXSTREAM_OZAKI_CACHE  | 0       | Preprocessing cache bitmask: 1=A, 2=B, 3=both (or any negative) |
| LIBXSTREAM_OZAKI_ARENA  | (auto)  | Device scratch arena in MB (0=off). Auto: on if no pool         |
| LIBXSTREAM_OZAKI_NPANEL | 1       | Sch.2: N-panel width (0=auto, 1=disable). See below             |

`LIBXSTREAM_OZAKI_CACHE` assumes that the content at a cached pointer does not
change between calls; enable it when A or B stays constant. Only
`LIBXSTREAM_OZAKI_CACHE=0` disables it: a negative value is another spelling of 3.
Scheme-1 calls on cached operands also skip the occupancy readback.

`LIBXSTREAM_OZAKI_ARENA` keeps the per-call device scratch (operand planes, residue
planes, device copy of C) for the life of the context, in as few allocations as the
device's largest allocation permits.
Unset, it is on wherever LIBXSTREAM has no device memory pool.
`LIBXSTREAM_OZAKI_ARENA=0` restores per-call allocation. A positive value caps the
arena in MB and also enables it where a pool exists (e.g.
`LIBXSTREAM_USM` on NVIDIA); what a call needs beyond the cap falls back
to allocating per buffer.
`ozaki_scratch_size` reports the requirement. Planes kept by
`LIBXSTREAM_OZAKI_CACHE` are never carved from the arena. A caller that owns device
memory can supply it with `ozaki_scratch_size`/`ozaki_scratch_set` (the
benchmark does so under `OZAKI_SCRATCH=1`); the LIBXS interceptor relies
on the default.

`LIBXSTREAM_OZAKI_NPANEL=0` (Scheme 2) splits N into panels whose upload,
preprocessing, GEMM and download overlap; a value above 1 sets the panel
width (rounded up to the tile). Panelling is skipped with too few tiles
per panel, `N` not above the tile width, K-grouping, device-resident
operands, or a B cache (`LIBXSTREAM_OZAKI_CACHE=2` or 3), which takes precedence.
With `transb`, B is uploaded whole. The panel slots are `OZAKI_NSLOTS`
(compile-time, 2 by default).

### Benchmark

| Variable      | Default | Description                                                                        |
|---------------|---------|------------------------------------------------------------------------------------|
| NREPEAT       | 1       | Number of benchmark repetitions                                                    |
| OZAKI_VERBOSE | 0       | 0=silent, non-zero=notes and warnings, 3+=all, negative=all                        |
| GRADE         | 0       | Componentwise grade of every result (non-zero=on)                                  |
| EVIL          | 0       | Exponent span: n>0 per column over 2n binades, n<0 per element over -n binades      |
| TAME          | 0       | Keep n mantissa bits of A and B, clear the rest                                    |
| HOLES         | 0       | Zero every n-th element of A and of B                                              |
| PEAK          | 0       | Residues at the fp32 bound: 1 symmetric, 2 on a carry, 3 unsigned; 4, 5: mod 512   |
| XREF          | 0       | Compensated reference on n rows (negative=all)                                     |
| OZAKI_SCRATCH | 0       | Non-zero=supply caller-owned device scratch (ozaki_scratch_size/ozaki_scratch_set) |
| OZAKI_SWITCH  | (unset) | Switch to n moduli after the warm-up call (2 up to the initial count)              |

`XREF=n` grades the Ozaki, the host BLAS and the cuBLAS result against
a reference computed by `libxs_dot2_gemm` (as if in twice the double
precision) on n rows spread over C, and prints one line
`XREF: rows=n ozaki_linf_rel=.. blas_linf_rel=.. cublas_linf_rel=..`
with `_l2_rel` and, under `GRADE`, `_grade` per result. With `GRADE`
and a cuBLAS result, a `vs-cuBLAS DIFF` line also grades the Ozaki
result against cuBLAS.

Additional variables for accuracy monitoring and complex GEMM dispatch
(`OZAKI_THRESHOLD`, `OZAKI_STAT`, `OZAKI_EPS`, `OZAKI_RSQ`, `OZAKI_EXIT`,
`OZAKI_COMPLEX`) are handled by the
[LIBXS Ozaki sample](https://github.com/hfp/libxs/blob/main/samples/ozaki/README.md),
which owns the GEMM interceptor. There, `OZAKI`, `OZAKI_N`,
`OZAKI_FLAGS`, `OZAKI_TRIM`, `OZAKI_MAXK`, `OZAKI_GROUPS`, `OZAKI_TM`,
`OZAKI_TN` and `OZAKI_VERBOSE` are read by LIBXS and passed on, with the
restrictions its README states; the kernel and memory variables above
are read by LIBXSTREAM itself in either case. Through LIBXS, GEMMs
smaller than `LIBXSTREAM_OZAKI_DEVICE_MIN` cubed (m\*n\*k) stay on the
host (0, the default, sends every GEMM to the device).

In `ozaki.x`, the driver reads `OZAKI`, `OZAKI_FP`, `OZAKI_FLAGS`,
`OZAKI_TRIM`, `OZAKI_GROUPS` and `OZAKI_VERBOSE` and passes them to
`ozaki_init`, which reads the other kernel and memory variables.

Kernel timings come from LIBXSTREAM: `LIBXSTREAM_PROFILE=1` reports one
row per kernel, and `LIBXSTREAM_PROFILE_MEM=1` reports transfer rates.

### cuBLAS Reference

When the OpenCL headers are taken from a CUDA installation, the sample
additionally links cuBLAS and reports a device-side reference GEMM
(`cuBLAS GEMM`, and `cuBLAS DIFF` against the host BLAS). Build with
`make CUBLAS=0` to opt out. `CUBLAS=1` (the default) also forces
`PEDANTIC=0`. A failing cuBLAS run is not fatal.

By default the sample requests FP64 emulation without the fallback to
native FP64 (CUDA 13.0u2 and later, compute capability 8.0 and later;
fp32 emulation needs compute capability 10.0). The variables below are
populated before cuBLAS is entered; any of them already set wins:

| Variable                                       | Sample default                        |
|------------------------------------------------|---------------------------------------|
| CUBLAS_EMULATE_DOUBLE_PRECISION                | 1                                     |
| CUBLAS_EMULATE_SINGLE_PRECISION                | 1 (`OZAKI_FP=32`)                     |
| CUBLAS_EMULATION_STRATEGY                      | eager                                 |
| CUBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK   | 0                                     |
| CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT | from `OZAKI_CUBLAS_BITS` (unset if 0) |

| Variable          | Default | Description                                              |
|-------------------|---------|----------------------------------------------------------|
| OZAKI_CUBLAS_BITS | 0       | Mantissa bits: 0=default, <0=match the OZAKI_N slices    |
| OZAKI_CUBLAS_XPTR | 0       | 1=pass LIBXSTREAM device pointers to cuBLAS (experiment) |

A non-zero `OZAKI_CUBLAS_BITS` fixes the number of int8 slices
(`slices = ceil((bits + 1) / 8)`) and is passed as
`CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT` unless that is already
set. A negative value takes the component count of this sample, which
is a slice count for OZAKI=1 and a modulus count otherwise.
`OZAKI_CUBLAS_XPTR=1` is expected to fail: LIBXSTREAM device pointers
are not addresses of the CUDA context.

Emulation needs a workspace, which the sample supplies (compile-time
`OZAKI_CUBLAS_WORKSPACE` in bytes, 2 GB by default, 0 to disable; see
Build); a workspace that is too small silently disables emulation.
