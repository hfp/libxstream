# Predict Model Fixtures (Format Versions 1 and 2)

Reference `libxs_predict_save` output in the serialization formats of the
**1.0.0** (version 1) and **2.0.0** (version 2) releases, kept so that
`libxs_predict_load` can be tested against the released formats it must keep
reading. A round-trip test cannot cover this: it only ever exercises
the current writer.

`libxs_predict.h` documents that files written by any released version load, so
each of these must continue to load, and re-saving one must produce a file the
current reader accepts.

| file | model | exercises |
| :--- | :--- | :--- |
| `predict_v1_flat.bin` | flat, `auto` | baseline flat container |
| `predict_v1_flat_c09.bin` | flat, `compress` | compressed clusters |
| `predict_v1_flat_interp.bin` | flat, `interp` | interpolated outputs |
| `predict_v1_flat_rf.bin` | flat, `rf` | random-forest block (100 trees x 16 outputs) |
| `predict_v1_hknn.bin` | hierarchical kNN | per-output clusters, one group per output |
| `predict_v1_hknn_c09.bin` | hierarchical kNN, `compress` | the above, compressed |
| `predict_v2_flat.bin` | flat, `knn` | baseline flat container, checksum |
| `predict_v2_flat_c09.bin` | flat, `knn compress` | compressed clusters |
| `predict_v2_flat_interp.bin` | flat, `knn interp` | interpolated outputs |
| `predict_v2_flat_quantile.bin` | flat, `knn quantile` | quantile outputs |
| `predict_v2_flat_rf.bin` | flat, `rf` | random-forest block |
| `predict_v2_hknn.bin` | hierarchical kNN | per-output clusters |
| `predict_v2_hknn_c09.bin` | hierarchical kNN, `compress` | the above, compressed |

All are 3 inputs (M,N,K), built from `tune_multiply_V100.csv` (157 entries).
LIBXS 1.0.0 reads 16 outputs from that table and 2.0.0 reads 17, so the
test takes the count from each loaded model. From 2.0.0 on, the build chooses between kNN, forest, and
hierarchical kNN by trial unless one is named, hence `knn` for the flat models.

## Provenance

Each set is generated with LIBXS at the tag of its release, `1.0.0` (2026-06-26)
or `2.0.0` (2026-12-16), so none can be produced by the current tree:

```sh
git -C ../libxs worktree add ../libxs-<tag> <tag>
make -C ../libxs-<tag>
make -C ../libxs-<tag>/samples/predict predict_params.x
../libxs-<tag>/samples/predict/predict_params.x <mode> \
  samples/smm/params/tune_multiply_V100.csv tests/predict_v<N>_<name>.bin
```

Unreleased or development versions may not be covered by backward compatibility.

## Adding fixtures for a new format version

At each release that changes the layout, add a `predict_v<N>_*.bin` set
generated from that release's tag, and keep the older sets. The version in the
name is what makes a fixture interpretable years later.
