#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2009-2026 Hans Pabst                                          #
# Copyright (c) 2009-2026 Intel Corporation                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Runs the Ozaki sample (fp64) on every GPU in GPUS, which are simulated NVIDIA
# or AMD GPUs (VGPU_GPU, see "vgpu list-gpus", with ":sm_NNN" for an architecture
# other than the profile's, e.g., one LLVM knows) or "local" for whatever device
# is present, through every kernel level the GPU has: on NVIDIA LIBXSTREAM_NV
# (1 generic, 2 dp4a and m8n8k16, 3 m16n8k32, 4 m16n8k32 on Hopper and later)
# with warp-group MMA where it is taken (on a simulated GPU of sm_90) and the
# fifth generation's MMA (tcgen05 on a simulated GPU from sm_100 to before
# sm_120: bf16 on each, int8 where kind::i8 exists), on Intel
# LIBXSTREAM_INTEL (0 generic, 1 Intel GPU, 2 DPAS), on AMD LIBXSTREAM_AMD (1
# generic, 2 MFMA 32x32x16 on gfx942, 3 MFMA 32x32x32 on gfx950, 4 WMMA on
# RDNA3, 5 WMMA on RDNA4: the levels the profile's gfx target has, not a range)
# with the level the sample's probe chooses and unsigned residues (generic
# kernels under MFMA) and, under MFMA, the 4x4 and the 4x2 pair on a 256x256
# tile, whose waves share their operands in local memory (by direct loads on
# gfx950, and there also through registers), elsewhere the one generic level. A local device's vendor and top level are what the sample selects, and
# a local NVIDIA device of compute capability 10.x or 11.x (nvidia-smi) takes the
# fifth generation as well (opt-in, LIBXSTREAM_OZAKI_TCGEN05=1: spliced in-process). Both
# schemes, with the carriers of Scheme 2 (int8, int8 with symmetric residues,
# and bf16 with symmetric residues, which needs warp-group MMA), at a size of
# whole tiles and at one that is not (SIZES). CASES selects cases by an
# extended regular expression on their names (default: all). The modulus count
# certified by the norms (LIBXSTREAM_OZAKI_CERTIFY=2) runs at the top level and,
# under MFMA, on the persistent shared-load GEMM; the sample's data certifies
# fewer moduli than configured, and a run that does not, or not by the norms of
# both operands, is a failure rather than a pass that never left the configured
# count. The accuracy certificate (LIBXSTREAM_OZAKI_GRADE) runs there as well, on
# exponents spread per element (EVIL=-16): the statistics of rows and columns
# certify no window count, the per-element certificate does (as one more GEMM,
# and on the vector units under LIBXSTREAM_OZAKI_GRADE_ELEM=1, with the same result),
# and a run that it does not, or whose componentwise grade is not below K, is a
# failure. Bordered operands, the default, have to settle it alone, and with
# every third element zero (the sample's HOLES) hand it on to the stacked ones. Where the carrier can be bf16 (warp-group MMA, the fifth generation,
# and warp-level MMA on the same GPUs), operands at the bound of what its fp32
# accumulators hold exactly (the sample's PEAK) run over several fold segments:
# symmetric residues at the bound and the bound on top of a folded residue,
# each against the integer carrier's result, also with folds four times as
# often (LIBXSTREAM_OZAKI_DEFINES), and with moduli of 9 bits (LIBXSTREAM_OZAKI_MBITS=9)
# at their own bound and on the ordinary operands, whose paths agree among themselves.
# The fifth generation also runs with its
# work-groups rasterized by rows (LIBXSTREAM_OZAKI_SWIZZLE=1), which is not
# its default order. The integer carrier also runs K in chunks
# (LIBXSTREAM_OZAKI_KCHUNK), whose result is the single launch's, and a K past
# what an unsigned accumulator holds (OZAKI_MAXK), which has to be chunked.
#
# What ran is asserted rather than assumed, since a kernel that fails to build
# downgrades to another path whose result is still right. A run passes if it
# exits cleanly, prints no error, every kernel was built for the level it asked
# for (-DNV, -DINTEL), its configuration (OZAKI_VERBOSE=3) names the warp-group
# state it asked for, its kernels were built with the definitions it asked for,
# every GEMM kernel took the local-memory path it asked for
# (AMD, the JIT line's lds), and its result is bit-identical to that of every other
# path of the same scheme and size on the same GPU (the DIFF line), which holds
# because the products are exact.
#
# On a simulated GPU, warp-group and fifth-generation MMA run from the PTX PoCL
# built (LIBXSTREAM_OZAKI_WGMMA=2, LIBXSTREAM_OZAKI_TCGEN05=2): a first run leaves it in a kernel
# cache of the case's own, samples/ozaki/ozaki_splice.x patches it there, and
# the run from that cache is the one checked. The first run computes nothing by
# construction and must not come out right, which shows that the patched kernel
# is what the second one ran; unpatched, the fifth generation never completes,
# hence a step budget for it (PRIME_STEPS per thread, default 20000000).
# Its certificate by one more GEMM is primed until a run completes, since such a
# GEMM may take a kernel of its own, which is built only once those before it run.
#
# Every checked run on a simulated GPU is counted (scripts/tool_collect.sh
# count). Into LOGS (default: ./ozaki): the logs, counts.tsv (per kernel and
# launch), and summary.md (every run, and the instructions per kernel that
# changed against PREV, a counts.tsv of an earlier run). META names what the
# counts depend on (toolchain, simulator). A target the LLVM behind PoCL does
# not know (POCL_LLVM, else read from PoCL's platform version) fails as a whole.
# The exit status is non-zero if a run failed.
#
# DUMP selects cases like CASES (default: none) whose kernels are kept, in
# LOGS/dumps/<target>/<case>: what LIBXSTREAM_DUMP=2 writes (<program>.cl, the
# instanced source, and <program>.dump, the program binary, which is a code
# object on AMD), and on a simulated NVIDIA GPU the PTX PoCL built, from a
# kernel cache of the case's own. LIBXSTREAM_DEBUG=0 keeps the build that of
# any other run, hence a dumped case is counted and checked like the others.
###############################################################################

HERE=$(cd "$(dirname "$0")" && pwd -P)
ROOT=${HERE}/..
LOGS=${LOGS:-${PWD}/ozaki}
SIZES=${SIZES:-256 257}
MAKE=${MAKE:-$(command -v make)}
NPROC=$(nproc 2> /dev/null || echo 4)
GPUS=${GPUS:-nvidia/h100-pcie nvidia/gh200-480gb nvidia/b200 nvidia/b300 nvidia/vr200:sm_103}
STATUS=0

mkdir -p "${LOGS}/logs" || exit 1
BIN=$(mktemp -d) || exit 1
trap 'rm -rf "${BIN}"' EXIT
export BIN # scripts/tool_collect.sh runs the binaries from there
COUNTS=${LOGS}/counts.tsv
RESULTS=${LOGS}/results.md
SUMMARY=${LOGS}/summary.md
{ echo "# ${META:-unknown}"; printf 'target\tkernel\tcategory\tvalue\n'; } > "${COUNTS}"
echo "| GPU | Case | Environment | Result |" > "${RESULTS}"
echo "|---|---|---|---|" >> "${RESULTS}"

"${MAKE}" -j "${NPROC}" -C "${ROOT}/samples/ozaki" || exit 1
"${MAKE}" -j "${NPROC}" -C "${ROOT}/samples/ozaki" splice || exit 1
cp "${ROOT}/samples/ozaki/ozaki.x" "${ROOT}/samples/ozaki/ozaki_splice.x" "${BIN}" || exit 1

# cases <var> <first> <top> <wgmma> <tcgen05> <int8>: name|environment|size,
# levels first to top of the variable that selects them (none: one generic
# level), warp-group MMA as LIBXSTREAM_OZAKI_WGMMA gives it and the fifth generation as
# LIBXSTREAM_OZAKI_TCGEN05 does (none: not taken, bf16 always and int8 where <int8> is 1),
# each also on the 128x256 tile, warp-group MMA also with B by bulk copies; a
# name ends in the precision
cases() {
  local VAR=$1 TOP=$3 WG=$4 TC=$5 TCI=$6 LEVEL N
  # the full tile, which a small problem gives back below the saturation floor
  local WIDE="LIBXSTREAM_OZAKI_TILE_SAT=1024 LIBXSTREAM_OZAKI_WGMMA_RESIDE=0"
  local TAG=${VAR#LIBXSTREAM_}
  TAG=${TAG,,}
  for N in ${SIZES}; do
    for LEVEL in ${LEVELS:-$(seq "$2" "$((4 < TOP ? 4 : TOP))")}; do
      local SEL="${VAR}=${LEVEL}"
      if [ -z "${VAR}" ]; then SEL=""; TAG="generic"; LEVEL=""; fi
      if [ "LIBXSTREAM_NV" = "${VAR}" ] && [ 4 = "${LEVEL}" ]; then SEL="${SEL} LIBXSTREAM_OZAKI_WGMMA=0"; fi
      echo "oz1_${TAG}${LEVEL}_n${N}_double|OZAKI=1 ${SEL}|${N}"
      echo "oz2int8_${TAG}${LEVEL}_n${N}_double|OZAKI=2 ${SEL}|${N}"
      echo "oz2sym_${TAG}${LEVEL}_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_SYMRES=1 ${SEL}|${N}"
      # mma.sync with the warps' operands shared in local memory, also across three work-groups' units
      if [ "LIBXSTREAM_NV" = "${VAR}" ] && [ 3 -le "${LEVEL}" ]; then
        local NVLDS="LIBXSTREAM_OZAKI_LDS=1 OZAKI_TM=128 OZAKI_TN=128 LIBXSTREAM_OZAKI_RTM=4 LIBXSTREAM_OZAKI_RTN=4"
        echo "oz2int8_nvlds${LEVEL}_n${N}_double|OZAKI=2 ${SEL} ${NVLDS}|${N}"
        echo "oz2int8_nvldsp${LEVEL}_n${N}_double|OZAKI=2 ${SEL} ${NVLDS} LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
      fi
      # consumer parts (compute capability 12.x) take two work-groups per SM by default
      if [ "LIBXSTREAM_NV" = "${VAR}" ] && [ 4 = "${LEVEL}" ] && [[ "${DEVCC}" == 12? ]]; then
        echo "oz2int8_nvcons${LEVEL}_n${N}_double|OZAKI=2 ${SEL}|${N}"
      fi
      if [ -z "${VAR}" ]; then break; fi
    done
    # the certified count at the top level, the last one above; warp-group MMA keeps the configured one
    local CERT=""
    if [ -n "${VAR}" ]; then CERT="${VAR}=${LEVEL}"; fi
    if [ "LIBXSTREAM_NV" = "${VAR}" ] && [ 4 = "${LEVEL}" ]; then CERT="${CERT} LIBXSTREAM_OZAKI_WGMMA=0"; fi
    echo "oz2cert_${TAG}${LEVEL}_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_CERTIFY=2 ${CERT}|${N}"
    # the accuracy certificate on exponents spread per element: per element, two windows
    echo "oz2grade_${TAG}${LEVEL}_n${N}_double|OZAKI=2 EVIL=-16 GRADE=1 LIBXSTREAM_OZAKI_GRADE_ELEM=1 ${CERT}|${N}"
    echo "oz2grade_gemm_${TAG}${LEVEL}_n${N}_double|OZAKI=2 EVIL=-16 GRADE=1 LIBXSTREAM_OZAKI_GRADE_ELEM=2 ${CERT}|${N}"
    # bordered operands first, by default: alone on dense operands, and with zeros before the stacked ones
    echo "oz2grade_border_${TAG}${LEVEL}_n${N}_double|OZAKI=2 EVIL=-16 GRADE=1 ${CERT}|${N}"
    echo "oz2grade_holes_${TAG}${LEVEL}_n${N}_double|OZAKI=2 EVIL=-16 HOLES=3 GRADE=1 ${CERT}|${N}"
    # three work-groups walk all units of (modulus, tile), across moduli and tiles
    echo "oz2int8_persist_${TAG}${LEVEL}_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_PERSIST=-3 ${CERT}|${N}"
    # K in chunks, each launch adding its residues to the previous one's: the single launch's result
    echo "oz2int8_kchunk_${TAG}${LEVEL}_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_KCHUNK=64 ${CERT}|${N}"
    # a K past the window of an unsigned accumulator ("M N K"), which the GEMM takes in chunks the window holds;
    # not under AMD, where unsigned residues leave the matrix cores and the simulated K takes minutes
    if [ 256 = "${N}" ] && [ "LIBXSTREAM_AMD" != "${VAR}" ]; then
      echo "oz2int8_kwindow_${TAG}${LEVEL}_double|OZAKI=2 OZAKI_MAXK=65536 LIBXSTREAM_OZAKI_SYMRES=0 ${CERT}|64 64 33792"
    fi
    # without a level the sample test-compiles the builtins; unsigned residues leave MFMA, not WMMA
    if [ "LIBXSTREAM_AMD" = "${VAR}" ]; then
      echo "oz2_amdprobe_n${N}_double|OZAKI=2|${N}"
      if [ 2 -le "${TOP}" ]; then echo "oz2u8_amd${TOP}_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_SYMRES=0 ${VAR}=${TOP}|${N}"; fi
      # MFMA with the 4x4 pair on a 256x256 tile, which large problems take: the waves share
      # their operands in local memory, by direct loads on CDNA4 and through registers otherwise;
      # CDNA4 takes the 4x2 pair on eight waves instead (amdlds42)
      if [ 2 -le "${TOP}" ] && [ 3 -ge "${TOP}" ]; then
        local LDS="OZAKI_TM=256 OZAKI_TN=256 LIBXSTREAM_OZAKI_RTM=4 LIBXSTREAM_OZAKI_RTN=4"
        local LDS42="OZAKI_TM=256 OZAKI_TN=256 LIBXSTREAM_OZAKI_RTM=4 LIBXSTREAM_OZAKI_RTN=2 LIBXSTREAM_OZAKI_WGS_MAX=512"
        echo "oz2int8_amdlds_n${N}_double|OZAKI=2 ${VAR}=${TOP} ${LDS}|${N}"
        echo "oz2int8_amdlds42_n${N}_double|OZAKI=2 ${VAR}=${TOP} ${LDS42}|${N}"
        # three work-groups walk all units of (modulus, tile), across moduli and tiles
        echo "oz2int8_amdldsp_n${N}_double|OZAKI=2 ${VAR}=${TOP} ${LDS42} LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
        echo "oz2cert_amdldsp_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_CERTIFY=2 ${VAR}=${TOP} ${LDS42} LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
        if [ 3 = "${TOP}" ]; then echo "oz2int8_amdldsreg_n${N}_double|OZAKI=2 ${VAR}=${TOP} ${LDS} LIBXSTREAM_OZAKI_DMA=0|${N}"; fi
        # ping-pong (direct loads only) across the units of three work-groups
        if [ 3 = "${TOP}" ]; then
          echo "oz2int8_amdldspp_n${N}_double|OZAKI=2 ${VAR}=${TOP} ${LDS42} LIBXSTREAM_OZAKI_PERSIST=-3 LIBXSTREAM_OZAKI_PINGPONG=1|${N}"
        fi
      fi
    fi
    # residues at the bound of an fp32 accumulator (PEAK: 1 symmetric, 2 on top of a folded residue;
    # 3 unsigned, for int8 alone), K of more than two fold segments ("M N K"): the integer carrier first, whose
    # result every bf16 path has to give, then bf16 on warp-level MMA
    if [ 256 = "${N}" ] && [ "LIBXSTREAM_NV" = "${VAR}" ] && { [ -n "${WG}" ] || [ -n "${TC}" ]; }; then
      local PK1="128 128 2112" PK2="128 128 4096" PK3="128 128 1088"
      local BF="OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1"
      echo "oz2int8_peak1_double|OZAKI=2 PEAK=1 ${CERT}|${PK1}"
      echo "oz2int8_peak2_double|OZAKI=2 PEAK=2 ${CERT}|${PK2}"
      echo "oz2int8_peak3_double|OZAKI=2 PEAK=3 ${CERT}|${PK3}"
      echo "oz2bf16_mma_peak1_double|OZAKI=2 PEAK=1 ${BF} ${CERT}|${PK1}"
      echo "oz2bf16_mma_peak2_double|OZAKI=2 PEAK=2 ${BF} ${CERT}|${PK2}"
      # the fold four times as often (OZAKI_FOLD_K)
      local FOLDK="LIBXSTREAM_OZAKI_DEFINES=-DOZAKI_FOLD_K=256"
      echo "oz2bf16_mmafoldk_peak1_double|OZAKI=2 PEAK=1 ${BF} ${CERT} ${FOLDK}|${PK1}"
      if [ -n "${WG}" ]; then
        echo "oz2bf16_wgmma_peak1_double|OZAKI=2 PEAK=1 ${BF} ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|${PK1}"
        echo "oz2bf16_wgmma_peak2_double|OZAKI=2 PEAK=2 ${BF} ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|${PK2}"
        echo "oz2bf16_wgmmafoldk_peak1_double|OZAKI=2 PEAK=1 ${BF} ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG} ${FOLDK}|${PK1}"
      fi
      # the fifth generation folds by segment into two accumulators (TC_WS=2) or one in place (TC_WS=0)
      if [ -n "${TC}" ]; then
        # (the moduli of 8 bits by request: by segment takes 9 by default, which PEAK=4|5 bound below)
        local TCP="${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_MBITS=8"
        echo "oz2bf16_tcgen05_peak1_double|OZAKI=2 PEAK=1 ${BF} ${TCP}|${PK1}"
        echo "oz2bf16_tcgen05_peak2_double|OZAKI=2 PEAK=2 ${BF} ${TCP}|${PK2}"
        echo "oz2bf16_tcgen05loop_peak1_double|OZAKI=2 PEAK=1 ${BF} ${TCP} LIBXSTREAM_OZAKI_TC_WS=0|${PK1}"
        echo "oz2bf16_tcgen05loop_peak2_double|OZAKI=2 PEAK=2 ${BF} ${TCP} LIBXSTREAM_OZAKI_TC_WS=0|${PK2}"
        # by segment the accumulators take turns before the bound, which only the full segment reaches
        local SEGB="LIBXSTREAM_OZAKI_DEFINES=-DOZAKI_FOLD_K=1024"
        echo "oz2bf16_tcgen05segbound_peak1_double|OZAKI=2 PEAK=1 ${BF} ${TCP} ${SEGB}|${PK1}"
        echo "oz2bf16_tcgen05segbound_peak2_double|OZAKI=2 PEAK=2 ${BF} ${TCP} ${SEGB}|${PK2}"
        echo "oz2bf16_tcgen05loopfoldk_peak2_double|OZAKI=2 PEAK=2 ${BF} ${TCP} LIBXSTREAM_OZAKI_TC_WS=0 ${FOLDK}|${PK2}"
        # int8 takes turns by unit below a K of 4096 (peak1) and by segment from there (peak2, nothing folds);
        # either loop for any K by definition: by segment (an odd number of them), and by unit alone
        if [ 1 = "${TCI}" ]; then
          local TCI8="${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}"
          local SEG="LIBXSTREAM_OZAKI_DEFINES=-DOZAKI_TC_SEG"
          echo "oz2int8_tcgen05_peak1_double|OZAKI=2 PEAK=1 ${TCI8}|${PK1}"
          echo "oz2int8_tcgen05_peak2_double|OZAKI=2 PEAK=2 ${TCI8}|${PK2}"
          echo "oz2int8_tcgen05seg_peak1_double|OZAKI=2 PEAK=1 ${TCI8} ${SEG}_KMIN=0|${PK1}"
          echo "oz2int8_tcgen05seg_peak3_double|OZAKI=2 PEAK=3 ${TCI8} ${SEG}_KMIN=0|${PK3}"
          echo "oz2int8_tcgen05seg512_peak2_double|OZAKI=2 PEAK=2 ${TCI8} ${SEG}=512|${PK2}"
          echo "oz2int8_tcgen05unit_peak2_double|OZAKI=2 PEAK=2 ${TCI8} ${SEG}=0|${PK2}"
        fi
      fi
      # moduli of 9 bits (LIBXSTREAM_OZAKI_MBITS=9, bf16 alone, the default by segment): the residues of the modulus 512 at the bound
      # (PEAK: 4 and 5 as 1 and 2), which folds every 256 of K. Their paths agree among themselves and not
      # with the 8-bit moduli's to the last bit: the reconstruction converts five group values, not four
      local M9="LIBXSTREAM_OZAKI_MBITS=9" PK4="128 128 576" PK5="128 128 1088"
      echo "oz2bf16m9_mma_peak4_double|OZAKI=2 PEAK=4 ${BF} ${M9} ${CERT}|${PK4}"
      echo "oz2bf16m9_mma_peak5_double|OZAKI=2 PEAK=5 ${BF} ${M9} ${CERT}|${PK5}"
      if [ -n "${WG}" ]; then
        echo "oz2bf16m9_wgmma_peak4_double|OZAKI=2 PEAK=4 ${BF} ${M9} ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|${PK4}"
        echo "oz2bf16m9_wgmma_peak5_double|OZAKI=2 PEAK=5 ${BF} ${M9} ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|${PK5}"
      fi
      if [ -n "${TC}" ]; then
        local TCM="${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}"
        echo "oz2bf16m9_tcgen05_peak4_double|OZAKI=2 PEAK=4 ${BF} ${M9} ${TCM}|${PK4}"
        echo "oz2bf16m9_tcgen05_peak5_double|OZAKI=2 PEAK=5 ${BF} ${M9} ${TCM}|${PK5}"
        echo "oz2bf16m9_tcgen05loop_peak4_double|OZAKI=2 PEAK=4 ${BF} ${M9} ${TCM} LIBXSTREAM_OZAKI_TC_WS=0|${PK4}"
        echo "oz2bf16m9_tcgen05loop_peak5_double|OZAKI=2 PEAK=5 ${BF} ${M9} ${TCM} LIBXSTREAM_OZAKI_TC_WS=0|${PK5}"
      fi
    fi
    if [ -n "${WG}" ]; then
      echo "oz2int8_wgmma_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|${N}"
      echo "oz2sym_wgmma_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|${N}"
      echo "oz2bf16_wgmma_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|${N}"
      echo "oz2bf16m9_wgmma_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_MBITS=9 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|${N}"
      echo "oz2int8_wgmmawide_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG} ${WIDE}|${N}"
      echo "oz2int8_wgmmapersist_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG} LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
      # K in chunks, and a K past the accumulator's window
      echo "oz2int8_wgmmakchunk_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG} LIBXSTREAM_OZAKI_KCHUNK=64|${N}"
      if [ 256 = "${N}" ]; then
        echo "oz2int8_wgmma_kwindow_double|OZAKI=2 OZAKI_MAXK=65536 LIBXSTREAM_OZAKI_SYMRES=0 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}|64 64 33792"
      fi
      echo "oz2bf16_wgmmawide_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG} ${WIDE}|${N}"
      # the accuracy certificate where the GEMMs of its windows are warp-group MMA, on either carrier
      local WGG="EVIL=-16 GRADE=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_WGMMA=${WG}"
      echo "oz2grade_wgmma_n${N}_double|OZAKI=2 ${WGG} LIBXSTREAM_OZAKI_GRADE_ELEM=1|${N}"
      echo "oz2grade_gemm_wgmma_n${N}_double|OZAKI=2 ${WGG} LIBXSTREAM_OZAKI_GRADE_ELEM=2|${N}"
      echo "oz2grade_gemm_wgmmabf16_n${N}_double|OZAKI=2 OZAKI_BF16=1 ${WGG} LIBXSTREAM_OZAKI_GRADE_ELEM=2|${N}"
      echo "oz2grade_border_wgmma_n${N}_double|OZAKI=2 ${WGG}|${N}"
    fi
    # level 5 takes the fifth generation by default (no LIBXSTREAM_OZAKI_TCGEN05): named _nv5_, which the
    # check below expects to report it; a local part whose probe chose bf16 reports level 6
    if [ 5 -le "${TOP}" ] && [ -n "${TC}" ]; then
      if [ 1 = "${TCI}" ]; then
        echo "oz2int8_${TAG}5_n${N}_double|OZAKI=2 ${VAR}=5|${N}"
        echo "oz2sym_${TAG}5_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=5|${N}"
      fi
      echo "oz2bf16_${TAG}5_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=5|${N}"
    fi
    if [ -n "${TC}" ] && [ 1 = "${TCI}" ]; then
      echo "oz2int8_tcgen05_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}|${N}"
      echo "oz2sym_tcgen05_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}|${N}"
      echo "oz2int8_tcgen05wide_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} ${WIDE}|${N}"
      echo "oz2int8_tcgen05persist_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
      echo "oz2int8_tcgen05refill_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_WGMMA_KU=1|${N}"
      echo "oz2int8_tcgen05loop_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_TC_WS=0|${N}"
      echo "oz2int8_tcgen05loopwide_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_TC_WS=0 ${WIDE}|${N}"
      echo "oz2int8_tcgen05looppersist_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_TC_WS=0 LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
      # tiles by rows instead of the launch order's columns, per work-group and per unit of the persistent loop
      echo "oz2int8_tcgen05swizzle_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_SWIZZLE=1|${N}"
      echo "oz2int8_tcgen05swizzlepersist_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_SWIZZLE=1 LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
      echo "oz2int8_tcgen05looprefill_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_TC_WS=0 LIBXSTREAM_OZAKI_WGMMA_KU=1 LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
      # K in chunks, and a K past the accumulator's window (its chunks by segment)
      echo "oz2int8_tcgen05kchunk_n${N}_double|OZAKI=2 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_KCHUNK=64|${N}"
      if [ 256 = "${N}" ]; then
        echo "oz2int8_tcgen05_kwindow_double|OZAKI=2 OZAKI_MAXK=65536 LIBXSTREAM_OZAKI_SYMRES=0 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}|64 64 33792"
      fi
    fi
    # the accuracy certificate where the GEMMs of its windows are the fifth generation's: int8 where it has it, and bf16
    if [ -n "${TC}" ]; then
      local TCG="EVIL=-16 GRADE=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}"
      if [ 1 = "${TCI}" ]; then
        echo "oz2grade_tcgen05_n${N}_double|OZAKI=2 ${TCG} LIBXSTREAM_OZAKI_GRADE_ELEM=1|${N}"
        echo "oz2grade_gemm_tcgen05_n${N}_double|OZAKI=2 ${TCG} LIBXSTREAM_OZAKI_GRADE_ELEM=2|${N}"
        echo "oz2grade_border_tcgen05_n${N}_double|OZAKI=2 ${TCG}|${N}"
      fi
      echo "oz2grade_gemm_tcgen05bf16_n${N}_double|OZAKI=2 OZAKI_BF16=1 ${TCG} LIBXSTREAM_OZAKI_GRADE_ELEM=2|${N}"
      echo "oz2grade_border_tcgen05bf16_n${N}_double|OZAKI=2 OZAKI_BF16=1 ${TCG}|${N}"
      echo "oz2grade_border_tcgen05bf16m8_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_MBITS=8 ${TCG}|${N}"
      echo "oz2grade_border_tcgen05bf16m9_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_MBITS=9 ${TCG}|${N}"
    fi
    if [ -n "${TC}" ]; then
      # level 6 takes bf16 by default, and without a level the carrier probe decides 5 or 6;
      # a simulated GPU names the fifth generation (spliced offline), a local one has it by default
      local TCSEL=""
      if [ 2 = "${TC}" ]; then TCSEL=" LIBXSTREAM_OZAKI_TCGEN05=${TC}"; fi
      echo "oz2_${TAG}6_n${N}_double|OZAKI=2 ${VAR}=6${TCSEL}|${N}"
      # simulated, the probe's decision rests on no real timing, so the prime run and
      # the measured run may decide differently; without the fifth generation there is
      # no offline splice that both have to agree on
      # a device of compute capability 10.3 (no kind::i8) takes level 6, and nothing is probed
      local PROBE="probe"
      if [ 103 = "${DEVCC}" ]; then PROBE="nvdefault"; fi
      if [ 2 = "${TC}" ]; then
        echo "oz2_${PROBE}_n${N}_double|OZAKI=2 LIBXSTREAM_OZAKI_WGMMA=0|${N}"
      else
        echo "oz2_${PROBE}_n${N}_double|OZAKI=2|${N}"
      fi
      echo "oz2bf16_tcgen05_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}|${N}"
      # bf16 takes symmetric residues, by fold segment (TC_WS=2) with moduli of 9 bits by default; of 8 by request
      echo "oz2bf16m8_tcgen05_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_MBITS=8 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}|${N}"
      echo "oz2bf16_tcgen05loop_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_TC_WS=0|${N}"
      # moduli of 9 bits: by fold segment, and one accumulator in place
      echo "oz2bf16m9_tcgen05_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_MBITS=9 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}|${N}"
      echo "oz2bf16m9_tcgen05loop_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_MBITS=9 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_TC_WS=0|${N}"
      # single precision: either width by segment and with one accumulator in place
      if [ 256 = "${N}" ]; then
        local TCF="OZAKI=2 OZAKI_FP=32 OZAKI_BF16=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC}"
        echo "oz2bf16_tcgen05_n${N}_float|${TCF}|${N}"
        echo "oz2bf16m9_tcgen05loop_n${N}_float|${TCF} LIBXSTREAM_OZAKI_MBITS=9 LIBXSTREAM_OZAKI_TC_WS=0|${N}"
        echo "oz2bf16m8_tcgen05_n${N}_float|${TCF} LIBXSTREAM_OZAKI_MBITS=8|${N}"
        echo "oz2bf16_tcgen05loop_n${N}_float|${TCF} LIBXSTREAM_OZAKI_TC_WS=0|${N}"
      fi
      echo "oz2bf16_tcgen05wide_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} ${WIDE}|${N}"
      echo "oz2bf16_tcgen05swizzle_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_SWIZZLE=1|${N}"
      echo "oz2bf16_tcgen05persist_n${N}_double|OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_PERSIST=-3|${N}"
      # accumulators by turns within a unit (TC_WS=2): K long enough that each is folded more than once,
      # an odd and an even number of segments (256 of K each by default); "M N K"
      if [ 256 = "${N}" ]; then
        TCK="OZAKI=2 OZAKI_BF16=1 LIBXSTREAM_OZAKI_SYMRES=1 LIBXSTREAM_OZAKI_MBITS=8 ${VAR}=${TOP} LIBXSTREAM_OZAKI_TCGEN05=${TC} LIBXSTREAM_OZAKI_PERSIST=-3"
        echo "oz2bf16_tcgen05loop_k1088_double|${TCK} LIBXSTREAM_OZAKI_TC_WS=0|128 128 1088"
        echo "oz2bf16_tcgen05ws2_k1088_double|${TCK} LIBXSTREAM_OZAKI_TC_WS=2|128 128 1088"
        echo "oz2bf16_tcgen05ws2_k832_double|${TCK} LIBXSTREAM_OZAKI_TC_WS=2|128 128 832"
        echo "oz2bf16_tcgen05ws2wide_k1088_double|${TCK} LIBXSTREAM_OZAKI_TC_WS=2 ${WIDE}|128 256 1088"
        echo "oz2bf16_tcgen05ws2refill_k1088_double|${TCK} LIBXSTREAM_OZAKI_TC_WS=2 LIBXSTREAM_OZAKI_WGMMA_KU=1|128 128 1088"
        echo "oz2bf16_tcgen05ws2_k2112_double|${TCK} LIBXSTREAM_OZAKI_TC_WS=2|128 128 2112"
        # the same with the default's moduli of 9 bits, against one accumulator in place
        echo "oz2bf16m9_tcgen05loop_k1088_double|${TCK/MBITS=8/MBITS=9} LIBXSTREAM_OZAKI_TC_WS=0|128 128 1088"
        echo "oz2bf16_tcgen05dfl_k1088_double|${TCK/LIBXSTREAM_OZAKI_MBITS=8 /}|128 128 1088"
      fi
    fi
  done
}

# amd_levels <top>: the AMD levels a device of that top level has (MFMA and WMMA are not one range)
amd_levels() {
  case "$1" in
    2) echo "1 2" ;;
    3) echo "1 2 3" ;;
    4) echo "1 4" ;;
    5) echo "1 5" ;;
    *) echo "1" ;;
  esac
}

# value <name> <environment>: the value a NAME=VALUE pair in the environment gives
value() {
  sed -n "s/.*\<$1=\([^ ]*\).*/\1/p" <<< "$2"
}

# llvm_min <sm_NNN>: the first LLVM (major) that targets it, empty where not listed
llvm_min() {
  case "$1" in
    sm_100 | sm_101 | sm_120) echo 20 ;;
    sm_103 | sm_121) echo 21 ;;
  esac
}

for SPEC in ${GPUS}; do
  GPU=${SPEC%%:*}
  LEVELS=
  TARGET=${GPU//\//_}
  if [ "local" = "${GPU}" ]; then
    # the device's vendor and top level, as the sample configures itself by default
    unset VGPU_GPU POCL_CUDA_GPU_ARCH
    CONFIG=$(OZAKI=2 OZAKI_VERBOSE=3 "${BIN}/ozaki.x" 64 2>&1 | grep -m1 "^INFO OZAKI: gpu=")
    WG="" TC="" TCI=0 DEVCC=""
    if [ -n "$(value intel "${CONFIG}")" ]; then
      VAR=LIBXSTREAM_INTEL FIRST=0 TOP=$(value intel "${CONFIG}")
    elif [ -n "$(value amd "${CONFIG}")" ]; then
      VAR=LIBXSTREAM_AMD FIRST=1 TOP=$(value amd "${CONFIG}")
      LEVELS=$(amd_levels "${TOP}")
    elif [ -n "$(value nv "${CONFIG}")" ]; then
      VAR=LIBXSTREAM_NV FIRST=1 TOP=$(value nv "${CONFIG}")
      if [ 1 = "$(value wgmma "${CONFIG}")" ]; then WG=1; fi
      # the fifth generation is not probed, hence the device's compute capability (nvidia-smi,
      # first GPU): tensor memory from 10.0 to before 12.0, kind::i8 on 10.0 and 11.0; it is the
      # default at level 5 (10.0 to 10.2), which TOP then is
      CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -n1 | tr -d ' .')
      if [ -n "${CC}" ] && [ 100 -le "${CC}" ] && [ 120 -gt "${CC}" ]; then TC=1; fi
      if [ 100 = "${CC}" ] || [ 110 = "${CC}" ]; then TCI=1; fi
      DEVCC=${CC}
      # these parts have no warp-group MMA: the fifth generation stands in for it (and reports
      # wgmma=1), hence no warp-group cases, as for the simulated parts
      if [ -n "${TC}" ]; then WG=""; fi
    else
      VAR="" FIRST=1 TOP=1
    fi
  elif [[ "${GPU}" == amd/* ]]; then
    GFX=$(vgpu info --gpu "${GPU}" | sed -n 's/.*gfx target:[[:space:]]*\(gfx[0-9a-f]*\).*/\1/p')
    if [ -z "${GFX}" ]; then
      echo "| ${GPU} | | | FAIL: not a simulated AMD GPU |" >> "${RESULTS}"
      STATUS=1
      continue
    fi
    export VGPU_GPU=${GPU}
    VAR=LIBXSTREAM_AMD FIRST=1 TOP=1 WG="" TC="" TCI=0
    case "${GFX}" in
      gfx942) TOP=2 ;;
      gfx950) TOP=3 ;;
      gfx11[0-9][0-9]) TOP=4 ;;
      gfx120[0-9]) TOP=5 ;;
    esac
    LEVELS=$(amd_levels "${TOP}")
  else
    SM=$(vgpu info --gpu "${GPU}" | sed -n 's/.*compute capability:[[:space:]]*\([0-9]*\)\.\([0-9]*\).*/sm_\1\2/p')
    if [ "${GPU}" != "${SPEC}" ] && [ -n "${SM}" ]; then SM=${SPEC#*:}; fi
    if [ -z "${SM}" ]; then
      echo "| ${GPU} | | | FAIL: not a simulated NVIDIA GPU |" >> "${RESULTS}"
      STATUS=1
      continue
    fi
    export VGPU_GPU=${GPU} POCL_CUDA_GPU_ARCH=${SM}
    # the LLVM behind PoCL (POCL_LLVM, else its platform version; empty without clinfo):
    # a target it does not know fails every kernel build, hence one line instead of every case
    if [ -z "${POCL_LLVM+x}" ]; then
      POCL_LLVM=$(clinfo --raw 2> /dev/null | sed -n 's/.*CL_PLATFORM_VERSION.* PoCL .* LLVM \([0-9]*\)\..*/\1/p' | head -n1)
    fi
    NEED=$(llvm_min "${SM}")
    if [ -n "${POCL_LLVM}" ] && [ -n "${NEED}" ] && [ "${POCL_LLVM}" -lt "${NEED}" ]; then
      RESULT="FAIL: PoCL's LLVM ${POCL_LLVM} cannot target ${SM} (LLVM ${NEED} or later)"
      echo "| ${GPU} | | | ${RESULT} |" >> "${RESULTS}"
      echo "${GPU}: ${RESULT}"
      STATUS=1
      continue
    fi
    VAR=LIBXSTREAM_NV FIRST=1 TOP=1 WG="" TC="" TCI=0
    # the compute capability the simulated device reports, which the library's level follows
    DEVCC=$(vgpu info --gpu "${GPU}" | sed -n 's/.*compute capability:[[:space:]]*\([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -n1)
    if [ 90 -le "${SM#sm_}" ]; then TOP=4; elif [ 80 -le "${SM#sm_}" ]; then TOP=3; elif [ 75 -le "${SM#sm_}" ]; then TOP=2; fi
    if [ sm_90 = "${SM}" ]; then WG=2; fi
    # tensor memory from sm_100 to before the consumer parts (sm_120), kind::i8 on sm_100a and sm_110a only
    if [ 100 -le "${SM#sm_}" ] && [ 120 -gt "${SM#sm_}" ]; then TC=2; fi
    if [ sm_100 = "${SM}" ] || [ sm_110 = "${SM}" ]; then TCI=1; fi
  fi
  CACHE=${BIN}/cache-${TARGET}
  declare -A REFERENCE=()
  while IFS='|' read -r NAME SETENV N; do
    if [ -n "${CASES}" ] && ! grep -qE "${CASES}" <<< "${NAME}"; then continue; fi
    SETENV="${SETENV} OZAKI_VERBOSE=3"
    LOG=${LOGS}/logs/run-${TARGET}-${NAME}.log
    PRIME=${LOGS}/logs/prime-${TARGET}-${NAME}.log
    TCGEN05=$(value LIBXSTREAM_OZAKI_TCGEN05 "${SETENV}")
    if [[ "${NAME}" =~ _(nv5|nv6|probe|nvdefault)_ ]] && [ "0" != "$(value LIBXSTREAM_OZAKI_WGMMA "${SETENV}")" ]; then
      TCGEN05=${TCGEN05:-1}
    fi
    # the fifth generation takes the warp-group geometry, which the configuration names as such
    WGMMA=$(value LIBXSTREAM_OZAKI_WGMMA "${SETENV}")
    WGMMA=${WGMMA:-${TCGEN05}}
    RESULT=""
    export POCL_CACHE_DIR=${CACHE}
    # where the case's kernels are kept (none: not dumped), and what keeps them
    DUMPDIR="" DUMPENV=""
    if [ -n "${DUMP}" ] && grep -qE "${DUMP}" <<< "${NAME}"; then
      DUMPDIR=${LOGS}/dumps/${TARGET}/${NAME}
      DUMPENV="LIBXSTREAM_DUMP=2 LIBXSTREAM_DEBUG=0"
      export POCL_CACHE_DIR=${CACHE}-${NAME}
      mkdir -p "${DUMPDIR}" || exit 1
    fi
    if [ 2 = "${WGMMA}" ]; then
      export POCL_CACHE_DIR=${CACHE}-${NAME}
      # unpatched, the fifth generation spins on mbarriers nothing arrives at, hence a step budget,
      # which ends the run by an abort: without a core file, and without the shell reporting it
      # shellcheck disable=SC2086
      { (ulimit -c 0 && exec env ${SETENV} VGPU_MAX_STEPS="${PRIME_STEPS:-20000000}" "${BIN}/ozaki.x" ${N} > "${PRIME}" 2>&1); } 2> /dev/null
      SPLICED=0
      # the register cap the library would splice in: explicit, or what a warp-specialized work-group
      # of ten warps leaves (registers go to warps in groups of four, 65536 / (12 * 32) rounded to 8);
      # tcgen05 is warp-specialized when asked, else by default
      MAXNREG=$(value LIBXSTREAM_OZAKI_MAXNREG "${SETENV}")
      WS=$(value LIBXSTREAM_OZAKI_TC_WS "${SETENV}")
      if [ -z "${WS}" ] && [ -n "$(value LIBXSTREAM_OZAKI_TCGEN05 "${SETENV}")" ]; then WS=1; fi
      if [ -z "${MAXNREG}" ] && [ -n "${WS}" ] && [ "0" != "${WS}" ]; then MAXNREG=168; fi
      while read -r PTX; do
        if "${BIN}/ozaki_splice.x" "${PTX}" "${PTX}" gemm_crt_fused "${MAXNREG:-0}" >> "${PRIME}" 2>&1; then
          SPLICED=$((SPLICED + 1))
        fi
      done < <(grep -rlE --include='*.ptx' "// (WGMMA_SLOT n|SPLICE )" "${POCL_CACHE_DIR}" 2> /dev/null)
      # a GEMM of the certificate may take a kernel of its own, which the fifth generation builds only
      # once those before it run: primed until a run completes, and what each built is patched as well
      if [ 0 != "${SPLICED}" ] && [[ "${NAME}" =~ ^oz2grade_(gemm|border|holes)_ ]] \
        && [ -n "$(value LIBXSTREAM_OZAKI_TCGEN05 "${SETENV}")" ]
      then
        for ROUND in 2 3 4; do
          PRIME2=${PRIME%.log}-${ROUND}.log
          # shellcheck disable=SC2086
          { (ulimit -c 0 && exec env ${SETENV} VGPU_MAX_STEPS="${PRIME_STEPS:-20000000}" "${BIN}/ozaki.x" ${N} > "${PRIME2}" 2>&1); } 2> /dev/null
          if grep -q "^DIFF: " "${PRIME2}"; then break; fi
          while read -r PTX; do
            "${BIN}/ozaki_splice.x" "${PTX}" "${PTX}" gemm_crt_fused "${MAXNREG:-0}" >> "${PRIME2}" 2>&1
          done < <(grep -rlE --include='*.ptx' "// (WGMMA_SLOT n|SPLICE )" "${POCL_CACHE_DIR}" 2> /dev/null)
        done
      fi
      if [ 0 = "${SPLICED}" ]; then
        RESULT="FAIL: no warp-group kernel to patch"
      elif grep "^DIFF: " "${PRIME}" | grep -qv " -> "; then
        RESULT="FAIL: the unpatched kernel was not what ran"
      fi
    fi
    if [ -z "${RESULT}" ] && [ "local" = "${GPU}" ]; then
      CODE=0
      # shellcheck disable=SC2086
      (cd "${DUMPDIR:-.}" && exec env ${SETENV} ${DUMPENV} "${BIN}/ozaki.x" ${N}) > "${LOG}" 2>&1 || CODE=$?
    elif [ -z "${RESULT}" ]; then
      printf '%s|ozaki.x|%s|%s\n' "${NAME}" "${SETENV} ${DUMPENV}" "${N}" > "${BIN}/case"
      (cd "${DUMPDIR:-.}" && CASES="" CASELIST=${BIN}/case exec "${ROOT}/scripts/tool_collect.sh" count "${BIN}/out") > /dev/null 2>&1
      mv "${BIN}/out/logs/count-${TARGET}-${NAME}.log" "${LOG}" 2> /dev/null
      if [ -s "${BIN}/out/counts.tsv" ]; then
        tail -n +2 "${BIN}/out/counts.tsv" >> "${COUNTS}"
      fi
      CODE=$(sed -n "s/^${NAME} //p" "${BIN}/out/status.txt" 2> /dev/null)
      rm -rf "${BIN}/out"
    fi
    # the PTX PoCL built for a dumped case (none on AMD)
    if [ -n "${DUMPDIR}" ] && [ -d "${POCL_CACHE_DIR}" ]; then
      (cd "${POCL_CACHE_DIR}" && find . -name '*.ptx' -exec cp --parents {} "${DUMPDIR}" \;)
    fi
    if [ -z "${RESULT}" ]; then
      CONFIG=$(grep -m1 "^INFO OZAKI: gpu=" "${LOG}" 2> /dev/null)
      DIFF=$(grep -m1 "^DIFF: " "${LOG}" 2> /dev/null)
      LEVEL=$(value "${VAR:-LEVEL}" "${SETENV}")
      # the carrier probe's decision (level 5 or 6), which a case without a level expects
      PROBED=$(sed -n 's/^INFO OZAKI: bf16 runs at .* - level \([56]\)$/\1/p' "${LOG}" 2> /dev/null | head -n1)
      if [[ "${NAME}" == *_probe_* ]]; then LEVEL=${PROBED}; fi
      if [[ "${NAME}" == *_nvdefault_* ]]; then LEVEL=6; fi
      # the level every kernel was built for (-DNV, -DINTEL)
      BUILT=$(grep "^INFO OZAKI: -D" "${LOG}" 2> /dev/null | grep -o -- "-D${VAR#LIBXSTREAM_}=[0-9]*" | sort -u | paste -sd' ' -)
      EXPECT="-D${VAR#LIBXSTREAM_}=${LEVEL}"
      if [ "LIBXSTREAM_AMD" = "${VAR}" ]; then
        # the level the probe chose, and the form it implies for int8: MFMA signed only (none: generic kernels)
        if [[ "${NAME}" == *_amdprobe_* ]]; then
          LEVEL=$(sed -n 's/^INFO OZAKI: AMD matrix cores - level \([0-9]\)$/\1/p' "${LOG}" 2> /dev/null | head -n1)
        fi
        BUILT=$(grep "^INFO OZAKI: -D" "${LOG}" 2> /dev/null | grep -oE -- "-DAMD_(MFMA|WMMA)=[0-9]*" | sort -u | paste -sd' ' -)
        EXPECT=""
        if [ -z "$(value OZAKI_BF16 "${SETENV}")" ]; then
          case "${LEVEL:-1}" in
            2 | 3) if [ "0" != "$(value LIBXSTREAM_OZAKI_SYMRES "${SETENV}")" ]; then EXPECT="-DAMD_MFMA=$((LEVEL - 1))"; fi ;;
            4 | 5) EXPECT="-DAMD_WMMA=$((LEVEL - 3))" ;;
          esac
        fi
      fi
      # the local-memory path the forced tile asks for (JIT line: 1 through registers, 2 direct
      # loads), on every kernel built: a tile that does not qualify falls back without an error
      LDSEXP="" LDSGOT=""
      if [[ "${NAME}" == *_amdlds* ]] || [[ "${NAME}" == *_nvlds* ]]; then
        LDSEXP=1
        if [[ "${NAME}" == *_amdlds* ]] && [ 3 = "${LEVEL}" ] && [ "0" != "$(value LIBXSTREAM_OZAKI_DMA "${SETENV}")" ]; then
          LDSEXP=2
        fi
        LDSGOT=$(sed -n 's/^INFO OZAKI: JIT crt .* lds=\([0-9]*\) .*/\1/p' "${LOG}" 2> /dev/null | sort -u | paste -sd' ' -)
      fi
      # the moduli the norms of both operands left of those configured (none: they did not decide)
      CERTIFIED=""
      if [[ "${NAME}" == oz2cert_* ]]; then
        CERTIFIED=$(sed -n 's/^INFO OZAKI: certified \([0-9]*\) of \([0-9]*\) moduli.*A norms, B norms.*/\1 \2/p' "${LOG}" 2> /dev/null | head -n1)
      fi
      # the windows the per-element certificate chose (none: it did not decide), and the grade
      ELEMWIN="" GRADED=""
      if [[ "${NAME}" == oz2grade_* ]]; then
        # the variant the case names: one more GEMM must not have fallen back to the vector units
        BY='\( by GEMM\)\{0,1\}'
        if [[ "${NAME}" =~ ^oz2grade_(gemm|holes)_ ]]; then BY='\( by GEMM\)'; fi
        if [[ "${NAME}" == oz2grade_border_* ]]; then BY='\( by bordered GEMM\)'; fi
        ELEMWIN=$(sed -n "s/^INFO OZAKI: per-element certificate${BY} (K=[0-9]*) -> \([0-9]*\) windows*$/\2/p" "${LOG}" 2> /dev/null | sort -u | paste -sd' ' -)
        GRADED=$(sed -n 's/^GRADE: //p' "${LOG}" 2> /dev/null | head -n1)
      fi
      KEY=$(value OZAKI "${SETENV}")_$(value EVIL "${SETENV}")_$(value PEAK "${SETENV}")_$(value HOLES "${SETENV}")_${N}
      # the width of the moduli as taken (9, or none for 8): by default the path decides it,
      # 9 bits where bf16 on the fifth generation folds by segment, and only there
      KEY=${KEY}_$(value mbits "${CONFIG}")_$(value OZAKI_FP "${SETENV}")
      MBDFL=""
      if [ -z "$(value LIBXSTREAM_OZAKI_MBITS "${SETENV}")" ] && [ 1 = "$(value bf16 "${CONFIG}")" ]; then
        MBDFL=8
        if [ 1 = "$(value tcgen05 "${CONFIG}")" ] && [ 0 != "$(value LIBXSTREAM_OZAKI_TC_WS "${SETENV}")" ]; then MBDFL=9; fi
      fi
      if [ "0" != "${CODE}" ]; then
        RESULT="FAIL: exit status ${CODE:-unknown}"
      elif grep -q "ERROR" "${LOG}"; then
        RESULT="FAIL: $(grep -m1 "ERROR" "${LOG}")"
      elif [[ "${NAME}" == *_amdprobe_* ]] && [ "${TOP}" != "${LEVEL}" ]; then
        RESULT="FAIL: the probe chose level ${LEVEL:-none}, the profile has ${TOP}"
      elif [[ "${NAME}" == *_probe_* ]] && [ -z "${PROBED}" ]; then
        RESULT="FAIL: the carrier probe did not decide"
      elif [ 6 = "${LEVEL}" ] && [ -z "$(value OZAKI_BF16 "${SETENV}")" ] && [ 1 != "$(value bf16 "${CONFIG}")" ]; then
        RESULT="FAIL: level 6 does not carry bf16 (${CONFIG#INFO OZAKI: })"
      elif [ -n "${VAR}" ] && [ "${EXPECT}" != "${BUILT}" ]; then
        RESULT="FAIL: not built for level ${LEVEL} (${BUILT:-no build line})"
      elif [ 1 = "$(value OZAKI_BF16 "${SETENV}")" ] && [ 1 != "$(value bf16 "${CONFIG}")" ]; then
        RESULT="FAIL: not the bf16 carrier (${CONFIG#INFO OZAKI: })"
      elif [ 9 = "$(value LIBXSTREAM_OZAKI_MBITS "${SETENV}")" ] && [ 9 != "$(value mbits "${CONFIG}")" ]; then
        RESULT="FAIL: not the moduli of 9 bits (${CONFIG#INFO OZAKI: })"
      elif [ 8 = "$(value LIBXSTREAM_OZAKI_MBITS "${SETENV}")" ] && [ -n "$(value mbits "${CONFIG}")" ]; then
        RESULT="FAIL: not the moduli of 8 bits (${CONFIG#INFO OZAKI: })"
      elif [ 9 = "${MBDFL}" ] && [ 9 != "$(value mbits "${CONFIG}")" ]; then
        RESULT="FAIL: bf16 by segment without the moduli of 9 bits (${CONFIG#INFO OZAKI: })"
      elif [ 8 = "${MBDFL}" ] && [ -n "$(value mbits "${CONFIG}")" ]; then
        RESULT="FAIL: moduli of 9 bits by default off the loop by segment (${CONFIG#INFO OZAKI: })"
      elif [ -n "$(value LIBXSTREAM_OZAKI_KCHUNK "${SETENV}")" ] && ! grep -q -- " -DOZAKI_KCHUNKED=1\>" "${LOG}"; then
        RESULT="FAIL: not built for chunks of K"
      elif [[ "${NAME}" == *_kwindow_* ]] && [ -z "$(value kwindow "${CONFIG}")" ]; then
        RESULT="FAIL: K past the accumulator's window is not taken in chunks (${CONFIG#INFO OZAKI: })"
      elif [ -n "$(value LIBXSTREAM_OZAKI_SWIZZLE "${SETENV}")" ] \
        && ! grep -q -- "-DOZAKI_SWIZZLE=$(value LIBXSTREAM_OZAKI_SWIZZLE "${SETENV}")\>" "${LOG}"; then
        RESULT="FAIL: not the rasterization asked for"
      elif [ -n "$(value LIBXSTREAM_OZAKI_DEFINES "${SETENV}")" ] \
        && ! grep -q -- " $(value LIBXSTREAM_OZAKI_DEFINES "${SETENV}")\>" "${LOG}"; then
        RESULT="FAIL: not built with the definition asked for"
      elif [ -n "$(value PEAK "${SETENV}")" ] \
        && ! grep -q "^INFO OZAKI: [0-9]* moduli carry 53 of 53 significand bits" "${LOG}"; then
        RESULT="FAIL: truncated operands are not at the bound (PEAK)"
      elif [ "${WGMMA:-0}" != "$(value wgmma "${CONFIG}" | grep . || echo 0)" ]; then
        RESULT="FAIL: warp-group MMA is not ${WGMMA:-0} (${CONFIG#INFO OZAKI: })"
      elif [ -n "$(value LIBXSTREAM_OZAKI_PERSIST "${SETENV}")" ] \
        && [ "$(value LIBXSTREAM_OZAKI_PERSIST "${SETENV}")" != "$(value persist "${CONFIG}")" ]; then
        RESULT="FAIL: not the persistent GEMM (${CONFIG#INFO OZAKI: })"
      elif [[ "${NAME}" == *_nvcons* ]] && [ 2 != "$(value persist "${CONFIG}")" ]; then
        RESULT="FAIL: not two work-groups per SM (${CONFIG#INFO OZAKI: })"
      elif [ -n "$(value LIBXSTREAM_OZAKI_PINGPONG "${SETENV}")" ] \
        && [ "$(value LIBXSTREAM_OZAKI_PINGPONG "${SETENV}")" != "$(value pingpong "${CONFIG}")" ]; then
        RESULT="FAIL: not the ping-pong GEMM (${CONFIG#INFO OZAKI: })"
      elif [ -n "${TCGEN05}" ] && [ 1 != "$(value tcgen05 "${CONFIG}")" ]; then
        RESULT="FAIL: not the fifth generation (${CONFIG#INFO OZAKI: })"
      elif [ -n "$(value LIBXSTREAM_OZAKI_TILE_SAT "${SETENV}")" ] && ! grep -q "^INFO OZAKI: JIT crt .* tile=128x256 " "${LOG}"; then
        RESULT="FAIL: not the 128x256 tile"
      elif [ "${LDSEXP}" != "${LDSGOT}" ]; then
        RESULT="FAIL: local memory lds=${LDSGOT:-none}, expected ${LDSEXP}"
      elif [[ "${NAME}" == oz2cert_* ]] && { [ -z "${CERTIFIED}" ] || [ "${CERTIFIED% *}" -ge "${CERTIFIED#* }" ]; }; then
        RESULT="FAIL: no modulus certified away (${CERTIFIED:-no certificate})"
      elif [[ "${NAME}" == oz2grade_holes_* ]] \
        && ! grep -q "^INFO OZAKI: per-element certificate by bordered GEMM .*, not settled$" "${LOG}"; then
        RESULT="FAIL: the bordered operands did not hand the zero elements on"
      elif [[ "${NAME}" == oz2grade_* ]] && { [ -z "${ELEMWIN}" ] || [ 1 -ge "${ELEMWIN%% *}" ]; }; then
        RESULT="FAIL: no windows certified per element (${ELEMWIN:-none})"
      elif [[ "${NAME}" == oz2grade_* ]] \
        && { [ -z "${GRADED}" ] || ! awk -v g="${GRADED}" -v k="${N}" 'BEGIN { exit !(g + 0 < k + 0) }'; }; then
        RESULT="FAIL: grade ${GRADED:-none} is not below K=${N}"
      elif [ -z "${DIFF}" ] || grep -q " -> " <<< "${DIFF}"; then
        RESULT="FAIL: wrong result (${DIFF:-none})"
      elif [ -z "${REFERENCE[${KEY}]}" ]; then
        REFERENCE[${KEY}]=${DIFF}
        RESULT="ok"
      elif [ "${REFERENCE[${KEY}]}" != "${DIFF}" ]; then
        RESULT="FAIL: differs from the first path (${DIFF#DIFF: })"
      else
        RESULT="ok"
      fi
    fi
    echo "| ${GPU} | ${NAME} | \`${SETENV% OZAKI_VERBOSE=3}\` | ${RESULT} |" >> "${RESULTS}"
    echo "${GPU} ${NAME}: ${RESULT}"
    if [ "ok" != "${RESULT}" ]; then STATUS=1; fi
  done < <(cases "${VAR}" "${FIRST}" "${TOP}" "${WG}" "${TC}" "${TCI}")
  unset REFERENCE
done

{ echo "## Ozaki sample on ${GPUS}"
  echo
  echo "$(grep -c '| ok |$' "${RESULTS}") of $(($(wc -l < "${RESULTS}") - 2)) runs passed (${META:-unknown})."
  echo
  if [ -n "${PREV}" ] && [ -s "${PREV}" ]; then
    if [ "$(head -1 "${PREV}")" != "$(head -1 "${COUNTS}")" ]; then
      echo "**Counter changes**: the counts depend on what changed ($(head -1 "${PREV}" | sed 's/^# //') -> ${META:-unknown}), hence differences are expected and not listed."
    else
      CHANGES=$(awk -F'\t' '
        FNR <= 2 || "instructions" != $3 { next }
        NR == FNR { prev[$1 FS $2] = $4; next }
        ($1 FS $2) in prev && prev[$1 FS $2] != $4 {
          p = prev[$1 FS $2]
          printf "- %s %s: %s -> %s instructions (%+.1f%%)\n", $1, $2, p, $4, 0 < p ? 100 * ($4 - p) / p : 0
        }' "${PREV}" "${COUNTS}")
      if [ -n "${CHANGES}" ]; then echo "**Counter changes** since the previous passing run:"; echo "${CHANGES}"
      else echo "**Counter changes** since the previous passing run: none."; fi
    fi
    echo
  fi
  echo "<details><summary>Every run</summary>"
  echo
  cat "${RESULTS}"
  echo
  echo "</details>"
} > "${SUMMARY}"
exit ${STATUS}
