#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2009-2026 Hans Pabst                                          #
# Copyright (c) 2009-2026 Intel Corporation                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
BASENAME=$(command -v basename)
DIRNAME=$(command -v dirname)
HEAD=$(command -v head)
SORT=$(command -v sort)
SED=$(command -v gsed)
CAT=$(command -v cat)
CPP=$(command -v cpp)
TR=$(command -v tr)
RM=$(command -v rm)
MV=$(command -v mv)
WC=$(command -v wc)

# flags used to control preprocessor
CPPBASEFLAGS="-dD -P -fpreprocessed"

# delimiters allowed in CSV-file
DELIMS=";,\t|/"

# GNU sed is desired (macOS), but expressions stay portable to BSD sed: a label or branch ends
# its expression (-e), "}" follows ";", and no GNU extensions (\s, \r, address 0)
if [ ! "${SED}" ]; then
  SED=$(command -v sed)
fi
CR=$(printf '\r')

trap_exit() {
  if [ "0" != "$?" ] && [ "${HFILE}" ]; then ${RM} -f "${OFILE}"; fi
}

process_pre() {
  if [ "$1" ]; then
    if [ "${CPP}" ] && \
       [ "$(eval "${CPP} ${CPPBASEFLAGS} \"$1\"" 2>/dev/null >/dev/null && echo "YES")" ];
    then
      if [ "${CPPFLAGS}" ] && \
         [ "$(eval "${CPP} ${CPPFLAGS} ${CPPBASEFLAGS} \"$1\"" 2>/dev/null >/dev/null && echo "YES")" ];
      then
        eval "${CPP} ${CPPFLAGS} ${CPPBASEFLAGS} \"$1\"" 2>/dev/null
      else
        eval "${CPP} ${CPPBASEFLAGS} \"$1\"" 2>/dev/null
      fi
    else # fallback to sed
      ${SED} -E -e ':a' -e 's%(.*)/\*.*\*/%\1%' -e 'ta' -e '/\/\*/!b' -e 'N' -e 'ba' "$1"
    fi | \
    if [ ! "$2" ] || [ "0" = "$2" ]; then # strip include guards
      GUARD=$(${BASENAME} "$1" | ${TR} '[:lower:]' '[:upper:]' | ${TR} '.' '_')
      if [ "${GUARD}" ] && [ "$(${SED} -n "/${GUARD}/p" "$1")" ]; then
        ${SED} -e "/${GUARD}/d" -e '$!b' -e '/#[[:space:]]*endif/d'
      else
        ${CAT}
      fi
    else
      ${CAT}
    fi
  fi
}

process_find() { # resolve include: $1=include-path, $2=parent-file
  local CLINC=$1 FILE
  # try relative to parent file's directory
  if [ "$2" ] && [ -e "$2" ]; then
    FILE=$(${DIRNAME} "$2")/${CLINC}
    if [ -e "${FILE}" ]; then echo "${FILE}"; return 0; fi
  fi
  # try -I search paths, then with leading directories dropped (longest match first):
  # an include relative to the source tree misses in an installed layout otherwise
  local IPATH SUFFIX=${CLINC} IFS=$' \t\n' # the caller splits lines: the paths are separated by spaces
  while [ "${SUFFIX}" ]; do
    for IPATH in ${INCPATHS}; do
      FILE=${IPATH}/${SUFFIX}
      if [ -e "${FILE}" ]; then echo "${FILE}"; return 0; fi
    done
    case "${SUFFIX}" in
      */*) SUFFIX=${SUFFIX#*/};;
      *) SUFFIX="";;
    esac
  done
  return 1
}

process() {
  IFS=$'\n'
  while read -r LINE; do
    INCLUDE=$(${SED} -n "s/#[[:space:]]*include[[:space:]][[:space:]]*\"/\"/p" <<<"${LINE}")
    if [ ! "${INCLUDE}" ]; then
      INCLUDE=$(${SED} -n "s/#[[:space:]]*include[[:space:]][[:space:]]*</</;s/[[:space:]]*$//;/^[[:space:]]*<.*>/p" <<<"${LINE}")
    fi
    FILE=""
    if [ "${INCLUDE}" ]; then
      CLINC=$(${SED} "s/[\"<>]//g" <<<"${INCLUDE}")
      FILE=$(process_find "${CLINC}" "$1")
      if [ "${FILE}" ]; then
        process_pre "${FILE}" "$2" | process "${FILE}" "$2"
      elif [ "<" != "${INCLUDE:0:1}" ]; then
        >&2 echo "WARNING: header file ${CLINC} not found!"
        #exit 1
      fi
    fi
    # an unresolved system header stays: under a guard it costs nothing, else the kernel build names it
    if [ ! "${FILE}" ] && { [ ! "${INCLUDE}" ] || [ "<" = "${INCLUDE:0:1}" ]; }; then
      ${SED} <<<"${LINE}" \
        -e '/^[[:space:]]*$/d' -e 's/[[:space:]]*$//' \
        -e 's/[[:space:]]*\\/ \\\\/g' -e 's/"/\\"/g' \
        -e 's/^/  "/' -e 's/$/\\n" \\/'
    fi
  done
  unset IFS
}

if [ "${BASENAME}" ] && [ "${DIRNAME}" ] && [ "${HEAD}" ] && [ "${SORT}" ] && \
   [ "${SED}" ] && [ "${CAT}" ] && [ "${TR}" ] && [ "${RM}" ] && [ "${MV}" ] && [ "${WC}" ];
then
  OFILE="${*: -1}"
  while test $# -gt 0; do
    case "$1" in
    -h|--help)
      shift $#;;
    -k|--keep)
      KEEP=1
      shift;;
    -b|--banner)
      BANNER=$2
      shift 2;;
    -p|--params)
      PARAMS="$2\t"
      shift 2;;
    -I|--include)
      INCPATHS="${INCPATHS:+${INCPATHS} }$2"
      shift 2;;
    -c|-d|--debug|--comments)
      CPPFLAGS+=" -C"
      shift;;
    -v|--verbose)
      VERBOSE=1
      shift;;
    *) break;;
    esac
  done
  HERE="$(cd "$(${DIRNAME} "$0")" && pwd -P)"
  PARAMDIR=${PARAMDIR:-${PARAMS}}
  PARAMDIR=${PARAMDIR:-${HERE}/smm/params}
  PARAMDIR=$(echo -e "${PARAMDIR}" | ${TR} -d '\t')
  if [ "$#" -gt 1 ]; then
    # allow for instance /dev/stdout
    if [ "${OFILE##*.}" = "h" ]; then
      if [ "${VERBOSE}" ] && [ "0" != "${VERBOSE}" ]; then
        echo "$0 $*" # stdout
      fi
      # written aside and renamed when complete: concurrent runs (parallel make) never interleave
      HFILE=${OFILE}
      OFILE="${HFILE}.$$"
      truncate -s0 "${OFILE}"
    elif [ "${OFILE##*.}" = "cl" ] || [ "${OFILE##*.}" = "csv" ]; then
      >&2 echo "ERROR: no output/header file given!"
      exit 1
    elif [ "${VERBOSE}" ] && [ "0" != "${VERBOSE}" ]; then
      if [[ ${OFILE} != /dev/stderr ]]; then
        >&2 echo "$0 $*"
      else # stdout
        echo "$0 $*"
      fi
    fi
    trap 'trap_exit' EXIT
    RNAME=$(${BASENAME} "$(cd "$(${DIRNAME} "$1")" && pwd -P)")
    ANAME=$(${TR} '[:lower:]' '[:upper:]' <<<"${RNAME}")
    NFILES_OCL=0
    for CLFILE in "${@:1:$#-1}"; do
      if [ "${CLFILE##*.}" = "cl" ]; then
        CLEXT=".cl"
      elif [ "${CLFILE##*.}" = "h" ]; then
        CLEXT=".h"
      else
        CLEXT=""
      fi
      if [ "${CLEXT}" ]; then
        if [ -e "${CLFILE}" ]; then
          CNAME=$(${BASENAME} "${CLFILE}" "${CLEXT}" | ${SED} "s/${RNAME}_//;s/_opencl//")
          BNAME=$(${TR} '[:lower:]' '[:upper:]' <<<"${CNAME}")
          SNAME=OPENCL_${ANAME}_STRING_${BNAME}
          VNAME=opencl_${RNAME}_source_${CNAME}
          MNAME=OPENCL_${ANAME}_SOURCE_${BNAME}
          if [ "0" != "$((0<(NFILES_OCL)))" ]; then
            echo
          elif [ "${BANNER}" ] && [ "0" != "${BANNER}" ]; then
            ${HEAD} -n"${BANNER}" "${CLFILE}"
          fi
          echo "#define ${MNAME} ${VNAME}"
          echo "#define ${SNAME} \\"
          process_pre "${CLFILE}" "${KEEP}" | process "${CLFILE}" "${KEEP}"
          echo "  \"\""
          echo "static const char ${VNAME}[] = ${SNAME};"
          NFILES_OCL=$((NFILES_OCL+1))
        else
          >&2 echo "ERROR: ${CLFILE} does not exist!"
          exit 1
        fi >>"${OFILE}"
      else
        CSVFILES=("${@:NFILES_OCL+1:$#-NFILES_OCL-1}")
        break
      fi
    done
    if [ "0" = "${NFILES_OCL}" ]; then
      >&2 echo "ERROR: no OpenCL file was given!"
      exit 1
    fi
    NFILES_CSV=0
    for CSVFILE in "${CSVFILES[@]}"; do
      if [ "${CSVFILE##*.}" = "csv" ]; then
        if [ -f "${CSVFILE}" ]; then
          NFILES_CSV=$((NFILES_CSV+1))
        fi
      else
        >&2 echo "ERROR: ${CSVFILE} is not a CSV file!"
        exit 1
      fi
    done
    if [ "0" = "${NFILES_CSV}" ] && [ "${PARAMDIR}" ] && [ -d "${PARAMDIR}" ]; then
      CSVFILES=("${PARAMDIR}"/*.csv)
      NFILES_CSV=${#CSVFILES[@]}
    fi
    for CSVFILE in "${CSVFILES[@]}"; do
      if [ ! "${DELIM}" ]; then
        SEPAR=$(${SED} -n "1s/[^${DELIMS}]//gp" "${CSVFILE}" 2>/dev/null)
        DELIM=${SEPAR:0:1}
        MATCH=$(${SED} -n "1s/[^${DELIM}]//gp" "${CSVFILE}" 2>/dev/null)
      fi
      if [ "${DELIM}" ]; then
        CHECK=$(${SED} "/^[[:space:]]*$/d;s/[^${DELIM}]//g" "${CSVFILE}" | ${SORT} -u | ${SED} -n 'p;/./q')
        if [ "0" != "$((${#MATCH}<${#CHECK}))" ]; then
          ERRFILE=${CSVFILES[0]}
        elif [ "${MATCH}" != "${CHECK}" ]; then
          ERRFILE=${CSVFILE}
        fi
      else
        ERRFILE=${CSVFILE}
      fi
      if [ "${ERRFILE}" ] && [ -f "${ERRFILE}" ]; then
        >&2 echo "WARNING: ${ERRFILE} is malformed and ignored!"
      fi
    done
    DEVPAT="s/${DELIM}..*//"
    DEVICES=$(for CSVFILE in "${CSVFILES[@]}"; do ${SED} "1d;/^[[:space:]]*$/d;${DEVPAT}" "${CSVFILE}"; done | ${SORT} -u)
    SNAME=OPENCL_${ANAME}_STRING_PARAMS_SMM
    VNAME=opencl_${RNAME}_params_smm
    DNAME=opencl_${RNAME}_devices
    MNAME=$(${TR} '[:lower:]' '[:upper:]' <<<"${VNAME}")
    NNAME=$(${TR} '[:lower:]' '[:upper:]' <<<"${DNAME}")
    if [ "${DEVICES}" ]; then
      # check if all CSVs have corresponding .bin prediction models
      BINFILES=()
      for CSVFILE in "${CSVFILES[@]}"; do
        BINFILE="${CSVFILE%.csv}.bin"
        if [ -f "${BINFILE}" ]; then
          BINFILES+=("${BINFILE}")
        fi
      done
      ALL_HAVE_BIN=0
      if [ "0" != "${#BINFILES[@]}" ] && [ "${#BINFILES[@]}" = "${NFILES_CSV}" ]; then
        ALL_HAVE_BIN=1
      fi
      IFS=$'\n'
      if [ "0" = "${ALL_HAVE_BIN}" ]; then
        echo
        echo "#define ${MNAME} ${VNAME}"
        echo "#define ${SNAME} \\"
        CSVLINES=$(for CSVFILE in "${CSVFILES[@]}"; do ${SED} "1d;/^[[:space:]]*$/d;s/${CR}*$/\\\n\" \\\/" "${CSVFILE}"; done)
        for LINE in ${CSVLINES}; do
          I=0; IDEVICE=$(${SED} "${DEVPAT}" <<<"${LINE}")
          for DEVICE in ${DEVICES}; do
            if [ "${DEVICE}" = "${IDEVICE}" ]; then break; fi
            I=$((I+1));
          done
          ${SED} "s/[^${DELIM}]*/  \"${I}/" <<<"${LINE}"
        done
        echo "  \"\""
        echo "static const char ${VNAME}[] = ${SNAME};"
      fi
      echo
      echo "#define ${NNAME} ${DNAME}"
      echo "static const char *const ${DNAME}[] = {"
      I=0; S=","; NDEVICES=$(${WC} -l <<<"${DEVICES}")
      for DEVICE in ${DEVICES}; do
        I=$((I+1)); if [ "0" != "$((NDEVICES==I))" ]; then S=""; fi
        echo "  \"${DEVICE}\"${S}"
      done
      unset IFS
      echo "};"
      if [ "0" != "${#BINFILES[@]}" ]; then
        echo
        echo "typedef struct opencl_${RNAME}_predict_entry_t {"
        echo "  const char* data;"
        echo "  const char* data_end;"
        echo "  int device_id;"
        echo "} opencl_${RNAME}_predict_entry_t;"
        echo
        printf "#define OPENCL_%s_PREDICT_INCBIN() \\\\\n" "${ANAME}"
        for BINFILE in "${BINFILES[@]}"; do
          BBASE=$(${BASENAME} "${BINFILE}" .bin)
          SYMNAME=opencl_${RNAME}_predict_$(echo "${BBASE}" | ${SED} "s/tune_multiply_//;s/[^A-Za-z0-9_]/_/g" | ${TR} '[:upper:]' '[:lower:]')
          printf "  LIBXS_INCBIN(%s, \"%s\", 16); \\\\\n" "${SYMNAME}" "${BINFILE}"
        done
        printf "  static const opencl_%s_predict_entry_t opencl_%s_predict_models[] = { \\\\\n" "${RNAME}" "${RNAME}"
        for BINFILE in "${BINFILES[@]}"; do
          BBASE=$(${BASENAME} "${BINFILE}" .bin)
          SYMNAME=opencl_${RNAME}_predict_$(echo "${BBASE}" | ${SED} "s/tune_multiply_//;s/[^A-Za-z0-9_]/_/g" | ${TR} '[:upper:]' '[:lower:]')
          # match .bin to device index: derive device name from CSV header
          CSVFILE="${BINFILE%.bin}.csv"
          DEVNAME=""
          if [ -f "${CSVFILE}" ]; then
            DEVNAME=$(${SED} -n "2{${DEVPAT};p;}" "${CSVFILE}" 2>/dev/null)
          fi
          DIDX=-1
          if [ "${DEVNAME}" ]; then
            J=0
            IFS=$'\n'
            for DEVICE in ${DEVICES}; do
              if [ "${DEVICE}" = "${DEVNAME}" ]; then DIDX=${J}; break; fi
              J=$((J+1))
            done
            unset IFS
          fi
          printf "    { %s, %s_end, %s }, \\\\\n" "${SYMNAME}" "${SYMNAME}" "${DIDX}"
        done
        printf "    { 0, 0, -1 } \\\\\n"
        echo "  }"
        echo "#define OPENCL_${ANAME}_PREDICT_MODELS opencl_${RNAME}_predict_models"
      fi
    fi >>"${OFILE}"
    if [ "${HFILE}" ]; then ${MV} -f "${OFILE}" "${HFILE}"; fi
  else
    echo "Usage: $0 infile.cl [infile2.cl .. infileN.cl] [infile.csv [.. infileN.csv]] outfile.h"
    echo "       At least one OpenCL file and one header file must be supplied."
    echo "       -k|--keep: do not strip include guards (stripped even if necessary)"
    echo "       -b|--banner N: number of lines used as banner (default: 0)"
    echo "       -p|--params P: directory-path to CSV-files (can be \"\")"
    echo "             default: ${PARAMDIR}"
    echo "       -I|--include P: search path for angle-bracket includes"
    echo "       -c|-d|--debug|--comments: keep comments in source-code"
    echo "       -v|--verbose: repeat command-line arguments"
  fi
else
  >&2 echo "ERROR: missing prerequisites!"
  exit 1
fi
