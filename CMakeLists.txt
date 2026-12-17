cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

set(LIBXSTREAM_VERSION_FILE "${CMAKE_CURRENT_SOURCE_DIR}/version.txt")
if(NOT EXISTS "${LIBXSTREAM_VERSION_FILE}")
  message(FATAL_ERROR "Missing ${LIBXSTREAM_VERSION_FILE}")
endif()

file(READ "${LIBXSTREAM_VERSION_FILE}" LIBXSTREAM_VERSION)
string(STRIP "${LIBXSTREAM_VERSION}" LIBXSTREAM_VERSION)
if(NOT LIBXSTREAM_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
  message(
    FATAL_ERROR
      "Invalid version '${LIBXSTREAM_VERSION}' in ${LIBXSTREAM_VERSION_FILE}; expected MAJOR.MINOR.PATCH"
  )
endif()

project(
  libxstream
  VERSION "${LIBXSTREAM_VERSION}"
  LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Set default build type (multi-config generators select at build time)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE
      "RelWithDebInfo"
      CACHE STRING "Build type" FORCE)
  # Set the possible values of build type for cmake-gui
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release"
                                               "RelWithDebInfo" "MinSizeRel")
endif()

option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(BUILD_TESTING "Build unit tests" OFF)

option(LIBXSTREAM_OMP "Use OpenMP for per-thread resource sizing" ON)
option(LIBXSTREAM_INSTALL_HEADER_ONLY
       "Install the header-only implementation sources" OFF)
option(LIBXSTREAM_BUILD_SAMPLES "Build samples; requires BLAS"
       "${BUILD_TESTING}")

if(LIBXSTREAM_OMP)
  # Homebrew's libomp is keg-only. Supply a search hint, not compiler flags.
  if(APPLE
     AND CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang)$"
     AND NOT DEFINED OpenMP_ROOT
     AND NOT DEFINED ENV{OpenMP_ROOT})
    find_program(LIBXSTREAM_BREW NAMES brew)
    if(LIBXSTREAM_BREW)
      execute_process(
        COMMAND "${LIBXSTREAM_BREW}" --prefix libomp
        OUTPUT_VARIABLE _libxstream_libomp_prefix
        RESULT_VARIABLE _libxstream_libomp_result
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(_libxstream_libomp_result EQUAL 0 AND IS_DIRECTORY
                                               "${_libxstream_libomp_prefix}")
        set(OpenMP_ROOT "${_libxstream_libomp_prefix}")
      endif()
    endif()
  endif()
  find_package(OpenMP REQUIRED COMPONENTS C)
endif()

find_package(libxs CONFIG QUIET HINTS "${PROJECT_SOURCE_DIR}/../libxs")
if(NOT TARGET libxs::libxs)
  message(
    STATUS "Cannot find libxs locally; downloading through FetchContent...")
  include(FetchContent)
  set(LIBXS_SAMPLES_OMP "${LIBXSTREAM_OMP}")
  FetchContent_Declare(
    libxs
    GIT_REPOSITORY "https://github.com/hfp/libxs.git"
    GIT_TAG "main")
  FetchContent_MakeAvailable(libxs)
  if(NOT TARGET libxs::libxs)
    message(FATAL_ERROR "libxs target libxs::libxs was not found or created")
  endif()
endif()

find_package(OpenCL REQUIRED)

set(LIBXSTREAM_LINK_LIBRARIES OpenCL::OpenCL libxs::libxs)
if(LIBXSTREAM_OMP)
  list(APPEND LIBXSTREAM_LINK_LIBRARIES OpenMP::OpenMP_C)
endif()

message(STATUS "******** Build Summary ********")
message(STATUS "  CMake version         : ${CMAKE_VERSION}")
message(STATUS "  System                : ${CMAKE_SYSTEM_NAME}")
message(STATUS "  libxs target          : libxs::libxs")
message(STATUS "  OpenCL                : ${OpenCL_VERSION_STRING}")
message(STATUS "  OpenMP                : ${LIBXSTREAM_OMP}")

set(LIBXSTREAM_ROOT_DIR "${PROJECT_SOURCE_DIR}")
set(LIBXSTREAM_INCLUDE_DIR "${LIBXSTREAM_ROOT_DIR}/libxstream")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_SKIP_TEST_ALL_DEPENDENCY FALSE)
include(CTest)

# Generate libxstream_version.h in the build tree.
set(LIBXSTREAM_VERSION_HEADER "${PROJECT_BINARY_DIR}/libxstream_version.h")
set(LIBXSTREAM_VERSION_SCRIPT
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_version.sh")

if(NOT EXISTS "${LIBXSTREAM_VERSION_SCRIPT}")
  message(FATAL_ERROR "Missing ${LIBXSTREAM_VERSION_SCRIPT}")
endif()

find_program(SH_EXECUTABLE NAMES bash sh REQUIRED)

execute_process(
  COMMAND "${SH_EXECUTABLE}" "${LIBXSTREAM_VERSION_SCRIPT}" libxstream -1
  OUTPUT_FILE "${LIBXSTREAM_VERSION_HEADER}"
  RESULT_VARIABLE LIBXSTREAM_VERSION_RC
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

if(NOT LIBXSTREAM_VERSION_RC EQUAL 0)
  message(
    FATAL_ERROR "tool_version.sh failed with code ${LIBXSTREAM_VERSION_RC}")
endif()

# libxstream.h includes "libxstream_version.h", i.e. a header left in the source
# tree by a GNU Make build takes precedence over the generated header.
if(EXISTS "${LIBXSTREAM_INCLUDE_DIR}/libxstream_version.h")
  message(
    WARNING
      "${LIBXSTREAM_INCLUDE_DIR}/libxstream_version.h shadows the "
      "generated header (run \"make realclean\" to build a consistent version)."
  )
endif()

# Re-run on reconfigure whenever version metadata changes.
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${LIBXSTREAM_VERSION_FILE}"
           "${LIBXSTREAM_VERSION_SCRIPT}")

# includes name the prefix (<libxstream/...>), as with a GNU Make build
set(LIBXSTREAM_PUBLIC_INCLUDE_DIRS
    $<BUILD_INTERFACE:${LIBXSTREAM_ROOT_DIR}>
    $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

set(LIBXSTREAM_PUBLIC_COMPILE_DEFINITIONS __LIBXS __LIBXSTREAM)

file(
  GLOB LIBXSTREAM_SRCS
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${LIBXSTREAM_ROOT_DIR}/src/*.c")
# the OpenCL-MPS server and ICD (below) are programs of their own
list(FILTER LIBXSTREAM_SRCS EXCLUDE REGEX "/libxstream_mpsd\\.c$")

# the library's own kernels, embedded: generated (not tracked) into src/ as with GNU Make,
# hence both agree on one header, and the header-only installation (below) carries it
set(LIBXSTREAM_SYRK_KERNELS_H "${LIBXSTREAM_ROOT_DIR}/src/libxstream_syrk_kernels.h")
set(LIBXSTREAM_SYRK_CL "${LIBXSTREAM_ROOT_DIR}/src/kernels/libxstream_syrk.cl")
# headers the kernels of the library and of all samples may include (opencl/*.h)
file(
  GLOB LIBXSTREAM_OPENCL_H
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${LIBXSTREAM_ROOT_DIR}/libxstream/opencl/*.h")
add_custom_command(
  OUTPUT "${LIBXSTREAM_SYRK_KERNELS_H}"
  COMMAND
    "${LIBXSTREAM_ROOT_DIR}/scripts/tool_opencl.sh" -b 9 -p "" -I
    "${LIBXSTREAM_ROOT_DIR}/libxstream" "${LIBXSTREAM_SYRK_CL}"
    "${LIBXSTREAM_SYRK_KERNELS_H}"
  DEPENDS "${LIBXSTREAM_SYRK_CL}" ${LIBXSTREAM_OPENCL_H}
          "${LIBXSTREAM_ROOT_DIR}/scripts/tool_opencl.sh"
  WORKING_DIRECTORY "${LIBXSTREAM_ROOT_DIR}"
  COMMENT "Generating libxstream_syrk_kernels.h from libxstream_syrk.cl"
  VERBATIM)
set(LIBXSTREAM_OZAKI_KERNELS_H "${LIBXSTREAM_ROOT_DIR}/src/libxstream_ozaki_kernels.h")
# the included libxstream_ozaki_common.cl is a dependency too
file(
  GLOB LIBXSTREAM_OZAKI_CL
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${LIBXSTREAM_ROOT_DIR}/src/kernels/libxstream_ozaki*.cl")
add_custom_command(
  OUTPUT "${LIBXSTREAM_OZAKI_KERNELS_H}"
  COMMAND
    "${LIBXSTREAM_ROOT_DIR}/scripts/tool_opencl.sh" -b 9 -p "" -I
    "${LIBXSTREAM_ROOT_DIR}/libxstream"
    "${LIBXSTREAM_ROOT_DIR}/src/kernels/libxstream_ozaki1.cl"
    "${LIBXSTREAM_ROOT_DIR}/src/kernels/libxstream_ozaki2.cl"
    "${LIBXSTREAM_ROOT_DIR}/src/kernels/libxstream_ozaki_gemm3m.cl"
    "${LIBXSTREAM_OZAKI_KERNELS_H}"
  DEPENDS ${LIBXSTREAM_OZAKI_CL} ${LIBXSTREAM_OPENCL_H}
          "${LIBXSTREAM_ROOT_DIR}/scripts/tool_opencl.sh"
  WORKING_DIRECTORY "${LIBXSTREAM_ROOT_DIR}"
  COMMENT "Generating libxstream_ozaki_kernels.h from libxstream_ozaki*.cl"
  VERBATIM)

add_library(libxstream ${LIBXSTREAM_SRCS} "${LIBXSTREAM_SYRK_KERNELS_H}"
                       "${LIBXSTREAM_OZAKI_KERNELS_H}")
add_library(libxstream::libxstream ALIAS libxstream)
set_target_properties(
  libxstream
  PROPERTIES OUTPUT_NAME xstream
             VERSION ${PROJECT_VERSION}
             SOVERSION ${PROJECT_VERSION_MAJOR}
             POSITION_INDEPENDENT_CODE ON)

target_compile_definitions(libxstream PRIVATE LIBXSTREAM_BUILD=1)
target_compile_definitions(libxstream
                           PUBLIC ${LIBXSTREAM_PUBLIC_COMPILE_DEFINITIONS})

target_include_directories(
  libxstream
  PUBLIC "${LIBXSTREAM_PUBLIC_INCLUDE_DIRS}"
  PRIVATE "${LIBXSTREAM_ROOT_DIR}/src")

target_link_libraries(libxstream PUBLIC ${LIBXSTREAM_LINK_LIBRARIES})

# No errno from math functions: sqrt and the like become an instruction rather than a libm call.
include(CheckCCompilerFlag)
check_c_compiler_flag("-fno-math-errno" LIBXSTREAM_C_HAS_NO_MATH_ERRNO)
if(LIBXSTREAM_C_HAS_NO_MATH_ERRNO)
  target_compile_options(
    libxstream
    PRIVATE $<$<COMPILE_LANGUAGE:C>:-fno-math-errno>
  )
endif()

# OpenCL-MPS server and the ICD given to the OpenCL loader, both beside the
# shared library in the build tree; installed into the bin and lib directories
# respectively (the ICD versioned like the library).
if(BUILD_SHARED_LIBS)
  file(RELATIVE_PATH LIBXSTREAM_MPS_LIBTOBIN "${CMAKE_INSTALL_FULL_LIBDIR}"
       "${CMAKE_INSTALL_FULL_BINDIR}")
  target_compile_definitions(
    libxstream PRIVATE LIBXSTREAM_MPS_BINDIR="${LIBXSTREAM_MPS_LIBTOBIN}")
  add_executable(libxstream_mpsd "${LIBXSTREAM_ROOT_DIR}/src/libxstream_mpsd.c")
  target_link_libraries(libxstream_mpsd PRIVATE libxstream)
  set_target_properties(
    libxstream_mpsd PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                               "$<TARGET_FILE_DIR:libxstream>")
  add_library(libxstream_icd SHARED
              "${LIBXSTREAM_ROOT_DIR}/src/libxstream_mpsd.c")
  target_compile_definitions(libxstream_icd PRIVATE LIBXSTREAM_MPS_ICD)
  target_link_libraries(libxstream_icd PRIVATE libxstream)
  set_target_properties(
    libxstream_icd
    PROPERTIES OUTPUT_NAME xstream_icd
               VERSION ${PROJECT_VERSION}
               SOVERSION ${PROJECT_VERSION_MAJOR}
               LIBRARY_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:libxstream>")
endif()

# Device BLAS (libxstream_blas.h): a plugin beside the library, which loads it at
# runtime. oneMKL's SYCL interface is compiled by the C++ compiler at hand (no SYCL
# compiler): built if CXX, the SYCL runtime (CMPLR_ROOT, icx, or next to MKL), and
# oneMKL's SYCL library are found, unless LIBXSTREAM_SYCL is OFF. MKL's Intel
# interface supplies the *_64 CBLAS names oneMKL calls.
option(LIBXSTREAM_SYCL "Device BLAS by oneMKL's SYCL interface (if found)" ON)
option(LIBXSTREAM_MKL_STATIC
       "MKL linked statically into the device BLAS (if the archives are found)" ON)
include(CheckLanguage)
check_language(CXX)
if(LIBXSTREAM_SYCL AND CMAKE_CXX_COMPILER)
  enable_language(CXX)
  set(LIBXSTREAM_MKLDIRS "$ENV{MKLROOT}/lib/intel64" "$ENV{MKLROOT}/lib"
                         "/opt/intel/oneapi/mkl/latest/lib")
  find_library(
    LIBXSTREAM_MKL_SYCL_BLAS
    NAMES mkl_sycl_blas
    HINTS ${LIBXSTREAM_MKLDIRS})
  find_program(LIBXSTREAM_ICX icx)
  set(LIBXSTREAM_SYCLROOTS "$ENV{CMPLR_ROOT}")
  if(LIBXSTREAM_ICX)
    get_filename_component(dir "${LIBXSTREAM_ICX}" DIRECTORY)
    list(APPEND LIBXSTREAM_SYCLROOTS "${dir}/..")
  endif()
  if(LIBXSTREAM_MKL_SYCL_BLAS)
    get_filename_component(LIBXSTREAM_MKLDIR "${LIBXSTREAM_MKL_SYCL_BLAS}"
                           DIRECTORY)
    list(APPEND LIBXSTREAM_SYCLROOTS "${LIBXSTREAM_MKLDIR}/../../compiler/latest"
         "${LIBXSTREAM_MKLDIR}/../../../compiler/latest")
  endif()
  find_path(
    LIBXSTREAM_SYCL_INCLUDE_DIR
    NAMES sycl/sycl.hpp
    HINTS ${LIBXSTREAM_SYCLROOTS}
    PATH_SUFFIXES include
    NO_DEFAULT_PATH)
  find_library(
    LIBXSTREAM_SYCL_LIBRARY
    NAMES sycl
    HINTS ${LIBXSTREAM_SYCLROOTS}
    PATH_SUFFIXES lib
    NO_DEFAULT_PATH)
  if(LIBXSTREAM_MKL_SYCL_BLAS
     AND LIBXSTREAM_SYCL_INCLUDE_DIR
     AND LIBXSTREAM_SYCL_LIBRARY)
    add_library(libxstream_mkl MODULE "${LIBXSTREAM_ROOT_DIR}/src/libxstream_mkl.cpp")
    # the SYCL headers as system headers of this file only: they bring CL headers
    target_compile_options(
      libxstream_mkl PRIVATE -isystem "${LIBXSTREAM_SYCL_INCLUDE_DIR}" -std=c++17)
    # static MKL keeps a consumer's MKL threading layer apart (libmkl_sycl_blas is shared only)
    if(LIBXSTREAM_MKL_STATIC
       AND EXISTS "${LIBXSTREAM_MKLDIR}/libmkl_core${CMAKE_STATIC_LIBRARY_SUFFIX}")
      set(LIBXSTREAM_MKL_SUFFIX "${CMAKE_STATIC_LIBRARY_SUFFIX}")
      set(LIBXSTREAM_MKL_GROUP_BEGIN "-Wl,--start-group")
      set(LIBXSTREAM_MKL_GROUP_END "-Wl,--end-group")
    else()
      set(LIBXSTREAM_MKL_SUFFIX "${CMAKE_SHARED_LIBRARY_SUFFIX}")
    endif()
    target_link_libraries(
      libxstream_mkl
      PRIVATE "${LIBXSTREAM_MKL_SYCL_BLAS}" "${LIBXSTREAM_SYCL_LIBRARY}"
              ${LIBXSTREAM_MKL_GROUP_BEGIN}
              "${LIBXSTREAM_MKLDIR}/libmkl_intel_lp64${LIBXSTREAM_MKL_SUFFIX}"
              "${LIBXSTREAM_MKLDIR}/libmkl_core${LIBXSTREAM_MKL_SUFFIX}"
              "${LIBXSTREAM_MKLDIR}/libmkl_sequential${LIBXSTREAM_MKL_SUFFIX}"
              ${LIBXSTREAM_MKL_GROUP_END})
    get_filename_component(LIBXSTREAM_SYCLDIR "${LIBXSTREAM_SYCL_LIBRARY}"
                           DIRECTORY)
    set_target_properties(
      libxstream_mkl
      PROPERTIES PREFIX "lib"
                 OUTPUT_NAME xstream_mkl
                 LIBRARY_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:libxstream>"
                 BUILD_RPATH "${LIBXSTREAM_MKLDIR};${LIBXSTREAM_SYCLDIR}"
                 INSTALL_RPATH "${LIBXSTREAM_MKLDIR};${LIBXSTREAM_SYCLDIR}")
    # found by a static library (or executable) as well
    target_compile_definitions(
      libxstream
      PRIVATE LIBXSTREAM_BLAS_PLUGIN_DIR="$<TARGET_FILE_DIR:libxstream>")
    install(TARGETS libxstream_mkl LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    message(STATUS "LIBXSTREAM: device BLAS by oneMKL (SYCL)")
  endif()
endif()

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

# Pkg-config file
set(PREFIX "${CMAKE_INSTALL_PREFIX}")
set(INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
set(LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
set(PROJECT "libxstream")
set(DESCRIPTION
    "OpenCL-based accelerator backend providing streams, events, and device memory management"
)
set(URL "https://github.com/hfp/libxstream/")
set(VERSION "${PROJECT_VERSION}")
set(PC_CFLAGS "-D__LIBXS -D__LIBXSTREAM")
set(REQUIRES "Requires: libxs")
# Consumers linking statically must resolve the OpenCL and OpenMP runtimes.
set(PRIVLIBS "${OpenCL_LIBRARIES}")
if(LIBXSTREAM_OMP)
  string(APPEND PRIVLIBS " ${OpenMP_C_FLAGS}")
endif()
if(BUILD_SHARED_LIBS)
  set(LIBS "-L\${libdir} -lxstream")
else()
  set(LIBS "\${libdir}/libxstream.a")
endif()
if(PRIVLIBS)
  set(LIBS_PRIVATE "Libs.private: ${PRIVLIBS}")
else()
  set(LIBS_PRIVATE "")
endif()

configure_file("${CMAKE_CURRENT_SOURCE_DIR}/scripts/libxstream.pc.in"
               "${CMAKE_CURRENT_BINARY_DIR}/libxstream.pc" @ONLY)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/scripts/libxstream-config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/libxstream-config.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libxstream"
  PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_DATADIR)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/libxstream-config-version.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)

# Installation rules
install(TARGETS libxstream EXPORT libxstream-targets)

if(BUILD_SHARED_LIBS)
  install(TARGETS libxstream_mpsd RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
  # the library loads the ICD by soname, hence no development link
  install(TARGETS libxstream_icd LIBRARY NAMELINK_SKIP)
endif()

install(
  DIRECTORY "${LIBXSTREAM_INCLUDE_DIR}/"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/libxstream"
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "libxstream_source.h" EXCLUDE)
install(FILES "${LIBXSTREAM_VERSION_HEADER}"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/libxstream")

# Install the optional header-only implementation.
if(LIBXSTREAM_INSTALL_HEADER_ONLY)
  file(READ "${LIBXSTREAM_INCLUDE_DIR}/libxstream_source.h"
       LIBXSTREAM_SOURCE_HEADER)
  string(REPLACE "../src/" "src/" LIBXSTREAM_SOURCE_HEADER
                 "${LIBXSTREAM_SOURCE_HEADER}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/libxstream_source.h"
       "${LIBXSTREAM_SOURCE_HEADER}")

  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/libxstream_source.h"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/libxstream")
  install(
    DIRECTORY "${LIBXSTREAM_ROOT_DIR}/src/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/libxstream/src"
    FILES_MATCHING
    PATTERN "*.c"
    PATTERN "*.h")
endif()

# Install pkg-config files
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/libxstream.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")

install(PROGRAMS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_opencl.sh"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/scripts")

set(LIBXSTREAM_SMM_SRC
    "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/smm_acc.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/smm_kernel.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/smm_params.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/smm_trans.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/smm_acc_opencl.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/acc.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/acc_bench.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/acc_libsmm.h")
install(FILES ${LIBXSTREAM_SMM_SRC}
        DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/smm")

install(
  DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/kernels/"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/smm/kernels"
  FILES_MATCHING
  PATTERN "*.cl")

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/tune_multiply.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/tune_multiply.sh"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/smm")

file(
  GLOB LIBXSTREAM_SMM_PARAMS
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/params/*.bin"
  "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/params/*.csv")
install(FILES ${LIBXSTREAM_SMM_PARAMS}
        DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/smm/params")

file(
  GLOB LIBXSTREAM_SMM_CL
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/kernels/*.cl")
file(
  GLOB LIBXSTREAM_SMM_CSV
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/params/*.csv")
file(
  GLOB LIBXSTREAM_SMM_BIN
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/params/*.bin")

set(LIBXSTREAM_SMM_KERNELS_H "${CMAKE_CURRENT_BINARY_DIR}/smm_kernels.h")

add_custom_command(
  OUTPUT "${LIBXSTREAM_SMM_KERNELS_H}"
  COMMAND
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_opencl.sh" ${LIBXSTREAM_SMM_CL}
    ${LIBXSTREAM_SMM_CSV} "${LIBXSTREAM_SMM_KERNELS_H}"
  DEPENDS ${LIBXSTREAM_SMM_CL} ${LIBXSTREAM_SMM_CSV} ${LIBXSTREAM_SMM_BIN}
          ${LIBXSTREAM_OPENCL_H}
          "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_opencl.sh"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/samples/smm/kernels"
  COMMENT "Generating smm_kernels.h from .cl and .csv sources"
  VERBATIM)

add_custom_target(smm_kernels_h ALL DEPENDS "${LIBXSTREAM_SMM_KERNELS_H}")

install(FILES "${LIBXSTREAM_SMM_KERNELS_H}"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/smm")

# DBM sample: generate dbm_kernels.h at build time and install sources, with the
# same kernels and options as libxstream_add_dbm
set(LIBXSTREAM_DBM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/dbm")
set(LIBXSTREAM_DBM_KERNELS_H "${CMAKE_CURRENT_BINARY_DIR}/dbm_kernels.h")
file(
  GLOB LIBXSTREAM_DBM_CL
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${LIBXSTREAM_DBM_DIR}/kernels/*.cl")

add_custom_command(
  OUTPUT "${LIBXSTREAM_DBM_KERNELS_H}"
  COMMAND
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_opencl.sh" -p
    "${LIBXSTREAM_DBM_DIR}/params" -I "${LIBXSTREAM_ROOT_DIR}/libxstream"
    ${LIBXSTREAM_DBM_CL} "${LIBXSTREAM_DBM_KERNELS_H}"
  DEPENDS ${LIBXSTREAM_DBM_CL} ${LIBXSTREAM_OPENCL_H}
          "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_opencl.sh"
  WORKING_DIRECTORY "${LIBXSTREAM_DBM_DIR}/kernels"
  COMMENT "Generating dbm_kernels.h from .cl sources"
  VERBATIM)

add_custom_target(dbm_kernels_h ALL DEPENDS "${LIBXSTREAM_DBM_KERNELS_H}")

install(
  FILES "${LIBXSTREAM_DBM_DIR}/dbm_opencl.c"
        "${LIBXSTREAM_DBM_DIR}/dbm_opencl.h" "${LIBXSTREAM_DBM_DIR}/dbm.mk"
        "${LIBXSTREAM_DBM_KERNELS_H}"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/dbm")

install(
  DIRECTORY "${LIBXSTREAM_DBM_DIR}/kernels/"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/dbm/kernels"
  FILES_MATCHING
  PATTERN "*.cl")

# GRID sample: the consumer generates grid_kernels.h (kernels inline its headers)
set(LIBXSTREAM_GRID_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/grid")
install(FILES "${LIBXSTREAM_GRID_DIR}/grid_opencl.c"
              "${LIBXSTREAM_GRID_DIR}/grid_opencl.h"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/grid")
install(
  DIRECTORY "${LIBXSTREAM_GRID_DIR}/kernels/"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/grid/kernels"
  FILES_MATCHING
  PATTERN "*.cl"
  PATTERN "*.h")

# Stencil sample: generate stencil_kernels.h at build time and install sources
set(LIBXSTREAM_STENCIL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/stencil")
set(LIBXSTREAM_STENCIL_KERNELS_H
    "${CMAKE_CURRENT_BINARY_DIR}/stencil_kernels.h")

set(LIBXSTREAM_STENCIL_CL
    "${LIBXSTREAM_STENCIL_DIR}/kernels/stencil_bf16.cl"
    "${LIBXSTREAM_STENCIL_DIR}/kernels/stencil_fp32.cl"
    "${LIBXSTREAM_STENCIL_DIR}/kernels/stencil_int8.cl")

file(
  GLOB LIBXSTREAM_STENCIL_CL_ALL
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${LIBXSTREAM_STENCIL_DIR}/kernels/*.cl")

add_custom_command(
  OUTPUT "${LIBXSTREAM_STENCIL_KERNELS_H}"
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_opencl.sh" -p ""
          ${LIBXSTREAM_STENCIL_CL} "${LIBXSTREAM_STENCIL_KERNELS_H}"
  DEPENDS ${LIBXSTREAM_STENCIL_CL_ALL} ${LIBXSTREAM_OPENCL_H}
          "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_opencl.sh"
  WORKING_DIRECTORY "${LIBXSTREAM_STENCIL_DIR}/kernels"
  COMMENT "Generating stencil_kernels.h from .cl sources"
  VERBATIM)

add_custom_target(stencil_kernels_h ALL
                  DEPENDS "${LIBXSTREAM_STENCIL_KERNELS_H}")

# the backends (OpenCL, CPU) and what they share, without the driver (stencil.c)
# and with the generated kernel header rather than one left in the source tree
file(
  GLOB LIBXSTREAM_STENCIL_SRC
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS "${LIBXSTREAM_STENCIL_DIR}/stencil_*.c"
  "${LIBXSTREAM_STENCIL_DIR}/stencil_*.h")
list(FILTER LIBXSTREAM_STENCIL_SRC EXCLUDE REGEX "/stencil_kernels\\.h$")
install(FILES ${LIBXSTREAM_STENCIL_SRC} "${LIBXSTREAM_STENCIL_KERNELS_H}"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/stencil")

install(
  DIRECTORY "${LIBXSTREAM_STENCIL_DIR}/kernels/"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/libxstream/samples/stencil/kernels"
  FILES_MATCHING
  PATTERN "*.cl")

if(LIBXSTREAM_BUILD_SAMPLES)
  add_subdirectory(samples)
endif()

install(
  EXPORT libxstream-targets
  FILE libxstream-targets.cmake
  NAMESPACE libxstream::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libxstream")

install(
  FILES "${CMAKE_CURRENT_BINARY_DIR}/libxstream-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/libxstream-config-version.cmake"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/libxstreamSamples.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libxstream")

# Install documentation.
install(
  DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/documentation/"
  DESTINATION "${CMAKE_INSTALL_DOCDIR}"
  FILES_MATCHING
  PATTERN "*.md"
  PATTERN "*.pdf"
  PATTERN "*.css"
  PATTERN "*.png"
  PATTERN "tests" EXCLUDE
  PATTERN "libxstream_present.md" EXCLUDE
  PATTERN "libxstream_samples.md" EXCLUDE
  PATTERN "libxstream_scripts.md" EXCLUDE)
