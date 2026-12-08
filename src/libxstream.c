/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXSTREAM library.                                *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxstream/                     *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxstream/libxstream_opencl.h>
#include <libxstream/libxstream_ozaki.h>
#include "libxstream_pinmap.h"
#include <libxs/libxs_hash.h>
#include <libxs/libxs_str.h>
#if defined(_OPENMP)
# include <omp.h>
#endif
#if defined(_WIN32)
# include <windows.h>
# include <process.h>
#else
# include <unistd.h>
# include <errno.h>
# include <glob.h>
# if defined(__linux__)
#   include <sys/syscall.h>
#   include <dirent.h>
# endif
#endif
#include <fcntl.h>
#include <sys/stat.h>
#if !defined(S_ISDIR) && defined(S_IFMT) && defined(S_IFDIR)
# define S_ISDIR(A) ((S_IFMT & (A)) == S_IFDIR)
#endif
#if !defined(S_IREAD)
# define S_IREAD S_IRUSR
#endif
#if !defined(S_IWRITE)
# define S_IWRITE S_IWUSR
#endif

#if !defined(LIBXSTREAM_NLOCKS)
# define LIBXSTREAM_NLOCKS 4
#endif
#if !defined(LIBXSTREAM_TEMPDIR) && 1
# define LIBXSTREAM_TEMPDIR "/tmp"
#endif
#if !defined(LIBXSTREAM_CACHE_DID) && 1
# define LIBXSTREAM_CACHE_DID
#endif
#if !defined(LIBXSTREAM_CACHE_DIR) && 0
# define LIBXSTREAM_CACHE_DIR ".cl_cache"
#endif
#if !defined(LIBXSTREAM_CPPBIN) && 1
# define LIBXSTREAM_CPPBIN "/usr/bin/cpp"
#endif
#if !defined(LIBXSTREAM_SEDBIN) && 1
# define LIBXSTREAM_SEDBIN "/usr/bin/sed"
#endif
/* disabled: let MPI runtime come up before */
#if !defined(LIBXSTREAM_PREINIT) && 0
# define LIBXSTREAM_PREINIT
#endif
/* attempt to enable command aggregation */
#if !defined(LIBXSTREAM_CMDAGR) && 1
# define LIBXSTREAM_CMDAGR
#endif
#if !defined(LIBXSTREAM_NCCS) && 1
# define LIBXSTREAM_NCCS 0
#endif


/* The domains, then lock_profile: past the table, so no LIBXSTREAM_NLOCKS aliases it. */
LIBXSTREAM_APIVAR_DEFINE(char internal_libxstream_opencl_locks[LIBXS_CACHELINE * (LIBXSTREAM_NLOCKS + 1)]);
/* global configuration discovered during initialization */
LIBXSTREAM_APIVAR_PUBLIC_DEF(libxstream_opencl_config_t libxstream_opencl_config);
/* Zero-initialized, so the sentinel cannot be -1: zero means "disable". */
LIBXSTREAM_APIVAR_DEFINE(libxstream_init_config_t internal_libxstream_init_cfg);
LIBXSTREAM_APIVAR_DEFINE(int internal_libxstream_init_cfg_valid);

#if defined(LIBXSTREAM_CACHE_DID)
LIBXSTREAM_APIVAR_DEFINE(int internal_libxstream_opencl_active_id);
#endif


LIBXSTREAM_API_INTERN void libxstream_opencl_notify(
  const char /*errinfo*/[], const void* /*private_info*/, size_t /*cb*/, void* /*user_data*/);
LIBXSTREAM_API_INTERN void libxstream_opencl_notify(const char errinfo[], const void* private_info, size_t cb, void* user_data)
{
  LIBXS_UNUSED(private_info);
  LIBXS_UNUSED(cb);
  LIBXS_UNUSED(user_data);
  fprintf(stderr, "ERROR ACC/OpenCL: %s\n", errinfo);
}


/* PCI bus of a device by its vendor's query (Intel, AMD, NVIDIA), or EXIT_FAILURE if none answers. */
LIBXSTREAM_API_INTERN int libxstream_opencl_pci_bus(cl_device_id device, cl_uint* bus);
LIBXSTREAM_API_INTERN int libxstream_opencl_pci_bus(cl_device_id device, cl_uint* bus)
{
  struct { cl_uint domain, bus, device, function; } pci_intel;
  struct { cl_uint type; unsigned char unused[17], bus, device, function; } pci_amd; /* cl_device_topology_amd */
  cl_uint pci_nv = 0;
  int result = EXIT_SUCCESS;
  assert(NULL != bus);
  if (EXIT_SUCCESS == clGetDeviceInfo(device, 0x420F /*CL_DEVICE_PCI_BUS_INFO_INTEL*/, sizeof(pci_intel), &pci_intel, NULL)) {
    *bus = pci_intel.bus;
  }
  else if (EXIT_SUCCESS == clGetDeviceInfo(device, 0x4037 /*CL_DEVICE_TOPOLOGY_AMD*/, sizeof(pci_amd), &pci_amd, NULL) &&
           1 == pci_amd.type /*CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD*/)
  {
    *bus = pci_amd.bus;
  }
  else if (EXIT_SUCCESS == clGetDeviceInfo(device, 0x4008 /*CL_DEVICE_PCI_BUS_ID_NV*/, sizeof(pci_nv), &pci_nv, NULL)) {
    *bus = pci_nv;
  }
  else result = EXIT_FAILURE;
  return result;
}


/* Discrete GPUs first, then integrated, then by memory capacity. */
LIBXSTREAM_API_INTERN int libxstream_opencl_order_devices(const void* /*dev_a*/, const void* /*dev_b*/);
LIBXSTREAM_API_INTERN int libxstream_opencl_order_devices(const void* dev_a, const void* dev_b)
{
  const cl_device_id* const a = (const cl_device_id*)dev_a;
  const cl_device_id* const b = (const cl_device_id*)dev_b;
  cl_device_type type_a = 0, type_b = 0;
  int result;
  assert(NULL != a && NULL != b && a != b);
  LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clGetDeviceInfo(*a, CL_DEVICE_TYPE, sizeof(cl_device_type), &type_a, NULL));
  LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clGetDeviceInfo(*b, CL_DEVICE_TYPE, sizeof(cl_device_type), &type_b, NULL));
  if (CL_DEVICE_TYPE_DEFAULT & type_a) {
    result = -1;
  }
  else if (CL_DEVICE_TYPE_DEFAULT & type_b) {
    result = 1;
  }
  else if (CL_DEVICE_TYPE_GPU & type_a) {
    if (CL_DEVICE_TYPE_GPU & type_b) {
      int unified_a, unified_b;
      size_t size_a, size_b;
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == libxstream_opencl_info_devmem(*a, NULL, &size_a, NULL, &unified_a));
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == libxstream_opencl_info_devmem(*b, NULL, &size_b, NULL, &unified_b));
      if ((0 == unified_a && 0 == unified_b) || (0 != unified_a && 0 != unified_b)) {
        if (size_a != size_b) {
          result = (size_a < size_b ? 1 : -1);
        }
        else {
          /* zero for both where the hint is off, which falls through to the
           * pointer order below rather than reordering the equal sizes */
          cl_uint bus_a = 0, bus_b = 0;
          if (0 != (64 & libxstream_opencl_config.xhints) &&
              (EXIT_SUCCESS != libxstream_opencl_pci_bus(*a, &bus_a) || EXIT_SUCCESS != libxstream_opencl_pci_bus(*b, &bus_b)))
          {
            bus_a = bus_b = 0; /* both or neither */
          }
          result = (bus_a != bus_b) ? (bus_a < bus_b ? -1 : 1) : (a < b ? -1 : 1);
        }
      }
      /* discrete GPU goes in front */
      else if (0 == unified_b) result = 1;
      else result = -1;
    }
    else result = -1;
  }
  else if (CL_DEVICE_TYPE_GPU & type_b) {
    result = 1;
  }
  else if (CL_DEVICE_TYPE_CPU & type_a) {
    if (CL_DEVICE_TYPE_CPU & type_b) {
      size_t size_a, size_b;
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == libxstream_opencl_info_devmem(*a, NULL, &size_a, NULL, NULL));
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == libxstream_opencl_info_devmem(*b, NULL, &size_b, NULL, NULL));
      result = (size_a < size_b ? 1 : (size_a != size_b ? -1 : (a < b ? -1 : 1)));
    }
    else result = -1;
  }
  else if (CL_DEVICE_TYPE_CPU & type_b) {
    result = 1;
  }
  else {
    size_t size_a = 0, size_b = 0;
    LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == libxstream_opencl_info_devmem(*a, NULL, &size_a, NULL, NULL));
    LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == libxstream_opencl_info_devmem(*b, NULL, &size_b, NULL, NULL));
    result = (size_a < size_b ? 1 : (size_a != size_b ? -1 : (a < b ? -1 : 1)));
  }
  return result;
}


/**
 * Idempotent and kept apart from the one-shot setup: a constructor may run
 * that setup before any caller could state a request.
 */
LIBXSTREAM_API_INTERN void libxstream_opencl_configure(void);
LIBXSTREAM_API_INTERN void libxstream_opencl_configure(void)
{
  const char* const env_verbose = getenv("LIBXSTREAM_VERBOSE");
  const char* const env_subbuffer = getenv("LIBXSTREAM_SUBBUFFER");
  const int verbosity = (0 != internal_libxstream_init_cfg_valid ? internal_libxstream_init_cfg.verbosity : -1);
  const int subbuffer = (0 != internal_libxstream_init_cfg_valid ? internal_libxstream_init_cfg.subbuffer : -1);
  libxstream_opencl_config.verbosity = (0 <= verbosity ? verbosity
    : (NULL == env_verbose ? /*default*/ 0 : atoi(env_verbose)));
  /* opt-in: sub-buffers for offset kernel-arguments (see the config field) */
  libxstream_opencl_config.subbuffer = (0 <= subbuffer ? subbuffer
    : (NULL == env_subbuffer ? /*default*/ 0 : atoi(env_subbuffer)));
}


/**
 * Whether the GPUs of the system are Intel's only (1), include AMD's or NVIDIA's (0),
 * or cannot be told (-1), e.g., no GPU on the PCI bus as under WSL. Reads the PCI
 * devices rather than any runtime, as it is meant to run before a driver is loaded.
 * A display controller of another vendor (e.g., a management controller) does not count.
 */
static int libxstream_pci_intel_only(void)
{
  int result = -1;
#if defined(__linux__)
  DIR* const dir = opendir("/sys/bus/pci/devices");
  if (NULL != dir) {
    const struct dirent* entry;
    int nintel = 0, nother = 0;
    while (NULL != (entry = readdir(dir))) {
      if ('.' != entry->d_name[0]) {
        char path[512];
        unsigned int devclass = 0, vendor = 0;
        FILE* file;
        LIBXS_SNPRINTF(path, sizeof(path), "/sys/bus/pci/devices/%s/class", entry->d_name);
        file = fopen(path, "r");
        if (NULL != file) {
          if (1 != fscanf(file, "%x", &devclass)) devclass = 0;
          fclose(file);
        }
        if (0x03 == (devclass >> 16)) { /* display controller */
          LIBXS_SNPRINTF(path, sizeof(path), "/sys/bus/pci/devices/%s/vendor", entry->d_name);
          file = fopen(path, "r");
          if (NULL != file) {
            if (1 != fscanf(file, "%x", &vendor)) vendor = 0;
            fclose(file);
          }
          if (0x8086 == vendor) ++nintel;
          else if (0x1002 == vendor || 0x10de == vendor) ++nother;
        }
      }
    }
    closedir(dir);
    result = (0 != nother ? 0 : (0 != nintel ? 1 : -1));
  }
#endif
  return result;
}


LIBXSTREAM_API_INTERN int libxstream_mpi_usm_host(void)
{
  const char* const env_offload = getenv("I_MPI_OFFLOAD");
  return (NULL == getenv("I_MPI_ROOT") || (NULL != env_offload && 0 != atoi(env_offload)));
}


/** Setup to run prior to touching OpenCL runtime. */
LIBXSTREAM_API_INTERN void libxstream_opencl_setup(void);
LIBXSTREAM_API_INTERN void libxstream_opencl_setup(void)
{
  const char *const env_devsplit = getenv("LIBXSTREAM_DEVSPLIT"), *const env_nlocks = getenv("LIBXSTREAM_NLOCKS");
  const char *const env_dump_acc = getenv("LIBXSTREAM_DUMP"), *const env_fallback = getenv("LIBXSTREAM_FALLBACK");
  const char *const env_debug = getenv("LIBXSTREAM_DEBUG"), *const env_profile = getenv("LIBXSTREAM_PROFILE");
  const char* const env_profile_mem = getenv("LIBXSTREAM_PROFILE_MEM");
  const char* const env_dump = (NULL != env_dump_acc ? env_dump_acc : getenv("IGC_ShaderDumpEnable"));
  const char *const env_neo = getenv("NEOReadDebugKeys"), *const env_wa = getenv("LIBXSTREAM_WA");
  static char neo_enable_debug_keys[] = "NEOReadDebugKeys=1";
  /**
   * A route, not a level: 1 stages a declared host range through a
   * runtime-owned buffer, 2 registers such a range with a loaded vendor
   * runtime, 3 also loads that runtime. Our own allocations are registered
   * under any non-zero setting. Staging serves memory the caller owns,
   * registration serves ours reaching a vendor runtime; neither replaces
   * the other.
   */
  const char* const env_pin = getenv("LIBXSTREAM_PIN");
  const char* const env_stage = getenv("LIBXSTREAM_STAGE");
  const char* const env_stage_nt = getenv("LIBXSTREAM_STAGE_NT");
#if defined(LIBXSTREAM_STREAM_PRIORITIES)
  const char* const env_priority = getenv("LIBXSTREAM_PRIORITY");
#endif
#if defined(LIBXSTREAM_NCCS)
  const char* const env_nccs = getenv("LIBXSTREAM_NCCS");
  const int nccs = (NULL == env_nccs ? LIBXSTREAM_NCCS : atoi(env_nccs));
#endif
#if defined(LIBXSTREAM_XHINTS)
  const char* const env_xhints = (LIBXSTREAM_XHINTS);
  const int xhints_default = 1 + 2 + 4 + 8 + 64;
#else
  const char* const env_xhints = NULL;
  const int xhints_default = 0;
#endif
#if defined(LIBXSTREAM_ASYNC)
  const char* const env_async = (LIBXSTREAM_ASYNC);
  const int async_default = 1 + 2 + 4 + 8;
#else
  const char* const env_async = NULL;
  const int async_default = 0;
#endif
  const int wa_default = 2 + 4 + 8 + 16 + 128;
  const int nlocks = (NULL == env_nlocks ? 1 /*default*/ : atoi(env_nlocks));
  const int neo = (NULL == env_neo ? 1 : atoi(env_neo));
  int i;
#if defined(_OPENMP)
  const int max_threads = omp_get_max_threads(), num_threads = omp_get_num_threads();
  memset(&libxstream_opencl_config, 0, sizeof(libxstream_opencl_config));
  libxstream_opencl_config.nthreads = (num_threads < max_threads ? max_threads : num_threads);
#else
  memset(&libxstream_opencl_config, 0, sizeof(libxstream_opencl_config));
  libxstream_opencl_config.nthreads = 1;
#endif
  assert(NULL == libxstream_opencl_config.lock_main); /* test condition to avoid initializing multiple times */
  libxs_init(); /* before using LIBXSMM's functionality */
  assert(sizeof(libxs_lock_t) <= LIBXS_CACHELINE);
  for (i = 0; i <= LIBXSTREAM_NLOCKS; ++i) {
    LIBXS_LOCK_ATTR_TYPE(LIBXS_LOCK) acc_opencl_attr_;
    LIBXS_LOCK_ATTR_INIT(LIBXS_LOCK, &acc_opencl_attr_);
    LIBXS_LOCK_INIT(LIBXS_LOCK, (libxs_lock_t*)(internal_libxstream_opencl_locks + LIBXS_CACHELINE * i), &acc_opencl_attr_);
    LIBXS_LOCK_ATTR_DESTROY(LIBXS_LOCK, &acc_opencl_attr_);
  }
  libxstream_opencl_config.lock_main = (libxs_lock_t*)internal_libxstream_opencl_locks;
  libxstream_opencl_config.lock_memory = /* 2nd lock-domain */
    (1 < LIBXS_MIN(nlocks, LIBXSTREAM_NLOCKS) ? ((libxs_lock_t*)(internal_libxstream_opencl_locks + LIBXS_CACHELINE * 1))
                                              : libxstream_opencl_config.lock_main);
  libxstream_opencl_config.lock_stream = /* 3rd lock-domain */
    (2 < LIBXS_MIN(nlocks, LIBXSTREAM_NLOCKS) ? ((libxs_lock_t*)(internal_libxstream_opencl_locks + LIBXS_CACHELINE * 2))
                                              : libxstream_opencl_config.lock_main);
  libxstream_opencl_config.lock_event = /* 4th lock-domain */
    (3 < LIBXS_MIN(nlocks, LIBXSTREAM_NLOCKS) ? ((libxs_lock_t*)(internal_libxstream_opencl_locks + LIBXS_CACHELINE * 3))
                                              : libxstream_opencl_config.lock_main);
  libxstream_opencl_config.lock_profile =
    (libxs_lock_t*)(internal_libxstream_opencl_locks + LIBXS_CACHELINE * LIBXSTREAM_NLOCKS);
  libxstream_opencl_configure(); /* verbosity is used below */
  libxstream_opencl_config.devsplit = (NULL == env_devsplit ? (/*1 < libxs_nranks() ? -1 :*/ 0) : atoi(env_devsplit));
#if defined(LIBXSTREAM_STREAM_PRIORITIES)
  libxstream_opencl_config.priority = (NULL == env_priority ? /*default*/ 3 : atoi(env_priority));
#endif
  libxstream_opencl_config.profile = (NULL == env_profile ? /*default*/ 0 : atoi(env_profile));
  libxstream_opencl_config.profile_mem = (NULL == env_profile_mem ? /*default*/ 0 : atoi(env_profile_mem));
  if (0 != libxstream_opencl_config.profile || 0 != libxstream_opencl_config.profile_mem) {
    /**
     * {begin, end}: a union across histograms cannot be assembled from theirs.
     */
    const libxs_hist_update_t update[] = {libxs_hist_update_avg, libxs_hist_update_avg};
    libxstream_opencl_config.span_device = libxs_span_create(LIBXSTREAM_PROFILE_NSEG);
    libxstream_opencl_config.hist_device = libxs_hist_create(2 /*nbuckets*/, 2 /*nvals*/,
      update, libxs_hist_fold_union, libxstream_opencl_config.span_device);
  }
  libxstream_opencl_config.xhints = (NULL == env_xhints ? xhints_default : atoi(env_xhints));
  libxstream_opencl_config.async = (NULL == env_async ? async_default : atoi(env_async));
  libxstream_opencl_config.dump = (NULL == env_dump ? /*default*/ 0 : atoi(env_dump));
  libxstream_opencl_config.debug = (NULL == env_debug ? libxstream_opencl_config.dump : atoi(env_debug));
  libxstream_opencl_config.fallback = (NULL == env_fallback ? /*default*/ 1 : atoi(env_fallback));
  /* Negative defers to device selection: the paying mode is a vendor trait. */
  libxstream_opencl_config.pin = (NULL == env_pin ? -1 : atoi(env_pin));
  { /* the window is halved for double buffering, so it wants room for two chunks */
    const int stage = (NULL == env_stage ? 0 : atoi(env_stage));
    const int stage_nt = (NULL == env_stage_nt ? 0 : atoi(env_stage_nt));
#if defined(_OPENMP)
    const int half = LIBXS_MAX(omp_get_max_threads() / 2, 1);
#else
    const int half = 1;
#endif
    libxstream_opencl_config.stage = (0 < stage ? ((size_t)stage << 20) : (size_t)(LIBXSTREAM_MEM_STAGE));
    libxstream_opencl_config.stage_nt = (0 < stage_nt ? stage_nt : LIBXS_MIN(half, LIBXSTREAM_MEM_STAGE_NT));
  }
  { /**
     * NEOReadDebugKeys gates only the bits that populate a NEO debug key (1-8).
     * The higher bits select library-side behavior with no such dependency, and
     * bit 16 disables USM to work around unified-memory stacks: losing a
     * correctness workaround by unsetting an unrelated variable is a trap.
     */
    const int wa = (NULL == env_wa ? ((1 != libxstream_opencl_config.devsplit ? 0 : 1) + wa_default) : atoi(env_wa));
    libxstream_opencl_config.wa = (0 != neo ? wa : (wa & ~0xF));
  }
  { /* ROCm's OpenCL bounds a work-group at 256 unless GPU_MAX_WORKGROUP_SIZE raises it before the runtime starts */
    static char amd_wgs[] = "GPU_MAX_WORKGROUP_SIZE=1024";
    if (NULL == getenv("GPU_MAX_WORKGROUP_SIZE")) LIBXS_EXPECT(0 == LIBXS_PUTENV(amd_wgs));
  }
  { /* LIBXSTREAM_CACHE=0: no kernel cache of any vendor, set before touching the compute runtime */
    const char* const env_cache = getenv("LIBXSTREAM_CACHE");
    if (NULL != env_cache && '\0' != *env_cache && 0 == atoi(env_cache)) {
      static char cuda_nocache[] = "CUDA_CACHE_DISABLE=1", neo_nocache[] = "NEO_CACHE_PERSISTENT=0";
      if (NULL == getenv("CUDA_CACHE_DISABLE")) LIBXS_EXPECT(0 == LIBXS_PUTENV(cuda_nocache));
      if (NULL == getenv("NEO_CACHE_PERSISTENT")) LIBXS_EXPECT(0 == LIBXS_PUTENV(neo_nocache));
    }
  }
#if defined(LIBXSTREAM_CACHE_DIR)
  { /* environment is populated before touching the compute runtime */
    const char *const env_cache = getenv("LIBXSTREAM_CACHE"), *env_cachedir = getenv("NEO_CACHE_DIR");
    int cache = (NULL == env_cache ? 0 : atoi(env_cache));
    struct stat cachedir;
    if (0 == cache && NULL == env_cache) { /* an explicit 0 is no cache (above) */
      if (stat(LIBXSTREAM_CACHE_DIR, &cachedir) == 0 && S_ISDIR(cachedir.st_mode)) cache = 1;
      else if (stat(LIBXSTREAM_TEMPDIR "/" LIBXSTREAM_CACHE_DIR, &cachedir) == 0 && S_ISDIR(cachedir.st_mode)) cache = 2;
    }
    if (1 == cache) {
      static char neo_cachedir[] = "NEO_CACHE_DIR=" LIBXSTREAM_CACHE_DIR;
      static char ocl_cachedir[] = "cl_cache_dir=" LIBXSTREAM_CACHE_DIR;
      LIBXS_EXPECT(0 == LIBXS_PUTENV(neo_cachedir)); /* putenv before entering OpenCL */
      LIBXS_EXPECT(0 == LIBXS_PUTENV(ocl_cachedir)); /* putenv before entering OpenCL */
      env_cachedir = LIBXSTREAM_CACHE_DIR;
    }
# if defined(LIBXSTREAM_TEMPDIR)
    else if (NULL == env_cachedir) { /* code-path entered by default */
      if (NULL == env_cache || 0 != cache) { /* customize NEO_CACHE_DIR unless LIBXSTREAM_CACHE=0 */
        static char neo_cachedir[] = "NEO_CACHE_DIR=" LIBXSTREAM_TEMPDIR "/" LIBXSTREAM_CACHE_DIR;
        LIBXS_EXPECT(0 == LIBXS_PUTENV(neo_cachedir)); /* putenv before entering OpenCL */
        env_cachedir = LIBXSTREAM_TEMPDIR "/" LIBXSTREAM_CACHE_DIR;
      }
      if (0 != cache) { /* legacy-NEO is treated with explicit opt-in */
        static char ocl_cachedir[] = "cl_cache_dir=" LIBXSTREAM_TEMPDIR "/" LIBXSTREAM_CACHE_DIR;
        LIBXS_EXPECT(0 == LIBXS_PUTENV(ocl_cachedir)); /* putenv before entering OpenCL */
      }
    }
# endif
    if (NULL != env_cachedir) {
# if defined(_WIN32)
      LIBXS_UNUSED(env_cachedir);
# else
#   if defined(S_IRWXU) && defined(S_IRGRP) && defined(S_IXGRP) && defined(S_IROTH) && defined(S_IXOTH)
      const int mode = S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH;
#   else
      const int mode = 0xFFFFFFFF;
#   endif
      LIBXS_EXPECT(0 == mkdir(env_cachedir, mode) || EEXIST == errno); /* soft-error */
# endif
    }
  }
#endif
#if defined(LIBXSTREAM_NCCS)
  if (0 != nccs && NULL == getenv("ZEX_NUMBER_OF_CCS")) {
    static char zex_nccs[LIBXSTREAM_MAXNDEVS * 8 + 32] = "ZEX_NUMBER_OF_CCS=";
    const int mode = ((1 == nccs || 2 == nccs) ? nccs : 4);
    int j = strlen(zex_nccs);
    for (i = 0; i < LIBXSTREAM_MAXNDEVS; ++i) {
      const int n = (0 < i ? LIBXS_SNPRINTF(zex_nccs + j, sizeof(zex_nccs) - j, ",%u:%i", i, mode)
                           : LIBXS_SNPRINTF(zex_nccs + j, sizeof(zex_nccs) - j, "%u:%i", i, mode));
      if (0 < n) j += n;
      else {
        j = 0;
        break;
      }
    }
    if (0 < j && 0 == LIBXS_PUTENV(zex_nccs) && /* populate before touching the compute runtime */
        (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity))
    {
      fprintf(stderr, "INFO ACC/OpenCL: directly map to Compute Command Streamers (%i-CCS mode)\n", mode);
    }
  }
#endif
  if (0 != neo && (NULL != env_neo || 0 == LIBXS_PUTENV(neo_enable_debug_keys))) {
    static char a[] = "ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE", b[] = "EnableRecoverablePageFaults=0";
    static char c[] = "DirectSubmissionOverrideBlitterSupport=0", d[] = "UCX_RCACHE_ENABLE=0";
    static char e[] = "DisableScratchPages=1", *const apply[] = {a, b, c, d, e};
    if ((1 & libxstream_opencl_config.wa) && NULL == getenv("ZE_FLAT_DEVICE_HIERARCHY")) {
      LIBXS_EXPECT(0 == LIBXS_PUTENV(apply[0]));
    }
#if (1 >= LIBXSTREAM_USM)
    if ((2 & libxstream_opencl_config.wa) && NULL == getenv("EnableRecoverablePageFaults")) {
      LIBXS_EXPECT(0 == LIBXS_PUTENV(apply[1]));
    }
#endif
    if ((4 & libxstream_opencl_config.wa) && NULL == getenv("DirectSubmissionOverrideBlitterSupport")) {
      LIBXS_EXPECT(0 == LIBXS_PUTENV(apply[2]));
    }
    if ((8 & libxstream_opencl_config.wa) && NULL == getenv("UCX_RCACHE_ENABLE")) {
      LIBXS_EXPECT(0 == LIBXS_PUTENV(apply[3]));
    }
    if (0 != libxstream_opencl_config.debug && NULL == getenv("DisableScratchPages")) {
      LIBXS_EXPECT(0 == LIBXS_PUTENV(apply[4]));
    }
  }
  libxstream_mps_presetup(libxstream_opencl_config.verbosity); /* before the loader reads it */
#if defined(LIBXS_INTERCEPT_DYNAMIC)
  /**
   * Registration is attempted under every mode but 0; a process without CUDA
   * resolves nothing. Mode 3 additionally loads the runtime and is opt-in:
   * that initializes CUDA, can fail against a mismatched driver, and may
   * collide with an application managing CUDA itself.
   */
  { const int cuda_pin = libxstream_opencl_config.pin;
    if (0 != cuda_pin) {
      union { const void* dlsym; int (*ptr)(void*, size_t, unsigned int); } reg;
      union { const void* dlsym; int (*ptr)(void*); } unreg;
      union { const void* dlsym; int (*ptr)(int*, int, int); } attr;
      dlerror(); /* clear an eventual error status */
      reg.dlsym = dlsym(LIBXS_RTLD_DEFAULT, "cudaHostRegister");
      unreg.dlsym = dlsym(LIBXS_RTLD_DEFAULT, "cudaHostUnregister");
      attr.dlsym = dlsym(LIBXS_RTLD_DEFAULT, "cudaDeviceGetAttribute");
      if (2 < cuda_pin && (NULL == reg.dlsym || NULL == unreg.dlsym)) {
        /**
         * The handle is never released: a registration must outlive whatever made
         * the entry point reachable.
         */
        static const char* const cudart[] = {
          "libcudart.so", "libcudart.so.13", "libcudart.so.12"
        };
        const int ncudart = (int)(sizeof(cudart) / sizeof(*cudart));
        int soname = 0;
        while (soname < ncudart && (NULL == reg.dlsym || NULL == unreg.dlsym)) {
          void* const handle = dlopen(cudart[soname], RTLD_LAZY | RTLD_LOCAL);
          if (NULL != handle) {
            reg.dlsym = dlsym(handle, "cudaHostRegister");
            unreg.dlsym = dlsym(handle, "cudaHostUnregister");
            attr.dlsym = dlsym(handle, "cudaDeviceGetAttribute");
            if (NULL == reg.dlsym || NULL == unreg.dlsym) {
              LIBXS_EXPECT(0 == dlclose(handle));
              reg.dlsym = NULL;
              unreg.dlsym = NULL;
            }
          }
          ++soname;
        }
      }
      /* the attribute query stands alone: it informs a decision, it owns nothing */
      libxstream_opencl_config.cudaDeviceGetAttribute = attr.ptr;
      /* both or neither: a registration that cannot be undone outlives the mapping */
      if (NULL != reg.dlsym && NULL != unreg.dlsym) {
        libxstream_opencl_config.cudaHostRegister = reg.ptr;
        libxstream_opencl_config.cudaHostUnregister = unreg.ptr;
      }
    }
  }
#endif
}


LIBXSTREAM_API void libxstream_init_config_default(libxstream_init_config_t* cfg)
{
  if (NULL != cfg) {
    cfg->usm = -1;
    cfg->device = -1;
    cfg->verbosity = -1;
    cfg->subbuffer = -1;
  }
}


LIBXSTREAM_API int libxstream_init_config(const libxstream_init_config_t* cfg)
{
  /* NULL resets to sentinels rather than keeping a prior call's request */
  if (NULL != cfg) internal_libxstream_init_cfg = *cfg;
  else libxstream_init_config_default(&internal_libxstream_init_cfg);
  internal_libxstream_init_cfg_valid = 1;
  return libxstream_init();
}


LIBXSTREAM_API int libxstream_init(void)
{
#if defined(_OPENMP) && 0 /* TODO */
  /* initialization/finalization is not meant to be thread-safe */
  int result = ((0 == omp_in_parallel() || /*main*/ 0 == omp_get_thread_num()) ? EXIT_SUCCESS : EXIT_FAILURE);
#else
  int result = EXIT_SUCCESS;
#endif
  if (NULL == libxstream_opencl_config.lock_main) { /* avoid to configure multiple times */
    libxstream_opencl_setup();
  }
  else { /* setup already ran (constructor): pick up an explicit configuration */
    libxstream_opencl_configure();
  }
  /* eventually touch OpenCL/compute runtime after configure */
  if (0 == libxstream_opencl_config.ndevices && EXIT_SUCCESS == result) { /* avoid to initialize multiple times */
    const unsigned int mxcsr_saved = LIBXS_MXCSR_GET();
    char buffer[LIBXSTREAM_BUFFERSIZE];
    cl_platform_id platforms[LIBXSTREAM_MAXNDEVS] = {NULL};
    cl_device_id devices[LIBXSTREAM_MAXNDEVS];
    cl_device_type type = CL_DEVICE_TYPE_ALL;
    cl_uint nplatforms = 0, ndevices = 0, i;
    const char* const env_devmatch = getenv("LIBXSTREAM_DEVMATCH");
    const char* const env_devtype = getenv("LIBXSTREAM_DEVTYPE");
    const char* const env_device = getenv("LIBXSTREAM_DEVICE");
    char* const env_devids = getenv("LIBXSTREAM_DEVIDS");
    const int cfg_device = (0 != internal_libxstream_init_cfg_valid ? internal_libxstream_init_cfg.device : -1);
    int device_id = (0 <= cfg_device) ? cfg_device : (NULL == env_device ? 0 : atoi(env_device));
#if defined(LIBXSTREAM_CACHE_DID)
    assert(0 == internal_libxstream_opencl_active_id);
#endif
    if (NULL != env_devmatch && '0' == env_devmatch[0] && '\0' == env_devmatch[1]) {
      libxstream_opencl_config.devmatch = 0; /* the UID parser would hash "0" into a non-zero UID */
    }
    else if (EXIT_SUCCESS != libxstream_opencl_device_uid(NULL /*device*/, env_devmatch, &libxstream_opencl_config.devmatch)) {
      libxstream_opencl_config.devmatch = 1;
    }
    if (EXIT_SUCCESS == clGetPlatformIDs(0, NULL, &nplatforms) && 0 < nplatforms) {
      CL_CHECK(result, clGetPlatformIDs(nplatforms <= LIBXSTREAM_MAXNDEVS ? nplatforms : LIBXSTREAM_MAXNDEVS, platforms, 0));
    }
    if (EXIT_SUCCESS == result) {
      if (NULL != env_devtype && '\0' != *env_devtype) {
        if (NULL != libxs_stristr(env_devtype, "gpu")) {
          type = CL_DEVICE_TYPE_GPU;
        }
        else if (NULL != libxs_stristr(env_devtype, "cpu")) {
          type = CL_DEVICE_TYPE_CPU;
        }
        else if (NULL != libxs_stristr(env_devtype, "acc") || NULL != libxs_stristr(env_devtype, "other")) {
          type = CL_DEVICE_TYPE_ACCELERATOR;
        }
        else {
          type = CL_DEVICE_TYPE_ALL;
        }
      }
      libxstream_opencl_config.ndevices = 0;
      for (i = 0; i < nplatforms; ++i) {
        if (EXIT_SUCCESS == clGetDeviceIDs(platforms[i], type, 0, NULL, &ndevices) && 0 < ndevices) {
          CL_CHECK(result, clGetDeviceIDs(platforms[i], type, ndevices, devices, NULL));
          if (EXIT_SUCCESS == result) {
            cl_uint j = 0;
            for (; j < ndevices; ++j) {
#if defined(CL_VERSION_1_2)
              cl_device_partition_property properties[] = {
                CL_DEVICE_PARTITION_BY_AFFINITY_DOMAIN, CL_DEVICE_AFFINITY_DOMAIN_NUMA, /*terminator*/ 0};
              cl_uint nunits = 0, n = 0;
              if ((1 < libxstream_opencl_config.devsplit || 0 > libxstream_opencl_config.devsplit) &&
                  /* Intel CPU (e.g., out of two sockets) yields thread-count of both sockets */
                  EXIT_SUCCESS == clGetDeviceInfo(devices[j], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cl_uint), &nunits, NULL) &&
                  1 < nunits)
              {
                n = LIBXS_MIN(
                  1 < libxstream_opencl_config.devsplit ? (cl_uint)libxstream_opencl_config.devsplit : nunits, LIBXSTREAM_MAXNDEVS);
                properties[0] = CL_DEVICE_PARTITION_EQUALLY;
                properties[1] = LIBXS_UPDIV(nunits, n);
              }
              if (0 == libxstream_opencl_config.devsplit || 1 == libxstream_opencl_config.devsplit ||
                  (libxstream_opencl_config.ndevices + 1) == LIBXSTREAM_MAXNDEVS ||
                  EXIT_SUCCESS != clCreateSubDevices(devices[j], properties, 0, NULL, &n))
#endif
              {
                libxstream_opencl_config.devices[libxstream_opencl_config.ndevices] = devices[j];
                ++libxstream_opencl_config.ndevices;
              }
#if defined(CL_VERSION_1_2)
              else if (1 < n) { /* create subdevices */
                if (LIBXSTREAM_MAXNDEVS < (libxstream_opencl_config.ndevices + n)) {
                  n = (cl_uint)LIBXSTREAM_MAXNDEVS - libxstream_opencl_config.ndevices;
                }
                if (EXIT_SUCCESS == clCreateSubDevices(devices[j], properties, n,
                                      libxstream_opencl_config.devices + libxstream_opencl_config.ndevices, NULL))
                {
                  CL_CHECK(result, clReleaseDevice(devices[j]));
                  libxstream_opencl_config.ndevices += n;
                }
                else break;
              }
              else {
                libxstream_opencl_config.devices[libxstream_opencl_config.ndevices] = devices[j];
                ++libxstream_opencl_config.ndevices;
              }
#endif
            }
          } /*else break;*/
        }
      }
    }
    if (EXIT_SUCCESS == result && 0 < libxstream_opencl_config.ndevices) {
      const char* const env_vendor = getenv("LIBXSTREAM_VENDOR");
      /* filter device by vendor (if requested) */
      if (NULL != env_vendor && '\0' != *env_vendor) {
        for (i = 0; LIBXS_CAST_INT(i) < libxstream_opencl_config.ndevices;) {
          if (EXIT_SUCCESS ==
              clGetDeviceInfo(libxstream_opencl_config.devices[i], CL_DEVICE_VENDOR, LIBXSTREAM_BUFFERSIZE, buffer, NULL))
          {
            if (NULL == libxs_stristr(buffer, env_vendor)) {
#if defined(CL_VERSION_1_2)
              LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseDevice(libxstream_opencl_config.devices[i]));
#endif
              --libxstream_opencl_config.ndevices;
              if (LIBXS_CAST_INT(i) < libxstream_opencl_config.ndevices) { /* keep original order (stable) */
                memmove(&libxstream_opencl_config.devices[i], &libxstream_opencl_config.devices[i + 1],
                  sizeof(cl_device_id) * (libxstream_opencl_config.ndevices - i));
              }
            }
            else ++i;
          }
          else break; /* error: retrieving device vendor */
        }
      }
      /* reorder devices according to libxstream_opencl_order_devices */
      if (EXIT_SUCCESS == result && 1 < libxstream_opencl_config.ndevices) {
        qsort(libxstream_opencl_config.devices, libxstream_opencl_config.ndevices, sizeof(cl_device_id),
          libxstream_opencl_order_devices);
      }
      /* LIBXSTREAM_DEVIDS is parsed as a list of devices (whitelist) */
      if (EXIT_SUCCESS == result && NULL != env_devids && '\0' != *env_devids) {
        cl_uint devids[LIBXSTREAM_MAXNDEVS], ndevids = 0;
        int di = 0, dlen = 0;
        const char* did = libxs_strtoken(env_devids, LIBXS_DELIMS " ", di, &dlen);
        for (; NULL != did && ndevids < LIBXSTREAM_MAXNDEVS;
          did = libxs_strtoken(env_devids, LIBXS_DELIMS " ", ++di, &dlen))
        {
          const int id = (int)strtol(did, NULL, 10);
          if (0 <= id && id < libxstream_opencl_config.ndevices) devids[ndevids++] = id;
        }
        if (0 < ndevids) {
          ndevices = (cl_uint)libxstream_opencl_config.ndevices;
          for (i = 0; i < ndevices; ++i) {
            cl_uint match = 0, j = 0;
            do
              if (i == devids[j]) {
                match = 1;
                break;
              }
            while (++j < ndevids);
            if (0 == match) {
#if defined(CL_VERSION_1_2)
              LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseDevice(libxstream_opencl_config.devices[i]));
#endif
              libxstream_opencl_config.devices[i] = NULL;
            }
          }
          for (i = libxstream_opencl_config.ndevices - 1;; --i) {
            if (NULL == libxstream_opencl_config.devices[i]) { /* keep original order (stable) */
              const cl_uint nmove = libxstream_opencl_config.ndevices - (i + 1);
              if (0 < nmove) {
                memmove(
                  &libxstream_opencl_config.devices[i], &libxstream_opencl_config.devices[i + 1], sizeof(cl_device_id) * nmove);
              }
              --libxstream_opencl_config.ndevices;
            }
            if (0 == i) break;
          }
        }
      }
    }
    if (EXIT_SUCCESS == result && 0 < libxstream_opencl_config.ndevices) {
      /* preselect any default device or prune to homogeneous set of devices */
      if (NULL == env_device || '\0' == *env_device) {
        char tmp[LIBXSTREAM_BUFFERSIZE] = "";
        ndevices = (cl_uint)libxstream_opencl_config.ndevices;
        for (i = 0; i < ndevices; ++i) {
          cl_device_type itype;
          result = clGetDeviceInfo(libxstream_opencl_config.devices[i], CL_DEVICE_TYPE, sizeof(cl_device_type), &itype, NULL);
          if (EXIT_SUCCESS == result) {
            if (0 != (CL_DEVICE_TYPE_DEFAULT & itype)) {
              if (0 < i) {
                libxstream_opencl_config.devices[0] = libxstream_opencl_config.devices[i];
              }
              libxstream_opencl_config.ndevices = 1;
              device_id = 0;
              break;
            }
            else if (CL_DEVICE_TYPE_ALL == type && NULL == env_devtype /*&& CL_DEVICE_TYPE_GPU == itype*/ &&
                     device_id <= LIBXS_CAST_INT(i))
            {
              result = clGetDeviceInfo(libxstream_opencl_config.devices[i], CL_DEVICE_NAME, LIBXSTREAM_BUFFERSIZE, buffer, NULL);
              if (EXIT_SUCCESS == result /* prune for homogeneous set of devices */
                  && ('\0' == *tmp || 0 == strncmp(buffer, tmp, LIBXSTREAM_BUFFERSIZE)))
              {
                libxstream_opencl_config.ndevices = i + 1;
                strncpy(tmp, buffer, LIBXSTREAM_BUFFERSIZE);
                tmp[LIBXSTREAM_BUFFERSIZE - 1] = '\0';
              }
              else break; /* error: retrieving device name */
            }
          }
          else break; /* error: retrieving device type */
        }
      }
      else { /* prune number of devices to only expose requested ID */
        if (1 < libxstream_opencl_config.ndevices) {
          if (0 < device_id) {
            libxstream_opencl_config.devices[0] = libxstream_opencl_config.devices[device_id % libxstream_opencl_config.ndevices];
          }
          libxstream_opencl_config.ndevices = 1;
        }
        device_id = 0;
      }
    }
    if (device_id < libxstream_opencl_config.ndevices) {
      if (EXIT_SUCCESS == result) {
        const size_t nhandles = LIBXSTREAM_MAXNITEMS * libxstream_opencl_config.nthreads;
        assert(0 < libxstream_opencl_config.ndevices);
        assert(libxstream_opencl_config.ndevices < LIBXSTREAM_MAXNDEVS);
        assert(NULL == libxstream_opencl_config.memptrs);
        assert(NULL == libxstream_opencl_config.memptr_data);
        assert(0 == libxstream_opencl_config.nmemptrs);
        assert(NULL == libxstream_opencl_config.streams);
        assert(NULL == libxstream_opencl_config.events);
        assert(NULL == libxstream_opencl_config.stream_data);
        assert(NULL == libxstream_opencl_config.event_data);
        assert(0 == libxstream_opencl_config.nstreams);
        assert(0 == libxstream_opencl_config.nevents);
        /* allocate and initialize memptr registry */
        libxstream_opencl_config.nmemptrs = nhandles;
        libxstream_opencl_config.memptrs = (libxstream_opencl_info_memptr_t**)malloc(
          sizeof(libxstream_opencl_info_memptr_t*) * nhandles);
        libxstream_opencl_config.memptr_data = (libxstream_opencl_info_memptr_t*)malloc(
          sizeof(libxstream_opencl_info_memptr_t) * nhandles);
        if (NULL != libxstream_opencl_config.memptrs && NULL != libxstream_opencl_config.memptr_data) {
          libxs_pmalloc_init(sizeof(libxstream_opencl_info_memptr_t), &libxstream_opencl_config.nmemptrs,
            (void**)libxstream_opencl_config.memptrs, libxstream_opencl_config.memptr_data);
        }
        else {
          free(libxstream_opencl_config.memptrs);
          free(libxstream_opencl_config.memptr_data);
          libxstream_opencl_config.memptr_data = NULL;
          libxstream_opencl_config.memptrs = NULL;
          libxstream_opencl_config.nmemptrs = 0;
          result = EXIT_FAILURE;
        }
        /* allocate and initialize streams registry */
        libxstream_opencl_config.nstreams = nhandles;
        libxstream_opencl_config.streams = (libxstream_opencl_stream_t**)malloc(sizeof(libxstream_opencl_stream_t*) * nhandles);
        libxstream_opencl_config.stream_data = (libxstream_opencl_stream_t*)malloc(sizeof(libxstream_stream_tracked_t) * nhandles);
        if (NULL != libxstream_opencl_config.streams && NULL != libxstream_opencl_config.stream_data) {
          libxs_pmalloc_init(sizeof(libxstream_stream_tracked_t), &libxstream_opencl_config.nstreams,
            (void**)libxstream_opencl_config.streams, libxstream_opencl_config.stream_data);
        }
        else {
          free(libxstream_opencl_config.streams);
          free(libxstream_opencl_config.stream_data);
          libxstream_opencl_config.stream_data = NULL;
          libxstream_opencl_config.streams = NULL;
          libxstream_opencl_config.nstreams = 0;
          result = EXIT_FAILURE;
        }
        /* allocate and initialize events registry */
        libxstream_opencl_config.nevents = nhandles;
        libxstream_opencl_config.events = (cl_event**)malloc(sizeof(cl_event*) * nhandles);
        libxstream_opencl_config.event_data = (cl_event*)malloc(sizeof(libxstream_event_tracked_t) * nhandles);
        if (NULL != libxstream_opencl_config.events && NULL != libxstream_opencl_config.event_data) {
          libxs_pmalloc_init(sizeof(libxstream_event_tracked_t), &libxstream_opencl_config.nevents, (void**)libxstream_opencl_config.events,
            libxstream_opencl_config.event_data);
        }
        else {
          free(libxstream_opencl_config.events);
          free(libxstream_opencl_config.event_data);
          libxstream_opencl_config.event_data = NULL;
          libxstream_opencl_config.events = NULL;
          libxstream_opencl_config.nevents = 0;
          result = EXIT_FAILURE;
        }
        /* allocate and initialize per-launch profile records (only if profiling) */
        if (EXIT_SUCCESS == result && 0 != libxstream_opencl_config.profile) {
          libxstream_opencl_config.nlaunch_infos = nhandles;
          libxstream_opencl_config.launch_infos = (libxstream_opencl_launch_info_t**)malloc(
            sizeof(libxstream_opencl_launch_info_t*) * nhandles);
          libxstream_opencl_config.launch_info_data = (libxstream_opencl_launch_info_t*)malloc(
            sizeof(libxstream_opencl_launch_info_t) * nhandles);
          if (NULL != libxstream_opencl_config.launch_infos && NULL != libxstream_opencl_config.launch_info_data) {
            libxs_pmalloc_init(sizeof(libxstream_opencl_launch_info_t), &libxstream_opencl_config.nlaunch_infos,
              (void**)libxstream_opencl_config.launch_infos, libxstream_opencl_config.launch_info_data);
          }
          else { /* profiling is optional: proceed without it rather than failing */
            free(libxstream_opencl_config.launch_infos);
            free(libxstream_opencl_config.launch_info_data);
            libxstream_opencl_config.launch_info_data = NULL;
            libxstream_opencl_config.launch_infos = NULL;
            libxstream_opencl_config.nlaunch_infos = 0;
          }
        }
        /* create host memory pool (USM/SVM-aware custom allocator) */
        if (EXIT_SUCCESS == result) {
          libxstream_opencl_config.pool_hst = libxs_malloc_xpool(
            (libxs_malloc_xfn)libxstream_mem_hst_xmalloc,
            (libxs_free_xfn)libxstream_mem_hst_xfree, libxstream_opencl_config.nthreads);
          if (NULL == libxstream_opencl_config.pool_hst) result = EXIT_FAILURE;
        }
        if (0 != libxstream_opencl_config.profile_mem) {
          const int profile = LIBXS_MAX(LIBXS_ABS(libxstream_opencl_config.profile_mem), 2);
          /**
           * Averaged, not accumulated, and the rate never uses vals[0]: that is the
           * binning key, not an aggregate of what landed in the bucket.
           */
          const libxs_hist_update_t update[] = {libxs_hist_update_avg, libxs_hist_update_avg,
            libxs_hist_update_avg, libxs_hist_update_avg, libxs_hist_update_avg};
          /**
           * {MB, MB, us, begin, end}: the last two carry the interval for the fold.
           */
          libxstream_opencl_config.span_h2d = libxs_span_create(LIBXSTREAM_PROFILE_NSEG);
          libxstream_opencl_config.span_d2h = libxs_span_create(LIBXSTREAM_PROFILE_NSEG);
          libxstream_opencl_config.span_d2d = libxs_span_create(LIBXSTREAM_PROFILE_NSEG);
          libxstream_opencl_config.span_zero = libxs_span_create(LIBXSTREAM_PROFILE_NSEG);
          libxstream_opencl_config.hist_h2d = libxs_hist_create(
            profile + 1, 5, update, libxs_hist_fold_union, libxstream_opencl_config.span_h2d);
          libxstream_opencl_config.hist_d2h = libxs_hist_create(
            profile + 1, 5, update, libxs_hist_fold_union, libxstream_opencl_config.span_d2h);
          libxstream_opencl_config.hist_d2d = libxs_hist_create(
            profile + 1, 5, update, libxs_hist_fold_union, libxstream_opencl_config.span_d2d);
          libxstream_opencl_config.hist_zero = libxs_hist_create(
            profile + 1, 5, update, libxs_hist_fold_union, libxstream_opencl_config.span_zero);
        }
        else {
          assert(NULL == libxstream_opencl_config.hist_h2d);
          assert(NULL == libxstream_opencl_config.hist_d2h);
          assert(NULL == libxstream_opencl_config.hist_d2d);
          assert(NULL == libxstream_opencl_config.hist_zero);
        }
        if (EXIT_SUCCESS == result) { /* lastly, print list of devices and actived device */
          const unsigned int nrank = libxs_nrank();
#if defined(LIBXSTREAM_ACTIVATE) && (0 <= LIBXSTREAM_ACTIVATE)
          if (LIBXSTREAM_ACTIVATE < libxstream_opencl_config.ndevices) {
            result = libxstream_opencl_set_active_device(NULL /*lock*/, LIBXSTREAM_ACTIVATE);
          }
          else
#endif
          { /* auto-select initial device */
            if (0 < nrank && 1 < libxstream_opencl_config.ndevices) {
              device_id = nrank % libxstream_opencl_config.ndevices;
            }
            result = libxstream_opencl_set_active_device(NULL /*lock*/, device_id);
          }
          if (EXIT_SUCCESS == result && (
#if (1 >= LIBXSTREAM_USM)
              NULL != libxstream_opencl_config.device.clDeviceMemAllocINTEL ||
              NULL != libxstream_opencl_config.device.clSharedMemAllocINTEL ||
#endif
#if (0 != LIBXSTREAM_USM)
              0 != libxstream_opencl_config.device.usm ||
#endif
              0 /*sentinel*/))
          {
            libxstream_opencl_config.pool_dev = libxs_malloc_xpool(
              (libxs_malloc_xfn)libxstream_mem_dev_xmalloc,
              (libxs_free_xfn)libxstream_mem_dev_xfree, libxstream_opencl_config.nthreads);
          }
          if ((2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity) && (0 == nrank)) {
            char platform_name[LIBXSTREAM_BUFFERSIZE];
            for (i = 0; i < (cl_uint)libxstream_opencl_config.ndevices; ++i) {
              if (EXIT_SUCCESS == libxstream_opencl_device_name(libxstream_opencl_config.devices[i], buffer, LIBXSTREAM_BUFFERSIZE,
                                    platform_name, LIBXSTREAM_BUFFERSIZE, /*cleanup*/ 0))
              {
                fprintf(stderr, "INFO ACC/OpenCL: DEVICE -> \"%s : %s\" (%u)\n", platform_name, buffer, i);
              }
            }
          }
        }
      }
    }
    else { /* mark as initialized */
      libxstream_opencl_config.ndevices = -1;
    }
    LIBXS_MXCSR_SET(mxcsr_saved);
  }
  /* LIBXS' Ozaki (libxs_ozaki_create) asks for the device, which LIBXS cannot link */
  if (EXIT_SUCCESS == result && 0 < libxstream_opencl_config.ndevices) {
    libxs_ozaki_register(libxstream_ozaki_device);
  }
  CL_RETURN(result, "");
}


/* attempt to automatically initialize backend */
LIBXSTREAM_API_INTERN LIBXS_ATTRIBUTE_CTOR void libxstream_opencl_init(void)
{
  if (NULL == libxstream_opencl_config.lock_main) { /* avoid to configure multiple times */
    libxstream_opencl_setup();
  }
  /**
   * MPI reads its settings at MPI_Init, hence they are set here rather than in
   * libxstream_opencl_setup, which may run after MPI_Init, and not at all if MPI
   * is already initialized (a library loaded later).
   */
  {
    static char ucx_tls[] = "UCX_TLS=^cma";
    int mpi_ready = 0;
#if defined(LIBXS_INTERCEPT_DYNAMIC)
    union { const void* dlsym; int (*ptr)(int*); } initialized;
    initialized.dlsym = dlsym(LIBXS_RTLD_DEFAULT, "MPI_Initialized");
    if (NULL != initialized.dlsym && 0 != initialized.ptr(&mpi_ready)) mpi_ready = 0;
#endif
#if (1 >= LIBXSTREAM_USM)
    /**
     * Intel MPI cannot read Intel USM host memory across processes without its offload
     * support. Only where Intel GPUs are all there is: the setting broke runs on other
     * GPUs. An MPS client never gets USM (no forwarded extensions), and an explicit
     * setting is kept (see libxstream_mpi_usm_host).
     */
    {
      static char mpi_offload[] = "I_MPI_OFFLOAD=1";
      const char *const env_usm = getenv("LIBXSTREAM_USM"), *const env_icd = getenv("OCL_ICD_FILENAMES");
      if ((NULL == env_usm || 1 == atoi(env_usm)) && NULL != getenv("I_MPI_ROOT") && NULL == getenv("I_MPI_OFFLOAD") &&
          0 == mpi_ready && (NULL == env_icd || NULL == strstr(env_icd, "libxstream_icd")) && 1 == libxstream_pci_intel_only() &&
          0 == LIBXS_PUTENV(mpi_offload) && (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity))
      {
        fprintf(stderr, "INFO ACC/OpenCL: I_MPI_OFFLOAD=1 for Intel USM\n");
      }
    }
#endif
    /**
     * UCX (MPICH, Open MPI) copies between processes by reading the peer's memory (CMA,
     * process_vm_readv), which fails on memory the Intel GPU driver mapped, e.g., USM or
     * SVM host memory handed to MPI. Without CMA, UCX copies through shared memory,
     * which costs a copy rather than correctness, hence also where GPUs cannot be told.
     */
    if ((128 & libxstream_opencl_config.wa) && 0 == mpi_ready && NULL == getenv("UCX_TLS") &&
        0 != libxstream_pci_intel_only() && 0 == LIBXS_PUTENV(ucx_tls) &&
        (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity))
    {
      fprintf(stderr, "INFO ACC/OpenCL: UCX_TLS=^cma for memory of the Intel GPU driver\n");
    }
  }
#if defined(LIBXSTREAM_PREINIT)
  LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == libxstream_init());
#endif
}


/* Under Slurm the job-ID is included so concurrent jobs stay attributable. */
LIBXSTREAM_API_INTERN void libxstream_opencl_print_id(FILE* ostream, const char name[]);
LIBXSTREAM_API_INTERN void libxstream_opencl_print_id(FILE* ostream, const char name[])
{
  const char* const env_slurm = getenv("SLURM_JOBID");
  const int slurm = (NULL == env_slurm ? -1 : atoi(env_slurm));
  if (0 > slurm) fprintf(ostream, "\nPROF ACC/OpenCL: ID=%i %s", libxs_rid(), name);
  else fprintf(ostream, "\nPROF ACC/OpenCL: ID=%i.%i %s", slurm, libxs_rid(), name);
}


/**
 * Returns the sample count, 0 if the histogram is empty or absent. The
 * duration sits at a different index per kind: transfers {MB, MB, us},
 * kernels {ms, gflop, mb}.
 */
LIBXSTREAM_API_INTERN int libxstream_opencl_hist_total(const libxs_hist_t* hist,
  const libxs_span_t* span, int amount_first, double* total_ms, double* union_ms);
LIBXSTREAM_API_INTERN int libxstream_opencl_hist_total(const libxs_hist_t* hist,
  const libxs_span_t* span, int amount_first, double* total_ms, double* union_ms)
{
  double total = 0, covered = 0;
  int result = 0;
  if (NULL != hist) {
    libxs_hist_info_t info;
    libxs_hist_query(NULL /*lock*/, hist, &info);
    if (NULL != info.sum && 0 < info.nsamples) {
      if (0 == amount_first) {
        total = info.sum[0];
        result = info.nsamples;
      }
      else if (2 < info.nvals) {
        total = 1E-3 * info.sum[2]; /* microseconds -> milliseconds */
        result = info.nsamples;
      }
      /* pushed relative to the epoch, hence nanoseconds */
      covered = 1E-6 * libxs_span_total(span, NULL /*inexact*/);
    }
  }
  if (NULL != total_ms) *total_ms = total;
  if (NULL != union_ms) *union_ms = covered;
  return result;
}


/**
 * A rate is always one sample's amount over that same sample's duration,
 * never an aggregate and never vals[0] of a transfer, which holds the
 * bucket bound. Returns 1 if a row was printed.
 */
LIBXSTREAM_API_INTERN int libxstream_opencl_print_hist(FILE* ostream, const libxs_hist_t* hist, const char name[],
  const libxs_span_t* span, int amount_first, const char unit[], double scale);
LIBXSTREAM_API_INTERN int libxstream_opencl_print_hist(FILE* ostream, const libxs_hist_t* hist, const char name[],
  const libxs_span_t* span, int amount_first, const char unit[], double scale)
{
  int result = 0;
  if (NULL != hist) {
    double total_ms = 0, union_ms = 0;
    const int nsamples = libxstream_opencl_hist_total(hist, span, amount_first, &total_ms, &union_ms);
    /**
     * Reported only above 1: at or below it the ratio describes the gaps
     * between intervals, not concurrency. The margin keeps it from printing
     * "1.00" while displaying no overlap.
     */
    const double inflight = (1 < nsamples && 0 < union_ms
      && total_ms > union_ms * LIBXSTREAM_PROFILE_INFLIGHT
      ? (total_ms / union_ms) : 0);
    /* An empty histogram leaves vals untouched, so clear it before reading. */
    double vals[5];
    vals[0] = 0;
    vals[1] = 0;
    vals[2] = 0;
    vals[3] = 0;
    vals[4] = 0;
    libxs_hist_query_median(NULL /*lock*/, hist, vals);
    if (0 != amount_first) { /* transfers: {amount, amount, us}, amount per time */
      /**
       * The mode, not the median: transfer sizes are commonly multi-modal and a
       * median can fall between the clusters and describe no observed transfer.
       */
      libxs_hist_query_mode(NULL /*lock*/, hist, vals);
      if (0 < vals[2]) {
        /**
         * prec[0] also formats the bucket bound, and a negative value suppresses
         * the whole line. The interval is there for the union alone and is not
         * reported.
         */
        const int precision[] = {1, 1, 1, -1, -1};
        libxstream_opencl_print_id(ostream, name);
        /* one decimal: a whole-number GB/s would quantize slow transfers away */
        fprintf(ostream, "=%.1f %s", scale * vals[1] / vals[2], unit);
        if (0 < inflight) fprintf(ostream, " inflight>=%.2f", inflight);
        libxs_hist_print(ostream, hist, precision, "\n");
        result = 1;
      }
    }
    else if (0 < vals[0]) { /* kernels: {ms, gflop, mb}, time always, rates if stated */
      /**
       * 3 decimals: kernels span microseconds to hundreds of milliseconds. A
       * negative precision suppresses a column.
       */
      int precision[5];
      precision[0] = 3;
      precision[1] = (0 < vals[1] ? 1 : -1);
      precision[2] = (0 < vals[2] ? 1 : -1);
      precision[3] = -1; /* the interval, reported as the ratio instead */
      precision[4] = -1;
      libxstream_opencl_print_id(ostream, name);
      fprintf(ostream, "=%.3f %s", vals[0], unit);
      if (0 < vals[1]) fprintf(ostream, " %.1f GFLOPS/s", 1E3 * vals[1] / vals[0]);
      if (0 < vals[2]) fprintf(ostream, " %.1f GB/s", vals[2] / vals[0]);
      if (0 < inflight) fprintf(ostream, " inflight>=%.2f", inflight);
      libxs_hist_print(ostream, hist, precision, "\n");
      result = 1;
    }
  }
  return result;
}


/** Print the transfer histograms. Caller holds the stdio lock. */
LIBXSTREAM_API_INTERN int libxstream_opencl_print_transfers(
  FILE* ostream, const libxs_hist_t* hist[], const libxs_span_t* span[], int nhist);
LIBXSTREAM_API_INTERN int libxstream_opencl_print_transfers(
  FILE* ostream, const libxs_hist_t* hist[], const libxs_span_t* span[], int nhist)
{
  const char *const kind[] = { "H2D", "D2H", "D2D", "ZERO" };
  int nrows = 0, i;
  assert(nhist <= (int)(sizeof(kind) / sizeof(*kind)));
  for (i = 0; i < nhist; ++i) {
    /* GB/s: samples carry megabytes over microseconds, so 1E3 converts. */
    nrows += libxstream_opencl_print_hist(ostream, hist[i], kind[i], span[i], 1 /*amount_first*/, "GB/s", 1E3);
  }
  return nrows;
}


/** Print the per-kernel histograms. Caller holds the stdio lock. */
LIBXSTREAM_API_INTERN int libxstream_opencl_print_kernels(FILE* ostream);
LIBXSTREAM_API_INTERN int libxstream_opencl_print_kernels(FILE* ostream)
{
  int nrows = 0;
  size_t i;
  for (i = 0; i < libxstream_opencl_config.nkernels; ++i) {
    const int printed = libxstream_opencl_print_hist(ostream, libxstream_opencl_config.hist_kernel[i],
      libxstream_opencl_config.name_kernel[i], libxstream_opencl_config.span_kernel[i],
      0 /*amount_first*/, "ms", 1.0);
    /**
     * Empty means it ran and every sample was rejected by the accuracy floor;
     * silence would read as "never launched".
     */
    if (0 == printed) {
      libxstream_opencl_print_id(ostream, libxstream_opencl_config.name_kernel[i]);
      fprintf(ostream, " (no sample above the accuracy floor)\n");
      ++nrows;
    }
    else nrows += printed;
  }
  if (0 != libxstream_opencl_config.nprofile_kernel_lost) {
    /* a silent cap would read as "these are all the kernels" */
    fprintf(ostream, "\nPROF ACC/OpenCL: kernels=%i (%lu not profiled, raise LIBXSTREAM_MAXNKERNELS)",
      (LIBXSTREAM_MAXNKERNELS), (unsigned long)libxstream_opencl_config.nprofile_kernel_lost);
    ++nrows;
  }
  return nrows;
}


/**
 * Device-wide envelope, which a sum of per-kernel rows cannot supply. The
 * contributing slots are named rather than assumed: with only
 * LIBXSTREAM_PROFILE set no transfer event exists, and an unqualified
 * busy figure would then read as full utilization.
 */
LIBXSTREAM_API_INTERN int libxstream_opencl_print_device(FILE* ostream);
LIBXSTREAM_API_INTERN int libxstream_opencl_print_device(FILE* ostream)
{
  const libxs_hist_t* transfer[4];
  double total_ms = 0, union_ms = 0, ms;
  int nsamples = 0, nkernels = 0, ntransfers = 0, inexact = 0, n, i;
  int result = 0;
  transfer[0] = libxstream_opencl_config.hist_h2d;
  transfer[1] = libxstream_opencl_config.hist_d2h;
  transfer[2] = libxstream_opencl_config.hist_d2d;
  transfer[3] = libxstream_opencl_config.hist_zero;
  for (i = 0; i < LIBXS_CAST_INT(libxstream_opencl_config.nkernels); ++i) {
    n = libxstream_opencl_hist_total(libxstream_opencl_config.hist_kernel[i],
      NULL /*the device union is folded separately*/, 0 /*amount_first*/, &ms, NULL);
    if (0 < n) {
      total_ms += ms;
      nsamples += n;
      ++nkernels;
    }
  }
  for (i = 0; i < (int)(sizeof(transfer) / sizeof(*transfer)); ++i) {
    n = libxstream_opencl_hist_total(transfer[i], NULL /*likewise*/, 1 /*amount_first*/, &ms, NULL);
    if (0 < n) {
      total_ms += ms;
      nsamples += n;
      ++ntransfers;
    }
  }
  /* Reported only where it shows an overlap the rows above do not. */
  if (NULL != libxstream_opencl_config.hist_device) {
    libxs_hist_info_t info; /* the query folds whatever is still queued */
    libxs_hist_query(NULL /*lock*/, libxstream_opencl_config.hist_device, &info);
    union_ms = 1E-6 * libxs_span_total(libxstream_opencl_config.span_device, &inexact);
  }
  if (1 < nsamples && 0 < union_ms && total_ms > union_ms * LIBXSTREAM_PROFILE_INFLIGHT) {
    libxstream_opencl_print_id(ostream, "device");
    fprintf(ostream, " inflight>=%.2f (%i kernels", total_ms / union_ms, nkernels);
    if (0 != ntransfers) fprintf(ostream, ", %i transfer kinds", ntransfers);
    fprintf(ostream, ")");
    /**
     * The union overstates where an interval reached past what the fold retired.
     */
    if (0 != inexact) fprintf(ostream, " (%i not merged exactly)", inexact);
    result = 1;
  }
  return result;
}


/**
 * Describes the clock rather than a transfer, and is only meaningful where
 * samples were dropped: alongside complete figures it is noise.
 */
LIBXSTREAM_API_INTERN int libxstream_opencl_print_floor(FILE* ostream);
LIBXSTREAM_API_INTERN int libxstream_opencl_print_floor(FILE* ostream)
{
  const unsigned long ndiscarded = (unsigned long)libxstream_opencl_config.nprofile_short;
  const unsigned long ninvalid = (unsigned long)libxstream_opencl_config.nprofile_invalid;
  int nrows = 0;
  if (0 != ndiscarded || 0 != ninvalid) {
    const unsigned long timer_ns = (unsigned long)libxstream_opencl_config.device.timer_ns;
    fprintf(ostream, "\nPROF ACC/OpenCL: discarded=%lu", ndiscarded);
    if (0 != ninvalid) fprintf(ostream, " invalid=%lu", ninvalid);
    if (0 != timer_ns) { /* floor is device-derived: ticks x granularity */
      fprintf(ostream, " timer=%luns", timer_ns);
      if (1 < (LIBXSTREAM_PROFILE_TICKS)) {
        fprintf(ostream, " floor=%luns", (unsigned long)(LIBXSTREAM_PROFILE_TICKS) * timer_ns);
      }
    }
    nrows = 1;
  }
  /**
   * A profile that collected nothing is still reported: silence there is
   * indistinguishable from a run that transferred nothing.
   */
  else if (0 == libxstream_opencl_config.nprofile) {
    fprintf(ostream, "\nPROF ACC/OpenCL: no samples recorded");
    nrows = 1;
  }
  return nrows;
}


/* attempt to automatically finalize backend */
LIBXSTREAM_API_INTERN LIBXS_ATTRIBUTE_DTOR void libxstream_opencl_finalize(void)
{
  assert(libxstream_opencl_config.ndevices < LIBXSTREAM_MAXNDEVS);
  if (0 != libxstream_opencl_config.ndevices) {
    const libxs_hist_t* hist[] = { NULL, NULL, NULL, NULL };
    const libxs_span_t* span[] = { NULL, NULL, NULL, NULL };
    const int nhist = (int)(sizeof(hist) / sizeof(*hist));
    /**
     * A completion callback may still be delivered while this runs, from an
     * OpenCL thread, so nothing it touches is released here. Runs at process
     * exit only, where the alternative is a use-after-free.
     */
    const int keep = (0 != libxstream_opencl_config.profile || 0 != libxstream_opencl_config.profile_mem);
    int i;
    hist[0] = libxstream_opencl_config.hist_h2d;
    hist[1] = libxstream_opencl_config.hist_d2h;
    hist[2] = libxstream_opencl_config.hist_d2d;
    hist[3] = libxstream_opencl_config.hist_zero;
    span[0] = libxstream_opencl_config.span_h2d;
    span[1] = libxstream_opencl_config.span_d2h;
    span[2] = libxstream_opencl_config.span_d2d;
    span[3] = libxstream_opencl_config.span_zero;
    /**
     * Kernel rows for LIBXSTREAM_PROFILE, transfers for LIBXSTREAM_PROFILE_MEM.
     */
    if (0 != keep) {
      int nrows = 0;
      LIBXS_STDIO_ACQUIRE();
      if (0 != libxstream_opencl_config.profile) nrows += libxstream_opencl_print_kernels(stderr);
      if (0 != libxstream_opencl_config.profile_mem) nrows += libxstream_opencl_print_transfers(stderr, hist, span, nhist);
      nrows += libxstream_opencl_print_device(stderr);
      nrows += libxstream_opencl_print_floor(stderr);
      if (0 != nrows) fprintf(stderr, "\n\n");
      { /* the pools are kept as well, hence their statistics would not appear on release */
        const int verbosity = libxs_get_verbosity();
        if (3 <= verbosity || 0 > verbosity) { /* as libxs_free_pool */
          libxs_malloc_pool_print(stderr, "INFO LIBXS: xpool ", libxstream_opencl_config.pool_hst);
          libxs_malloc_pool_print(stderr, "INFO LIBXS: xpool ", libxstream_opencl_config.pool_dev);
        }
      }
      LIBXS_STDIO_RELEASE();
    }
    /* Both counts: a partial refusal reads as a slow GEMM, not a slow copy. */
    if (0 != libxstream_opencl_config.nstaged &&
        (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity))
    {
      fprintf(stderr, "INFO ACC/OpenCL: %lu transfers staged (%lu MB) through a page-locked window\n",
        (unsigned long)libxstream_opencl_config.nstaged,
        (unsigned long)(libxstream_opencl_config.nstaged_bytes >> 20));
    }
    if (0 != libxstream_opencl_config.nhostreg &&
        (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity))
    {
      fprintf(stderr, "INFO ACC/OpenCL: %lu of %lu host allocations registered with the CUDA runtime\n",
        (unsigned long)libxstream_opencl_config.nhostreg_ok, (unsigned long)libxstream_opencl_config.nhostreg);
    }
    if (0 == keep) {
      for (i = 0; i < LIBXSTREAM_MAXNDEVS; ++i) {
        const cl_device_id device_id = libxstream_opencl_config.devices[i];
        if (NULL != device_id) {
#if defined(CL_VERSION_1_2) && 0 /* avoid potential segfault */
          LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseDevice(device_id));
#endif
        }
      }
      /* release/reset buffers */
      libxs_hist_destroy(libxstream_opencl_config.hist_h2d);
      libxs_hist_destroy(libxstream_opencl_config.hist_d2h);
      libxs_hist_destroy(libxstream_opencl_config.hist_d2d);
      libxs_hist_destroy(libxstream_opencl_config.hist_zero);
      libxs_hist_destroy(libxstream_opencl_config.hist_device);
      libxstream_opencl_config.hist_device = NULL;
      /* after the histograms, which borrow them */
      libxs_span_destroy(libxstream_opencl_config.span_h2d);
      libxs_span_destroy(libxstream_opencl_config.span_d2h);
      libxs_span_destroy(libxstream_opencl_config.span_d2d);
      libxs_span_destroy(libxstream_opencl_config.span_zero);
      libxs_span_destroy(libxstream_opencl_config.span_device);
      libxstream_opencl_config.span_device = NULL;
      for (i = 0; i < LIBXS_CAST_INT(libxstream_opencl_config.nkernels); ++i) {
        void* name;
        libxs_hist_destroy(libxstream_opencl_config.hist_kernel[i]);
        libxs_span_destroy(libxstream_opencl_config.span_kernel[i]);
        libxstream_opencl_config.span_kernel[i] = NULL;
        LIBXS_UNION_ASSIGN(void*, name, const char*, libxstream_opencl_config.name_kernel[i]);
        free(name); /* strdup'ed from CL_KERNEL_FUNCTION_NAME */
        libxstream_opencl_config.hist_kernel[i] = NULL;
        libxstream_opencl_config.name_kernel[i] = NULL;
      }
      free(libxstream_opencl_config.launch_infos);
      free(libxstream_opencl_config.launch_info_data);
      libxstream_opencl_config.launch_info_data = NULL;
      libxstream_opencl_config.launch_infos = NULL;
      libxstream_opencl_config.nlaunch_infos = 0;
      libxstream_mem_release_poll(1 /*wait*/); /* deferred releases, before pools and context */
      libxstream_mem_host_pin_release(); /* host buffers of declared ranges, before their context */
      libxs_free_pool(libxstream_opencl_config.pool_dev);
      libxs_free_pool(libxstream_opencl_config.pool_hst);
      if (NULL != libxstream_opencl_config.pool_hst_queue) {
        clReleaseCommandQueue(libxstream_opencl_config.pool_hst_queue); /* ignore return code */
      }
      if (NULL != libxstream_opencl_config.pool_hst_context) {
        clReleaseContext(libxstream_opencl_config.pool_hst_context); /* ignore return code */
      }
      if (NULL != libxstream_opencl_config.device.stream.queue) { /* release private stream */
        clReleaseCommandQueue(libxstream_opencl_config.device.stream.queue); /* ignore return code */
      }
      if (NULL != libxstream_opencl_config.device.memptr_kernel) {
        clReleaseKernel(libxstream_opencl_config.device.memptr_kernel); /* ignore return code */
        libxstream_opencl_config.device.memptr_kernel = NULL;
        libxstream_opencl_config.device.memptr_context = NULL;
      }
      if (NULL != libxstream_opencl_config.device.context) {
        const cl_context context = libxstream_opencl_config.device.context;
        libxstream_opencl_config.device.context = NULL;
        clReleaseContext(context); /* ignore return code */
      }
      /* Not lock_profile: a completion callback may still be delivered and take it. */
      for (i = 0; i < LIBXSTREAM_NLOCKS; ++i) { /* destroy locks */
        LIBXS_LOCK_DESTROY(LIBXS_LOCK, (libxs_lock_t*)(internal_libxstream_opencl_locks + LIBXS_CACHELINE * i));
      }
      /* Registered streams and events are reclaimed by the runtime at exit. */
      free(libxstream_opencl_config.memptrs);
      free(libxstream_opencl_config.memptr_data);
      free(libxstream_opencl_config.subs);
      free(libxstream_opencl_config.streams);
      free(libxstream_opencl_config.stream_data);
      free(libxstream_opencl_config.events);
      free(libxstream_opencl_config.event_data);
      /* clear entire configuration structure */
      memset(&libxstream_opencl_config, 0, sizeof(libxstream_opencl_config));
    }
    /* recording stops in either case: the histograms are printed by now */
    libxstream_opencl_config.nkernels = 0;
    libxstream_opencl_config.nhandles = 0;
    libxstream_opencl_config.ndevices = 0;
#if defined(LIBXSTREAM_CACHE_DID)
    internal_libxstream_opencl_active_id = 0; /* reset cached active device-ID */
#endif
    libxs_finalize();
  }
}


/**
 * The two runtimes enumerate independently, so an ordinal means nothing
 * until matched by PCI location; the domain is part of the match. The
 * scan ends at the first rejected ordinal, which is how the count is
 * learned without resolving a second entry point.
 */
static int libxstream_pin_cuda_device(cl_device_id device, int (*attr)(int*, int, int), int* ndevices)
{
  cl_uint bus = 0, slot = 0, domain = 0;
  int result = -1, n = 0;
  if (EXIT_SUCCESS == clGetDeviceInfo(device, 0x4008 /*CL_DEVICE_PCI_BUS_ID_NV*/, sizeof(bus), &bus, NULL)
    && EXIT_SUCCESS == clGetDeviceInfo(device, 0x4009 /*CL_DEVICE_PCI_SLOT_ID_NV*/, sizeof(slot), &slot, NULL))
  {
    if (EXIT_SUCCESS != clGetDeviceInfo(device, 0x400A /*CL_DEVICE_PCI_DOMAIN_ID_NV*/, sizeof(domain), &domain, NULL)) {
      domain = 0;
    }
    result = libxstream_pin_match(bus, slot, domain, attr,
      33 /*cudaDevAttrPciBusId*/, 34 /*cudaDevAttrPciDeviceId*/,
      50 /*cudaDevAttrPciDomainId*/, LIBXSTREAM_MAXNDEVS, &n);
  }
  if (NULL != ndevices) *ndevices = n;
  return result;
}


/**
 * Resolves an unset LIBXSTREAM_PIN against the device: staging pays where a
 * foreign host pointer transfers slowly and costs where it does not, and
 * nothing OpenCL reports separates the two (both answer
 * CL_DEVICE_HOST_UNIFIED_MEMORY=0). Deferred until a device is activated
 * because the CUDA query initializes the driver, and because a declaration
 * (libxstream_mem_host_pin) must not bring up a device to be recorded.
 * The ordinal is CUDA's: a node mixing device models would need a map.
 */
LIBXSTREAM_API int libxstream_opencl_device_pageable(void)
{
  libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int pageable = -1;
  if (NULL != devinfo->context && -2 != devinfo->pageable) pageable = devinfo->pageable;
  else if (NULL != devinfo->context) {
    if (0 != devinfo->nv) {
      int (*attr)(int*, int, int) = libxstream_opencl_config.cudaDeviceGetAttribute;
#if defined(LIBXS_INTERCEPT_DYNAMIC)
      if (NULL == attr) { /* the drop-in case: nothing linked the runtime */
        static const char* const cudart[] = {"libcudart.so", "libcudart.so.13", "libcudart.so.12"};
        const int ncudart = (int)(sizeof(cudart) / sizeof(*cudart));
        union { const void* dlsym; int (*ptr)(int*, int, int); } sym;
        int soname = 0;
        sym.dlsym = NULL;
        dlerror(); /* clear an eventual error status */
        while (soname < ncudart && NULL == sym.dlsym) {
          void* const handle = dlopen(cudart[soname], RTLD_LAZY | RTLD_LOCAL);
          /* the handle is deliberately kept: the pointer must outlive this call */
          if (NULL != handle) sym.dlsym = dlsym(handle, "cudaDeviceGetAttribute");
          ++soname;
        }
        attr = sym.ptr;
        libxstream_opencl_config.cudaDeviceGetAttribute = attr;
      }
#endif
      if (NULL != attr) {
        /**
         * Only a matched ordinal is asked. CUDA_VISIBLE_DEVICES can hide the very
         * device OpenCL selected, and then the sole ordinal on offer describes a
         * different part, so an unmatched device does not stage.
         */
        int ndevices = 0;
        const int ordinal = libxstream_pin_cuda_device(
          libxstream_opencl_config.devices[libxstream_opencl_config.device_id], attr, &ndevices);
        if (0 > ordinal || EXIT_SUCCESS != attr(&pageable, 88 /*cudaDevAttrPageableMemoryAccess*/, ordinal)) {
          pageable = -1;
        }
        else if (0 != pageable) { /* so does HMM on a discrete part: ATS means coherent */
          int ats = 0;
          if (EXIT_SUCCESS != attr(&ats, 100 /*cudaDevAttrPageableMemoryAccessUsesHostPageTables*/, ordinal)) {
            pageable = -1;
          }
          else pageable = ats;
        }
        if (0 > libxstream_opencl_config.verbosity || 2 < libxstream_opencl_config.verbosity) {
          fprintf(stderr, "INFO ACC/OpenCL: OpenCL device %i maps to CUDA ordinal %i of %i\n",
            libxstream_opencl_config.device_id, ordinal, ndevices);
        }
      }
    }
    devinfo->pageable = (0 > pageable ? -1 : (0 != pageable ? 1 : 0));
    pageable = devinfo->pageable;
  }
  return pageable;
}


LIBXSTREAM_API_INTERN void libxstream_pin_resolve(void);
LIBXSTREAM_API_INTERN void libxstream_pin_resolve(void)
{
  if (0 > libxstream_opencl_config.pin && NULL != libxstream_opencl_config.device.context) {
    /* Staging pays only where the device cannot read pageable memory itself. */
    const int pageable = libxstream_opencl_device_pageable();
    const int mode = (0 == pageable ? 1 : 2);
    libxstream_opencl_config.pin = mode;
    if (0 > libxstream_opencl_config.verbosity || 2 < libxstream_opencl_config.verbosity) {
      fprintf(stderr, "INFO ACC/OpenCL: LIBXSTREAM_PIN=%i (pageable access %s)\n", mode,
        0 > pageable ? "unknown" : (0 != pageable ? "yes" : "no"));
    }
  }
}


LIBXSTREAM_API int libxstream_finalize(void)
{
#if defined(_OPENMP)
  /* initialization/finalization is not meant to be thread-safe */
  int result = ((0 == omp_in_parallel() || /*main*/ 0 == omp_get_thread_num()) ? EXIT_SUCCESS : EXIT_FAILURE);
#else
  int result = EXIT_SUCCESS;
#endif
  static void (*cleanup)(void) = libxstream_opencl_finalize;
  assert(libxstream_opencl_config.ndevices < LIBXSTREAM_MAXNDEVS);
  libxs_ozaki_register(NULL); /* handles created before keep their device */
  if (0 != libxstream_opencl_config.ndevices && NULL != cleanup) {
    if (EXIT_SUCCESS == result) result = atexit(cleanup);
    cleanup = NULL;
  }
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_opencl_use_cmem_size(const libxstream_opencl_device_t* devinfo, size_t size)
{
#if defined(LIBXSTREAM_CMEM)
  const size_t needed = (0 != size) ? size : devinfo->size_maxalloc;
  return (0 != devinfo->size_maxcmem && needed <= devinfo->size_maxcmem) ? EXIT_SUCCESS : EXIT_FAILURE;
#else
  LIBXS_UNUSED(size);
  return EXIT_FAILURE;
#endif
}


LIBXSTREAM_API int libxstream_opencl_use_cmem(const libxstream_opencl_device_t* devinfo)
{
  return libxstream_opencl_use_cmem_size(devinfo, 0);
}


LIBXSTREAM_API int libxstream_device_count(int* ndevices)
{
  int result;
  result = libxstream_init();
  if (EXIT_SUCCESS == result) {
    if (NULL != ndevices) {
      *ndevices = (0 < libxstream_opencl_config.ndevices ? libxstream_opencl_config.ndevices : 0);
      result = EXIT_SUCCESS;
    }
    else result = EXIT_FAILURE;
  }
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_opencl_device_id(cl_device_id device, int* device_id, int* global_id)
{
  int result = EXIT_SUCCESS, i;
  assert(libxstream_opencl_config.ndevices < LIBXSTREAM_MAXNDEVS);
  assert(NULL != device_id || NULL != global_id);
  for (i = 0; i < libxstream_opencl_config.ndevices; ++i) {
    if (device == libxstream_opencl_config.devices[i]) break;
  }
  if (i < libxstream_opencl_config.ndevices) {
    if (NULL != device_id) *device_id = i;
    if (NULL != global_id) {
      *global_id = i;
      for (++i; i < LIBXSTREAM_MAXNDEVS; ++i) {
        if (NULL != libxstream_opencl_config.devices[i]) {
          if (device == libxstream_opencl_config.devices[i]) {
            *global_id = i;
            break;
          }
        }
        else break;
      }
    }
  }
  else {
    if (NULL != device_id) *device_id = -1;
    if (NULL != global_id) *global_id = -1;
    if (NULL != device) result = EXIT_FAILURE;
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_device_vendor(cl_device_id device, const char vendor[], int use_platform_name)
{
  char buffer[LIBXSTREAM_BUFFERSIZE];
  int result = EXIT_SUCCESS;
  assert(NULL != device && NULL != vendor);
  if (0 == use_platform_name) {
    result = clGetDeviceInfo(device, CL_DEVICE_VENDOR, LIBXSTREAM_BUFFERSIZE, buffer, NULL);
  }
  else {
    cl_platform_id platform;
    result = clGetDeviceInfo(device, CL_DEVICE_PLATFORM, sizeof(cl_platform_id), &platform, NULL);
    if (EXIT_SUCCESS == result) {
      result = clGetPlatformInfo(
        platform, 1 == use_platform_name ? CL_PLATFORM_NAME : CL_PLATFORM_VENDOR, LIBXSTREAM_BUFFERSIZE, buffer, NULL);
    }
  }
  if (EXIT_SUCCESS == result) {
    result = (NULL != libxs_stristr(buffer, vendor) ? EXIT_SUCCESS : EXIT_FAILURE);
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_device_uid(cl_device_id device, const char devname[], unsigned int* uid)
{
  int result;
  if (NULL != uid) {
    if (NULL != device && EXIT_SUCCESS == libxstream_opencl_device_vendor(device, "intel", 0 /*use_platform_name*/) &&
        EXIT_SUCCESS == libxstream_opencl_device_vendor(device, "intel", 2 /*platform vendor*/))
    {
      result = clGetDeviceInfo(device, 0x4251 /*CL_DEVICE_ID_INTEL*/, sizeof(unsigned int), uid, NULL);
    }
    else result = EXIT_FAILURE;
    if (EXIT_SUCCESS != result) {
      if (NULL != devname && '\0' != *devname) {
        *uid = LIBXS_CAST_UINT(strtoul(devname, NULL, 0));
        if (0 == *uid) {
          const char *const begin = strrchr(devname, '['), *const end = strrchr(devname, ']');
          if (NULL != begin && begin < end) {
            *uid = LIBXS_CAST_UINT(strtoul(begin + 1, NULL, 0));
          }
          if (0 == *uid) {
            const size_t size = strlen(devname);
            const unsigned int hash = libxs_hash(devname, LIBXS_CAST_UINT(size), 25071975 /*seed*/);
            *uid = libxs_hash(&hash, 4 /*size*/, hash >> 16 /*seed*/) & 0xFFFF;
          }
        }
        result = EXIT_SUCCESS;
      }
      else {
        result = EXIT_FAILURE;
        *uid = 0;
      }
    }
  }
  else result = EXIT_FAILURE;
  return result;
}


LIBXSTREAM_API int libxstream_opencl_device_name(
  cl_device_id device, char name[], size_t name_maxlen, char platform[], size_t platform_maxlen, int cleanup)
{
  int result_name = 0, result_platform = 0;
  assert(NULL != name || NULL != platform);
  if (NULL == device && 0 < libxstream_opencl_config.ndevices) {
    device = libxstream_opencl_config.devices[0]; /* NULL-device refers to device 0 */
  }
  if (NULL != name && 0 != name_maxlen) {
    result_name = clGetDeviceInfo(device, CL_DEVICE_NAME, name_maxlen, name, NULL);
    if (0 != cleanup && EXIT_SUCCESS == result_name) {
      char* const part = strchr(name, ':');
      if (NULL != part) *part = '\0';
    }
  }
  if (NULL != platform && 0 != platform_maxlen) {
    cl_platform_id platform_id;
    result_platform = clGetDeviceInfo(device, CL_DEVICE_PLATFORM, sizeof(cl_platform_id), &platform_id, NULL);
    if (EXIT_SUCCESS == result_platform) {
      result_platform = clGetPlatformInfo(platform_id, CL_PLATFORM_NAME, platform_maxlen, platform, NULL);
    }
  }
  return result_name | result_platform;
}


LIBXSTREAM_API void libxstream_opencl_device_name_cleanup(char name[])
{
  char* dst = name;
  char* src = name;
  if (NULL == name) return;
  while ('\0' != *src) {
    if ('[' == *src && '0' == src[1] && 'x' == src[2]) {
      while ('\0' != *src && ']' != *src) ++src;
      if (']' == *src) ++src;
    }
    else if ('(' == *src && (('R' == src[1] && ')' == src[2]) ||
      ('T' == src[1] && 'M' == src[2] && ')' == src[3])))
    {
      src += ('T' == src[1]) ? 4 : 3;
    }
    else if ((' ' == *src || src == name) && 0 != isdigit((unsigned char)src[' ' == *src ? 1 : 0])) {
      char* p = src + (' ' == *src ? 1 : 0);
      while (0 != isdigit((unsigned char)*p)) ++p;
      if (('G' == *p || 'g' == *p) && ('B' == p[1] || 'b' == p[1]) &&
          ('\0' == p[2] || ' ' == p[2] || '-' == p[2]))
      {
        src = p + 2;
      }
      else {
        *dst++ = *src++;
      }
    }
    else if ('-' == *src && 0 != isdigit((unsigned char)src[1])) {
      char* p = src + 1;
      while (0 != isdigit((unsigned char)*p)) ++p;
      if (('G' == *p || 'g' == *p) && ('B' == p[1] || 'b' == p[1]) &&
          ('\0' == p[2] || ' ' == p[2]))
      {
        src = p + 2;
      }
      else {
        *dst++ = *src++;
      }
    }
    else {
      *dst++ = *src++;
    }
  }
  *dst = '\0';
  while (dst > name && ' ' == dst[-1]) *--dst = '\0';
  dst = name;
  src = name;
  while ('\0' != *src) {
    if (' ' == *src && ' ' == src[1]) {
      ++src;
    }
    else {
      *dst++ = *src++;
    }
  }
  *dst = '\0';
  if (' ' == *name) {
    src = name + 1;
    dst = name;
    while ('\0' != *src) *dst++ = *src++;
    *dst = '\0';
  }
}


LIBXSTREAM_API int libxstream_opencl_device_match(
  const char device[], unsigned int uid, const char* const names[], int nnames)
{
  int result = -1;
  if (NULL != device && NULL != names) {
    char devclean[LIBXSTREAM_BUFFERSIZE], clean[LIBXSTREAM_BUFFERSIZE];
    int i = 0, best_dist = 0, found = 0;
    double best = 0;
    LIBXS_SNPRINTF(devclean, sizeof(devclean), "%s", device);
    libxstream_opencl_device_name_cleanup(devclean);
    for (; i < nnames && 0 == found; ++i) {
      unsigned int id = 0;
      /* the ID identifies the device, whereas a better score from a later name would only resemble it */
      if (NULL != names[i] && 0 != uid && EXIT_SUCCESS == libxstream_opencl_device_uid(NULL /*device*/, names[i], &id) &&
          uid == id)
      {
        result = i;
        found = 1;
      }
      else if (NULL != names[i]) {
        int count = 0, n;
        LIBXS_SNPRINTF(clean, sizeof(clean), "%s", names[i]);
        libxstream_opencl_device_name_cleanup(clean);
        n = libxs_strimatch(devclean, clean, NULL, &count);
        if (0 < n && 0 < count) {
          const double score = (double)n / count;
          const int dist = libxs_strisimilar(devclean, clean, NULL, LIBXS_STRISIMILAR_DEFAULT, NULL);
          if (best < score || (best == score && dist < best_dist)) {
            result = i;
            best = score;
            best_dist = dist;
          }
        }
      }
    }
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_device_level(
  cl_device_id device, int std_clevel[2], int std_level[2], char std_flag[32], cl_device_type* type)
{
  char buffer[LIBXSTREAM_BUFFERSIZE];
  unsigned int std_clevel_uint[2] = {0}, std_level_uint[2] = {0};
  int result = EXIT_SUCCESS;
  assert(NULL != device && (NULL != std_clevel || NULL != std_level || NULL != std_flag || NULL != type));
  result = clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, LIBXSTREAM_BUFFERSIZE / 2, buffer, NULL);
  if (EXIT_SUCCESS == result && (NULL != std_clevel || NULL != std_flag)) {
    if (2 == sscanf(buffer, "OpenCL C %u.%u", std_clevel_uint, std_clevel_uint + 1)) {
      if (NULL != std_clevel) {
        std_clevel[0] = LIBXS_CAST_INT(std_clevel_uint[0]);
        std_clevel[1] = LIBXS_CAST_INT(std_clevel_uint[1]);
      }
    }
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && (NULL != std_level || NULL != std_flag)) {
    result = clGetDeviceInfo(
      device, CL_DEVICE_VERSION, LIBXSTREAM_BUFFERSIZE - LIBXSTREAM_BUFFERSIZE / 2, buffer + LIBXSTREAM_BUFFERSIZE / 2, NULL);
    if (EXIT_SUCCESS == result) {
      if (2 == sscanf(buffer + LIBXSTREAM_BUFFERSIZE / 2, "OpenCL %u.%u", std_level_uint, std_level_uint + 1)) {
        if (NULL != std_level) {
          std_level[0] = LIBXS_CAST_INT(std_level_uint[0]);
          std_level[1] = LIBXS_CAST_INT(std_level_uint[1]);
        }
      }
      else result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result && NULL != std_flag) {
    if (2 <= std_level_uint[0]) {
      const int nchar = LIBXS_SNPRINTF(std_flag, 32, "-cl-std=CL%u.0", std_level_uint[0]);
      if (0 >= nchar || 32 <= nchar) result = EXIT_FAILURE;
    }
    else if (1 <= std_level_uint[0]) {
      if (1 <= std_level_uint[1]) {
        const int nchar = LIBXS_SNPRINTF(std_flag, 32, "-cl-std=CL%u.%u", std_level_uint[0], std_level_uint[1]);
        if (0 >= nchar || 32 <= nchar) result = EXIT_FAILURE;
      }
      else if (1 <= std_clevel_uint[0]) { /* fallback */
        const int nchar = LIBXS_SNPRINTF(std_flag, 32, "-cl-std=CL%u.%u", std_clevel_uint[0], std_clevel_uint[1]);
        if (0 >= nchar || 32 <= nchar) result = EXIT_FAILURE;
      }
      else *std_flag = '\0'; /* not an error */
    }
    else *std_flag = '\0'; /* not an error */
  }
  if (EXIT_SUCCESS == result && NULL != type) {
    result = clGetDeviceInfo(device, CL_DEVICE_TYPE, sizeof(cl_device_type), type, NULL);
  }
  if (EXIT_SUCCESS != result) {
    if (NULL != std_clevel) std_clevel[0] = std_clevel[1] = 0;
    if (NULL != std_level) std_level[0] = std_level[1] = 0;
    if (NULL != std_flag) *std_flag = '\0';
    if (NULL != type) *type = 0;
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_device_ext(cl_device_id device, const char* const extnames[], int num_exts)
{
  int result = ((NULL != extnames && 0 < num_exts) ? EXIT_SUCCESS : EXIT_FAILURE);
  char extensions[LIBXSTREAM_BUFFERSIZE], buffer[LIBXSTREAM_BUFFERSIZE];
  assert(NULL != device);
  CL_CHECK(result, clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, LIBXSTREAM_BUFFERSIZE, extensions, NULL));
  if (EXIT_SUCCESS == result) {
    do {
      if (NULL != extnames[--num_exts]) {
        const char* const end = buffer + strlen(extnames[num_exts]); /* before strtok */
        char* ext;
        strncpy(buffer, extnames[num_exts], LIBXSTREAM_BUFFERSIZE - 1);
        buffer[LIBXSTREAM_BUFFERSIZE - 1] = '\0';
        ext = strtok(buffer, LIBXS_DELIMS " \t");
        for (; NULL != ext; ext = ((ext + 1) < end ? strtok((ext + 1) + strlen(ext), LIBXS_DELIMS " \t") : NULL)) {
          if (NULL == strstr(extensions, ext)) {
            result = EXIT_FAILURE;
            break;
          }
        }
      }
    } while (0 < num_exts && EXIT_SUCCESS == result);
  }
  return result;
}


#if defined(__linux__) && defined(SYS_sched_getaffinity) && defined(SYS_sched_setaffinity) && defined(_OPENMP) && \
  (201511 <= _OPENMP)
/**
 * A driver's threads inherit the CPU mask of the thread that creates the context, and
 * OpenMP binding (OMP_PROC_BIND) confines that thread to one CPU before any parallel
 * region. Every thread NVIDIA's driver starts then shares that CPU, where its locking
 * deadlocks: a blocking read-back waits for a completion the event thread cannot
 * deliver while it waits on a lock of the driver's own. So the creating thread is
 * widened to the CPUs OpenMP may use, i.e. what the process was granted, and restored
 * afterwards, which keeps both the caller's binding and a taskset's limits.
 *
 * A raw syscall and a plain mask rather than cpu_set_t: in a header-only build the
 * caller's translation unit may include the system headers without _GNU_SOURCE.
 */
# define LIBXSTREAM_AFFINITY_WORDS 64
LIBXSTREAM_API_INTERN int libxstream_opencl_affinity_widen(unsigned long /*saved*/[LIBXSTREAM_AFFINITY_WORDS]);
LIBXSTREAM_API_INTERN int libxstream_opencl_affinity_widen(unsigned long saved[LIBXSTREAM_AFFINITY_WORDS])
{
  const size_t nbits = 8 * sizeof(*saved);
  unsigned long wide[LIBXSTREAM_AFFINITY_WORDS];
  int result = 0, nsaved = 0, nwide = 0, place, i;
  memset(saved, 0, LIBXSTREAM_AFFINITY_WORDS * sizeof(*saved));
  memset(wide, 0, sizeof(wide));
  if (omp_proc_bind_false != omp_get_proc_bind()
    && 0 < syscall(SYS_sched_getaffinity, 0, LIBXSTREAM_AFFINITY_WORDS * sizeof(*saved), saved))
  {
    for (place = 0; place < omp_get_num_places(); ++place) {
      const int n = omp_get_place_num_procs(place);
      int* const ids = (0 < n ? (int*)malloc((size_t)n * sizeof(int)) : NULL);
      if (NULL != ids) {
        omp_get_place_proc_ids(place, ids);
        for (i = 0; i < n; ++i) {
          if (0 <= ids[i] && (size_t)ids[i] < LIBXSTREAM_AFFINITY_WORDS * nbits) {
            wide[(size_t)ids[i] / nbits] |= 1UL << ((size_t)ids[i] % nbits);
          }
        }
        free(ids);
      }
    }
    for (i = 0; i < (int)(LIBXSTREAM_AFFINITY_WORDS * nbits); ++i) {
      nsaved += (0 != (saved[(size_t)i / nbits] & (1UL << ((size_t)i % nbits))));
      nwide += (0 != (wide[(size_t)i / nbits] & (1UL << ((size_t)i % nbits))));
    }
    if (nsaved < nwide && 0 == syscall(SYS_sched_setaffinity, 0, sizeof(wide), wide)) {
      if (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity) {
        fprintf(stderr, "INFO ACC/OpenCL: driver threads started on %i CPUs rather than the caller's %i\n", nwide, nsaved);
      }
      result = 1;
    }
  }
  return result;
}
# define LIBXSTREAM_AFFINITY_WIDEN(SAVED) libxstream_opencl_affinity_widen(SAVED)
# define LIBXSTREAM_AFFINITY_RESTORE(SAVED) \
    LIBXS_EXPECT(0 == syscall(SYS_sched_setaffinity, 0, LIBXSTREAM_AFFINITY_WORDS * sizeof(*(SAVED)), SAVED))
#else
# define LIBXSTREAM_AFFINITY_WORDS 1
# define LIBXSTREAM_AFFINITY_WIDEN(SAVED) ((void)(SAVED), 0)
# define LIBXSTREAM_AFFINITY_RESTORE(SAVED) LIBXS_UNUSED(SAVED)
#endif


LIBXSTREAM_API int libxstream_opencl_create_context(cl_device_id active_id, cl_context* context)
{
  cl_platform_id platform = NULL;
  int result;
  assert(0 < libxstream_opencl_config.ndevices);
  assert(NULL != active_id && NULL != context);
  result = clGetDeviceInfo(active_id, CL_DEVICE_PLATFORM, sizeof(cl_platform_id), &platform, NULL);
  assert(EXIT_SUCCESS != result || NULL != platform);
  if (EXIT_SUCCESS == result) {
    void (*const notify)(
      const char*, const void*, size_t, void*) = (0 != libxstream_opencl_config.verbosity ? libxstream_opencl_notify : NULL);
    cl_context_properties properties[] = {
      CL_CONTEXT_PLATFORM, 0 /*placeholder*/, 0 /* end of properties */
    };
    cl_context ctx = NULL;
    unsigned long affinity[LIBXSTREAM_AFFINITY_WORDS];
    /* the driver starts its threads here, and they keep the mask they inherit */
    const int widened = LIBXSTREAM_AFFINITY_WIDEN(affinity);
    properties[1] = (cl_context_properties)platform;
    ctx = clCreateContext(properties, 1 /*num_devices*/, &active_id, notify, NULL /* user_data*/, &result);
    if (EXIT_SUCCESS != result && CL_INVALID_DEVICE != result) { /* retry */
      ctx = clCreateContext(NULL /*properties*/, 1 /*num_devices*/, &active_id, notify, NULL /* user_data*/, &result);
    }
    if (0 != widened) LIBXSTREAM_AFFINITY_RESTORE(affinity);
    if (EXIT_SUCCESS == result) {
      assert(NULL != ctx);
      *context = ctx;
      if (0 != libxstream_opencl_config.verbosity) {
        char buffer[LIBXSTREAM_BUFFERSIZE];
        int global_id = 0;
        if (EXIT_SUCCESS == libxstream_opencl_device_name(
                              active_id, buffer, LIBXSTREAM_BUFFERSIZE, NULL /*platform*/, 0 /*platform_maxlen*/, /*cleanup*/ 1) &&
            EXIT_SUCCESS == libxstream_opencl_device_id(active_id, NULL /*devid*/, &global_id))
        {
          const size_t size = strlen(buffer);
          unsigned int uid[] = {0, 0};
          if ((EXIT_SUCCESS == libxstream_opencl_device_uid(NULL /*device*/, buffer, uid + 1)) &&
              (EXIT_SUCCESS == libxstream_opencl_device_uid(active_id, NULL /*devname*/, uid) || 0 != uid[1]) && uid[0] != uid[1])
          {
            LIBXS_EXPECT(0 < LIBXS_SNPRINTF(buffer + size, LIBXS_MAX(0, LIBXSTREAM_BUFFERSIZE - size), " [0x%04x]",
                               0 != uid[0] ? uid[0] : uid[1]));
          }
          fprintf(stderr, "INFO ACC/OpenCL: ndevices=%i device%i=\"%s\" context=%p pid=%u nthreads=%i\n",
            libxstream_opencl_config.ndevices, global_id, buffer, (void*)ctx, libxs_pid(), libxstream_opencl_config.nthreads);
        }
      }
    }
    else {
      if (EXIT_SUCCESS == libxstream_opencl_device_vendor(active_id, "nvidia", 0 /*use_platform_name*/)) {
        if (CL_INVALID_DEVICE == result) {
          fprintf(stderr, "WARN ACC/OpenCL: if MPI-ranks target the same device in exclusive mode,\n"
                          "                    SMI must be used to enable sharing the device.\n");
        }
        else if (-9999 == result) { /* an MPS client fails here rather than at enumeration */
          fprintf(stderr, "WARN ACC/OpenCL: if MPS is active, OpenCL cannot create a context,\n"
                          "                    stop the MPS daemon or unset CUDA_MPS_PIPE_DIRECTORY.\n");
        }
      }
      *context = NULL;
    }
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_set_active_device(libxs_lock_t* lock, int device_id)
{
  libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = EXIT_SUCCESS;
  assert(libxstream_opencl_config.ndevices < LIBXSTREAM_MAXNDEVS);
  if (0 <= device_id && device_id < libxstream_opencl_config.ndevices) {
    /* accessing devices is thread-safe (array is fixed after initialization) */
    const cl_device_id active_id = libxstream_opencl_config.devices[device_id];
    if (NULL != active_id) {
      cl_context context = NULL;
      if (NULL != lock) LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, lock);
      context = devinfo->context;
      if (NULL != context) {
        if (device_id != libxstream_opencl_config.device_id) {
          const cl_device_id context_id = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
          assert(NULL != context_id);
#if defined(CL_VERSION_1_2)
          LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseDevice(context_id));
#endif
          if (NULL != devinfo->memptr_kernel) {
            LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseKernel(devinfo->memptr_kernel));
            devinfo->memptr_kernel = NULL;
            devinfo->memptr_context = NULL;
          }
          libxstream_mem_host_pin_release(); /* registered again for the next device */
          result = clReleaseContext(context);
          if (EXIT_SUCCESS == result) devinfo->context = NULL;
          context = NULL;
        }
      }
      if (EXIT_SUCCESS == result && (NULL == devinfo->context || device_id != libxstream_opencl_config.device_id)) {
        result = libxstream_opencl_create_context(active_id, &context);
        assert(NULL != context || EXIT_SUCCESS != result);
      }
      /* update/cache device-specific information */
      if (EXIT_SUCCESS == result && (NULL == devinfo->context || device_id != libxstream_opencl_config.device_id)) {
        if (NULL != devinfo->stream.queue) { /* release private stream */
          LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseCommandQueue(devinfo->stream.queue));
        }
        memset(devinfo, 0, sizeof(*devinfo));
        result = libxstream_opencl_device_level(
          active_id, devinfo->std_clevel, devinfo->std_level, devinfo->std_flag, &devinfo->type);
        if (EXIT_SUCCESS == result) {
          char devname[LIBXSTREAM_BUFFERSIZE] = "";
          const char* const sgexts[] = {
            "cl_khr_subgroups", "cl_intel_required_subgroup_size",
            "cl_intel_subgroups", "cl_intel_subgroups_long",
          };
          size_t sgsizes[16], nbytes = 0, i;
          LIBXSTREAM_STREAM_PROPERTIES_TYPE properties[4] = {
            CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0 /* terminator */
          };
          /* PoCL reports the vendor of the CPU it runs on, hence the platform must be Intel's as well */
          devinfo->intel = (EXIT_SUCCESS == libxstream_opencl_device_vendor(active_id, "intel", 0 /*use_platform_name*/) &&
                            EXIT_SUCCESS == libxstream_opencl_device_vendor(active_id, "intel", 2 /*platform vendor*/));
          if (0 != devinfo->intel) { /* intel: 1=GPU, 2=GPU with XMX (DPAS + 2D block I/O) */
            const char* const xmx_exts[] = {
              "cl_intel_subgroup_matrix_multiply_accumulate", "cl_intel_subgroup_2d_block_io"
            };
            if (EXIT_SUCCESS == libxstream_opencl_device_ext(active_id, xmx_exts, 2)) {
              devinfo->intel = 2;
            }
          }
          { const char* const env_intel = getenv("LIBXSTREAM_INTEL");
            if (NULL != env_intel) devinfo->intel = atoi(env_intel);
          }
          devinfo->nv = (EXIT_SUCCESS == libxstream_opencl_device_vendor(active_id, "nvidia", 0 /*use_platform_name*/));
          /* nv: 1=generic, 2=SM>=7.5 (dp4a/mma.m8n8k16), 3=SM>=8.0 (mma.m16n8k32), 4=SM>=9.0 (TMA/wgmma), 5=SM 10.x-11.x
           * (tcgen05), 6=as 5 with bf16 instead of int8 (int8 slower: by LIBXSTREAM_NV or a caller's probe) */
          if (0 != devinfo->nv) {
            cl_uint sm_major = 0, sm_minor = 0;
            if (EXIT_SUCCESS == clGetDeviceInfo(active_id, 0x4000 /*CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV*/, sizeof(cl_uint),
                                  &sm_major, NULL) &&
                EXIT_SUCCESS == clGetDeviceInfo(active_id, 0x4001 /*CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV*/, sizeof(cl_uint),
                                  &sm_minor, NULL))
            {
              const int sm = (int)(sm_major * 10 + sm_minor);
              if (100 <= sm && 120 > sm) devinfo->nv = 5;
              else if (90 <= sm) devinfo->nv = 4;
              else if (80 <= sm) devinfo->nv = 3;
              else if (75 <= sm) devinfo->nv = 2;
            }
          }
          { const char* const env_nv = getenv("LIBXSTREAM_NV");
            if (NULL != env_nv) devinfo->nv = atoi(env_nv);
          }
          if (EXIT_SUCCESS != libxstream_opencl_device_name(active_id, devname, LIBXSTREAM_BUFFERSIZE, NULL /*platform*/,
                                0 /*platform_maxlen*/, /*cleanup*/ 1) ||
              EXIT_SUCCESS != libxstream_opencl_device_uid(active_id, devname, &devinfo->uid))
          {
            devinfo->uid = (cl_uint)-1;
          }
          /* what an AMD device's compiler accepts is test-compiled (libxstream_opencl_atomics_probe), not told by its name */
          if (EXIT_SUCCESS == libxstream_opencl_device_vendor(active_id, "amd", 0 /*use_platform_name*/) ||
              EXIT_SUCCESS == libxstream_opencl_device_vendor(active_id, "amd", 1 /*use_platform_name*/))
          { /* amd: 1=generic, 2/3=CDNA3/4 (MFMA int8), 4/5=RDNA3/4 (WMMA int8): by LIBXSTREAM_AMD or a caller's probe */
            const char* const env_amd = getenv("LIBXSTREAM_AMD");
            devinfo->amd = (NULL != env_amd) ? atoi(env_amd) : 1;
          }
          libxstream_opencl_config.atomics_probe[0] = libxstream_opencl_config.atomics_probe[1] = 0;
          if (EXIT_SUCCESS !=
              clGetDeviceInfo(active_id, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(cl_bool) /*cl_int*/, &devinfo->unified, NULL))
          {
            devinfo->unified = CL_FALSE;
          }
          devinfo->pageable = -2; /* asked on first use: it may load a vendor runtime */
          if (EXIT_SUCCESS !=
              clGetDeviceInfo(active_id, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(cl_ulong), &devinfo->size_maxalloc, NULL))
          {
            devinfo->size_maxalloc = 0;
          }
          if (EXIT_SUCCESS !=
              clGetDeviceInfo(active_id, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, sizeof(cl_ulong), &devinfo->size_maxcmem, NULL))
          {
            devinfo->size_maxcmem = 0;
          }
          if (EXIT_SUCCESS != clGetDeviceInfo(active_id, CL_DEVICE_PROFILING_TIMER_RESOLUTION, sizeof(size_t),
                                &devinfo->timer_ns, NULL))
          {
            devinfo->timer_ns = 0; /* unknown: no sample is rejected */
          }
          if (EXIT_SUCCESS != clGetDeviceInfo(active_id, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), devinfo->wgsize, NULL)) {
            devinfo->wgsize[0] = 1;
          }
          if (EXIT_SUCCESS != clGetDeviceInfo(active_id, 4199 /*CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_MULTIPLE*/, sizeof(size_t),
                                devinfo->wgsize + 1, NULL)) /* CL_VERSION_3_0 */
          {
            devinfo->wgsize[1] = 1;
          }
          assert(0 == devinfo->wgsize[2]);
          if (EXIT_SUCCESS == libxstream_opencl_device_ext(active_id, sgexts, 1) && 1 < devinfo->wgsize[1]) {
            if (0 != devinfo->intel &&
                EXIT_SUCCESS == libxstream_opencl_device_ext(active_id, sgexts + 1, 1) &&
                EXIT_SUCCESS ==
                  clGetDeviceInfo(active_id, 0x4108 /*CL_DEVICE_SUB_GROUP_SIZES_INTEL*/, sizeof(sgsizes), sgsizes, &nbytes))
            {
              for (i = 0; (i * sizeof(size_t)) < nbytes; ++i) {
                const size_t sgsize = sgsizes[i];
                if (devinfo->wgsize[2] < sgsize && (0 == (sgsize % devinfo->wgsize[1]) || 0 == (devinfo->wgsize[1] % sgsize))) {
                  if (devinfo->wgsize[1] < sgsize) devinfo->wgsize[1] = sgsize;
                  devinfo->wgsize[2] = sgsize;
                }
              }
            }
            else devinfo->wgsize[2] = devinfo->wgsize[1]; /* KHR-only */
          }
          if (0 != devinfo->intel) {
            const char* const env_biggrf = getenv("LIBXSTREAM_BIGGRF");
            devinfo->biggrf = (NULL != env_biggrf && 0 != atoi(env_biggrf));
          }
          /**
           * LIBXSTREAM_USM levels:
           *   not set: level 1 on an Intel discrete GPU unless Intel MPI runs
           *            without its offload support, else as level 2
           *   0: disable all USM, force clCreateBuffer path
           *   1: Intel USM ext
           *   2: OpenCL 2.0 SVM coarse-grain only (skip Intel ext)
           *   3: OpenCL 2.0 SVM with device-reported caps (skip Intel ext)
           *
           * Level 1 transfers asynchronously from pinned host memory. Intel MPI was
           * the reason to keep it opt-in, hence the default follows I_MPI_OFFLOAD
           * (see libxstream_opencl_init). Level 3 is opt-in: it takes whatever the
           * driver reports, which can reach fine-grain system allocations.
           */
          {
            const char* const env_usm = getenv("LIBXSTREAM_USM");
            const int cfg_usm = (0 != internal_libxstream_init_cfg_valid ? internal_libxstream_init_cfg.usm : -1);
#if (0 != LIBXSTREAM_USM)
            /**
             * WA-16 disables USM on unified-memory Intel GPUs, where some stacks are
             * not correct with SVM. It supplies the default level only, so an explicit
             * request still wins. Restricted to a GPU: a CPU device reports unified
             * memory as well but is correct. Transfers stay asynchronous: buffers
             * are correct asynchronously on such a GPU.
             */
# if (1 >= LIBXSTREAM_USM)
            /* Intel USM on an Intel discrete GPU, unless Intel MPI could not exchange its host memory */
            const int usm_intel = (CL_DEVICE_TYPE_GPU == devinfo->type && 0 != devinfo->intel && 0 == devinfo->unified &&
                                   0 != libxstream_mpi_usm_host());
# else
            const int usm_intel = 0;
# endif
            const int usm_default = (LIBXSTREAM_WA_UNIFIED(devinfo) ? 0 : (0 != usm_intel ? 1 : -1 /*as level 2*/));
#else
            const int usm_default = -1;
#endif
            const int usm_level = (0 <= cfg_usm) ? cfg_usm : (NULL != env_usm ? atoi(env_usm) : usm_default);
#if (0 != LIBXSTREAM_USM)
            /* the only symptom is a different transfer path, hence worth stating */
            if (0 == usm_default && NULL == env_usm && 0 > cfg_usm &&
                (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity))
            {
              fprintf(stderr, "WARN ACC/OpenCL: USM disabled on unified memory (LIBXSTREAM_WA=%i).\n",
                libxstream_opencl_config.wa);
            }
#endif
#if defined(LIBXSTREAM_XHINTS) && (1 >= LIBXSTREAM_USM)
            /* Intel USM extensions: level 1, explicit or by default */
            if (1 == usm_level && 2 <= *devinfo->std_level && 0 != devinfo->intel &&
                (0 == devinfo->unified || NULL != (LIBXSTREAM_XHINTS)))
            {
              cl_platform_id platform = NULL;
              cl_bitfield bitfield = 0;
              if (EXIT_SUCCESS == clGetDeviceInfo(active_id, CL_DEVICE_PLATFORM, sizeof(cl_platform_id), &platform, NULL) &&
                  EXIT_SUCCESS == libxstream_opencl_device_vendor(active_id, "intel", 2 /*platform vendor*/) &&
                  EXIT_SUCCESS == clGetDeviceInfo(active_id, 0x4191 /*CL_DEVICE_DEVICE_MEM_CAPABILITIES_INTEL*/, sizeof(cl_bitfield),
                                    &bitfield, NULL) &&
                  0 != bitfield)
              {
                void* ptr[8] = {NULL};
                int ii = 0, n = 0;
                ptr[0] = clGetExtensionFunctionAddressForPlatform(platform, "clSetKernelArgMemPointerINTEL");
                ptr[1] = clGetExtensionFunctionAddressForPlatform(platform, "clEnqueueMemFillINTEL");
                ptr[2] = clGetExtensionFunctionAddressForPlatform(platform, "clEnqueueMemcpyINTEL");
                ptr[3] = clGetExtensionFunctionAddressForPlatform(platform, "clDeviceMemAllocINTEL");
                ptr[4] = clGetExtensionFunctionAddressForPlatform(platform, "clSharedMemAllocINTEL");
                ptr[5] = clGetExtensionFunctionAddressForPlatform(platform, "clHostMemAllocINTEL");
                ptr[6] = clGetExtensionFunctionAddressForPlatform(platform, "clMemFreeINTEL");
                for (; ii < (int)(sizeof(ptr) / sizeof(*ptr)); ++ii) {
                  if (NULL != ptr[ii]) ++n;
                }
                if (7 == n) {
                  LIBXS_ASSIGN(&devinfo->clSetKernelArgMemPointerINTEL, ptr + 0);
                  LIBXS_ASSIGN(&devinfo->clEnqueueMemFillINTEL, ptr + 1);
                  LIBXS_ASSIGN(&devinfo->clEnqueueMemcpyINTEL, ptr + 2);
                  LIBXS_ASSIGN(&devinfo->clDeviceMemAllocINTEL, ptr + 3);
                  LIBXS_ASSIGN(&devinfo->clSharedMemAllocINTEL, ptr + 4);
                  LIBXS_ASSIGN(&devinfo->clHostMemAllocINTEL, ptr + 5);
                  LIBXS_ASSIGN(&devinfo->clMemFreeINTEL, ptr + 6);
                }
                else if (0 != n) {
                  fprintf(stderr, "WARN ACC/OpenCL: inconsistent state discovered!\n");
                }
              }
            }
#endif
#if (0 != LIBXSTREAM_USM)
            /**
             * Only level 3 keeps the reported capabilities; everything else is held to
             * coarse-grain, so a driver advertising fine-grain system allocations does
             * not silently widen what the default relies on.
             */
            if (0 > usm_level || 2 <= usm_level || (1 == usm_level && NULL == devinfo->clMemFreeINTEL)) {
              cl_device_svm_capabilities svmcaps = 0;
              cl_int query_result = EXIT_SUCCESS;
              /**
               * Not queried on NVIDIA by default (vendor workaround), but an explicit
               * level is honoured. The capability is real and correct, merely slower
               * than the default. Nor on AMD: a declared host range transfers without
               * locking per copy only between buffers (libxstream_mem_host_pin).
               */
              if ((0 == devinfo->nv && 0 == devinfo->amd) || 0 < usm_level) {
                query_result = clGetDeviceInfo(active_id, CL_DEVICE_SVM_CAPABILITIES, sizeof(cl_device_svm_capabilities), &svmcaps, NULL);
                assert(EXIT_SUCCESS == query_result || 0 == svmcaps);
                if (EXIT_SUCCESS != query_result && 0 <= usm_level) result = query_result;
              }
              if (EXIT_SUCCESS == query_result && 3 != usm_level) { /* coarse-grain only */
                svmcaps &= CL_DEVICE_SVM_COARSE_GRAIN_BUFFER;
              }
              if (EXIT_SUCCESS == query_result) devinfo->usm = (cl_int)svmcaps;
            }
#endif
#if (0 != LIBXSTREAM_USM)
            /**
             * Only an unsatisfied explicit request warrants a warning: level 1 asked
             * for the asynchronous path and did not get it, and the symptom is merely
             * a slower run. A default that cannot be met (e.g., under MPS) falls back
             * quietly.
             */
            if (1 == usm_level && NULL == devinfo->clMemFreeINTEL && (0 <= cfg_usm || NULL != env_usm) &&
                (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity))
            {
              fprintf(stderr, "WARN ACC/OpenCL: no Intel USM extensions, falling back to SVM.\n");
            }
#endif
          }
#if defined(LIBXSTREAM_CMDAGR)
          if (0 != devinfo->intel) { /* device vendor (above) can now be used */
            int result_cmdagr = EXIT_SUCCESS;
            const cl_command_queue q = LIBXSTREAM_CREATE_COMMAND_QUEUE(context, active_id, properties, &result_cmdagr);
            if (EXIT_SUCCESS == result_cmdagr) {
              assert(NULL != q);
              clReleaseCommandQueue(q);
            }
          }
#endif
          /* timestamps as for any stream (libxstream_stream_create): work may run on the internal one */
          properties[1] = ((0 != libxstream_opencl_config.profile || 0 != libxstream_opencl_config.profile_mem)
                             ? CL_QUEUE_PROFILING_ENABLE
                             : 0);
          if (EXIT_SUCCESS == result) {
            devinfo->stream.queue = LIBXSTREAM_CREATE_COMMAND_QUEUE(context, active_id, properties, &result);
          }
        }
        if (EXIT_SUCCESS == result) {
          if (NULL == devinfo->context || device_id != libxstream_opencl_config.device_id) {
            libxstream_opencl_config.device_id = device_id;
            devinfo->context = context;
          }
        }
        else memset(devinfo, 0, sizeof(*devinfo));
      }
      if (NULL != lock) LIBXS_LOCK_RELEASE(LIBXS_LOCK, lock);
    }
    else result = EXIT_FAILURE;
  }
  else result = EXIT_FAILURE;
  /* ranges declared before this device existed can be pinned now */
  if (EXIT_SUCCESS == result && 0 != libxstream_opencl_config.npins) {
    libxstream_mem_host_pin_apply();
  }
  assert(EXIT_SUCCESS == result || NULL == devinfo->context);
  return result;
}


LIBXSTREAM_API int libxstream_device_set_active(int device_id)
{
  int result = EXIT_SUCCESS;
  if (0 <= device_id) {
    if (0 == libxstream_opencl_config.ndevices) { /* not initialized */
      result = libxstream_init();
    }
  }
  else result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result) {
    if (device_id < libxstream_opencl_config.ndevices) {
#if defined(LIBXSTREAM_CACHE_DID)
      if (internal_libxstream_opencl_active_id != (device_id + 1))
#endif
      {
        result = libxstream_opencl_set_active_device(libxstream_opencl_config.lock_main, device_id);
#if defined(LIBXSTREAM_CACHE_DID)
        if (EXIT_SUCCESS == result) internal_libxstream_opencl_active_id = device_id + 1;
#endif
      }
    }
    else result = EXIT_FAILURE;
  }
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_opencl_fallback(const char origin[], const char what[])
{
  const int result = (0 != libxstream_opencl_config.fallback ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS != result) { /* printed at any verbosity: the refusal is what was asked for */
    fprintf(stderr, "ERROR %s: no fallback to %s (LIBXSTREAM_FALLBACK=0)\n", NULL != origin ? origin : "ACC/OpenCL",
      NULL != what ? what : "another path");
  }
  return result;
}


/* Whether the active device's compiler accepts an FP-atomic expression: built, not run, once per precision. */
LIBXSTREAM_API_INTERN int libxstream_opencl_atomics_probe(
  cl_device_id device_id, libxstream_opencl_atomic_fp_t kind, const char expr[]);
LIBXSTREAM_API_INTERN int libxstream_opencl_atomics_probe(
  cl_device_id device_id, libxstream_opencl_atomic_fp_t kind, const char expr[])
{
  cl_int* const probe = &libxstream_opencl_config.atomics_probe[libxstream_opencl_atomic_fp_64 == kind ? 1 : 0];
  int state = LIBXS_ATOMIC_LOAD(probe, LIBXS_ATOMIC_RELAXED);
  assert(NULL != expr);
  if (0 == state) { /* concurrent probes give the same answer */
    static const char source[] = "#if defined(cl_khr_fp64)\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#endif\n"
                                 "kernel void libxstream_atomics_probe(global T* a) { ATOMIC_ADD_GLOBAL(a, (T)1); }\n";
    const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
    const char* lines = source; /* not const: clCreateProgramWithSource takes const char** */
    cl_program program = NULL;
    cl_int result = EXIT_FAILURE;
    char options[LIBXSTREAM_BUFFERSIZE];
    state = 1; /* rejected unless built */
    if (NULL != devinfo->context && 0 < LIBXS_SNPRINTF(options, sizeof(options), "%s -DT=%s -DATOMIC_ADD_GLOBAL(A,B)=%s",
                                          devinfo->std_flag, libxstream_opencl_atomic_fp_64 == kind ? "double" : "float", expr))
    {
      program = clCreateProgramWithSource(devinfo->context, 1 /*nlines*/, &lines, NULL, &result);
    }
    if (EXIT_SUCCESS == result && NULL != program) {
      if (CL_SUCCESS == clBuildProgram(program, 1 /*num_devices*/, &device_id, options, NULL /*callback*/, NULL /*user_data*/)) {
        state = 2;
      }
    }
    if (NULL != program) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseProgram(program));
    LIBXS_ATOMIC_STORE(probe, state, LIBXS_ATOMIC_RELAXED);
    if (0 != libxstream_opencl_config.verbosity) {
      fprintf(stderr, "INFO ACC/OpenCL: %s %s\n", expr, 2 == state ? "accepted" : "not accepted - emulated (cmpxchg)");
    }
  }
  return (2 == state ? EXIT_SUCCESS : EXIT_FAILURE);
}


LIBXSTREAM_API int libxstream_opencl_flags_atomics(const libxstream_opencl_device_t* devinfo, libxstream_opencl_atomic_fp_t kind,
  const char* exts[], size_t* exts_maxlen, char flags[], size_t flags_maxlen)
{
  size_t ext1, ext2;
  int result = 0;
  for (ext1 = 0; ext1 < (NULL != exts_maxlen ? *exts_maxlen : 0); ++ext1) {
    if (NULL == exts[ext1] || '\0' == *exts[ext1]) break;
  }
  for (ext2 = ext1 + 1; ext2 < (NULL != exts_maxlen ? *exts_maxlen : 0); ++ext2) {
    if (NULL == exts[ext2] || '\0' == *exts[ext2]) break;
  }
  if (NULL != devinfo && NULL != exts_maxlen && ext2 < *exts_maxlen) {
    const cl_device_id device_id = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
    const char* atomic_type = "";
    switch (kind) {
      case libxstream_opencl_atomic_fp_64: {
        exts[ext1] = "cl_khr_fp64 cl_khr_int64_base_atomics cl_khr_int64_extended_atomics";
        if (2 <= *devinfo->std_level && EXIT_SUCCESS == libxstream_opencl_device_ext(device_id, exts, ext2)) {
          atomic_type = "-DTA=long -DTA2=atomic_long -DTF=atomic_double";
        }
        else {
          exts[ext1] = "cl_khr_fp64 cl_khr_int64_base_atomics";
          if (EXIT_SUCCESS == libxstream_opencl_device_ext(device_id, exts, ext2)) {
            atomic_type = "-DTA=long";
          }
          else { /* fallback */
            exts[ext1] = "cl_khr_fp64 cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics";
            if (2 <= *devinfo->std_level && EXIT_SUCCESS == libxstream_opencl_device_ext(device_id, exts, ext2)) {
              atomic_type = "-DATOMIC32_ADD64 -DTA=int -DTA2=atomic_int -DTF=atomic_double";
            }
            else {
              exts[ext1] = "cl_khr_fp64 cl_khr_global_int32_base_atomics";
              if (EXIT_SUCCESS == libxstream_opencl_device_ext(device_id, exts, ext2)) {
                atomic_type = "-DATOMIC32_ADD64 -DTA=int";
              }
              else kind = libxstream_opencl_atomic_fp_no;
            }
          }
        }
      } break;
      case libxstream_opencl_atomic_fp_32: {
        exts[ext1] = "cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics";
        if (2 <= *devinfo->std_level && EXIT_SUCCESS == libxstream_opencl_device_ext(device_id, exts, ext2)) {
          exts[ext2] = "cl_khr_int64_base_atomics cl_khr_int64_extended_atomics";
          atomic_type = "-DTA=int -DTA2=atomic_int -DTF=atomic_float";
        }
        else {
          exts[ext1] = "cl_khr_global_int32_base_atomics";
          if (EXIT_SUCCESS == libxstream_opencl_device_ext(device_id, exts, ext2)) {
            exts[ext2] = "cl_khr_int64_base_atomics";
            atomic_type = "-DTA=int";
          }
          else kind = libxstream_opencl_atomic_fp_no;
        }
      } break;
      default: assert(libxstream_opencl_atomic_fp_no == kind);
    }
    if (libxstream_opencl_atomic_fp_no != kind) {
      const char *barrier_expr = NULL, *atomic_exp = NULL, *atomic_ops = "";
      const char* const env_barrier = getenv("LIBXSTREAM_BARRIER");
      const char* const env_atomics = getenv("LIBXSTREAM_ATOMICS");
      if (NULL == env_barrier || '0' != *env_barrier) {
        barrier_expr = ((2 <= *devinfo->std_level && (0 == devinfo->intel || (CL_DEVICE_TYPE_CPU != devinfo->type)))
                          ? "-D\"BARRIER(A)=work_group_barrier(A,memory_scope_work_group)\""
                          : "-D\"BARRIER(A)=barrier(A)\"");
      }
      else barrier_expr = ""; /* no barrier */
      assert(NULL != barrier_expr);
      if (NULL == env_atomics || '0' != *env_atomics) {
        /* can signal/force atomics without confirmation */
        const int force_atomics = ((NULL == env_atomics || '\0' == *env_atomics) ? 0 : atoi(env_atomics));
        if (NULL == env_atomics || '\0' == *env_atomics || 0 != force_atomics) {
          cl_bitfield fp_atomics = 0;
          if (EXIT_SUCCESS == clGetDeviceInfo(device_id, (cl_device_info)(libxstream_opencl_atomic_fp_64 == kind ? 0x4232 : 0x4231),
                                sizeof(cl_bitfield), &fp_atomics, NULL) &&
              0 != (/*add*/ (1 << 1) & fp_atomics))
          {
            exts[ext2] = "cl_ext_float_atomics";
#if 1 /* enabling this permitted extension in source code causes compiler warning */
            *exts_maxlen = ext2; /* quietly report extension by reducing exts_maxlen */
#endif
            atomic_exp = (libxstream_opencl_atomic_fp_64 == kind ? "atomic_fetch_add_explicit((GLOBAL_VOLATILE(atomic_double)*)A,B,"
                                                                   "memory_order_relaxed,ATOMIC_SCOPE)"
                                                                 : "atomic_fetch_add_explicit((GLOBAL_VOLATILE(atomic_float)*)A,B,"
                                                                   "memory_order_relaxed,ATOMIC_SCOPE)");
          }
          else if (0 != force_atomics || (0 != devinfo->intel && ((0x4905 != devinfo->uid && 0 == devinfo->unified)))) {
            if ((((0 != force_atomics || (0 != devinfo->intel && ((0x0bd0 <= devinfo->uid && 0x0bdb >= devinfo->uid) ||
                                                                   libxstream_opencl_atomic_fp_32 == kind))))))
            {
              if (0 == force_atomics && (0 == devinfo->intel || 0x0bd0 > devinfo->uid || 0x0bdb < devinfo->uid)) {
                exts[ext2] = "cl_intel_global_float_atomics";
                atomic_ops = "-Dcl_intel_global_float_atomics";
              }
              else {
                atomic_ops = ((2 > *devinfo->std_level && 2 > force_atomics)
                                ? "-DATOMIC_PROTOTYPES=1"
                                : (3 > force_atomics ? "-DATOMIC_PROTOTYPES=2" : "-DATOMIC_PROTOTYPES=3"));
              }
              atomic_exp = ((2 > *devinfo->std_level && 2 > force_atomics) ? "atomic_add(A,B)"
                                                                           : "atomic_fetch_add_explicit((GLOBAL_VOLATILE(TF)*)A,B,"
                                                                             "memory_order_relaxed,ATOMIC_SCOPE)");
            }
            else {
              atomic_exp = "atomic_add_global_cmpxchg(A,B)";
              atomic_ops = "-DCMPXCHG=atom_cmpxchg";
            }
          }
          else if (0 == devinfo->nv) {
            const char* const amdgcn = (libxstream_opencl_atomic_fp_64 == kind
                                          ? "__builtin_amdgcn_global_atomic_fadd_f64(A,B,__ATOMIC_RELAXED,__OPENCL_MEMORY_SCOPE_WORK_GROUP)"
                                          : "__builtin_amdgcn_global_atomic_fadd_f32(A,B,__ATOMIC_RELAXED,__OPENCL_MEMORY_SCOPE_WORK_GROUP)");
            if (0 != devinfo->amd && EXIT_SUCCESS == libxstream_opencl_atomics_probe(device_id, kind, amdgcn)) {
              atomic_exp = amdgcn;
            }
            else { /* detection, not a failure: LIBXSTREAM_FALLBACK does not apply */
              atomic_ops = (libxstream_opencl_atomic_fp_32 == kind ? "-DCMPXCHG=atomic_cmpxchg" : "-DCMPXCHG=atom_cmpxchg");
              atomic_exp = "atomic_add_global_cmpxchg(A,B)";
              exts[ext2] = NULL;
            }
          }
          else { /* xchg */
            assert(NULL != atomic_ops && '\0' == *atomic_ops);
            atomic_exp = "atomic_add_global_xchg(A,B)";
          }
        }
        else if (NULL != libxs_stristr(env_atomics, "cmpxchg")) {
          atomic_ops = (libxstream_opencl_atomic_fp_32 == kind ? "-DCMPXCHG=atomic_cmpxchg" : "-DCMPXCHG=atom_cmpxchg");
          atomic_exp = "atomic_add_global_cmpxchg(A,B)";
          exts[ext2] = NULL;
        }
        else { /* xchg */
          atomic_exp = "atomic_add_global_xchg(A,B)";
          atomic_ops = (libxstream_opencl_atomic_fp_32 == kind ? "-DXCHG=atomic_xchg" : "-DXCHG=atom_xchg");
        }
      }
      else { /* unsynchronized */
        atomic_exp = "*(A)+=(B)"; /* non-atomic update */
      }
      assert(NULL != atomic_exp);
      /* compose build parameters and flags */
      result = LIBXS_SNPRINTF(flags, flags_maxlen, " -DTAN=%i %s %s -D\"ATOMIC_ADD_GLOBAL(A,B)=%s\" -DATOMIC_SCOPE=%s %s", kind,
        atomic_type, atomic_ops, atomic_exp,
        /* GPUs keep the scope they were tuned with (see libxstream_atomics.h) */
        CL_DEVICE_TYPE_GPU == devinfo->type ? "memory_scope_work_group" : "memory_scope_device", barrier_expr);
    }
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_defines(const char defines[], char buffer[], size_t buffer_size, int cleanup)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = 0;
  if (NULL != buffer) {
    /* no context is the deviceless dump: the caller states the level in defines */
    if (NULL != devinfo->context) {
      const int std_clevel = 100 * devinfo->std_clevel[0] + 10 * devinfo->std_clevel[1];
      const int std_level = 100 * devinfo->std_level[0] + 10 * devinfo->std_level[1];
      result = LIBXS_SNPRINTF(buffer, buffer_size, " -DLIBXSTREAM_OCLVER=%u -DLIBXSTREAM_OCLVER_C=%u%s", std_level,
        std_clevel, 0 == libxstream_opencl_config.debug ? " -DNDEBUG" : "");
    }
    else {
      buffer[0] = '\0';
      result = 0;
    }
    if (0 <= result && LIBXS_CAST_INT(buffer_size) > result) {
      const int n = LIBXS_SNPRINTF(buffer + result, buffer_size - result,
        (0 != result && ' ' != buffer[result - 1]) ? " %s" : "%s", NULL != defines ? defines : "");
      if (0 <= n) {
        if (LIBXS_CAST_INT(buffer_size) > (result += n) && 0 != cleanup) {
          char* replace = strpbrk(buffer + result - n, "\""); /* more portable (system/cpp needs quotes to protect braces) */
          for (; NULL != replace; replace = strpbrk(replace + 1, "\"")) *replace = ' ';
        }
      }
      else result = -1;
    }
  }
  else result = -1;
  return result;
}


LIBXSTREAM_API int libxstream_opencl_kernel_flags(const char build_params[], const char build_options[], const char try_options[],
  cl_program program, char buffer[], size_t buffer_size)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = EXIT_SUCCESS, nchar = 0;
  assert(NULL != program && (NULL != buffer || 0 == buffer_size));
  nchar = libxstream_opencl_defines(build_params, buffer, buffer_size, 1 /*cleanup*/);
  if (0 <= nchar && LIBXS_CAST_INT(buffer_size) > nchar) {
    const int debug = (0 != libxstream_opencl_config.debug && 0 != devinfo->intel && CL_DEVICE_TYPE_CPU != devinfo->type);
    int n = LIBXS_SNPRINTF(buffer + nchar, buffer_size - nchar, " %s%s %s%s", 0 == debug ? "" : "-gline-tables-only ",
      devinfo->std_flag, NULL != build_options ? build_options : "", 0 != devinfo->biggrf ? " -cl-intel-256-GRF-per-thread" : "");
    if (0 <= n) {
      nchar += n;
      if (NULL != try_options && '\0' != *try_options) { /* length is not reported in result */
        n = LIBXS_SNPRINTF(buffer + nchar, buffer_size - nchar, " %s", try_options);
        if (0 > n || LIBXS_CAST_INT(buffer_size) <= (nchar + n)) buffer[nchar] = '\0';
      }
    }
    else nchar = n;
  }
  if (0 <= nchar && LIBXS_CAST_INT(buffer_size) > nchar) { /* check if internal flags apply */
    const cl_device_id device_id = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
    result = clBuildProgram(program, 1 /*num_devices*/, &device_id, buffer, NULL /*callback*/, NULL /*user_data*/);
    if (EXIT_SUCCESS != result) { /* failed to apply internal flags */
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseProgram(program)); /* avoid unclean state */
      buffer[nchar] = '\0'; /* remove internal flags */
    }
  }
  else result = EXIT_FAILURE;
  return result;
}


LIBXSTREAM_API int libxstream_opencl_program_binary(cl_program program, char** binary, size_t* size)
{
  int result = (NULL != program && NULL != binary && NULL != size) ? EXIT_SUCCESS : EXIT_FAILURE;
  size_t nbytes = 0;
  char* data = NULL;
  if (EXIT_SUCCESS == result) {
    result = clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(size_t), &nbytes, NULL);
    if (EXIT_SUCCESS == result && 0 == nbytes) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    data = (char*)libxs_malloc(NULL, nbytes + 1 /*terminator*/, 0 /*auto-align*/);
    result = (NULL != data) ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    result = clGetProgramInfo(program, CL_PROGRAM_BINARIES, sizeof(char*), &data, NULL);
  }
  if (EXIT_SUCCESS == result) {
    data[nbytes] = '\0'; /* text representations (NVIDIA emits PTX) stay usable as C strings */
    *binary = data;
    *size = nbytes;
  }
  else if (NULL != data) {
    libxs_free(data);
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_retarget_ptx(const char text[], size_t size,
  int maxnreg, const char entry[], char** result_text, size_t* result_size)
{
  static const char needle[] = ".target sm_";
  const char* const target = (NULL != text && NULL != result_text) ? strstr(text, needle) : NULL;
  int result = EXIT_FAILURE;
  if (NULL != target) {
    const char* digit = target + sizeof(needle) - 1;
    while ('0' <= *digit && '9' >= *digit) ++digit;
    /* only rewrite a plain numeric target, never an already accelerated one */
    if (digit > target + sizeof(needle) - 1 && 'a' != *digit) {
      char directive[32];
      size_t ndirective = 0;
      if (0 < maxnreg) {
        /* Terminated, since the insertion point is the brace that opens the body. */
        const int n = LIBXS_SNPRINTF(directive, sizeof(directive), ".maxnreg %i\n", maxnreg);
        if (0 < n) ndirective = (size_t)n;
      }
      /* Worst case is every entry, which is what a NULL name asks for. */
      { size_t nentry = 0;
        if (0 != ndirective) {
          const char* scan = text;
          while (NULL != (scan = strstr(scan, ".entry "))) {
            ++nentry;
            ++scan;
          }
        }
        { char* const out =
            (char*)libxs_malloc(NULL, size + 2 /*suffix and terminator*/ + nentry * ndirective, 0 /*auto-align*/);
        if (NULL != out) {
          const size_t prefix = (size_t)(digit - text);
          size_t at = size + 1;
          memcpy(out, text, prefix);
          out[prefix] = 'a';
          memcpy(out + prefix + 1, text + prefix, size - prefix);
          out[size + 1] = '\0';
          if (0 != ndirective) {
            /**
             * A performance-tuning directive belongs between the entry's parameter
             * list and its body, so the insertion point is the brace and not the
             * name: an entry whose parameters span lines has text between the two,
             * and inserting at the name emits the directive inside the list.
             */
            char* scan = out;
            while (NULL != (scan = strstr(scan, ".entry "))) {
              char* const brace = strchr(scan, '{');
              if (NULL == brace) break;
              if (NULL == entry || 0 == strncmp(scan + 7, entry, strlen(entry))) {
                memmove(brace + ndirective, brace, (size_t)(out + at - brace) + 1);
                memcpy(brace, directive, ndirective);
                at += ndirective;
                scan = brace + ndirective;
              }
              else scan = brace;
            }
          }
          *result_text = out;
          if (NULL != result_size) *result_size = at;
          result = EXIT_SUCCESS;
        } }
      }
    }
  }
  return result;
}


/* Value of a define the caller stated, or zero where it did not state it. */
static int libxstream_opencl_stated(const char defines[], const char name[])
{
  const char* const found = (NULL != defines ? strstr(defines, name) : NULL);
  return (NULL != found ? atoi(found + strlen(name)) : 0);
}


/* Appends one definition, or reports that it does not fit (LIBXS_SNPRINTF is sprintf). */
static int libxstream_opencl_predefine(char buffer[], size_t buffer_size, int at, const char name[], size_t nname, int value)
{
  int result = -1;
  if (0 <= at && buffer_size > ((size_t)at + nname + sizeof("#define  1\n") + 8 /*value*/)) {
    const int n = LIBXS_SNPRINTF(buffer + at, buffer_size - at, "#define %.*s %i\n", (int)nname, name, value);
    if (0 <= n) result = at + n;
  }
  return result;
}


/**
 * What the device compiler predefines and the host preprocessor does not: the
 * language version, the extensions, and the optional features of OpenCL 3.0.
 * Without them a kernel preprocessed on its way to the device (LIBXSTREAM_DUMP=3
 * replaces the source with what came out) takes the branch of a device that has
 * nothing, and is then built from that: one inverted test is enough for a dump to
 * ship a different kernel than the run it was meant to explain.
 *
 * They are emitted as directives for the preprocessor's input rather than as
 * options on its command line. The line has no room for an extension list next
 * to the caller's own defines, and running out of it would leave the pass
 * resolving only half of them, which is worse than not resolving at all. They
 * also must not reach the build options, where naming a predefine is the device
 * compiler's to refuse.
 *
 * Nothing is emitted where nothing is known: a deviceless dump has only what the
 * caller stated, and a version nobody states stays absent rather than zero.
 */
static int libxstream_opencl_predefines(const char defines[], char buffer[], size_t buffer_size)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  /* no context is the deviceless dump: the caller states the level in defines */
  const int ver = (NULL != devinfo->context)
                    ? (100 * devinfo->std_level[0] + 10 * devinfo->std_level[1])
                    : libxstream_opencl_stated(defines, "-DLIBXSTREAM_OCLVER=");
  const int cver = (NULL != devinfo->context)
                     ? (100 * devinfo->std_clevel[0] + 10 * devinfo->std_clevel[1])
                     : libxstream_opencl_stated(defines, "-DLIBXSTREAM_OCLVER_C=");
  int result = 0;
  buffer[0] = '\0';
  if (0 < ver) {
    result = libxstream_opencl_predefine(
      buffer, buffer_size, result, "__OPENCL_VERSION__", sizeof("__OPENCL_VERSION__") - 1, ver);
  }
  if (0 < cver) {
    result = libxstream_opencl_predefine(
      buffer, buffer_size, result, "__OPENCL_C_VERSION__", sizeof("__OPENCL_C_VERSION__") - 1, cver);
  }
  if (0 <= result && NULL != devinfo->context) {
    const cl_device_id device_id = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
    char extensions[LIBXSTREAM_BUFFERSIZE];
    extensions[0] = '\0';
    if (CL_SUCCESS == clGetDeviceInfo(device_id, CL_DEVICE_EXTENSIONS, sizeof(extensions), extensions, NULL)) {
      const char* ext = extensions;
      while (0 <= result && '\0' != *ext) {
        const size_t n = strcspn(ext, " \t\r\n");
        if (0 != n) result = libxstream_opencl_predefine(buffer, buffer_size, result, ext, n, 1);
        ext += n + (('\0' != ext[n]) ? 1 : 0);
      }
    }
#   if defined(CL_DEVICE_OPENCL_C_FEATURES)
    /* A feature is not an extension: the 3.0 collectives have no extension name. */
    if (0 <= result && 300 <= cver) {
      cl_name_version features[64];
      size_t nbytes = 0;
      if (CL_SUCCESS == clGetDeviceInfo(device_id, CL_DEVICE_OPENCL_C_FEATURES, sizeof(features), features, &nbytes)
        && 0 != nbytes && sizeof(features) >= nbytes)
      {
        const size_t nfeatures = nbytes / sizeof(cl_name_version);
        size_t i = 0;
        for (; i < nfeatures && 0 <= result; ++i) {
          result = libxstream_opencl_predefine(
            buffer, buffer_size, result, features[i].name, strlen(features[i].name), 1);
        }
      }
    }
#   endif
  }
  return result;
}


/**
 * Instantiates a kernel template as <name>.cl with the build parameters
 * applied as defines and the includes fused. Sets *instanced to the
 * preprocessed text (caller frees) or NULL. Separate from
 * libxstream_opencl_program because the artifact is worth having where no
 * program can be built at all.
 */
static int libxstream_opencl_instance(const char source[], size_t size_src, const char name[],
  const char build_params[], int nv, const char std_flag[], int want_cpp, char** instanced)
{
  char nm[LIBXSTREAM_MAXSTRLEN * 4];
  char dump_filename[sizeof(nm) + 8];
  char buffer_name[sizeof(nm) + 32];
  int result = EXIT_FAILURE, nchar = 0;
  if (NULL != instanced) *instanced = NULL;
  /* LIBXS_SNPRINTF is sprintf: an oversized name would overflow, not truncate. */
  if (NULL != source && NULL != name && sizeof(nm) > strlen(name)) {
    strcpy(nm, name);
    nchar = LIBXS_SNPRINTF(dump_filename, sizeof(dump_filename), "%s.cl", nm);
  }
  if (0 < nchar && (int)sizeof(dump_filename) > nchar) {
    const int std_flag_len = (NULL != std_flag ? LIBXS_CAST_INT(strlen(std_flag)) : 0);
    const char* const env_cpp = getenv("LIBXSTREAM_CPP");
    const int cpp = (NULL == env_cpp ? want_cpp : atoi(env_cpp));
    char predefines[LIBXSTREAM_BUFFERSIZE];
    int npredefines = 0;
#if defined(LIBXSTREAM_CPPBIN)
    const char* const env_cppbin = getenv("LIBXSTREAM_CPPBIN");
    const char* const cppbin = (NULL != env_cppbin && '\0' != *env_cppbin)
                                 ? env_cppbin : LIBXSTREAM_CPPBIN;
    FILE* const file_cpp = (0 != cpp ? fopen(cppbin, "rb") : NULL);
#else
    FILE* const file_cpp = NULL;
    LIBXSTREAM_UNUSED(cpp);
#endif
    int file_dmp = -1;
    buffer_name[0] = '\0';
    if (NULL != file_cpp) {
      nchar = LIBXS_SNPRINTF(buffer_name, sizeof(buffer_name), LIBXSTREAM_TEMPDIR "/.%s.XXXXXX", nm);
      if (0 < nchar && (int)sizeof(buffer_name) > nchar) file_dmp = mkstemp(buffer_name);
      fclose(file_cpp); /* existence-check */
      /* only what is preprocessed needs them, and a raw dump stays the source */
      npredefines = libxstream_opencl_predefines(build_params, predefines, sizeof(predefines));
      if (0 > npredefines) npredefines = 0;
    }
    else file_dmp = open(dump_filename, O_CREAT | O_TRUNC | O_RDWR, S_IREAD | S_IWRITE);
    if (0 <= file_dmp) {
      if ((0 != std_flag_len &&
            (3 != write(file_dmp, "/*\n", 3) || std_flag_len != write(file_dmp, std_flag, std_flag_len) ||
              4 != write(file_dmp, "\n*/\n", 4))) ||
          (0 != npredefines && npredefines != write(file_dmp, predefines, npredefines)) ||
          size_src != (size_t)write(file_dmp, source, size_src))
      {
        file_dmp = -1;
      }
      else if (NULL == file_cpp) result = EXIT_SUCCESS; /* the raw dump IS the artifact */
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == close(file_dmp));
    }
#if defined(LIBXSTREAM_CPPBIN)
    if (NULL != file_cpp && 0 <= file_dmp) { /* preprocess source-code */
      char buffer[LIBXSTREAM_BUFFERSIZE];
      const char* const env_cppflags = getenv("LIBXSTREAM_CPPFLAGS");
      const char* sed_bin = NULL;
# if defined(LIBXSTREAM_SEDBIN)
      FILE* const file_sed = fopen(LIBXSTREAM_SEDBIN, "rb");
      if (NULL != file_sed) {
        sed_bin = LIBXSTREAM_SEDBIN;
        fclose(file_sed); /* existence-check */
      }
# endif
      /**
       * Preprocessor and flags are both nameable because the spellings are not
       * interchangeable: a clang driver must be told the language ("-E -x cl"),
       * inferring it otherwise from an extensionless temporary, while GNU cpp
       * rejects "-x cl" outright. So the flags travel with the binary.
       */
      nchar = LIBXS_SNPRINTF(buffer, LIBXSTREAM_BUFFERSIZE, "%s %s -P -C -nostdinc %s",
        cppbin, (NULL != env_cppflags ? env_cppflags : ""),
        0 == nv ? "" : "-D__NV_CL_C_VERSION ");
      if (0 < nchar && LIBXSTREAM_BUFFERSIZE > nchar) {
        int n = libxstream_opencl_defines(build_params, buffer + nchar, LIBXSTREAM_BUFFERSIZE - nchar, 0 /*cleanup*/);
        if (0 <= n && LIBXSTREAM_BUFFERSIZE > (nchar += n)) {
          const char* const sep = (' ' != buffer[nchar - 1] ? " " : "");
          /**
           * The comment-only lines are dropped from what the preprocessor wrote, not from a
           * pipe: a pipeline's status is its last command's, which lost the preprocessor's
           * failure (an #error) and let a refused instance pass as dumped.
           */
          if (NULL != sed_bin) {
            n = LIBXS_SNPRINTF(buffer + nchar, LIBXSTREAM_BUFFERSIZE - nchar,
              "%s%s >%s.i && %s '/^[[:space:]]*\\(\\/\\/.*\\)*$/d' %s.i >%s; s=$?; rm -f %s.i; exit $s",
              sep, buffer_name, dump_filename, sed_bin, dump_filename, dump_filename, dump_filename);
          }
          else {
            n = LIBXS_SNPRINTF(buffer + nchar, LIBXSTREAM_BUFFERSIZE - nchar, "%s%s >%s", sep, buffer_name, dump_filename);
          }
        }
        nchar = (0 <= n ? nchar : 0) + n;
      }
      if (0 < nchar && LIBXSTREAM_BUFFERSIZE > nchar && EXIT_SUCCESS == system(buffer)) {
        FILE* const file = fopen(dump_filename, "r");
        if (NULL != file) {
          const long int size_file = (EXIT_SUCCESS == fseek(file, 0 /*offset*/, SEEK_END) ? ftell(file) : 0);
          char* const src = (char*)(EXIT_SUCCESS == fseek(file, 0 /*offset*/, SEEK_SET)
                                      ? libxs_malloc(NULL, size_file + 1 /*terminator*/, 0 /*auto-align*/)
                                      : NULL);
          result = EXIT_SUCCESS; /* the file exists whether or not it is read back */
          if (NULL != src) {
            if ((size_t)size_file == fread(src, 1 /*sizeof(char)*/, size_file /*count*/, file)) {
              src[size_file] = '\0';
              if (NULL != instanced) *instanced = src; else libxs_free(src);
            }
            else libxs_free(src);
          }
          LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == fclose(file));
        }
      }
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == unlink(buffer_name)); /* remove temporary file */
    }
#endif
  }
  return result;
}


LIBXSTREAM_API int libxstream_opencl_dump(const char source[], size_t size_src, const char name[],
  const char build_params[], int nv, const char std_flag[], char** instanced)
{
  const size_t nbytes = (0 != size_src ? size_src : (NULL != source ? strlen(source) : 0));
  return libxstream_opencl_instance(source, nbytes, name, build_params, nv, std_flag, 1 /*cpp*/, instanced);
}


LIBXSTREAM_API int libxstream_opencl_program(size_t source_kind, const char source[], const char name[], const char build_params[],
  const char build_options[], const char try_options[], int* try_ok, const char* const extnames[], size_t num_exts,
  cl_program* program)
{
  char buffer[LIBXSTREAM_BUFFERSIZE] = "", buffer_name[LIBXSTREAM_MAXSTRLEN * 2];
  const cl_device_id device_id = libxstream_opencl_config.devices[libxstream_opencl_config.device_id];
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = ((NULL != source && NULL != name && '\0' != *name) ? EXIT_SUCCESS : EXIT_FAILURE);
  int ok = EXIT_SUCCESS, source_is_cl = (2 > source_kind), nchar = 0;
  size_t size_src = 0, size = 0;
  FILE* file_src = NULL;
  assert(NULL != devinfo->context);
  assert(NULL != program);
  *program = NULL;
  if (EXIT_SUCCESS == result && (1 == source_kind)) file_src = fopen(source, "rb");
  if (NULL != file_src) {
    if (EXIT_SUCCESS == result) {
      const char* const file_ext = strrchr(source, '.');
      char* src = NULL;
      source_is_cl = ((NULL != file_ext && NULL != libxs_stristr(file_ext + 1, "cl")) ? 1 : 0);
      size_src = (EXIT_SUCCESS == fseek(file_src, 0 /*offset*/, SEEK_END) ? ftell(file_src) : 0);
      src = (char*)((0 != size_src && EXIT_SUCCESS == fseek(file_src, 0 /*offset*/, SEEK_SET))
              ? libxs_malloc(NULL, size_src + source_is_cl /*terminator?*/, 0 /*auto-align*/)
              : NULL);
      if (NULL != src) {
        if (size_src == fread(src, 1 /*sizeof(char)*/, size_src /*count*/, file_src)) {
          if (0 != source_is_cl) src[size_src] = '\0'; /* terminator */
          source = src;
        }
        else {
          result = EXIT_FAILURE;
          libxs_free(src);
        }
      }
      else result = EXIT_FAILURE;
    }
    fclose(file_src);
  }
  else size_src = source_kind;
  if (EXIT_SUCCESS == result && 0 != source_is_cl) {
    const char* ext_source = source;
    size_src = strlen(ext_source);
    if (NULL != extnames) {
      int n = num_exts, nflat = 0;
      size_t size_ext = 0;
      for (; 0 < n; --n) {
        if (NULL != extnames[n - 1]) {
          const char* const end = buffer + strlen(extnames[n - 1]); /* before strtok */
          char* ext = strtok(strncpy(buffer, extnames[n - 1], LIBXSTREAM_BUFFERSIZE - 1), LIBXS_DELIMS " \t");
          for (; NULL != ext; ext = ((ext + 1) < end ? strtok((ext + 1) + strlen(ext), LIBXS_DELIMS " \t") : NULL), ++nflat) {
            size_ext += strlen(ext);
          }
        }
      }
      if (0 < size_ext && 0 < nflat) {
        const char* const enable_ext = "#pragma OPENCL EXTENSION %s : enable\n";
        const size_t size_src_ext = size_src + size_ext + nflat * (strlen(enable_ext) - 2 /*%s*/);
        char* const ext_source_buffer = (char*)libxs_malloc(
          NULL, size_src_ext + 1 /*terminator*/, 0 /*auto-align*/);
        if (NULL != ext_source_buffer) {
          for (n = 0; 0 < num_exts; --num_exts) {
            if (NULL != extnames[num_exts - 1]) {
              const char* const end = buffer_name + strlen(extnames[num_exts - 1]); /* before strtok */
              char* ext;
              strncpy(buffer_name, extnames[num_exts - 1], LIBXSTREAM_MAXSTRLEN * 2 - 1);
              buffer_name[LIBXSTREAM_MAXSTRLEN * 2 - 1] = '\0';
              ext = strtok(buffer_name, LIBXS_DELIMS " \t");
              for (; NULL != ext; ext = ((ext + 1) < end ? strtok((ext + 1) + strlen(ext), LIBXS_DELIMS " \t") : NULL)) {
                const char* line = source;
                for (;;) {
                  if (2 != sscanf(line, "#pragma OPENCL EXTENSION %[^: ]%*[: ]%[^\n]", buffer, buffer + LIBXSTREAM_BUFFERSIZE / 2)) {
                    line = NULL;
                    break;
                  }
                  else if (0 == strncmp(buffer, ext, LIBXSTREAM_BUFFERSIZE / 2) &&
                           0 == strncmp(buffer + LIBXSTREAM_BUFFERSIZE / 2, "enable", LIBXSTREAM_BUFFERSIZE / 2))
                  {
                    break;
                  }
                  line = strchr(line, '\n');
                  if (NULL != line) {
                    ++line;
                  }
                  else break;
                }
#if !defined(NDEBUG)
                if (EXIT_SUCCESS == libxstream_opencl_device_ext(device_id, (const char* const*)&ext, 1))
#endif
                { /* NDEBUG: assume given extension is supported (confirmed upfront) */
                  if (NULL == line) { /* extension is not already part of source */
                    n += LIBXS_SNPRINTF(
                      ext_source_buffer + n, size_src_ext + 1 /*terminator*/ - n, "#pragma OPENCL EXTENSION %s : enable\n", ext);
                  }
                }
#if !defined(NDEBUG)
                else if (0 != strcmp("cl_intel_global_float_atomics", ext)) {
                  fprintf(stderr, "WARN ACC/OpenCL: extension \"%s\" is not supported.\n", ext);
                }
#endif
              }
            }
          }
          memcpy(ext_source_buffer + n, source, size_src);
          size_src += n; /* according to given/permitted extensions */
          assert(size_src <= size_src_ext);
          ext_source_buffer[size_src] = '\0';
          ext_source = ext_source_buffer;
        }
      }
      buffer[0] = '\0'; /* reset to empty */
    }
    /* cpp: consider to preprocess kernel (failure does not impact result code) */
    if (0 != libxstream_opencl_config.dump && NULL == file_src) {
      char* instanced = NULL;
      if (EXIT_SUCCESS == libxstream_opencl_instance(ext_source, size_src, name, build_params,
            devinfo->nv, devinfo->std_flag, 3 <= libxstream_opencl_config.dump, &instanced)
        && NULL != instanced)
      {
        if (source != ext_source) {
          void* p = NULL;
          LIBXS_ASSIGN(&p, &ext_source);
          libxs_free(p);
        }
        ext_source = instanced;
      }
    }
    *program = clCreateProgramWithSource(devinfo->context, 1 /*nlines*/, &ext_source, NULL, &result);
    assert(EXIT_SUCCESS != result || NULL != *program);
    if (EXIT_SUCCESS == result) {
      ok = libxstream_opencl_kernel_flags(build_params, build_options, try_options, *program, buffer, LIBXSTREAM_BUFFERSIZE);
      if (EXIT_SUCCESS != ok) {
        *program = clCreateProgramWithSource(devinfo->context, 1 /*nlines*/, &ext_source, NULL, &result);
        assert(EXIT_SUCCESS != result || NULL != *program);
        if (EXIT_SUCCESS == result) {
          result = clBuildProgram(*program, 1 /*num_devices*/, &device_id, buffer, NULL /*callback*/, NULL /*user_data*/);
        }
      }
      else if (0 != libxstream_opencl_config.verbosity && 0 != libxstream_opencl_config.debug) {
        fprintf(stderr, "INFO ACC/OpenCL [%s]: %s\n", name, buffer);
      }
    }
    if (EXIT_SUCCESS == result) {
      if (source != ext_source) {
        void* p = NULL;
        LIBXS_ASSIGN(&p, &ext_source);
        libxs_free(p);
      }
      buffer[0] = '\0'; /* reset to empty */
      if (EXIT_SUCCESS == result && NULL == file_src && (2 <= libxstream_opencl_config.dump || 0 > libxstream_opencl_config.dump)) {
        char* binary = NULL;
        result = libxstream_opencl_program_binary(*program, &binary, &size);
        if (EXIT_SUCCESS == result) { /* successfully queried program binary */
          FILE* file;
          nchar = LIBXS_SNPRINTF(buffer, LIBXSTREAM_BUFFERSIZE, "%s.dump", name);
          file = ((0 < nchar && LIBXSTREAM_BUFFERSIZE > nchar) ? fopen(buffer, "wb") : NULL);
          buffer[0] = '\0'; /* reset to empty */
          if (NULL != file) {
            if (size != fwrite(binary, 1, size, file)) result = EXIT_FAILURE;
            fclose(file);
          }
          else result = EXIT_FAILURE;
          libxs_free(binary);
        }
      }
    }
    else if (source != ext_source) { /* error: creating program */
      void* p = NULL;
      LIBXS_ASSIGN(&p, &ext_source);
      libxs_free(p);
    }
  }
  else if (EXIT_SUCCESS == result) { /* binary representation */
    /**
     * Decided by the blob itself: SPIR-V starts with a magic number, whereas a
     * device binary can be anything (PTX text must not be taken for IL).
     */
    const int is_il = (4 <= size_src && 0 == memcmp(source, "\x03\x02\x23\x07", 4)) ||
                      (4 <= size_src && 0 == memcmp(source, "\x07\x23\x02\x03", 4));
    assert(1 < size_src || 0 == size_src);
#if defined(CL_VERSION_2_1)
    if (0 != is_il) *program = clCreateProgramWithIL(devinfo->context, source, size_src, &result);
    else
#endif
    {
      LIBXS_UNUSED(is_il);
      *program = clCreateProgramWithBinary(
        devinfo->context, 1, &device_id, &size_src, (const unsigned char**)&source, NULL /*binary_status*/, &result);
    }
    assert(EXIT_SUCCESS != result || NULL != *program);
    if (EXIT_SUCCESS == result) {
      ok = libxstream_opencl_kernel_flags(build_params, build_options, try_options, *program, buffer, LIBXSTREAM_BUFFERSIZE);
      if (EXIT_SUCCESS != ok) {
#if defined(CL_VERSION_2_1)
        if (0 != is_il) *program = clCreateProgramWithIL(devinfo->context, source, size_src, &result);
        else
#endif
        {
          *program = clCreateProgramWithBinary(
            devinfo->context, 1, &device_id, &size_src, (const unsigned char**)&source, NULL /*binary_status*/, &result);
        }
        assert(EXIT_SUCCESS != result || NULL != *program);
        if (EXIT_SUCCESS == result) {
          result = clBuildProgram(*program, 1 /*num_devices*/, &device_id, buffer, NULL /*callback*/, NULL /*user_data*/);
        }
      }
      else if (0 != libxstream_opencl_config.verbosity && 0 != libxstream_opencl_config.debug) {
        fprintf(stderr, "INFO ACC/OpenCL [%s]: %s\n", name, buffer);
      }
    }
  }
  if (NULL != file_src) {
    void* p = NULL;
    LIBXS_ASSIGN(&p, (const void**)&source);
    assert(1 == source_kind);
    libxs_free(p);
  }
  if (NULL != *program) {
    if (2 <= libxstream_opencl_config.verbosity || 0 > libxstream_opencl_config.verbosity) {
      if (EXIT_SUCCESS == clGetProgramBuildInfo(*program, device_id, CL_PROGRAM_BUILD_LOG, LIBXSTREAM_BUFFERSIZE, buffer, &size)) {
        const char* info = buffer;
        while ('\0' != *info && NULL != strchr("\n\r\t ", *info)) ++info; /* remove preceding newline etc. */
        assert(NULL != name && '\0' != *name);
        if ('\0' != *info) fprintf(stderr, "INFO ACC/OpenCL: %s -> %s\n", name, info);
      }
      else buffer[0] = '\0'; /* reset to empty */
    }
    if (EXIT_SUCCESS != result) {
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseProgram(*program));
      *program = NULL;
    }
  }
  if (NULL != try_ok) *try_ok = result | ok;
  CL_RETURN(result, buffer);
}


LIBXSTREAM_API int libxstream_opencl_kernel_query(cl_program program, const char kernel_name[], cl_kernel* kernel)
{
  int result;
  assert(NULL != kernel);
  *kernel = NULL;
  if (NULL != program && NULL != kernel_name && '\0' != *kernel_name) {
    *kernel = clCreateKernel(program, kernel_name, &result);
#if defined(CL_VERSION_1_2)
    if (EXIT_SUCCESS != result) { /* discover available kernels in program, and adopt the last kernel listed */
      char kbuf[LIBXSTREAM_BUFFERSIZE];
      if (EXIT_SUCCESS == clGetProgramInfo(program, CL_PROGRAM_KERNEL_NAMES, sizeof(kbuf), kbuf, NULL) && '\0' != *kbuf) {
        const char *const semicolon = strrchr(kbuf, ';'), *const kname = (NULL == semicolon ? kbuf : (semicolon + 1));
        *kernel = clCreateKernel(program, kname, &result);
      }
    }
#endif
    assert(EXIT_SUCCESS != result || NULL != *kernel);
  }
  else result = EXIT_FAILURE;
  return result;
}


LIBXSTREAM_API int libxstream_opencl_kernel(size_t source_kind, const char source[], const char kernel_name[],
  const char build_params[], const char build_options[], const char try_options[], int* try_ok, const char* const extnames[],
  size_t num_exts, cl_kernel* kernel, cl_program* program)
{
  cl_program built = NULL;
  int result;
  assert(NULL != kernel);
  *kernel = NULL;
  result = libxstream_opencl_program(
    source_kind, source, kernel_name, build_params, build_options, try_options, try_ok, extnames, num_exts, &built);
  if (EXIT_SUCCESS == result) {
    result = libxstream_opencl_kernel_query(built, kernel_name, kernel);
  }
  if (NULL != built) {
    if (EXIT_SUCCESS != result && NULL != *kernel) {
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseKernel(*kernel));
      *kernel = NULL;
    }
    if (NULL == program || EXIT_SUCCESS != result) { /* not handed to the caller */
      LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseProgram(built));
      built = NULL;
    }
  }
  if (NULL != program) *program = built;
  return result;
}


/**
 * Sub-buffer covering info->memory from offset onward, recorded so that the
 * parent's deallocation releases it. Caller must hold lock_memory.
 *
 * Never release after clSetKernelArg: it does not retain the cl_mem, and
 * dropping the last reference left the pending launch with a freed handle.
 * A fresh sub-buffer per argument rather than one cached per offset:
 * reusing a handle across launches computed wrong results for reasons not
 * established, so the list grows per launch and deallocation bounds it.
 */
LIBXSTREAM_API_INTERN cl_mem libxstream_opencl_subbuffer(cl_mem /*parent*/, size_t /*offset*/, int* /*result*/);
LIBXSTREAM_API_INTERN cl_mem libxstream_opencl_subbuffer(cl_mem parent, size_t offset, int* result)
{
  cl_mem sub = NULL;
  size_t total = 0;
  assert(NULL != parent && NULL != result && 0 != offset);
  *result = clGetMemObjectInfo(parent, CL_MEM_SIZE, sizeof(size_t), &total, NULL);
  if (EXIT_SUCCESS == *result && offset < total) {
    cl_buffer_region region;
    region.origin = offset;
    region.size = total - offset;
    sub = clCreateSubBuffer(parent, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &region, result);
    if (EXIT_SUCCESS == *result && NULL != sub) {
      size_t i = 0;
      for (; i < libxstream_opencl_config.nsubs; ++i) { /* reuse a free entry */
        if (NULL == libxstream_opencl_config.subs[i].parent) break;
      }
      if (i == libxstream_opencl_config.nsubs) { /* grow */
        const size_t n = (0 != libxstream_opencl_config.nsubs ? (2 * libxstream_opencl_config.nsubs) : 32);
        libxstream_opencl_info_sub_t* const subs = (libxstream_opencl_info_sub_t*)realloc(
          libxstream_opencl_config.subs, sizeof(libxstream_opencl_info_sub_t) * n);
        if (NULL != subs) {
          memset(subs + libxstream_opencl_config.nsubs, 0,
            sizeof(libxstream_opencl_info_sub_t) * (n - libxstream_opencl_config.nsubs));
          libxstream_opencl_config.subs = subs;
          libxstream_opencl_config.nsubs = n;
        }
      }
      if (i < libxstream_opencl_config.nsubs) {
        libxstream_opencl_config.subs[i].memory = sub;
        libxstream_opencl_config.subs[i].parent = parent;
      }
      else { /* cannot track it, hence cannot keep it alive */
        LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseMemObject(sub));
        sub = NULL;
        *result = EXIT_FAILURE;
      }
    }
    else sub = NULL;
  }
  else if (EXIT_SUCCESS == *result) *result = EXIT_FAILURE;
  return sub;
}


LIBXSTREAM_API int libxstream_opencl_set_kernel_ptr(cl_kernel kernel, cl_uint arg_index, const void* arg_value)
{
  const libxstream_opencl_device_t* const devinfo = &libxstream_opencl_config.device;
  int result = EXIT_FAILURE;
  assert(NULL != devinfo->context);
#if (1 >= LIBXSTREAM_USM)
  if (NULL != devinfo->clSetKernelArgMemPointerINTEL) {
    result = devinfo->clSetKernelArgMemPointerINTEL(kernel, arg_index, arg_value);
  }
  else
#endif
#if (0 != LIBXSTREAM_USM)
    if (0 != devinfo->usm) {
    result = clSetKernelArgSVMPointer(kernel, arg_index, arg_value);
  }
  else
#elif defined(NDEBUG)
  LIBXS_UNUSED(devinfo);
#endif
  {
    size_t offset = 0;
    void* nc;
    libxstream_opencl_info_memptr_t* info;
    LIBXS_UNION_ASSIGN(void*, nc, const void*, arg_value);
    /**
     * The lock spans the sub-buffer table too: it is shared with the free path.
     */
    LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
    info = libxstream_opencl_info_devptr_modify(NULL, nc, 1 /*elsize*/, NULL /*amount*/, &offset);
    if (NULL != info) {
      if (0 == offset) {
        result = clSetKernelArg(kernel, arg_index, sizeof(cl_mem), &info->memory);
      }
      /**
       * Off by default: the kernel is the better place to apply an offset. Opting
       * in costs a driver object per distinct offset that must outlive the
       * launch, and releasing one was observed to fault inside the NVIDIA driver
       * even for a handle the API otherwise accepts.
       */
      else if (0 != libxstream_opencl_config.subbuffer) {
        cl_mem sub = libxstream_opencl_subbuffer(info->memory, offset, &result);
        if (EXIT_SUCCESS == result) {
          /**
           * No release: clSetKernelArg does not retain the cl_mem. The table owns it
           * until the parent buffer is deallocated.
           */
          result = clSetKernelArg(kernel, arg_index, sizeof(cl_mem), &sub);
        }
      }
      else { /* the caller must offset inside the kernel, or opt into sub-buffers */
        if (0 != libxstream_opencl_config.verbosity) {
          fprintf(stderr, "ERROR ACC/OpenCL: offset kernel-argument requires LIBXSTREAM_SUBBUFFER=1"
                          " or libxstream_init_config_t::subbuffer=1.\n");
        }
        result = EXIT_FAILURE;
      }
    }
    LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_memory);
  }
  CL_RETURN(result, "");
}


/** Return a per-launch record to the pool. */
LIBXSTREAM_API_INTERN void libxstream_launch_info_free(libxstream_opencl_launch_info_t* info);
LIBXSTREAM_API_INTERN void libxstream_launch_info_free(libxstream_opencl_launch_info_t* info)
{
  if (NULL != info) {
    libxs_pfree_lock(info, (void**)libxstream_opencl_config.launch_infos, &libxstream_opencl_config.nlaunch_infos,
      libxstream_opencl_config.lock_profile);
  }
}


/**
 * Work amounts come from the per-launch record rather than the table, so two
 * launches of the same kernel in flight cannot overwrite each other.
 */
LIBXSTREAM_API_INTERN void CL_CALLBACK libxstream_kernel_notify(cl_event /*event*/, cl_int /*event_status*/, void* /*data*/);
LIBXSTREAM_API_INTERN void CL_CALLBACK libxstream_kernel_notify(cl_event event, cl_int event_status, void* data)
{
  libxstream_opencl_launch_info_t* const info = (libxstream_opencl_launch_info_t*)data;
  cl_ulong begin = 0, end = 0;
  cl_command_type type = 0;
  int result = EXIT_SUCCESS;
  double vals[5];
  result = libxstream_opencl_interval(event, &begin, &end);
  vals[0] = 1E-6 * LIBXS_DELTA(begin, end); /* Milliseconds */
  LIBXS_UNUSED(event_status);
  assert(CL_COMPLETE == event_status && NULL != info);
  if (EXIT_SUCCESS == result && NULL != info
    && EXIT_SUCCESS == clGetEventInfo(event, CL_EVENT_COMMAND_TYPE, sizeof(type), &type, NULL)
    && CL_COMMAND_NDRANGE_KERNEL == type)
  {
    const size_t i = info->slot;
    libxs_hist_t* const hist = (i < libxstream_opencl_config.nkernels ? libxstream_opencl_config.hist_kernel[i] : NULL);
    if (NULL != hist) {
      /* Same floor as the transfer path: too few timer ticks is quantization. */
      const double floor_ms = 1E-6 * (double)(LIBXSTREAM_PROFILE_TICKS * libxstream_opencl_config.device.timer_ns);
      vals[1] = info->gflop;
      vals[2] = info->mb;
      vals[3] = libxstream_opencl_reltime(begin);
      vals[4] = libxstream_opencl_reltime(end);
      if (vals[0] >= floor_ms) {
        libxs_hist_push(libxstream_opencl_config.lock_profile, hist, vals);
        /* the same interval device-wide, where a union across kernels forms */
        libxs_hist_push(libxstream_opencl_config.lock_profile,
          libxstream_opencl_config.hist_device, vals + 3);
        LIBXS_ATOMIC_ADD_FETCH(&libxstream_opencl_config.nprofile, 1, LIBXS_ATOMIC_RELAXED);
        if (0 > libxstream_opencl_config.profile) {
          /**
           * Relative to the profiling epoch, not absolute: those are above 2^53,
           * where a double quantizes them and can make adjacent intervals touch.
           */
          fprintf(stderr, "PROF ACC/OpenCL: %s ms=%.3f ns=%.0f-%.0f\n",
            libxstream_opencl_config.name_kernel[i], vals[0], vals[3], vals[4]);
        }
      }
      else {
        LIBXS_ATOMIC_ADD_FETCH(&libxstream_opencl_config.nprofile_short, 1, LIBXS_ATOMIC_RELAXED);
        if (0 > libxstream_opencl_config.profile) {
          fprintf(stderr, "PROF ACC/OpenCL: %s ms=%.3f ns=%.0f-%.0f (below %.3f ms, discarded)\n",
            libxstream_opencl_config.name_kernel[i], vals[0], vals[3], vals[4], floor_ms);
        }
      }
    }
  }
  libxstream_launch_info_free(info);
  if (NULL != event) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(event));
}


/**
 * Maps a kernel handle to its slot, creating the entry on first sight. Handles of
 * the same program and name share a slot. Returns the slot count when the table
 * is full or the kernel cannot be identified, which the caller treats as "do not
 * profile this launch".
 */
LIBXSTREAM_API_INTERN size_t libxstream_kernel_slot(cl_kernel kernel);
LIBXSTREAM_API_INTERN size_t libxstream_kernel_slot(cl_kernel kernel)
{
  size_t result = LIBXSTREAM_MAXNKERNELS, nhandles, i;
  int known = 0;
  LIBXS_LOCK_ACQUIRE(LIBXS_LOCK, libxstream_opencl_config.lock_event);
  nhandles = libxstream_opencl_config.nhandles;
  for (i = 0; i < nhandles; ++i) {
    if (kernel == libxstream_opencl_config.handle_kernel[i]) {
      result = libxstream_opencl_config.slot_handle[i];
      known = 1;
      break;
    }
  }
  if (0 == known) { /* first sight of this handle */
    char* name = (char*)malloc(LIBXSTREAM_MAXSTRLEN);
    cl_program program = NULL;
    if (NULL != name
      && EXIT_SUCCESS == clGetKernelInfo(kernel, CL_KERNEL_PROGRAM, sizeof(program), &program, NULL)
      && EXIT_SUCCESS == clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, LIBXSTREAM_MAXSTRLEN, name, NULL))
    {
      for (i = 0; i < libxstream_opencl_config.nkernels; ++i) {
        if (program == libxstream_opencl_config.program_kernel[i]
          && 0 == strcmp(name, libxstream_opencl_config.name_kernel[i]))
        {
          result = i;
          break;
        }
      }
      i = libxstream_opencl_config.nkernels;
      if (LIBXSTREAM_MAXNKERNELS == result && i < LIBXSTREAM_MAXNKERNELS) {
        const int nbuckets = LIBXS_MAX(LIBXS_ABS(libxstream_opencl_config.profile), 2) + 1;
        /**
         * Averaged, not accumulated: query_percentile reports vals[0] as a
         * per-sample duration, so the work amounts must be per-sample too.
         */
        const libxs_hist_update_t update[] = {libxs_hist_update_avg, libxs_hist_update_avg,
          libxs_hist_update_avg, libxs_hist_update_avg, libxs_hist_update_avg};
        /* {ms, gflop, mb, begin, end}: the interval feeds the union fold */
        libxs_span_t* const span = libxs_span_create(LIBXSTREAM_PROFILE_NSEG);
        libxs_hist_t* const hist = libxs_hist_create(nbuckets, 5, update,
          libxs_hist_fold_union, span);
        if (NULL != hist) {
          libxstream_opencl_config.hist_kernel[i] = hist;
          libxstream_opencl_config.span_kernel[i] = span;
          libxstream_opencl_config.name_kernel[i] = name;
          libxstream_opencl_config.program_kernel[i] = program;
          name = NULL; /* owned by the table */
          /* Publish once complete: the callback reads it without the lock. */
          LIBXS_ATOMIC_ADD_FETCH(&libxstream_opencl_config.nkernels, 1, LIBXS_ATOMIC_SEQ_CST);
          result = i;
        }
      }
      /* a full table is remembered as well, which spares the queries next time */
      if (nhandles < LIBXSTREAM_MAXNHANDLES
        && (LIBXSTREAM_MAXNKERNELS != result || LIBXSTREAM_MAXNKERNELS <= libxstream_opencl_config.nkernels))
      {
        libxstream_opencl_config.handle_kernel[nhandles] = kernel;
        libxstream_opencl_config.slot_handle[nhandles] = result;
        libxstream_opencl_config.nhandles = nhandles + 1;
      }
      if (LIBXSTREAM_MAXNKERNELS == result && LIBXSTREAM_MAXNKERNELS <= libxstream_opencl_config.nkernels) {
        LIBXS_ATOMIC_ADD_FETCH(&libxstream_opencl_config.nprofile_kernel_lost, 1, LIBXS_ATOMIC_RELAXED);
      }
    }
    free(name);
  }
  else if (LIBXSTREAM_MAXNKERNELS == result) {
    LIBXS_ATOMIC_ADD_FETCH(&libxstream_opencl_config.nprofile_kernel_lost, 1, LIBXS_ATOMIC_RELAXED);
  }
  LIBXS_LOCK_RELEASE(LIBXS_LOCK, libxstream_opencl_config.lock_event);
  return result;
}


LIBXSTREAM_API int libxstream_opencl_launch_work(libxstream_stream_t* stream, cl_kernel kernel, cl_uint work_dim,
  const size_t* global_work_offset, const size_t* global_work_size, const size_t* local_work_size,
  cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event, size_t nflops, size_t nbytes)
{
  libxstream_opencl_stream_t* const str = (libxstream_opencl_stream_t*)stream;
  int result = EXIT_SUCCESS;
  if (NULL != str && NULL != kernel) {
    /**
     * The record is taken before the launch and returned by the callback, so an
     * exhausted pool skips profiling rather than the launch. The pool bounds
     * launches in flight, not total launches.
     */
    libxstream_opencl_launch_info_t* info = NULL;
    int track = LIBXSTREAM_STREAM_TRACK(stream);
    cl_event evt = NULL;
    if (0 != libxstream_opencl_config.profile && NULL != libxstream_opencl_config.launch_infos) {
      const size_t slot = libxstream_kernel_slot(kernel);
      if (slot < LIBXSTREAM_MAXNKERNELS) {
        info = (libxstream_opencl_launch_info_t*)libxs_pmalloc_lock(
          (void**)libxstream_opencl_config.launch_infos, &libxstream_opencl_config.nlaunch_infos,
          libxstream_opencl_config.lock_profile);
        if (NULL != info) {
          info->slot = slot;
          info->gflop = 1E-9 * (double)nflops;
          info->mb = 1E-6 * (double)nbytes;
        }
      }
    }
    if (0 != track) track = libxstream_stream_enter(stream);
    result = clEnqueueNDRangeKernel(str->queue, kernel, work_dim, global_work_offset, global_work_size, local_work_size,
      num_events_in_wait_list, event_wait_list, (NULL != info || NULL != event || 0 != track) ? &evt : NULL);
    if (0 != track) {
      evt = libxstream_stream_leave(stream, track, EXIT_SUCCESS == result ? evt : NULL, NULL != info || NULL != event);
    }
    if (EXIT_SUCCESS == result && NULL != info) {
      /* Retain when the caller keeps the event: each side releases its own. */
      if (NULL == event || EXIT_SUCCESS == clRetainEvent(evt)) {
        if (EXIT_SUCCESS != clSetEventCallback(evt, CL_COMPLETE, libxstream_kernel_notify, info)) {
          /* the launch succeeded: a profile that cannot be taken is not an error */
          if (NULL != event) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(evt));
          libxstream_launch_info_free(info);
          info = NULL;
        }
      }
      else {
        libxstream_launch_info_free(info);
        info = NULL;
      }
    }
    else if (NULL != info) { /* launch failed: no callback will run */
      libxstream_launch_info_free(info);
      info = NULL;
    }
    if (NULL != event) *event = evt;
    else if (NULL != evt && NULL == info) LIBXS_EXPECT_DEBUG(EXIT_SUCCESS == clReleaseEvent(evt));
  }
  else result = EXIT_FAILURE;
  CL_RETURN(result, "");
}


LIBXSTREAM_API int libxstream_opencl_launch(libxstream_stream_t* stream, cl_kernel kernel, cl_uint work_dim,
  const size_t* global_work_offset, const size_t* global_work_size, const size_t* local_work_size,
  cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event)
{
  return libxstream_opencl_launch_work(stream, kernel, work_dim, global_work_offset, global_work_size, local_work_size,
    num_events_in_wait_list, event_wait_list, event, 0 /*nflops*/, 0 /*nbytes*/);
}


LIBXSTREAM_API int libxstream_opencl_interval(cl_event event, cl_ulong* begin, cl_ulong* end)
{
  cl_ulong b = 0, e = 0;
  int result = EXIT_FAILURE;
  if (NULL != event) {
    result = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &b, NULL);
    if (EXIT_SUCCESS == result) {
      result = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    }
    /* taken as absolute difference, an unset begin read as the device clock itself */
    if (EXIT_SUCCESS == result && (0 == b || e < b)) {
      LIBXS_ATOMIC_ADD_FETCH(&libxstream_opencl_config.nprofile_invalid, 1, LIBXS_ATOMIC_RELAXED);
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS != result) b = e = 0;
  if (NULL != begin) *begin = b;
  if (NULL != end) *end = e;
  return result;
}


LIBXSTREAM_API double libxstream_opencl_duration(cl_event event, int* result_code)
{
  cl_ulong begin = 0, end = 0;
  const int r = libxstream_opencl_interval(event, &begin, &end);
  const double result = (EXIT_SUCCESS == r ? (1E-9 * LIBXS_DELTA(begin, end)) : 0); /* Nanoseconds->seconds */
  if (NULL != result_code) *result_code = r;
  return result;
}


LIBXSTREAM_API_INTERN double libxstream_opencl_reltime(cl_ulong timestamp)
{
  /**
   * Lock-free: the origin is written once, and a thread that loses the
   * exchange adopts the winner's value. A lock would serialize every sample
   * to publish something that never changes again.
   */
  cl_ulong epoch = LIBXS_ATOMIC(LIBXS_ATOMIC_LOAD, 64)(
    &libxstream_opencl_config.timer_epoch, LIBXS_ATOMIC_RELAXED);
  double result;
  if (0 == epoch) {
    if (LIBXS_ATOMIC(LIBXS_ATOMIC_CMPSWP, 64)(
      &libxstream_opencl_config.timer_epoch, 0, timestamp, LIBXS_ATOMIC_SEQ_CST))
    {
      epoch = timestamp;
    }
    else {
      epoch = LIBXS_ATOMIC(LIBXS_ATOMIC_LOAD, 64)(
        &libxstream_opencl_config.timer_epoch, LIBXS_ATOMIC_RELAXED);
    }
  }
  /* A completion can arrive out of order, so the difference stays signed. */
  if (timestamp >= epoch) result = (double)(timestamp - epoch);
  else result = -(double)(epoch - timestamp);
  return result;
}


LIBXSTREAM_API int libxstream_opencl_error_consume(void)
{
  const int code = libxstream_opencl_config.device.error.code;
  libxstream_opencl_config.device.error.name = NULL;
  libxstream_opencl_config.device.error.code = EXIT_SUCCESS;
  return code;
}


LIBXSTREAM_API const char* libxstream_opencl_strerror(cl_int err)
{
  const char* result;
  switch (err) {
    case 0: result = "CL_SUCCESS"; break;
    case -1: result = "CL_DEVICE_NOT_FOUND"; break;
    case -2: result = "CL_DEVICE_NOT_AVAILABLE"; break;
    case -3: result = "CL_COMPILER_NOT_AVAILABLE"; break;
    case -4: result = "CL_MEM_OBJECT_ALLOCATION_FAILURE"; break;
    case -5: result = "CL_OUT_OF_RESOURCES"; break;
    case -6: result = "CL_OUT_OF_HOST_MEMORY"; break;
    case -7: result = "CL_PROFILING_INFO_NOT_AVAILABLE"; break;
    case -8: result = "CL_MEM_COPY_OVERLAP"; break;
    case -9: result = "CL_IMAGE_FORMAT_MISMATCH"; break;
    case -10: result = "CL_IMAGE_FORMAT_NOT_SUPPORTED"; break;
    case -11: result = "CL_BUILD_PROGRAM_FAILURE"; break;
    case -12: result = "CL_MAP_FAILURE"; break;
    case -13: result = "CL_MISALIGNED_SUB_BUFFER_OFFSET"; break;
    case -14: result = "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST"; break;
    case -15: result = "CL_COMPILE_PROGRAM_FAILURE"; break;
    case -16: result = "CL_LINKER_NOT_AVAILABLE"; break;
    case -17: result = "CL_LINK_PROGRAM_FAILURE"; break;
    case -18: result = "CL_DEVICE_PARTITION_FAILED"; break;
    case -19: result = "CL_KERNEL_ARG_INFO_NOT_AVAILABLE"; break;
    case -30: result = "CL_INVALID_VALUE"; break;
    case -31: result = "CL_INVALID_DEVICE_TYPE"; break;
    case -32: result = "CL_INVALID_PLATFORM"; break;
    case -33: result = "CL_INVALID_DEVICE"; break;
    case -34: result = "CL_INVALID_CONTEXT"; break;
    case -35: result = "CL_INVALID_QUEUE_PROPERTIES"; break;
    case -36: result = "CL_INVALID_COMMAND_QUEUE"; break;
    case -37: result = "CL_INVALID_HOST_PTR"; break;
    case -38: result = "CL_INVALID_MEM_OBJECT"; break;
    case -39: result = "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR"; break;
    case -40: result = "CL_INVALID_IMAGE_SIZE"; break;
    case -41: result = "CL_INVALID_SAMPLER"; break;
    case -42: result = "CL_INVALID_BINARY"; break;
    case -43: result = "CL_INVALID_BUILD_OPTIONS"; break;
    case -44: result = "CL_INVALID_PROGRAM"; break;
    case -45: result = "CL_INVALID_PROGRAM_EXECUTABLE"; break;
    case -46: result = "CL_INVALID_KERNEL_NAME"; break;
    case -47: result = "CL_INVALID_KERNEL_DEFINITION"; break;
    case -48: result = "CL_INVALID_KERNEL"; break;
    case -49: result = "CL_INVALID_ARG_INDEX"; break;
    case -50: result = "CL_INVALID_ARG_VALUE"; break;
    case -51: result = "CL_INVALID_ARG_SIZE"; break;
    case -52: result = "CL_INVALID_KERNEL_ARGS"; break;
    case -53: result = "CL_INVALID_WORK_DIMENSION"; break;
    case -54: result = "CL_INVALID_WORK_GROUP_SIZE"; break;
    case -55: result = "CL_INVALID_WORK_ITEM_SIZE"; break;
    case -56: result = "CL_INVALID_GLOBAL_OFFSET"; break;
    case -57: result = "CL_INVALID_EVENT_WAIT_LIST"; break;
    case -58: result = "CL_INVALID_EVENT"; break;
    case -59: result = "CL_INVALID_OPERATION"; break;
    case -60: result = "CL_INVALID_GL_OBJECT"; break;
    case -61: result = "CL_INVALID_BUFFER_SIZE"; break;
    case -62: result = "CL_INVALID_MIP_LEVEL"; break;
    case -63: result = "CL_INVALID_GLOBAL_WORK_SIZE"; break;
    case -64: result = "CL_INVALID_PROPERTY"; break;
    case -65: result = "CL_INVALID_IMAGE_DESCRIPTOR"; break;
    case -66: result = "CL_INVALID_COMPILER_OPTIONS"; break;
    case -67: result = "CL_INVALID_LINKER_OPTIONS"; break;
    case -68: result = "CL_INVALID_DEVICE_PARTITION_COUNT"; break;
    case -69: result = "CL_INVALID_PIPE_SIZE"; break;
    case -70: result = "CL_INVALID_DEVICE_QUEUE"; break;
    case -9999: result = "CL_NV_UNSPECIFIED"; break; /* NVIDIA, not a Khronos code */
    default: result = "CL_UNKNOWN_ERROR";
  }
  return result;
}
