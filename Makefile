# ROOTDIR avoid abspath to match Makefile targets
ROOTDIR := $(subst //,,$(dir $(firstword $(MAKEFILE_LIST)))/)
PROJECT := libxstream
# Source and scripts locations
ROOTINC := $(ROOTDIR)/$(PROJECT)
ROOTSCR := $(ROOTDIR)/scripts
ROOTSRC := $(ROOTDIR)/src
# Project directory structure
INCDIR := $(PROJECT)
SCRDIR := scripts
TSTDIR := tests
BLDDIR := obj
SRCDIR := src
OUTDIR := lib
BINDIR := bin
SPLDIR := samples
DOCDIR := documentation

# subdirectories (relative) to PREFIX (install targets)
PINCDIR ?= include/$(PROJECT)
PSRCDIR ?= src
POUTDIR ?= lib
PPKGDIR ?= lib/pkgconfig
PCMKDIR ?= lib/cmake/$(PROJECT)
PMODDIR ?= lib
PBINDIR ?= $(BINDIR)
PTSTDIR ?= $(TSTDIR)
PSHRDIR ?= share/$(PROJECT)
PDOCDIR ?= share/doc/$(PROJECT)
LICFDIR ?= $(PDOCDIR)
LICFILE ?= LICENSE.md

# initial default flags: RPM_OPT_FLAGS are usually NULL
CFLAGS := $(RPM_OPT_FLAGS)
CXXFLAGS := $(RPM_OPT_FLAGS)

# Enable thread-local cache (registry)
# 0: "disable", 1: "enable", or small power-of-two number.
CACHE ?= 1

# Specify the size of a cacheline (Bytes)
CACHELINE ?= 64

# Determines if the library is thread-safe
THREADS ?= 1

# 0: link all dependencies as specified for the target
# 1: attempt to avoid dependencies if not referenced
ASNEEDED ?= 0

# project needs OpenCL by default
OCL ?= 2

# OpenMP is needed for correct per-thread resource sizing
# (streams, memory pointers) when called from threaded consumers.
OMP ?= 1

# There is no reliance on Fortran
FORTRAN ?= 0

# Timeout when downloading documentation parts
TIMEOUT := 30

# fixed .state file directory (included by source), one per target
DIRSTATE = lib/$(LIBARCH)

# avoid to link with C++ standard library
FORCE_CXX := 0

# enable additional/compile-time warnings
WCHECK := 1

# state to be excluded from tracking the (re-)build state
EXCLUDE_STATE := \
  DESTDIR PREFIX BINDIR CURDIR DOCDIR DOCEXT INCDIR LICFDIR OUTDIR TSTDIR TIMEOUT \
  PBINDIR PINCDIR POUTDIR PPKGDIR PMODDIR PSRCDIR PTSTDIR PSHRDIR PDOCDIR SCRDIR \
  SPLDIR SRCDIR TEST VERSION_STRING ALIAS_% %ROOT

# root directory of LIBXS
ifeq (,$(LIBXSROOT))
  LIBXSROOT := $(wildcard $(ROOTDIR)/../libxs)
endif
ifeq (,$(LIBXSROOT))
  LIBXSROOT := $(shell pkg-config --variable=prefix libxs 2>/dev/null)
endif

# include common Makefile artifacts
LIBXSINC := $(wildcard $(LIBXSROOT)/Makefile.inc)
ifeq (,$(LIBXSINC))
  LIBXSINC := $(wildcard $(LIBXSROOT)/share/libxs/Makefile.inc)
endif
include $(LIBXSINC)

# build per target (lib/<target>), lib/ refers to the latest build
OUTTOP := $(OUTDIR)
OUTDIR := $(OUTTOP)/$(LIBARCH)
BLDTOP := $(BLDDIR)
BLDDIR := $(BLDTOP)/$(LIBARCH)

# setup LIBXS (source-tree layout): lib/<target>, lib/<machine>, then lib/
ifneq (,$(LIBXSROOT))
  LIBXS_LIBDIR := $(call archlibdir,$(LIBXSROOT),libxs)
  LIBXS_SL := $(call libexists,$(wildcard $(LIBXS_LIBDIR)/libxs.$(SLIBEXT)))
  LIBXS_DL := $(call libexists,$(wildcard $(LIBXS_LIBDIR)/libxs.$(DLIBEXT)))
  LIBXS := $(call libexists,$(wildcard $(LIBXS_LIBDIR)/libxs.$(LIBEXT)))
  LIBXS := $(strip $(if $(LIBXS),$(LIBXS), \
    $(if $(LIBXS_SL),$(LIBXS_SL),$(LIBXS_DL))))
  IFLAGS += -I$(call quote,$(LIBXSROOT))
  ifneq (,$(LIBXS_DL))
    LIBXS_LINK := -L$(LIBXS_LIBDIR) -lxs
  else ifneq (,$(LIBXS))
    LIBXS_LINK := $(LIBXS)
  endif
endif
# setup LIBXS (installed layout via pkg-config)
ifeq (,$(LIBXS))
  LIBXS_PC := $(shell pkg-config --variable=prefix libxs 2>/dev/null)
  ifneq (,$(LIBXS_PC))
    IFLAGS += -I$(LIBXS_PC)/include
    LIBXS_LINK := $(shell pkg-config --libs libxs)
  endif
endif
ifneq (,$(LIBXS)$(LIBXS_PC))
  DFLAGS += -D__LIBXS
endif

# building the library (export symbols, suppress header-only fallback)
DFLAGS += -DLIBXSTREAM_BUILD

# OpenCL-MPS installs the server into PBINDIR and the ICD into POUTDIR:
# the server relative to the library's directory, e.g., lib/x86_64 -> ../../bin
MPS_SPACE := $(NULL) $(NULL)
MPS_LIBTOBIN := $(subst $(MPS_SPACE),/,$(patsubst %,..,$(subst /, ,$(POUTDIR))))/$(PBINDIR)
ifneq (../bin,$(MPS_LIBTOBIN))
  DFLAGS += -DLIBXSTREAM_MPS_BINDIR=\"$(MPS_LIBTOBIN)\"
endif

# 0: static, 1: shared, 2: static and shared
ifneq (,$(filter-out file,$(origin STATIC)))
  ifneq (0,$(STATIC))
    BUILD := 0
  else # shared
    BUILD := 1
  endif
else # default
  BUILD := 2
endif

# target library for a broad range of systems
SSE ?= 1

# include directories
IFLAGS += -I.
IFLAGS += -I$(call quote,$(INCDIR))

# Version numbers according to interface
VERSION_MAJOR ?= $(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 1)
VERSION_MINOR ?= $(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 2)
VERSION_UPDATE ?= $(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 3)
VERSION_STRING ?= $(VERSION_MAJOR).$(VERSION_MINOR).$(VERSION_UPDATE)
VERSION_ALL ?= $(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 0)
VERSION_API ?= $(VERSION_MAJOR)
VERSION_RELEASED ?= $(if $(filter-out 0,$(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 4)),0,1)
VERSION_RELEASE ?= HEAD
VERSION_PACKAGE ?= 1

# Link shared library with correct version stamp
solink_version = $(call solink,$1,$(VERSION_MAJOR),$(VERSION_MINOR),$(VERSION_UPDATE),$(VERSION_API))
# OpenCL-MPS: the ICD's soname follows VERSION_API, which may differ from the major version
ifneq ($(VERSION_MAJOR),$(VERSION_API))
  DFLAGS += -DLIBXSTREAM_MPS_ICD_SONAME=\"libxstream_icd.$(DLIBEXT).$(VERSION_API)\"
endif

# target library for a broad range of systems
ifeq (file,$(origin AVX))
  AVX_STATIC := 0
endif
AVX_STATIC ?= $(AVX)

HEADERS_MAIN := $(ROOTINC)/libxstream_blas.h $(ROOTINC)/libxstream_cp2k.h $(ROOTINC)/libxstream_dbcsr.h $(ROOTINC)/libxstream_macros.h $(ROOTINC)/libxstream_opencl.h $(ROOTINC)/libxstream_ozaki.h $(ROOTINC)/libxstream_syrk.h $(ROOTINC)/libxstream.h
LIBXS_SOURCE := $(wildcard $(LIBXSROOT)/libxs/libxs_source.h)
# without a LIBXS library, the objects embed the sources libxs_source.h includes
LIBXS_SRCDEP := $(if $(LIBXS)$(LIBXS_PC),,$(if $(LIBXS_SOURCE), \
  $(wildcard $(LIBXSROOT)/src/*.c) $(wildcard $(LIBXSROOT)/src/*.h)))
HEADERS_SRC := $(sort $(wildcard $(ROOTSRC)/*.h) $(ROOTSRC)/libxstream_syrk_kernels.h $(ROOTSRC)/libxstream_ozaki_kernels.h)
HEADERS := $(HEADERS_SRC) $(HEADERS_MAIN)
SRCFILES := $(patsubst %,$(ROOTSRC)/%,libxstream_blas.c libxstream_cp2k.c libxstream_dbcsr.c libxstream.c libxstream_event.c libxstream_mem.c libxstream_mps.c libxstream_ozaki.c libxstream_ozaki_gemm.c libxstream_ozaki_gemm3m.c libxstream_ozaki_wgmma.c libxstream_stream.c libxstream_syrk.c)
# OpenCL-MPS server and the ICD given to the OpenCL loader, both beside the shared library
# in the build tree (installed into PBINDIR and POUTDIR/libxstream, the ICD versioned)
MPSFILE := $(ROOTSRC)/libxstream_mpsd.c
MPSTARGETS := $(if $(filter-out 1 2,$(BUILD))$(filter-out 0,$(ANALYZE)),,$(OUTDIR)/libxstream_icd.$(DLIBEXT) $(OUTDIR)/libxstream_mpsd)
OBJFILES := $(patsubst %,$(BLDDIR)/intel64/%.o,$(basename $(notdir $(SRCFILES))))

# Device BLAS (libxstream_blas.h): a plugin beside the shared library, which loads it at runtime.
# oneMKL's SYCL interface is compiled by the C++ compiler at hand (no SYCL compiler): built if CXX,
# the SYCL runtime (CMPLR_ROOT, icx, or next to MKL), and oneMKL's SYCL library are found, and
# dropped otherwise (SYCL=0 drops it as well). Libraries are linked by path (oneAPI's lib directory
# also holds an OpenCL loader) with an RPATH, since the SYCL runtime loads its backend by name, and
# MKL's Intel interface supplies the *_64 CBLAS names oneMKL calls. MKL is linked statically unless
# BLAS_STATIC=0 (or no archives are found), which keeps a consumer's MKL threading layer apart.
SYCL ?= 1
ifneq (0,$(SYCL))
  PLUGIN_MKLROOT := $(firstword $(MKLROOT) $(wildcard /opt/intel/oneapi/mkl/latest))
  PLUGIN_MKLDIR := $(firstword $(foreach DIR,$(PLUGIN_MKLROOT)/lib/$(MKL_ARCH) $(PLUGIN_MKLROOT)/lib, \
    $(if $(wildcard $(DIR)/libmkl_sycl_blas.$(DLIBEXT)),$(call qapath,$(DIR)))))
  PLUGIN_SYCLROOT := $(firstword $(foreach DIR,$(CMPLR_ROOT) $(ICXROOT) $(PLUGIN_MKLROOT)/../../compiler/latest, \
    $(if $(wildcard $(DIR)/include/sycl/sycl.hpp),$(if $(wildcard $(DIR)/lib/libsycl.$(DLIBEXT)),$(call qapath,$(DIR))))))
  ifneq (,$(and $(PLUGIN_MKLDIR),$(PLUGIN_SYCLROOT),$(call which,$(CXX))))
    MKLPLUGIN := $(if $(filter-out 1 2,$(BUILD))$(filter-out 0,$(ANALYZE)),,$(OUTDIR)/libxstream_mkl.$(DLIBEXT))
    PLUGIN_STATIC := $(if $(wildcard $(PLUGIN_MKLDIR)/libmkl_core.$(SLIBEXT)),$(BLAS_STATIC),0)
    # found by a static library (or executable) as well, which has no directory of its own
    DFLAGS += -DLIBXSTREAM_BLAS_PLUGIN_DIR=\"$(abspath $(OUTDIR))\"
  endif
endif

# no warning conversion for released versions
ifneq (0,$(VERSION_RELEASED))
  WERROR := 0
endif
# no warning conversion for non-x86
#ifneq (x86_64,$(MNAME))
#  WERROR := 0
#endif
# warnings are not converted if the compiler rejects -Werror: say so
ifneq (0,$(WERROR))
ifeq (,$(strip $(WERROR_CFLAG)))
  $(info WARNING: CC=$(CC) does not accept -Werror, warnings are not converted into errors!)
endif
endif

information = \
  $(info ================================================================================) \
  $(info $(PROJUPP)$(if $(VERSION_ALL), $(VERSION_ALL)) ($(UNAME)$(if $(HOSTNAME),@$(HOSTNAME)))) \
  $(info --------------------------------------------------------------------------------) \
  $(info $(GINFO)) \
  $(info $(CINFO)) \
  $(info --------------------------------------------------------------------------------) \
  $(if $(ENVSTATE),$(info Environment: $(ENVSTATE)) \
  $(info --------------------------------------------------------------------------------))

ifneq (,$(strip $(TEST)))
.PHONY: run-tests
run-tests: tests
endif

.PHONY: $(PROJECT)
$(PROJECT): lib
	$(information)

.PHONY: lib
lib: libs

.PHONY: all
all: $(PROJECT)

.PHONY: realall
realall: all samples

.PHONY: headers
headers: cheader

.PHONY: header-only
header-only: cheader

.PHONY: winterface
winterface: headers sources

.PHONY: config
config: $(INCDIR)/$(PROJECT)_version.h

# the library's own kernels, embedded: the header is generated (not tracked), also for header-only builds
.PHONY: kernels
kernels: $(ROOTSRC)/libxstream_syrk_kernels.h $(ROOTSRC)/libxstream_ozaki_kernels.h
$(ROOTSRC)/libxstream_syrk_kernels.h: $(ROOTSRC)/kernels/libxstream_syrk.cl $(wildcard $(ROOTINC)/opencl/*.h) $(ROOTSCR)/tool_opencl.sh
	$(ROOTSCR)/tool_opencl.sh -b 9 -p "" -I $(ROOTINC) $(ROOTSRC)/kernels/libxstream_syrk.cl $@
# the included libxstream_ozaki_common.cl is a prerequisite too, or editing it leaves the header stale
$(ROOTSRC)/libxstream_ozaki_kernels.h: $(wildcard $(ROOTSRC)/kernels/libxstream_ozaki*.cl) $(wildcard $(ROOTINC)/opencl/*.h) $(ROOTSCR)/tool_opencl.sh
	$(ROOTSCR)/tool_opencl.sh -b 9 -p "" -I $(ROOTINC) $(ROOTSRC)/kernels/libxstream_ozaki1.cl \
		$(ROOTSRC)/kernels/libxstream_ozaki2.cl $(ROOTSRC)/kernels/libxstream_ozaki_gemm3m.cl $@

.PHONY: cheader
cheader: $(INCDIR)/$(PROJECT)_source.h $(INCDIR)/$(PROJECT)_version.h
$(INCDIR)/$(PROJECT)_source.h: $(INCDIR)/.make $(ROOTSCR)/tool_source.sh $(HEADERS_SRC) $(SRCFILES)
	@$(ROOTSCR)/tool_source.sh >$@

$(INCDIR)/$(PROJECT)_version.h: $(INCDIR)/.make $(DIRSTATE)/.state $(ROOTDIR)/version.txt $(ROOTSCR)/tool_version.sh
	$(information)
	$(info --- $(PROJUPP) build log)
	@$(CP) -r $(ROOTSCR) . 2>/dev/null || true
	@$(CP) $(HEADERS_MAIN) $(INCDIR) 2>/dev/null || true
	@$(CP) $(SRCFILES) $(HEADERS_SRC) $(SRCDIR) 2>/dev/null || true
	@$(ROOTSCR)/tool_version.sh $(PROJECT) -1 >$@
	@$(ROOTSCR)/tool_pkgversion.sh 2>/dev/null || true

define DEFINE_COMPILE_RULE
$(1): $(2) $(3) $(dir $(1))/.make
# @-rm -f $(1)
	-$(CC) $(if $(filter 0,$(WERROR)),$(4),$(filter-out $(WERROR_CFLAG),$(4)) $(WERROR_CFLAG)) -c $(2) -o $(1)
endef

$(foreach OBJ,$(OBJFILES),$(eval $(call DEFINE_COMPILE_RULE, \
  $(OBJ),$(patsubst %.o,$(ROOTSRC)/%.c,$(notdir $(OBJ))), \
  $(HEADERS) $(INCDIR)/$(PROJECT)_version.h $(LIBXS_SOURCE) $(LIBXS_SRCDEP), \
  $(DFLAGS) $(IFLAGS) $(CTARGET) $(CFLAGS))))

.PHONY: libs
libs: $(PPKGDIR)/$(PROJECT)-static.pc $(PPKGDIR)/$(PROJECT)-shared.pc $(PCMKDIR)/$(PROJECT)Config.cmake $(MPSTARGETS) $(MKLPLUGIN)
	@if [ -d $(OUTDIR) ]; then cd $(OUTTOP) && for LINK in *; do \
		if [ -L "$${LINK}" ]; then case "$$(readlink "$${LINK}")" in \
			/*) ;; */*) if [ -d "$$(dirname "$$(readlink "$${LINK}")")" ]; then rm -f "$${LINK}"; fi;; \
		esac; fi; \
	done && for FILE in $(LIBARCH)/*; do \
		if [ -f "$${FILE}" ]; then ln -fs "$${FILE}" .; fi; \
	done; fi
ifeq (,$(filter-out 0 2,$(BUILD)))
$(OUTDIR)/$(PROJECT).$(SLIBEXT): $(OUTDIR)/.make $(OBJFILES) $(FTNOBJS) $(LIBXS) $(LNKSTATE)
ifneq (,$(LIBXS_SL))
	$(MAKE_AR) $(OUTDIR)/$(PROJECT).$(SLIBEXT) $(OBJFILES) $(FTNOBJS)
	@TMPDIR=$$(mktemp -d) && cd $${TMPDIR} && \
		$(AR) -x $(abspath $(LIBXS_SL)) && \
		$(AR) -rs $(abspath $(OUTDIR)/$(PROJECT).$(SLIBEXT)) *.o && \
		$(RM) -rf $${TMPDIR}
else
	$(MAKE_AR) $(OUTDIR)/$(PROJECT).$(SLIBEXT) $(call tailwords,$^)
endif
else
.PHONY: $(OUTDIR)/$(PROJECT).$(SLIBEXT)
endif
ifeq (0,$(filter-out 1 2,$(BUILD))$(ANALYZE))
$(OUTDIR)/$(PROJECT).$(DLIBEXT): $(OUTDIR)/.make $(OBJFILES) $(FTNOBJS) $(LIBXS) $(LNKSTATE)
	$(LIB_SOLD) $(call solink_version,$(OUTDIR)/$(PROJECT).$(DLIBEXT)) \
		$(OBJFILES) $(FTNOBJS) $(LIBXS_LINK) $(if $(LIBXS_DL),$(call abslibrpath,$(LIBXS_LIBDIR))) \
		$(call cleanld,$(LDFLAGS) $(CLDFLAGS))
else
.PHONY: $(OUTDIR)/$(PROJECT).$(DLIBEXT)
endif

ifneq (,$(MKLPLUGIN))
$(MKLPLUGIN): $(OUTDIR)/.make $(ROOTSRC)/libxstream_mkl.cpp $(ROOTSRC)/libxstream_blas_plugin.h $(LNKSTATE)
	$(CXX) $(CXXFLAGS) $(CTARGET) $(PICFLAG) -std=c++17 -shared -isystem $(PLUGIN_SYCLROOT)/include \
		$(ROOTSRC)/libxstream_mkl.cpp -o $@ $(PLUGIN_MKLDIR)/libmkl_sycl_blas.$(DLIBEXT) \
		$(PLUGIN_SYCLROOT)/lib/libsycl.$(DLIBEXT) $(call mkl_ldflags,$(PLUGIN_MKLDIR),intel_lp64,sequential,$(PLUGIN_STATIC)) \
		-Wl,--disable-new-dtags -Wl,-rpath,$(PLUGIN_MKLDIR) -Wl,-rpath,$(PLUGIN_SYCLROOT)/lib
endif

$(OUTDIR)/libxstream_icd.$(DLIBEXT): $(OUTDIR)/$(PROJECT).$(DLIBEXT) $(MPSFILE) $(HEADERS) $(INCDIR)/$(PROJECT)_version.h
	$(LIB_SOLD) $(DFLAGS) $(IFLAGS) $(CTARGET) $(CFLAGS) -DLIBXSTREAM_MPS_ICD $(MPSFILE) $(call solink_version,$@) \
		-L$(OUTDIR) -l$(patsubst lib%,%,$(PROJECT)) $(call abslibrpath,$(OUTDIR)) \
		$(LIBXS_LINK) $(if $(LIBXS_DL),$(call abslibrpath,$(LIBXS_LIBDIR))) $(call cleanld,$(LDFLAGS) $(CLDFLAGS))

$(OUTDIR)/libxstream_mpsd: $(OUTDIR)/$(PROJECT).$(DLIBEXT) $(MPSFILE) $(HEADERS) $(INCDIR)/$(PROJECT)_version.h
	$(CC) $(DFLAGS) $(IFLAGS) $(CTARGET) $(CFLAGS) $(MPSFILE) -o $@ \
		-L$(OUTDIR) -l$(patsubst lib%,%,$(PROJECT)) $(call abslibrpath,$(OUTDIR)) \
		$(LIBXS_LINK) $(if $(LIBXS_DL),$(call abslibrpath,$(LIBXS_LIBDIR))) $(call cleanld,$(LDFLAGS) $(CLDFLAGS))

# use dir not qdir to avoid quotes
SAMPLES := $(dir $(shell $(if $(GIT),$(GIT) ls-files,ls -1) $(SPLDIR)/*/Makefile 2>/dev/null))
SPLMDS := $(addprefix $(ABSDIR)/,$(shell $(if $(GIT),$(GIT) ls-files,ls -1) \
  $(SPLDIR)/*/README.md 2>/dev/null))
DOCMDS := $(addprefix $(ABSDIR)/,$(filter-out \
    $(DOCDIR)/$(PROJECT)_present.md \
    $(DOCDIR)/$(PROJECT)_libxs.md \
    $(DOCDIR)/$(PROJECT)_samples.md \
    $(DOCDIR)/$(PROJECT)_scripts.md \
    $(DOCDIR)/$(PROJECT)_contrib.md, \
  $(shell $(if $(GIT),$(GIT) ls-files,ls -1) \
    $(DOCDIR)/$(PROJECT)_*.md 2>/dev/null)))
INSTMDS := $(DOCMDS) $(addprefix $(ABSDIR)/,$(shell $(if $(GIT),$(GIT) ls-files,ls -1) \
    $(DOCDIR)/index.md $(DOCDIR)/LICENSE.md 2>/dev/null))
TSTSRC := $(shell $(if $(GIT),$(GIT) ls-files,ls -1) $(TSTDIR)/*.c 2>/dev/null)
TSTMDS := $(patsubst $(TSTDIR)/%.c,$(DOCDIR)/tests/%.md,$(TSTSRC))

.PHONY: samples $(SAMPLES)
samples: $(SAMPLES)
$(SAMPLES): $(if $(wildcard $(OUTDIR)/$(PROJECT).$(SLIBEXT) $(OUTDIR)/$(PROJECT).$(DLIBEXT)),libs)
	@$(FLOCK) $@ "$(MAKE)"

.PHONY: test-all
test-all: tests

.PHONY: test
test: tests

.PHONY: drytest
drytest: build-tests

.PHONY: build-tests
build-tests: $(if $(wildcard $(OUTDIR)/$(PROJECT).$(SLIBEXT) $(OUTDIR)/$(PROJECT).$(DLIBEXT)),libs)
	@$(FLOCK) $(ROOTDIR)/$(TSTDIR) "$(MAKE) --no-print-directory"

.PHONY: tests
tests: $(if $(wildcard $(OUTDIR)/$(PROJECT).$(SLIBEXT) $(OUTDIR)/$(PROJECT).$(DLIBEXT)),libs)
	@$(FLOCK) $(ROOTDIR)/$(TSTDIR) "$(MAKE) --no-print-directory test"

$(DOCDIR)/index.md: $(DOCDIR)/.make $(ROOTDIR)/Makefile $(ROOTDIR)/README.md
	@$(SED) $(DOC_MD_SED) <$(ROOTDIR)/README.md >$@
	@$(CP) $(ROOTDIR)/LICENSE.md $(DOCDIR)/LICENSE.md

$(DOCDIR)/$(PROJECT)_scripts.md: $(DOCDIR)/.make $(ROOTDIR)/Makefile $(ROOTSCR)/README.md
	@$(SED) $(DOC_MD_SED) <$(ROOTSCR)/README.md >$@

$(DOCDIR)/$(PROJECT)_samples.md: $(DOCDIR)/.make $(DOCDIR)/$(SPLDIR)/.make $(ROOTDIR)/Makefile $(SPLMDS)
	@for MD in $(SPLMDS); do \
		$(SED) $(DOC_MD_SED) \
			<$${MD} >$(DOCDIR)/$(SPLDIR)/$(PROJECT)_$$(basename $$(dirname $${MD})).md; \
	done
	@for MD in $(SPLMDS); do cat $${MD} && echo; done | $(SED) \
		-e 's/^#/##/' \
		$(DOC_HTML_SED) \
		-e '/^----*$$/d' \
		-e '1s/^/# [$(PROJUPP) Samples](https:\/\/github.com\/hfp\/$(PROJECT)\/raw\/main\/$(DOCDIR)\/$(PROJECT)_samples.pdf)\n\n/' \
		>$@

MDAUTHOR := Hans\ Pabst
$(DOCDIR)/$(PROJECT).$(DOCEXT): $(DOCDIR)/.make $(ROOTDIR)/Makefile $(DOCDIR)/index.md $(DOCDIR)/$(PROJECT)_scripts.md $(DOCDIR)/$(PROJECT)_contrib.md $(DOCMDS)
	@cd $(ROOTDIR)/$(DOCDIR) && ( \
		cat $(ABSDIR)/$(DOCDIR)/index.md && echo && \
		echo "# $(PROJUPP) Domains" && \
		for DOC in $(DOCMDS); do \
			$(SED) "s/^\(##*\) /#\1 /" $${DOC} && echo; \
		done && \
		echo "# Appendix" && \
		$(SED) "s/^\(##*\) /#\1 /" $(ABSDIR)/$(DOCDIR)/$(PROJECT)_present.md && echo && \
		$(SED) "s/^\(##*\) /#\1 /" $(ABSDIR)/$(DOCDIR)/$(PROJECT)_scripts.md && echo && \
		$(SED) "s/^\(##*\) /#\1 /" $(ABSDIR)/$(DOCDIR)/$(PROJECT)_contrib.md && echo; ) \
	| $(SED) $(DOC_HTML_SED) \
	| $(call md2pdf,$(PROJUPP) Documentation,$(MDAUTHOR),$(call qndir,$@))

MDFILE := $(ROOTDIR)/$(DOCDIR)/$(PROJECT)_samples.md
DOCFILE := $(if $(filter file,$(origin MDFILE)),$(DOCDIR)/$(PROJECT)_samples,$(basename $(MDFILE))).$(DOCEXT)
$(DOCFILE): $(ROOTDIR)/Makefile $(MDFILE)
	@cat $(MDFILE) | $(call md2pdf, \
		$(if $(filter file,$(origin MDFILE)),$(PROJUPP) Sample Code Summary), \
		$(if $(filter file,$(origin MDFILE)),$(MDAUTHOR)),$@)

.PHONY: documentation
documentation: $(POLICYMDS) $(DOCDIR)/$(PROJECT).$(DOCEXT) $(DOCFILE)

.PHONY: mkdocs
mkdocs: $(POLICYMDS) mkdocs-tests $(ROOTDIR)/$(DOCDIR)/index.md
#	@mkdocs build --clean
	@mkdocs serve

.PHONY: mkslides
SLIDES ?= stencil
mkslides:
#	@mkslides build $(DOCDIR)/$(SLIDES) -d site/$(SLIDES)
	@mkslides serve $(DOCDIR)/$(SLIDES)

# The deck as a PDF with selectable text, through LIBXS's scripts/deck2typst.py:
# it needs pandoc and "pip install typst", and names what is missing.
.PHONY: mkslides-pdf
mkslides-pdf:
	@if [ -e "$(LIBXSROOT)/scripts/deck2typst.py" ]; then \
		$(PYTHON) $(LIBXSROOT)/scripts/deck2typst.py $(ROOTDIR)/$(DOCDIR)/$(SLIDES)/index.md \
			$(ROOTDIR)/$(DOCDIR)/$(PROJECT)_$(SLIDES).pdf; \
	else \
		echo "mkslides-pdf: no LIBXS with scripts/deck2typst.py (LIBXSROOT)" >&2; \
		exit 1; \
	fi

.PHONY: mkdocs-tests
mkdocs-tests: $(TSTMDS)

# a test's own description (tests/NAME.md) opens its page in place of the generic one
$(foreach MD,$(wildcard $(TSTDIR)/*.md),$(eval $(DOCDIR)/tests/$(notdir $(MD)): $(MD)))
$(DOCDIR)/tests/%.md: $(TSTDIR)/%.c $(DOCDIR)/tests/.make
	@if [ -e $(TSTDIR)/$*.md ]; then \
		cat $(TSTDIR)/$*.md >$@; \
	else \
		TITLE=$$(printf '%s\n' "$*" | $(SED) \
			-e 's/_/ /g' \
			-e 's/-/ /g' \
			-e 's/\<\(.\)/\u\1/g' \
			-e 's/\<Fp32\>/FP32/g' -e 's/\<Fp32f\>/FP32f/g' \
			-e 's/\<Fp64\>/FP64/g' -e 's/\<Fp64f\>/FP64f/g' \
			-e 's/\<Ozaki2\>/Ozaki-2/g' -e 's/\<Ptx\>/PTX/g' -e 's/\<Smm\>/SMM/g'); \
		echo "# $${TITLE}" >$@; \
		echo "" >>$@; \
		echo "$${TITLE} test source." >>$@; \
	fi
	@echo "" >>$@
	@echo '```c'  >>$@
	@echo '--8<-- "tests/$*.c"' >>$@
	@echo '```'   >>$@

.PHONY: clean
clean:
ifneq ($(call qapath,$(BLDDIR)),$(ROOTDIR))
ifneq ($(call qapath,$(BLDDIR)),$(HEREDIR))
	@-rm -rf $(BLDDIR)
endif
endif
ifneq (,$(wildcard $(BLDDIR))) # still exists
	@-rm -f $(OBJFILES) $(FTNOBJS)
	@-rm -f $(BLDDIR)/*.gcno $(BLDDIR)/*.gcda $(BLDDIR)/*.gcov
endif

.PHONY: realclean
realclean: clean
	@-rm -f $(ROOTSRC)/libxstream_syrk_kernels.h $(ROOTSRC)/libxstream_ozaki_kernels.h
ifneq ($(call qapath,$(BLDTOP)),$(ROOTDIR))
ifneq ($(call qapath,$(BLDTOP)),$(HEREDIR))
	@-rm -rf $(BLDTOP)
endif
endif
ifneq ($(call qapath,$(OUTTOP)),$(ROOTDIR))
ifneq ($(call qapath,$(OUTTOP)),$(HEREDIR))
	@-rm -rf $(OUTTOP)
endif
endif
ifneq (,$(wildcard $(OUTTOP))) # still exists
	@-rm -f $(OUTTOP)/$(PROJECT)*.$(SLIBEXT) $(OUTTOP)/$(PROJECT)*.$(DLIBEXT)*
	@-rm -rf $(PPKGDIR) $(PCMKDIR)
endif
ifneq ($(call qapath,$(BINDIR)),$(ROOTDIR))
ifneq ($(call qapath,$(BINDIR)),$(HEREDIR))
	@-rm -rf $(BINDIR)
endif
endif
	@-rm -f $(INCDIR)/$(PROJECT)_version.h

.PHONY: deepclean
deepclean: realclean
	@find . -type f \( -name .make -or -name .state \) -exec rm {} \;

.PHONY: reformat
reformat: $(SRCFILES) $(HEADERS_MAIN) $(wildcard $(ROOTINC)/$(PROJECT)_macros.h $(ROOTINC)/opencl/*.h)
	$(ROOTSCR)/tool_clangformat.sh -style=file:$(ROOTDIR)/.clang-format -i $^

.PHONY: distclean
distclean: deepclean
	@find $(ROOTDIR)/$(SPLDIR) $(ROOTDIR)/$(TSTDIR) -type f -name Makefile -exec $(FLOCK) {} \
		"$(MAKE) --no-print-directory deepclean" \; 2>/dev/null || true
	@find . -maxdepth 1 -name '$(PROJECT)*' -not -name '*.in' -not -name '$(PROJECT)' -exec rm -rf {} +

# remove existing PREFIX
CLEAN ?= 0

# install the header-only implementation sources
HEADER_ONLY ?= 0

.PHONY: install-minimal
install-minimal: $(PROJECT)
ifneq ($(PREFIX),$(ABSDIR))
	@echo
ifneq (0,$(CLEAN))
#ifneq (,$(findstring ?$(HOMEDIR),?$(call qapath,$(PREFIX))))
	@if [ -d $(PREFIX) ]; then echo "$(PROJUPP) removing $(PREFIX)..." && rm -rf $(PREFIX) || true; fi
#endif
endif
	@echo "$(PROJUPP) installing libraries..."
	@$(MKDIR) -p $(PREFIX)/$(POUTDIR)
	@$(CP) -va $(OUTDIR)/$(PROJECT).$(DLIBEXT)* $(PREFIX)/$(POUTDIR) 2>/dev/null || true
	@$(CP) -v  $(OUTDIR)/$(PROJECT).$(SLIBEXT)  $(PREFIX)/$(POUTDIR) 2>/dev/null || true
	@if [ -e $(OUTDIR)/libxstream_icd.$(DLIBEXT) ]; then \
		$(CP) -va $(OUTDIR)/libxstream_icd.$(DLIBEXT).* $(PREFIX)/$(POUTDIR); \
	fi
	@if [ -e $(OUTDIR)/libxstream_mkl.$(DLIBEXT) ]; then \
		$(CP) -v $(OUTDIR)/libxstream_mkl.$(DLIBEXT) $(PREFIX)/$(POUTDIR); \
	fi
	@if [ -e $(OUTDIR)/libxstream_mpsd ]; then \
		$(MKDIR) -p $(PREFIX)/$(PBINDIR) && $(CP) -v $(OUTDIR)/libxstream_mpsd $(PREFIX)/$(PBINDIR); \
	fi
	@echo
	@echo "$(PROJUPP) installing pkg-config and CMake config files..."
	@$(MKDIR) -p $(PREFIX)/$(PPKGDIR)
	@$(CP) -va $(PPKGDIR)/*.pc $(PREFIX)/$(PPKGDIR) 2>/dev/null || true
	@$(MKDIR) -p $(PREFIX)/$(PCMKDIR)
	@$(CP) -v $(PCMKDIR)/*.cmake $(PREFIX)/$(PCMKDIR) 2>/dev/null || true
	@if [ ! -e $(PREFIX)/$(PMODDIR)/$(PROJECT).env ]; then \
		$(MKDIR) -p $(PREFIX)/$(PMODDIR); \
		$(CP) -v $(OUTDIR)/$(PROJECT).env $(PREFIX)/$(PMODDIR) 2>/dev/null || true; \
	fi
	@echo
	@echo "$(PROJUPP) installing interface..."
	@$(MKDIR) -p $(PREFIX)/$(PINCDIR)
	@$(CP) -v  $(HEADERS_MAIN) $(PREFIX)/$(PINCDIR)
	@$(CP) -v  $(INCDIR)/$(PROJECT)_version.h $(PREFIX)/$(PINCDIR)
	@$(CP) -v  $(INCDIR)/$(PROJECT).h $(PREFIX)/$(PINCDIR)
	@$(CP) -va $(INCDIR)/*.mod* $(PREFIX)/$(PINCDIR) 2>/dev/null || true
	@$(MKDIR) -p $(PREFIX)/$(PINCDIR)/opencl
	@$(CP) -v  $(ROOTINC)/opencl/*.h $(PREFIX)/$(PINCDIR)/opencl
	@echo
ifneq (0,$(HEADER_ONLY))
	@echo "$(PROJUPP) installing header-only..."
	@$(MKDIR) -p $(PREFIX)/$(PINCDIR)/$(PSRCDIR)
	@$(CP) -r $(ROOTSRC)/* $(PREFIX)/$(PINCDIR)/$(PSRCDIR)
# regenerate header-only
	@$(ROOTSCR)/tool_source.sh $(PSRCDIR) >$(PREFIX)/$(PINCDIR)/$(PROJECT)_source.h
	@echo
endif
	@echo "$(PROJUPP) installing support scripts..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(SCRDIR)
	@$(CP) -v $(ROOTSCR)/tool_opencl.sh $(PREFIX)/$(PSHRDIR)/$(SCRDIR)
	@echo
	@echo "$(PROJUPP) installing OpenCL SMM support files..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm/kernels
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm/params
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/smm_acc.c $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/smm_kernel.c $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/smm_params.c $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/smm_trans.c $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/smm_acc_opencl.h $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/acc.h $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/acc_bench.h $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/acc_libsmm.h $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/kernels/*.cl $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm/kernels
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/tune_multiply.py $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/tune_multiply.sh $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/params/*.bin $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm/params 2>/dev/null || true
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/smm/params/*.csv $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm/params 2>/dev/null || true
	@$(ROOTSCR)/tool_opencl.sh \
		$(ROOTDIR)/$(SPLDIR)/smm/kernels/*.cl \
		$(ROOTDIR)/$(SPLDIR)/smm/params/*.csv \
		$(PREFIX)/$(PSHRDIR)/$(SPLDIR)/smm/smm_kernels.h
	@echo
	@echo "$(PROJUPP) installing OpenCL DBM support files..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/dbm/kernels
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/dbm/dbm_opencl.c $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/dbm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/dbm/dbm_opencl.h $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/dbm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/dbm/dbm.mk $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/dbm
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/dbm/kernels/*.cl $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/dbm/kernels
	@$(ROOTSCR)/tool_opencl.sh -p "" -I $(ROOTDIR)/libxstream \
		$(ROOTDIR)/$(SPLDIR)/dbm/kernels/multiply.cl \
		$(PREFIX)/$(PSHRDIR)/$(SPLDIR)/dbm/dbm_kernels.h
	@echo
	@echo "$(PROJUPP) installing OpenCL stencil support files..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/stencil/kernels
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/stencil/stencil_opencl.c $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/stencil
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/stencil/stencil_opencl.h $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/stencil
	@$(CP) -v $(ROOTDIR)/$(SPLDIR)/stencil/kernels/*.cl $(PREFIX)/$(PSHRDIR)/$(SPLDIR)/stencil/kernels
	@$(ROOTSCR)/tool_opencl.sh -p "" \
		$(ROOTDIR)/$(SPLDIR)/stencil/kernels/stencil_bf16.cl \
		$(ROOTDIR)/$(SPLDIR)/stencil/kernels/stencil_fp32.cl \
		$(ROOTDIR)/$(SPLDIR)/stencil/kernels/stencil_int8.cl \
		$(PREFIX)/$(PSHRDIR)/$(SPLDIR)/stencil/stencil_kernels.h
endif

.PHONY: install
install: install-minimal
ifneq ($(PREFIX),$(ABSDIR))
	@echo
	@echo "$(PROJUPP) installing documentation..."
	@$(MKDIR) -p $(PREFIX)/$(PDOCDIR)
	@$(CP) -va $(ROOTDIR)/$(DOCDIR)/*.pdf $(PREFIX)/$(PDOCDIR)
	@$(CP) -va $(INSTMDS) $(PREFIX)/$(PDOCDIR)
#	@$(CP) -v  $(ROOTDIR)/SECURITY.md $(PREFIX)/$(PDOCDIR) || true
#	@$(CP) -v  $(ROOTDIR)/version.txt $(PREFIX)/$(PDOCDIR) || true
	@$(SED) "s/^\"//;s/\\\n\"$$//;/STATIC=/d" $(DIRSTATE)/.state >$(PREFIX)/$(PDOCDIR)/build.txt 2>/dev/null || true
	@$(MKDIR) -p $(PREFIX)/$(LICFDIR)
ifneq ($(call qapath,$(PREFIX)/$(PDOCDIR)/LICENSE.md),$(call qapath,$(PREFIX)/$(LICFDIR)/$(LICFILE)))
	@$(MV) $(PREFIX)/$(PDOCDIR)/LICENSE.md $(PREFIX)/$(LICFDIR)/$(LICFILE)
endif
endif

.PHONY: install-all
install-all: install build-tests
ifneq ($(PREFIX),$(ABSDIR))
	@echo
	@echo "$(PROJUPP) installing tests..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(PTSTDIR)
	@$(CP) -v $(basename $(wildcard $(ROOTDIR)/$(TSTDIR)/*.c)) $(PREFIX)/$(PSHRDIR)/$(PTSTDIR) 2>/dev/null || true
endif

.PHONY: install-dev
install-dev: install
ifneq ($(PREFIX),$(ABSDIR))
	@if test -t 0; then \
		echo; \
		echo "================================================================================"; \
		echo "Installing development tools does not respect a common PREFIX, e.g., /usr/local."; \
		echo "For development, consider checking out https://github.com/hfp/$(PROJECT),"; \
		echo "or perform plain \"install\" (or \"install-all\")."; \
		echo "Hit CTRL-C to abort, or wait $(WAIT) seconds to continue."; \
		echo "--------------------------------------------------------------------------------"; \
		sleep $(WAIT); \
	fi
	@echo
	@echo "$(PROJUPP) tool scripts..."
	@$(MKDIR) -p $(PREFIX)/$(SCRDIR)
	@$(CP) -v $(ROOTSCR)/tool_checkenvars.sh $(PREFIX)/$(SCRDIR) 2>/dev/null || true
endif

.PHONY: install-realall
install-realall: install-all install-dev samples
ifneq ($(PREFIX),$(ABSDIR))
	@echo
	@echo "$(PROJUPP) installing samples..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(SPLDIR)
	@for SAMPLE in $(SAMPLES); do \
		$(CP) -v $(addprefix $(ROOTDIR)/$(SPLDIR)/$${SAMPLE}/,*.x) $(PREFIX)/$(PSHRDIR)/$(SPLDIR) 2>/dev/null || true; \
	done
endif

ALIAS_INCDIR := $(subst $$$$,$(if $(findstring $$$$/,$$$$$(PINCDIR)),,\$${prefix}/),$(subst $$$$$(ALIAS_PREFIX),\$${prefix},$$$$$(PINCDIR)))
ALIAS_LIBDIR := $(subst $$$$,$(if $(findstring $$$$/,$$$$$(POUTDIR)),,\$${prefix}/),$(subst $$$$$(ALIAS_PREFIX),\$${prefix},$$$$$(POUTDIR)))

# Consumers linking statically must resolve the OpenCL and OpenMP runtimes.
# OMP is already resolved to 0 here if no OpenMP flag was detected. Drop any
# include path OMPFLAG_FORCE carries: it belongs to compiling, not linking.
ALIAS_PRIVLIBS :=
ifneq (0,$(OCL))
	# Not OCL_ICD_LINK: it names the build host's loader by absolute path.
	ALIAS_PRIVLIBS += $(shell pkg-config --libs OpenCL 2>/dev/null || echo "-lOpenCL")
endif
ifneq (,$(filter-out 0,$(OMP)))
	ALIAS_PRIVLIBS += $(filter-out -I%,$(OMPFLAG_FORCE))
endif

PCTEMPLATE := $(ROOTSCR)/$(PROJECT).pc.in
PCSUBST_BASE = $(SED) \
  -e 's|@PROJECT@|$(PROJECT)|g' \
  -e 's|@DESCRIPTION@|OpenCL-based accelerator backend providing streams, events, and device memory management|g' \
  -e 's|@URL@|https://github.com/hfp/$(PROJECT)/|g' \
  -e 's|@VERSION@|$(VERSION_STRING)|g' \
  -e 's|@PREFIX@|$(ALIAS_PREFIX)|g' \
  -e 's|@INCLUDEDIR@|$(ALIAS_INCDIR)|g' \
  -e 's|@LIBDIR@|$(ALIAS_LIBDIR)|g' \
	$(if $(LIBXS)$(LIBXS_PC),-e 's|@PC_CFLAGS@|-D__LIBXS -D__LIBXSTREAM|g',-e 's|@PC_CFLAGS@|-D__LIBXSTREAM|g') \
  $(if $(ALIAS_PRIVLIBS),-e 's|@LIBS_PRIVATE@|Libs.private: $(ALIAS_PRIVLIBS)|g', \
    -e 's|@LIBS_PRIVATE@||g')

ifeq (,$(filter-out 0 2,$(BUILD)))
$(PPKGDIR)/$(PROJECT)-static.pc: $(OUTDIR)/$(PROJECT).$(SLIBEXT) $(PPKGDIR)/.make $(PCTEMPLATE)
	@$(PCSUBST_BASE) \
	  -e 's|@LIBS@|$${libdir}/$(PROJECT).$(SLIBEXT)|g' \
    $(if $(LIBXS)$(LIBXS_PC),-e 's|@REQUIRES@|Requires: libxs-static|g',-e 's|@REQUIRES@||g') <$(PCTEMPLATE) >$@
	@$(MKDIR) -p $(OUTDIR)/pkgconfig && $(SED) -e 's|^libdir=\(..*\)$$|libdir=\1/$(LIBARCH)|' <$@ >$(OUTDIR)/pkgconfig/$(notdir $@)
  ifeq (,$(filter-out 0 2,$(BUILD)))
	@ln -fs $(notdir $@) $(PPKGDIR)/$(PROJECT).pc
	@ln -fs $(notdir $@) $(OUTDIR)/pkgconfig/$(PROJECT).pc
  endif
else
.PHONY: $(PPKGDIR)/$(PROJECT)-static.pc
endif

ifeq (,$(filter-out 1 2,$(BUILD)))
$(PPKGDIR)/$(PROJECT)-shared.pc: $(OUTDIR)/$(PROJECT).$(DLIBEXT) $(PPKGDIR)/.make $(PCTEMPLATE)
	@$(PCSUBST_BASE) \
	  -e 's|@LIBS@|-L$${libdir} -l$(patsubst lib%,%,$(PROJECT))|g' \
    $(if $(LIBXS)$(LIBXS_PC),-e 's|@REQUIRES@|Requires: libxs|g',-e 's|@REQUIRES@||g') <$(PCTEMPLATE) >$@
	@$(MKDIR) -p $(OUTDIR)/pkgconfig && $(SED) -e 's|^libdir=\(..*\)$$|libdir=\1/$(LIBARCH)|' <$@ >$(OUTDIR)/pkgconfig/$(notdir $@)
  ifeq (,$(filter-out 1,$(BUILD)))
	@ln -fs $(notdir $@) $(PPKGDIR)/$(PROJECT).pc
	@ln -fs $(notdir $@) $(OUTDIR)/pkgconfig/$(PROJECT).pc
  endif
else
.PHONY: $(PPKGDIR)/$(PROJECT)-shared.pc
endif

.PHONY: FORCE
FORCE:

$(PPKGDIR)/$(PROJECT)-static.pc: FORCE
$(PPKGDIR)/$(PROJECT)-shared.pc: FORCE
$(PCMKDIR)/$(PROJECT)Config.cmake: $(ROOTSCR)/$(PROJECT)Config.cmake $(PCMKDIR)/.make FORCE
	@$(SED) -e 's|@LIBXSTREAM_OMP@|$(if $(filter-out 0,$(OMP)),ON,OFF)|g' <$< >$@
	@$(CP) $(ROOTSCR)/$(PROJECT)Samples.cmake $(PCMKDIR)
	@$(SED) -e 's|@VERSION@|$(VERSION_STRING)|g' \
		<$(ROOTSCR)/$(PROJECT)ConfigVersion.cmake.in >$(PCMKDIR)/$(PROJECT)ConfigVersion.cmake
	@$(MKDIR) -p $(OUTDIR)/cmake/$(PROJECT) && $(CP) $(PCMKDIR)/$(PROJECT)*.cmake $(OUTDIR)/cmake/$(PROJECT)

$(OUTDIR)/$(PROJECT).env: $(OUTDIR)/.make $(INCDIR)/$(PROJECT).h
	@echo "#%Module1.0" >$@
	@echo >>$@
	@echo "module-whatis \"$(PROJUPP) $(VERSION_STRING)\"" >>$@
	@echo >>$@
	@echo "set PREFIX \"$(ALIAS_PREFIX)\"" >>$@
	@echo "prepend-path PATH \"\$$PREFIX/bin\"" >>$@
	@echo "prepend-path LD_LIBRARY_PATH \"\$$PREFIX/lib\"" >>$@
	@echo >>$@
	@echo "prepend-path PKG_CONFIG_PATH \"\$$PREFIX/lib/pkgconfig\"" >>$@
	@echo "prepend-path LIBRARY_PATH \"\$$PREFIX/lib\"" >>$@
	@echo "prepend-path CPATH \"\$$PREFIX/include\"" >>$@

.PHONY: deb
deb:
	@if [ "$$(command -v git)" ]; then \
		VERSION_ARCHIVE_SONAME=$$($(ROOTSCR)/tool_version.sh $(PROJECT) 1); \
		VERSION_ARCHIVE=$$($(ROOTSCR)/tool_version.sh $(PROJECT) 5); \
	fi; \
	if [ "$${VERSION_ARCHIVE}" ] && [ "$${VERSION_ARCHIVE_SONAME}" ]; then \
		ARCHIVE_AUTHOR_NAME="$$(git config user.name)"; \
		ARCHIVE_AUTHOR_MAIL="$$(git config user.email)"; \
		ARCHIVE_NAME=$(PROJECT)$${VERSION_ARCHIVE_SONAME}; \
		ARCHIVE_DATE="$$(LANG=C date -R)"; \
		if [ "$${ARCHIVE_AUTHOR_NAME}" ] && [ "$${ARCHIVE_AUTHOR_MAIL}" ]; then \
			ARCHIVE_AUTHOR="$${ARCHIVE_AUTHOR_NAME} <$${ARCHIVE_AUTHOR_MAIL}>"; \
		else \
			echo "Warning: Please git-config user.name and user.email!"; \
			if [ "$${ARCHIVE_AUTHOR_NAME}" ] || [ "$${ARCHIVE_AUTHOR_MAIL}" ]; then \
				ARCHIVE_AUTHOR="$${ARCHIVE_AUTHOR_NAME}$${ARCHIVE_AUTHOR_MAIL}"; \
			fi \
		fi; \
		if ! [ -e $${ARCHIVE_NAME}_$${VERSION_ARCHIVE}.orig.tar.gz ]; then \
			git archive --prefix $${ARCHIVE_NAME}-$${VERSION_ARCHIVE}/ \
				-o $${ARCHIVE_NAME}_$${VERSION_ARCHIVE}.orig.tar.gz $(VERSION_RELEASE); \
		fi; \
		tar xf $${ARCHIVE_NAME}_$${VERSION_ARCHIVE}.orig.tar.gz; \
		cd $${ARCHIVE_NAME}-$${VERSION_ARCHIVE}; \
		$(MKDIR) -p debian/source; cd debian/source; \
		echo "3.0 (quilt)" >format; \
		cd ..; \
		echo "Source: $${ARCHIVE_NAME}" >control; \
		echo "Section: libs" >>control; \
		echo "Homepage: https://github.com/hfp/$(PROJECT)/" >>control; \
		echo "Vcs-Git: https://github.com/hfp/$(PROJECT)/$(PROJECT).git" >>control; \
		echo "Maintainer: $${ARCHIVE_AUTHOR}" >>control; \
		echo "Priority: optional" >>control; \
		echo "Build-Depends: debhelper (>= 13)" >>control; \
		echo "Standards-Version: 3.9.8" >>control; \
		echo >>control; \
		echo "Package: $${ARCHIVE_NAME}" >>control; \
		echo "Section: libs" >>control; \
		echo "Architecture: amd64" >>control; \
		echo "Depends: \$${shlibs:Depends}, \$${misc:Depends}" >>control; \
		echo "Description: Specialized tensor operations" >>control; \
		wget -T $(TIMEOUT) -qO- "https://api.github.com/repos/$(PROJECT)/$(PROJECT)" \
		| $(SED) -n 's/ *\"description\": \"\(..*\)\".*/\1/p' \
		| fold -s -w 79 | $(SED) -e 's/^/ /' -e 's/[[:space:]][[:space:]]*$$//' >>control; \
		echo "$${ARCHIVE_NAME} ($${VERSION_ARCHIVE}-$(VERSION_PACKAGE)) UNRELEASED; urgency=low" >changelog; \
		echo >>changelog; \
		wget -T $(TIMEOUT) -qO- "https://api.github.com/repos/$(PROJECT)/$(PROJECT)/releases/tags/$${VERSION_ARCHIVE}" \
		| $(SED) -n 's/ *\"body\": \"\(..*\)\".*/\1/p' \
		| $(SED) -e 's/\\r\\n/\n/g' -e 's/\\"/"/g' -e 's/\[\([^]]*\)\]([^)]*)/\1/g' \
		| $(SED) -n 's/^\* \(..*\)/\* \1/p' \
		| fold -s -w 78 | $(SED) -e 's/^/  /g' -e 's/^  \* /\* /' -e 's/^/  /' -e 's/[[:space:]][[:space:]]*$$//' >>changelog; \
		echo >>changelog; \
		echo " -- $${ARCHIVE_AUTHOR}  $${ARCHIVE_DATE}" >>changelog; \
		echo "#!/usr/bin/make -f" >rules; \
		echo "export DH_VERBOSE = 1" >>rules; \
		echo >>rules; \
		echo "%:" >>rules; \
		$$(which echo) -e "\tdh \$$@" >>rules; \
		echo >>rules; \
		echo "override_dh_auto_install:" >>rules; \
		$$(which echo) -e "\tdh_auto_install -- prefix=/usr" >>rules; \
		echo >>rules; \
		echo "13" >compat; \
		$(CP) ../LICENSE.md copyright; \
		rm -f ../$(TSTDIR)/mhd_test.mhd; \
		chmod +x rules; \
		debuild \
			-e PREFIX=debian/$${ARCHIVE_NAME}/usr \
			-e PDOCDIR=share/doc/$${ARCHIVE_NAME} \
			-e LICFILE=copyright \
			-e LICFDIR=../.. \
			-e SONAMELNK=1 \
			-e SYM=1 \
			-us -uc; \
	else \
		echo "Error: Git is unavailable or make-deb runs outside of cloned repository!"; \
	fi
