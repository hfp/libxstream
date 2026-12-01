ROOTDIR = $(abspath $(dir $(firstword $(MAKEFILE_LIST))))
PROJECT := libxstream
DEPDIR = $(ROOTDIR)/../..
SRCDIR = .
INCDIR = .
BLDDIR = obj
OUTDIR = .

CXXFLAGS = $(NULL)
CFLAGS = -Wno-format-nonliteral
DFLAGS = $(NULL)

BLAS = 2
OMP = 1
SYM = 0
OCL = 2

# arguments of dbm_bench.x (acc_bench.x) for the test target
TESTARG ?= $(NULL)

# root directory of LIBXS
LIBXSROOT := $(wildcard $(DEPDIR)/../libxs)
# CP2K source tree (miniapp target only)
CP2K_ROOT ?= $(wildcard $(DEPDIR)/../cp2k)
# miniapp: non-zero links LIBSMM (../smm) for DBM_MULTIPLY_SMM
SMM ?= 0

# include common Makefile artifacts
include $(LIBXSROOT)/Makefile.inc

# setup LIBXS (library or header-only)
ifneq (,$(LIBXSROOT))
  LIBXS_LIBDIR := $(call archlibdir,$(LIBXSROOT),libxs)
  LIBXS_SL := $(call libexists,$(wildcard $(LIBXS_LIBDIR)/libxs.$(SLIBEXT)))
  LIBXS_DL := $(call libexists,$(wildcard $(LIBXS_LIBDIR)/libxs.$(DLIBEXT)))
  LIBXS := $(call libexists,$(wildcard $(LIBXS_LIBDIR)/libxs.$(LIBEXT)))
  LIBXS := $(strip $(if $(LIBXS),$(LIBXS), \
    $(if $(LIBXS_SL),$(LIBXS_SL),$(LIBXS_DL))))
  IFLAGS += -I$(call quote,$(LIBXSROOT))
  ifneq (,$(LIBXS))
    DFLAGS += -D__LIBXS
  else ifneq (,$(wildcard $(LIBXSROOT)/libxs/libxs_source.h))
    DFLAGS += -D__LIBXS -DLIBXS_SOURCE
    LIBXS_SRCDEP := $(wildcard $(LIBXSROOT)/src/*.c) $(wildcard $(LIBXSROOT)/src/*.h)
  endif
endif

# setup LIBXSTREAM (library or header-only)
ifneq (,$(XLIB))
ifneq (,$(LIBXS))
  DFLAGS += -D__LIBXSTREAM
else
  DFLAGS += -D__LIBXSTREAM -DLIBXSTREAM_SOURCE
  XSTREAM_SRCDEP := $(wildcard $(DEPDIR)/src/*.c) $(sort $(wildcard $(DEPDIR)/src/*.h) $(DEPDIR)/src/libxstream_syrk_kernels.h $(DEPDIR)/src/libxstream_ozaki_kernels.h)
endif
else
  XSTREAM_SOURCE := $(wildcard $(DEPDIR)/libxstream/libxstream_source.h)
  ifneq (,$(XSTREAM_SOURCE))
    DFLAGS += -D__LIBXSTREAM -DLIBXSTREAM_SOURCE
    XSTREAM_SRCDEP := $(wildcard $(DEPDIR)/src/*.c) $(sort $(wildcard $(DEPDIR)/src/*.h) $(DEPDIR)/src/libxstream_syrk_kernels.h $(DEPDIR)/src/libxstream_ozaki_kernels.h)
  endif
endif

# include directories
IFLAGS += -I$(call quote,$(DEPDIR))
IFLAGS += -I$(call quote,$(INCDIR))

# kernel source and generated header
SCRDIR := $(DEPDIR)/scripts
KRNELS := $(SRCDIR)/kernels/multiply.cl
GENHDR := $(SRCDIR)/dbm_kernels.h
GENSCR := $(SCRDIR)/tool_opencl.sh
GENARG := -p "" -I $(call quote,$(DEPDIR)/libxstream)

ifneq (0,$(SYM))
  GENARG += -d
endif

# acc_bench and LIBSMM come from the SMM sample, which owns their build knobs
SMMDIR := $(ROOTDIR)/../smm
SMMOBJ := $(addprefix $(SMMDIR)/obj/,acc_bench-c.o smm_acc-c.o smm_trans-c.o smm_params-c.o smm_kernel-c.o)

OUTNAME := dbm_bench
# header-only builds also depend on the sources libxs_source.h and libxstream_source.h include
HEADERS := $(wildcard $(INCDIR)/*.h) $(GENHDR) \
           $(wildcard $(DEPDIR)/libxstream/*.h) \
           $(wildcard $(DEPDIR)/libxstream/opencl/*.h) \
           $(wildcard $(LIBXSROOT)/libxs/*.h) \
           $(LIBXS_SRCDEP) $(XSTREAM_SRCDEP)
CSOURCS := $(SRCDIR)/dbm_opencl.c
COBJCTS := $(patsubst %,$(BLDDIR)/%,$(notdir $(CSOURCS:.c=-c.o)))
OBJECTS := $(COBJCTS)
XFILES := $(OUTDIR)/$(OUTNAME).x

.PHONY: all
all: $(XFILES)

.PHONY: compile
compile: $(OBJECTS)

# generate embedded kernel header from .cl sources
$(GENHDR): $(KRNELS) $(wildcard $(DEPDIR)/libxstream/opencl/*.h) $(GENSCR) Makefile $(LIBXSROOT)/Makefile.inc
	$(GENSCR) $(GENARG) $(KRNELS) $@

# under the lock the top level holds while building ../smm, or both compile the same objects
.PHONY: smm
smm:
	@$(FLOCK) $(SMMDIR) "$(MAKE) compile"

$(SMMOBJ): smm

$(OUTDIR)/$(OUTNAME).x: $(OUTDIR)/.make $(OBJECTS) $(SMMOBJ) $(XLIB) $(LIBXS)
	$(LD) -o $@ $(OBJECTS) $(SMMOBJ) $(XLIB) $(LIBXS) $(SLDFLAGS) $(LDFLAGS) $(CLDFLAGS) $(LIBS)

$(BLDDIR)/%-c.o: $(SRCDIR)/%.c .state $(BLDDIR)/.make $(HEADERS) Makefile $(LIBXSROOT)/Makefile.inc
	$(CC) $(DFLAGS) $(IFLAGS) $(CFLAGS) $(CTARGET) -c $< -o $@

# A negative DBM_MULTIPLY_SMM routes the homogeneous LIBSMM stacks into the DBM kernel. The
# verbose output is what proves it ran: otherwise LIBSMM's own kernel passes the same check.
.PHONY: test
test: $(XFILES)
	@OUTPUT=$$(DBM_MULTIPLY_SMM=-1 LIBXSTREAM_VERBOSE=2 $(OUTDIR)/$(OUTNAME).x $(TESTARG) 2>&1); \
	RESULT=$$?; echo "$${OUTPUT}"; \
	if [ "0" != "$${RESULT}" ]; then exit $${RESULT}; fi; \
	if ! echo "$${OUTPUT}" | grep -q "DBM-kernel"; then \
		echo "ERROR: the DBM kernel did not run"; exit 1; \
	fi

# CP2K builds dbm_miniapp.x, taking the DBM backend from this directory
.PHONY: miniapp
miniapp:
	$(if $(CP2K_ROOT),,$(error CP2K_ROOT is not set))
	@$(MAKE) -C $(CP2K_ROOT)/src/dbm OPENCL=1 SMM=$(SMM) \
		LIBXSTREAMROOT=$(call quote,$(abspath $(DEPDIR))) \
		LIBXSROOT=$(call quote,$(abspath $(LIBXSROOT)))

.PHONY: clean
clean:
ifneq ($(call qapath,$(BLDDIR)),$(ROOTDIR))
ifneq ($(call qapath,$(BLDDIR)),$(call qapath,.))
	@-rm -rf $(BLDDIR)
endif
endif
ifneq (,$(wildcard $(BLDDIR))) # still exists
	@-rm -f $(OBJECTS)
endif

.PHONY: realclean
realclean: clean
ifneq ($(call qapath,$(OUTDIR)),$(ROOTDIR))
ifneq ($(call qapath,$(OUTDIR)),$(call qapath,.))
	@-rm -rf $(OUTDIR)
endif
endif
ifneq (,$(wildcard $(OUTDIR))) # still exists
	@-rm -f $(XFILES)
endif
	@-rm -f $(GENHDR)

.PHONY: deepclean
deepclean: realclean
	@-rm -f .make .state

# Relink when only the link flags changed: those are tracked apart from .state so
# that a link-only change no longer recompiles every object, which leaves the link
# as the one step that still has to see them.
$(XFILES): $(LNKSTATE)

# header-only: the library's embedded kernels are generated (not tracked)
$(DEPDIR)/src/libxstream_syrk_kernels.h $(DEPDIR)/src/libxstream_ozaki_kernels.h: $(wildcard $(DEPDIR)/src/kernels/libxstream_*.cl)
	@$(FLOCK) $(DEPDIR) "$(MAKE) --no-print-directory kernels"
