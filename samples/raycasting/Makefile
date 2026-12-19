ROOTDIR = $(abspath $(dir $(firstword $(MAKEFILE_LIST))))
PROJECT := libxstream
DEPDIR = $(ROOTDIR)/../..
SRCDIR = .
INCDIR = .
BLDDIR = obj
OUTDIR = .

CXXFLAGS = $(NULL)
CFLAGS = -Wno-format-nonliteral
DFLAGS = $(if $(DEGLIMIT),-DRAYCASTING_DEGLIMIT=$(DEGLIMIT) -DBEZIER_MAXDEG=$(DEGLIMIT))

BLAS = 0
OMP = 1
SYM = 0
OCL = 2
SSE = 0

# arguments of raycasting.x for the test target: scene, width, height, frames, sub-patches
TESTARG ?= data/utah_teapot.iv 256 192 4 3
# arguments of the bench target: a scene of one's own (models/bench.iv) if present, else the duck
BENCHARG ?= $(firstword $(wildcard models/bench.iv) data/nrbduck.iv) 1280 720 64 3

# root directory of LIBXS
LIBXSROOT := $(wildcard $(DEPDIR)/../libxs)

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
# the host reference compiles the kernel, which includes <opencl/...>
IFLAGS += -I$(call quote,$(DEPDIR)/libxstream)

# kernel source and generated header
SCRDIR := $(DEPDIR)/scripts
KRNELS := $(SRCDIR)/kernels/raycasting.cl
GENHDR := $(SRCDIR)/raycasting_kernels.h
GENSCR := $(SCRDIR)/tool_opencl.sh
GENARG := -p "" -I $(call quote,$(DEPDIR)/libxstream)

ifneq (0,$(SYM))
  GENARG += -d
endif

OUTNAME := raycasting
# header-only builds also depend on the sources libxs_source.h and libxstream_source.h include
HEADERS := $(wildcard $(INCDIR)/*.h) $(GENHDR) \
           $(wildcard $(DEPDIR)/libxstream/*.h) \
           $(wildcard $(DEPDIR)/libxstream/opencl/*.h) \
           $(wildcard $(LIBXSROOT)/libxs/*.h) \
           $(LIBXS_SRCDEP) $(XSTREAM_SRCDEP)
CSOURCS := $(SRCDIR)/raycasting.c $(SRCDIR)/raycasting_replay.c $(SRCDIR)/raycasting_evil.c $(SRCDIR)/raycasting_scene.c \
           $(SRCDIR)/raycasting_cpu.c $(SRCDIR)/raycasting_ref.c $(SRCDIR)/raycasting_cases.c \
           $(SRCDIR)/raycasting_mesh.c
COBJCTS := $(patsubst %,$(BLDDIR)/%,$(notdir $(CSOURCS:.c=-c.o)))
OBJECTS := $(COBJCTS)
# objects of both programs, the sample and the replay of harvested cases
SHARED := $(filter-out $(BLDDIR)/$(OUTNAME)-c.o $(BLDDIR)/$(OUTNAME)_replay-c.o $(BLDDIR)/$(OUTNAME)_evil-c.o,$(COBJCTS))
XFILES := $(OUTDIR)/$(OUTNAME).x $(OUTDIR)/$(OUTNAME)_replay.x $(OUTDIR)/$(OUTNAME)_evil.x

.PHONY: all
all: $(XFILES)

.PHONY: compile
compile: $(OBJECTS)

# generate embedded kernel header from .cl sources
$(GENHDR): $(KRNELS) $(wildcard $(DEPDIR)/libxstream/opencl/*.h) $(GENSCR) Makefile $(LIBXSROOT)/Makefile.inc
	$(GENSCR) $(GENARG) $(KRNELS) $@

$(OUTDIR)/%.x: $(OUTDIR)/.make $(BLDDIR)/%-c.o $(SHARED) $(XLIB) $(LIBXS)
	$(LD) -o $@ $(BLDDIR)/$*-c.o $(SHARED) $(XLIB) $(LIBXS) $(SLDFLAGS) $(LDFLAGS) $(CLDFLAGS) $(LIBS)

$(BLDDIR)/%-c.o: $(SRCDIR)/%.c .state $(BLDDIR)/.make $(HEADERS) Makefile $(LIBXSROOT)/Makefile.inc
	$(CC) $(DFLAGS) $(IFLAGS) $(CFLAGS) $(CTARGET) -c $< -o $@

# the host compiles the kernel as well (reference)
$(BLDDIR)/raycasting_cpu-c.o: $(KRNELS)

# compares every frame with the host reference (exit status)
.PHONY: test
test: $(XFILES)
	RAYCASTING_CHECK=1 RAYCASTING_PREVIEW=0 $(OUTDIR)/$(OUTNAME).x $(TESTARG)
	RAYCASTING_SOLVER=0 RAYCASTING_CHECK=1 RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x data/sphere.iv 128 96 2 3
	RAYCASTING_SOLVER=1 RAYCASTING_CHECK=1 RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x data/sphere.iv 128 96 2 3
	RAYCASTING_ROOTS=4 RAYCASTING_CHECK=1 RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x data/torus.iv 128 96 2 3
	RAYCASTING_BVH=0 RAYCASTING_CHECK=1 RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x $(TESTARG)
	RAYCASTING_CHECK=3 RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x data/shapes.iv 160 120 4 3
	RAYCASTING_CHECK=3 RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x data/scenegraph.iv 160 120 4 3
	RAYCASTING_CHECK=1 RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x data/surf_deg7.iv 128 96 2 3
	RAYCASTING_CHECK=1 RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x data/trimmed_surf.iv 128 96 2 3
	RAYCASTING_SOLVER=0 RAYCASTING_NORMALIZE=0 RAYCASTING_REPARAM=8 RAYCASTING_HARVEST=$(BLDDIR)/test.cases RAYCASTING_PREVIEW=0 RAYCASTING_PNG= \
	  $(OUTDIR)/$(OUTNAME).x data/sphere.iv 128 96 2 3
	$(OUTDIR)/$(OUTNAME)_replay.x $(BLDDIR)/test.cases

.PHONY: bench
bench: $(XFILES)
	@for SOLVER in 0 1 2; do \
	  RAYCASTING_SOLVER=$${SOLVER} RAYCASTING_PREVIEW=0 RAYCASTING_PNG= $(OUTDIR)/$(OUTNAME).x $(BENCHARG) 2>&1 | tail -n1 \
	  | sed "s/^raycasting:/raycasting (solver $${SOLVER}):/"; \
	done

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
	@-rm -f $(GENHDR) $(OUTNAME).png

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
