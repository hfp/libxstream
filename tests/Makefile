ROOTDIR = $(abspath $(dir $(firstword $(MAKEFILE_LIST))))
PROJECT := libxstream
DEPDIR = $(ROOTDIR)/..
SRCDIR = $(ROOTDIR)
INCDIR = $(ROOTDIR)
BLDDIR = obj
OUTDIR = .

CXXFLAGS = $(NULL)
CFLAGS = $(NULL)
DFLAGS = $(NULL)

OMP = 1
SYM = 1

# Mirrors the top-level default so the OpenCL-facing tests are built with the
# dialect the library uses.  Headers and the ICD loader are enough: no platform
# and no device is opened. Without it they compile to a stub that reports
# success, which is worse than not having the test.
OCL ?= 2

EXCLUDE_STATE := DESTDIR PREFIX CURDIR OUTDIR TEST VERSION_STRING ALIAS_% %ROOT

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

# header-only when library is not (yet) built
XLIB_SL := $(call libexists,$(wildcard $(DEPDIR)/lib/$(PROJECT).$(SLIBEXT)))
XLIB_DL := $(call libexists,$(wildcard $(DEPDIR)/lib/$(PROJECT).$(DLIBEXT)))
XLIB := $(strip $(if $(XLIB_SL),$(XLIB_SL),$(XLIB_DL)))
ifeq (,$(XLIB))
ifneq (,$(wildcard $(DEPDIR)/libxstream/libxstream_source.h))
  DFLAGS += -DLIBXSTREAM_SOURCE
  XSTREAM_SRCDEP := $(wildcard $(DEPDIR)/src/*.c) $(sort $(wildcard $(DEPDIR)/src/*.h) $(DEPDIR)/src/libxstream_syrk_kernels.h $(DEPDIR)/src/libxstream_ozaki_kernels.h)
  HEADERONLY = 1
endif
endif

# include directories
IFLAGS += -I$(call quote,$(DEPDIR))

OUTNAME := $(shell basename "$(ROOTDIR)")
# header-only builds also depend on the sources libxs_source.h and libxstream_source.h include
HEADERS := $(wildcard $(INCDIR)/*.h) $(wildcard $(SRCDIR)/*.h) \
           $(wildcard $(DEPDIR)/$(PROJECT)/*.h) \
           $(wildcard $(LIBXSROOT)/libxs/*.h) \
           $(LIBXS_SRCDEP) $(XSTREAM_SRCDEP)
CSOURCX := $(wildcard $(SRCDIR)/*.c)
OBJECTS := $(NULL)
OBJECTX := $(call objname,$(CSOURCX))
XFILES  := $(addsuffix .x,$(addprefix $(OUTDIR)/,$(basename $(notdir $(CSOURCX)))))

.PHONY: all
all: $(XFILES)

.PHONY: tests
tests: test

.PHONY: test
test: $(OUTDIR)/.make $(SRCDIR)/test.sh $(XFILES)
	@BLDDIR=$(abspath $(OUTDIR)) $(SRCDIR)/test.sh

# Separate from "test" because it builds the stencil sample rather than a test
# here. SANITIZE and the usual flags reach it through the environment.
.PHONY: stencil
stencil: $(SRCDIR)/stencil.sh
	@$(SRCDIR)/stencil.sh

define DEFINE_LINK_RULE
$(1).x: $(2) $(dir $(1))/.make Makefile $(XLIB) $(LIBXS)
	$(LD) $(SLDFLAGS) -o $(1).x $(2) $(XLIB) $(LIBXS) \
		$(call cleanld,$(LDFLAGS) $(CLDFLAGS))
endef

$(foreach SRC, $(CSOURCX), \
  $(eval $(call DEFINE_LINK_RULE, $(basename $(notdir $(SRC))), $(call objname,$(SRC)))))

$(BLDDIR)/%-c.o: $(SRCDIR)/%.c .state $(BLDDIR)/.make $(HEADERS) Makefile
	$(CC) $(DFLAGS) $(IFLAGS) $(CFLAGS) $(CTARGET) -c $< -o $@

# The shim tests compile kernels into themselves rather than reading them at run
# time, so the kernels and the shim are sources of those objects: without them an
# edited kernel leaves a test running the previous one, and passing.
$(call objname,$(wildcard $(SRCDIR)/shim*.c)): $(wildcard $(DEPDIR)/$(PROJECT)/opencl/*.h) \
  $(wildcard $(DEPDIR)/samples/*/kernels/*.cl)

.PHONY: clean
clean:
ifneq ($(call qapath,$(BLDDIR)),$(ROOTDIR))
ifneq ($(call qapath,$(BLDDIR)),$(call qapath,.))
	@-rm -rf $(BLDDIR)
endif
endif
	@-rm -f $(OBJECTX) $(XFILES)

.PHONY: realclean
realclean: clean

# Relink when only the link flags changed: those are tracked apart from .state so
# that a link-only change no longer recompiles every object, which leaves the link
# as the one step that still has to see them.
$(XFILES): $(LNKSTATE)

# header-only: the library's embedded kernels are generated (not tracked)
$(DEPDIR)/src/libxstream_syrk_kernels.h $(DEPDIR)/src/libxstream_ozaki_kernels.h: $(wildcard $(DEPDIR)/src/kernels/libxstream_*.cl)
	@$(FLOCK) $(DEPDIR) "$(MAKE) --no-print-directory kernels"
