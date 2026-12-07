ROOTDIR = $(abspath $(dir $(firstword $(MAKEFILE_LIST))))
DEPDIR = $(ROOTDIR)/../..
BLDDIR = obj
OUTDIR = .

# CP2K source tree, which provides the grid library and its miniapp
CP2K_ROOT ?= $(wildcard $(abspath $(DEPDIR)/../cp2k))
# BLAS for the REF and CPU backends (dgemm transforms pab and hab)
BLAS_LIBS ?= -lblas
# CUDA backend if nvcc is found (CUDA=0 disables it)
NVCC ?= $(shell which nvcc 2>/dev/null)
CUDA ?= $(if $(NVCC),1,0)
CUDA_ARCH ?= sm_70
# OpenCL backend (grid_opencl.c) as the GPU backend unless CUDA is used (OPENCL=0 disables it)
LIBXSROOT ?= $(wildcard $(abspath $(DEPDIR)/../libxs))
OPENCL ?= $(if $(and $(LIBXSROOT),$(filter 0,$(CUDA))),1,0)
# as in Makefile.inc (not included here): serializes concurrent generations of the library's kernels
FLOCK ?= $(LIBXSROOT)/.flock.sh
# arguments of the test target: cycles of each replay
TESTARG ?= 3

CC ?= gcc
CFLAGS ?= -O3 -march=native
OMPFLAG ?= -fopenmp
GRIDFLAGS := -std=c11 $(OMPFLAG) -Wall -Wextra -Wno-vla-parameter
LIBS := $(BLAS_LIBS) -lm

GRIDDIR := $(CP2K_ROOT)/src/grid
SRCDIR := $(CP2K_ROOT)/src
SOURCES := $(filter-out %/grid_miniapp.c %/grid_unittest.c, \
  $(wildcard $(GRIDDIR)/*.c $(GRIDDIR)/common/*.c $(GRIDDIR)/ref/*.c $(GRIDDIR)/cpu/*.c)) \
  $(SRCDIR)/offload/offload_buffer.c $(SRCDIR)/offload/offload_library.c \
  $(SRCDIR)/offload/offload_mempool.c $(SRCDIR)/mpiwrap/cp_mpi.c
ifneq (0,$(CUDA))
  CUSOURCES := $(wildcard $(GRIDDIR)/gpu/*.cu)
  GRIDFLAGS += -D__OFFLOAD_CUDA $(if $(CUDA_PATH),-I$(CUDA_PATH)/include)
  LIBS += $(if $(CUDA_PATH),-L$(CUDA_PATH)/lib64) -lcudart -lcuda -lcublas
endif
ifneq (0,$(OPENCL))
  # header-only LIBXS and LIBXSTREAM, which need POSIX beyond C11
  GRIDFLAGS := $(patsubst -std=c11,-std=gnu11,$(GRIDFLAGS)) -D__LIBXSTREAM -DLIBXSTREAM_SOURCE \
    -I$(DEPDIR) -I$(LIBXSROOT) -I$(SRCDIR) -I$(abspath $(BLDDIR))
  LIBS += -lOpenCL -ldl -lpthread
  XSTREAM_SRCDEP := $(wildcard $(DEPDIR)/src/*.c) $(sort $(wildcard $(DEPDIR)/src/*.h) $(DEPDIR)/src/libxstream_syrk_kernels.h $(DEPDIR)/src/libxstream_ozaki_kernels.h)
  CLOBJECTS := $(BLDDIR)/grid_opencl.o
  CLKERNELS := $(wildcard $(ROOTDIR)/kernels/*.cl)
  CLHEADER := $(BLDDIR)/grid_kernels.h
endif
OBJECTS := $(patsubst $(SRCDIR)/%.c,$(BLDDIR)/%.o,$(SOURCES)) \
  $(patsubst $(SRCDIR)/%.cu,$(BLDDIR)/%-cu.o,$(CUSOURCES)) $(CLOBJECTS)
HEADERS := $(wildcard $(GRIDDIR)/*.h $(GRIDDIR)/*/*.h $(SRCDIR)/offload/*.h \
  $(SRCDIR)/mpiwrap/*.h)
MINIAPP := $(OUTDIR)/grid_miniapp.x
UNITTEST := $(OUTDIR)/grid_unittest.x

.PHONY: all
ifneq (,$(CP2K_ROOT))
all: miniapp
else
all:
	@echo "INFO: CP2K not found (CP2K_ROOT), the grid miniapp is not built"
endif

# CP2K's grid miniapp and unit test, built here rather than in CP2K's tree
.PHONY: miniapp
miniapp: $(MINIAPP) $(UNITTEST)

$(OUTDIR)/grid_%.x: $(BLDDIR)/grid/grid_%.o $(OBJECTS)
	$(if $(CP2K_ROOT),,$(error CP2K_ROOT is not set))
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAG) -o $@ $^ $(LIBS)

$(BLDDIR)/%.o: $(SRCDIR)/%.c $(HEADERS) $(XSTREAM_SRCDEP) $(ROOTDIR)/Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(GRIDFLAGS) -c $< -o $@

$(BLDDIR)/%-cu.o: $(SRCDIR)/%.cu $(HEADERS) $(ROOTDIR)/Makefile
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch $(CUDA_ARCH) -Xcompiler "$(CFLAGS) $(OMPFLAG)" \
		-D__OFFLOAD_CUDA -c $< -o $@

# kernels with CP2K's headers inlined, whose include guards are kept since headers repeat
$(CLHEADER): $(CLKERNELS) $(ROOTDIR)/grid_opencl.h $(wildcard $(ROOTDIR)/kernels/*.h $(DEPDIR)/libxstream/opencl/*.h) \
            $(DEPDIR)/scripts/tool_opencl.sh $(HEADERS)
	@mkdir -p $(dir $@)
	$(DEPDIR)/scripts/tool_opencl.sh -k -I $(DEPDIR)/libxstream -I $(GRIDDIR)/common $(CLKERNELS) $@

$(BLDDIR)/grid_opencl.o: $(ROOTDIR)/grid_opencl.c $(ROOTDIR)/grid_opencl.h $(CLHEADER) $(HEADERS) $(XSTREAM_SRCDEP) \
                        $(ROOTDIR)/Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(GRIDFLAGS) -c $< -o $@

# header-only: the library's embedded kernels are generated (not tracked)
$(DEPDIR)/src/libxstream_syrk_kernels.h $(DEPDIR)/src/libxstream_ozaki_kernels.h: $(wildcard $(DEPDIR)/src/kernels/libxstream_*.cl)
	@$(FLOCK) $(DEPDIR) "$(MAKE) --no-print-directory kernels"

# CP2K's unit test, then each sample task recorded as task list (collocate and
# integrate) by the reference backend and replayed by every other backend.
# The references follow CP2K's point set (GRID_CENTRED=0), not the default of grid_opencl.c.
TESTBACKENDS ?= ref cpu $(if $(filter-out 0,$(CUDA) $(OPENCL)),gpu)
# A recorded list holds TESTCOPIES copies of a sample task, whose equal contributions to a point carry
# the same rounding: the relative tolerance grows with them (if the miniapp takes --tolerance).
TESTCOPIES := 50
TESTTOL ?= $(TESTCOPIES)e-12
# The OpenCL backend collocates once more with GRID_PRUNE (bits below a task's eps): exercises the bounds and
# the skip (a check of the path, not a calibration). The threshold is absolute, and the sample tasks' loose radii
# imply an eps up to ~0.3 (ortho_density_l0122): 2^-48 of it times TESTCOPIES stays below the tolerance.
TESTPRUNE ?= 48
TESTDIR := $(BLDDIR)/tasklists
.PHONY: test
test: miniapp
	@GRID_CENTRED=0 $(abspath $(UNITTEST)) $(CP2K_ROOT)/
	@rm -rf $(TESTDIR) && mkdir -p $(TESTDIR)
	@cd $(TESTDIR) && for TASK in $(GRIDDIR)/sample_tasks/*.task; do \
		NAME=$$(basename $${TASK} .task); \
		for KIND in "" --integrate; do \
			$(abspath $(MINIAPP)) --backend ref --dump 1 $${KIND} --batch $(TESTCOPIES) $(TESTCOPIES) \
				$${TASK} >/dev/null || exit 1; \
		done; \
		for FILE in grid_*_0_0.tasklist; do mv $${FILE} $${NAME}_$${FILE}; done; \
	done
	@cd $(TESTDIR) && TOL=$$($(abspath $(MINIAPP)) 2>&1 | grep -q -- --tolerance && echo "--tolerance $(TESTTOL)"); \
	for FILE in *.tasklist; do \
		for BACKEND in $(TESTBACKENDS); do \
			OUTPUT=$$(GRID_CENTRED=0 $(abspath $(MINIAPP)) --backend $${BACKEND} $${TOL} $(TESTARG) \
				$${FILE} 2>&1) || { echo "$${OUTPUT}"; exit 1; }; \
			echo "$${OUTPUT}" | grep "^Task:"; \
		done; \
	done
	$(if $(filter gpu,$(TESTBACKENDS)),@cd $(TESTDIR) && \
	TOL=$$($(abspath $(MINIAPP)) 2>&1 | grep -q -- --tolerance && echo "--tolerance $(TESTTOL)"); \
	for FILE in *_grid_collocate_*.tasklist; do \
		OUTPUT=$$(GRID_CENTRED=0 GRID_PRUNE=$(TESTPRUNE) $(abspath $(MINIAPP)) --backend gpu $${TOL} $(TESTARG) \
			$${FILE} 2>&1) || { echo "$${OUTPUT}"; exit 1; }; \
		echo "$${OUTPUT}" | grep "^Task:" | sed "s/^/GRID_PRUNE=$(TESTPRUNE): /"; \
	done)

.PHONY: clean
clean:
	@-rm -rf $(BLDDIR)

.PHONY: realclean
realclean: clean
	@-rm -f $(MINIAPP) $(UNITTEST)
