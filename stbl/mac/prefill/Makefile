# stbl/mac/prefill: the prompt path's kernels. `make test` runs the correctness tests (synthetic data at the model's
# shapes; the real-weight test when its shard is complete), `make bench` the timings at real shapes.
CXX ?= clang++
CXXFLAGS := -O2 -std=c++17 -ffp-contract=off -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I. -Ibuild
LDFLAGS := -framework Metal -framework Foundation -pthread
T := ../../../tests/mac/prefill
SRC := pf_kernels.mm pf_plan.cpp
HDR := pf_kernels.h pf_ctx.h pf_plan.h build/prefill.metal.inc

.PHONY: all test bench real clean api
all: build/test_prefill build/bench_prefill build/test_real api

build/prefill.metal.inc: prefill.metal
	@mkdir -p build
	{ printf 'R"PFMETAL('; cat prefill.metal; printf ')PFMETAL"\n'; } > $@

# core's safetensors reader (the shared copy, or the branch's stbl/mac/core once merged)
CORE ?= $(firstword $(wildcard ../core/safetensors.h) $(wildcard $(HOME)/src/external/mac-dsv41-shared/core/safetensors.h))
CORE_DIR := $(dir $(CORE))

build/test_prefill build/bench_prefill: build/%: $(T)/%.mm $(SRC) $(HDR) $(T)/pf_ref.h
	$(CXX) $(CXXFLAGS) -I$(T) $< $(SRC) $(LDFLAGS) -o $@

build/test_real: $(T)/test_real.mm $(SRC) $(HDR) $(T)/pf_ref.h
ifeq ($(CORE),)
	@printf '#!/bin/sh\necho "test_real: skipped (no core safetensors reader)"\n' > $@ && chmod +x $@
else
	$(CXX) $(CXXFLAGS) -I$(T) -I$(CORE_DIR) $< $(SRC) $(CORE_DIR)safetensors.cpp $(LDFLAGS) -o $@
endif

# the engine-facing entry points compile against the engine's published types (shared copy until merged)
ENGINE_SHARED ?= $(HOME)/src/external/mac-dsv41-shared
api: build/prefill_api.o
build/prefill_api.o: prefill.mm prefill.h pf_kernels.h pf_ctx.h
	@mkdir -p build
	@if [ -f $(ENGINE_SHARED)/engine/types.h ]; then $(CXX) $(CXXFLAGS) -std=c++20 -I$(ENGINE_SHARED) -c prefill.mm -o $@; else echo "api: skipped (no engine/types.h)"; touch $@; fi

test: build/test_prefill build/test_real api
	./build/test_prefill
	./build/test_real

bench: build/bench_prefill
	./build/bench_prefill

clean:
	rm -rf build
