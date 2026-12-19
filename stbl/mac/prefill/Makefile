# stbl/mac/prefill: the prompt path's kernels. `make test` runs the correctness tests (synthetic data at the model's
# shapes; the real-weight test when its shard is complete), `make bench` the timings at real shapes.
CXX ?= clang++
CXXFLAGS := -O2 -std=c++17 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I. -Ibuild
LDFLAGS := -framework Metal -framework Foundation -pthread
T := ../../../tests/mac/prefill
SRC := prefill.mm pf_plan.cpp
HDR := prefill.h pf_ctx.h pf_plan.h build/prefill.metal.inc

.PHONY: all test bench real clean
all: build/test_prefill build/bench_prefill build/test_real

build/prefill.metal.inc: prefill.metal
	@mkdir -p build
	{ printf 'R"PFMETAL('; cat prefill.metal; printf ')PFMETAL"\n'; } > $@

build/%: $(T)/%.mm $(SRC) $(HDR) $(T)/pf_ref.h
	$(CXX) $(CXXFLAGS) -I$(T) $< $(SRC) $(LDFLAGS) -o $@

test: build/test_prefill build/test_real
	./build/test_prefill
	./build/test_real

bench: build/bench_prefill
	./build/bench_prefill

clean:
	rm -rf build
