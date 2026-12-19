# make -C stbl/mac/block test   : correctness on synthetic data at the model's shapes, then real layer weights if present
# make -C stbl/mac/block bench  : time per call at decode (1 row) and verify (2..16 rows)
CXX ?= clang++
BLK_DIR := .
BLK_BUILD := build
include block.mk

TESTS := ../../../tests/mac/block
LDFLAGS := -framework Metal -framework Foundation
TFLAGS := $(BLK_CXXFLAGS) -iquote . -iquote $(TESTS)  # -iquote: <Block.h> (Apple blocks) must not find block.h
MODEL ?= $(HOME)/models/DeepSeek-V4.1-Flash-1214
# the core module's safetensors reader (test_real): the branch's own, else the shared copy core publishes
CORE_DIR ?= $(if $(wildcard ../core/safetensors.h),../core,$(HOME)/src/external/mac-dsv41-shared/core)

.PHONY: all test test-synth test-real bench clean
all: $(BLK_OBJ) build/test_block build/test_real build/bench_block

build/test_block: $(TESTS)/test_block.mm $(TESTS)/ref.h $(TESTS)/util.h $(BLK_OBJ)
	$(CXX) $(TFLAGS) $< $(BLK_OBJ) $(LDFLAGS) -o $@
build/test_real: $(TESTS)/test_real.mm $(TESTS)/ref.h $(TESTS)/util.h $(BLK_OBJ)
	$(CXX) $(TFLAGS) -iquote $(CORE_DIR) $< $(CORE_DIR)/safetensors.cpp $(BLK_OBJ) $(LDFLAGS) -o $@
build/bench_block: $(TESTS)/bench_block.mm $(TESTS)/util.h $(BLK_OBJ)
	$(CXX) $(TFLAGS) $< $(BLK_OBJ) $(LDFLAGS) -o $@

test: test-synth test-real
test-synth: build/test_block
	./build/test_block
test-real: build/test_real
	./build/test_real $(MODEL)
bench: build/bench_block
	./build/bench_block
clean:
	rm -rf build
