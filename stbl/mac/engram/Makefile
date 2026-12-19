# Engram (docs/mac/engram.md). make test: the tests that need no checkpoint tables (hashing against the official
# implementation, kernels against FP64 references, the reader on a synthetic table); make test-real: the real tables
# and weights of MODEL; make bench-ssd: this Mac's SSD at Engram row sizes.
ROOT := ../../..
# the core module (Metal context, safetensors reader): in the tree once merged, else its shared copy
CORE ?= $(if $(wildcard ../core/mac_ctx.h),$(abspath ../core),$(HOME)/src/external/mac-dsv41-shared/core)
MODEL ?= $(HOME)/models/DeepSeek-V4.1-Flash-1214
META ?= $(abspath $(ROOT)/stbl/meta/c90dfa01249db1be.engram)
# build output under stbl/build (ignored by git)
BUILD := $(ROOT)/stbl/build/mac/engram
TESTS := $(ROOT)/tests/mac/engram
HERE := $(abspath .)

CXX := clang++
CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter -I$(ROOT) -I$(CORE) -I.
OBJCFLAGS := $(CXXFLAGS) -fobjc-arc -DSTBL_MAC_CORE_SRC_DIR='"$(CORE)"' -DSTBL_ENGRAM_DIR='"$(HERE)"'
LIBS := -framework Metal -framework Foundation

CPU_SRC := engram_layout.cpp engram_io.cpp $(CORE)/safetensors.cpp
GPU_SRC := engram.mm $(CORE)/mac_ctx.mm
HDR := engram.h $(CORE)/safetensors.h $(CORE)/mac_ctx.h

all: $(BUILD)/test_hash $(BUILD)/test_io $(BUILD)/test_kernels $(BUILD)/test_real $(BUILD)/bench_ssd

$(BUILD):
	mkdir -p $@

$(BUILD)/libengram_cpu.a: $(CPU_SRC) $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c engram_layout.cpp -o $(BUILD)/engram_layout.o
	$(CXX) $(CXXFLAGS) -c engram_io.cpp -o $(BUILD)/engram_io.o
	$(CXX) $(CXXFLAGS) -c $(CORE)/safetensors.cpp -o $(BUILD)/safetensors.o
	ar rcs $@ $(BUILD)/engram_layout.o $(BUILD)/engram_io.o $(BUILD)/safetensors.o

$(BUILD)/test_hash: $(TESTS)/test_hash.cpp $(BUILD)/libengram_cpu.a
	$(CXX) $(CXXFLAGS) $< $(BUILD)/libengram_cpu.a -o $@

$(BUILD)/test_io: $(TESTS)/test_io.cpp $(BUILD)/libengram_cpu.a
	$(CXX) $(CXXFLAGS) $< $(BUILD)/libengram_cpu.a -o $@

$(BUILD)/bench_ssd: $(TESTS)/bench_ssd.cpp $(BUILD)/libengram_cpu.a
	$(CXX) $(CXXFLAGS) $< $(BUILD)/libengram_cpu.a -o $@

$(BUILD)/test_kernels: $(TESTS)/test_kernels.mm $(GPU_SRC) engram.metal $(BUILD)/libengram_cpu.a
	$(CXX) $(OBJCFLAGS) $(TESTS)/test_kernels.mm $(GPU_SRC) $(BUILD)/libengram_cpu.a $(LIBS) -o $@

$(BUILD)/test_real: $(TESTS)/test_real.mm $(GPU_SRC) engram.metal $(BUILD)/libengram_cpu.a
	$(CXX) $(OBJCFLAGS) $(TESTS)/test_real.mm $(GPU_SRC) $(BUILD)/libengram_cpu.a $(LIBS) -o $@

test: $(BUILD)/test_hash $(BUILD)/test_io $(BUILD)/test_kernels
	$(BUILD)/test_hash $(META) $(MODEL)/config.json $(TESTS)/golden_hash.bin
	$(BUILD)/test_io $(META) $(MODEL)/config.json
	$(BUILD)/test_kernels

test-real: $(BUILD)/test_real
	$(BUILD)/test_real $(META) $(MODEL)

bench-ssd: $(BUILD)/bench_ssd
	$(BUILD)/bench_ssd $(META) $(MODEL)

clean:
	rm -rf $(BUILD)

.PHONY: all test test-real bench-ssd clean
