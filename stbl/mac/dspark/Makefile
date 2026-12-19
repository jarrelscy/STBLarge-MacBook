# The DSpark drafter (stbl/mac/dspark): `make test` runs the protocol test (host only), the drafter against the FP64
# reference on synthetic weights at the real shapes, and on the real weights when their shards are complete; `make bench`
# times a draft. The kernels compile at load from dspark.metal (no offline Metal toolchain needed).
CXX ?= clang++
HERE := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(HERE)/../../..)
TESTS := $(ROOT)/tests/mac/dspark
BUILD := $(HERE)build
CKPT ?= $(HOME)/models/DeepSeek-V4.1-Flash-1214
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -Wno-unused-parameter -I$(HERE)
OBJCFLAGS := $(CXXFLAGS) -fobjc-arc -DDSPARK_METAL_SRC='"$(HERE)dspark.metal"'
LDFLAGS := -framework Metal -framework Foundation -pthread

LIB_SRC := $(HERE)drafter.mm $(HERE)st_reader.cpp
LIB_HDR := $(HERE)drafter.h $(HERE)protocol.h $(HERE)formats.h $(HERE)st_reader.h

.PHONY: all test test-protocol test-drafter bench clean

all: $(BUILD)/test_protocol $(BUILD)/test_drafter

$(BUILD)/test_protocol: $(TESTS)/test_protocol.mm $(LIB_SRC) $(LIB_HDR) $(HERE)dspark.metal Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(OBJCFLAGS) $(TESTS)/test_protocol.mm $(LIB_SRC) $(LDFLAGS) -o $@

$(BUILD)/test_drafter: $(TESTS)/test_drafter.mm $(TESTS)/ref_dspark.cpp $(TESTS)/ref_dspark.h $(LIB_SRC) $(LIB_HDR) $(HERE)dspark.metal Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(OBJCFLAGS) $(TESTS)/test_drafter.mm $(TESTS)/ref_dspark.cpp $(LIB_SRC) $(LDFLAGS) -o $@

test-protocol: $(BUILD)/test_protocol
	$(BUILD)/test_protocol

test-drafter: $(BUILD)/test_drafter
	$(BUILD)/test_drafter --real $(CKPT) --bench 10

test: test-protocol test-drafter

bench: $(BUILD)/test_drafter
	$(BUILD)/test_drafter --skip-synthetic --real $(CKPT) --bench 50

clean:
	rm -rf $(BUILD)
