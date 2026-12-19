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

.PHONY: all test test-protocol test-drafter test-engine-api test-golden bench clean

# the engine's interface (dspark.h / dspark.mm) against core's shared copy and the engine's published types
SHARED ?= $(HOME)/src/external/mac-dsv41-shared
API_FLAGS := -O2 -std=c++20 -ffp-contract=off -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
	-I$(SHARED) -I$(ROOT)/stbl/mac -DSTBL_MAC_CORE_SRC_DIR='"$(SHARED)/core"' -DDSPARK_METAL_SRC='"$(HERE)dspark.metal"'
API_SRC := $(HERE)dspark.mm $(LIB_SRC) $(SHARED)/core/mac_ctx.mm $(SHARED)/core/safetensors.cpp
HAVE_SHARED := $(wildcard $(SHARED)/engine/types.h)

all: $(BUILD)/test_protocol $(BUILD)/test_drafter $(BUILD)/test_golden $(if $(HAVE_SHARED),$(BUILD)/test_engine_api)

GOLDEN ?= $(HOME)/mk-ref/dsv41-1214
$(BUILD)/test_golden: $(TESTS)/test_golden.mm $(TESTS)/npz.h $(LIB_SRC) $(LIB_HDR) $(HERE)dspark.metal Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(OBJCFLAGS) $(TESTS)/test_golden.mm $(LIB_SRC) $(LDFLAGS) -o $@

test-golden: $(BUILD)/test_golden
	$(BUILD)/test_golden $(CKPT) $(GOLDEN)

$(BUILD)/test_engine_api: $(TESTS)/test_engine_api.mm $(API_SRC) $(LIB_HDR) $(HERE)dspark.h $(HERE)dspark.metal Makefile
	@mkdir -p $(BUILD)
	$(CXX) $(API_FLAGS) $(TESTS)/test_engine_api.mm $(API_SRC) $(LDFLAGS) -o $@

test-engine-api: $(if $(HAVE_SHARED),$(BUILD)/test_engine_api)
	$(if $(HAVE_SHARED),$(BUILD)/test_engine_api $(CKPT),@echo "test_engine_api: SKIPPED (no $(SHARED)/engine/types.h)")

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

test: test-protocol test-engine-api test-golden test-drafter

bench: $(BUILD)/test_drafter
	$(BUILD)/test_drafter --skip-synthetic --real $(CKPT) --bench 50

clean:
	rm -rf $(BUILD)
