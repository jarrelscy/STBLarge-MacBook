# The block module's own build and tests (the library build is stbl/mac/Makefile, through module.mk).
#   make -C stbl/mac/block test        correctness: synthetic data at the model's shapes, then the checkpoint's tensors
#   make -C stbl/mac/block test-synth  only the synthetic part (no checkpoint needed)
#   make -C stbl/mac/block bench       GPU time per call at decode (1 row) and verify (2..16 rows)
CXX ?= clang++
TESTS := ../../../tests/mac/block
MODEL ?= $(HOME)/models/DeepSeek-V4.1-Flash-1214
# core (Ctx, Step, the safetensors reader) and the engine's types: the tree's when present, else the shared copies
SHARED ?= $(HOME)/src/external/mac-dsv41-shared
CORE_DIR ?= $(if $(wildcard ../core/mac_ctx.h),../core,$(SHARED)/core)
ENGINE_DIR ?= $(if $(wildcard ../engine/types.h),../engine,$(SHARED)/engine)
# -iquote: Apple's <Block.h> must not find block.h on a case-insensitive file system
CXXFLAGS := -O2 -std=c++20 -fobjc-arc -ffp-contract=off -Wall -Wextra -Wno-unused-parameter
INC := -iquote . -iquote $(TESTS) -iquote build -I build/inc
LDFLAGS := -framework Metal -framework Foundation

.PHONY: all test test-synth test-real test-api bench clean
all: build/test_block build/test_real build/test_api build/bench_block

# block.metal as the engine embeds it (engine/embed_metal.py's table, one entry)
build/metal_sources.cpp: block.metal Makefile
	@mkdir -p build
	{ printf 'struct StblMetalSource { const char *name, *text; };\nextern "C" const StblMetalSource stbl_mac_metal_sources[] = {\n{"block/block.metal", R"stblmtl('; \
	  cat block.metal; printf ')stblmtl"},\n{nullptr, nullptr}};\nextern "C" const int stbl_mac_metal_source_count = 1;\n'; } > $@
# "core/...", "engine/...", "block/..." as the library's include path has them
build/inc: 
	@mkdir -p build/inc
	ln -sfn $(abspath $(CORE_DIR)) build/inc/core
	ln -sfn $(abspath $(ENGINE_DIR)) build/inc/engine
	ln -sfn $(abspath .) build/inc/block
build/kernels.o: kernels.mm kernels.h | build/inc
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
build/block.o: block.mm block.h kernels.h | build/inc
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
build/metal_sources.o: build/metal_sources.cpp
	$(CXX) -std=c++20 -c $< -o $@
build/core_ctx.o: | build/inc
	$(CXX) $(CXXFLAGS) -DSTBL_MAC_CORE_SRC_DIR='"$(abspath $(CORE_DIR))"' -c $(CORE_DIR)/mac_ctx.mm -o $@
build/core_st.o: | build/inc
	$(CXX) $(CXXFLAGS) -c $(CORE_DIR)/safetensors.cpp -o $@
KOBJ := build/kernels.o build/metal_sources.o

build/test_block: $(TESTS)/test_block.mm $(TESTS)/ref.h $(TESTS)/util.h $(KOBJ)
	$(CXX) $(CXXFLAGS) $(INC) $< $(KOBJ) $(LDFLAGS) -o $@
build/test_real: $(TESTS)/test_real.mm $(TESTS)/ref.h $(TESTS)/util.h $(KOBJ) build/core_st.o
	$(CXX) $(CXXFLAGS) $(INC) -iquote $(CORE_DIR) $< $(KOBJ) build/core_st.o $(LDFLAGS) -o $@
build/test_api: $(TESTS)/test_api.mm $(TESTS)/ref.h $(TESTS)/util.h $(KOBJ) build/block.o build/core_ctx.o build/core_st.o
	$(CXX) $(CXXFLAGS) $(INC) $< $(KOBJ) build/block.o build/core_ctx.o build/core_st.o $(LDFLAGS) -o $@
build/bench_block: $(TESTS)/bench_block.mm $(TESTS)/util.h $(KOBJ)
	$(CXX) $(CXXFLAGS) $(INC) $< $(KOBJ) $(LDFLAGS) -o $@

test: test-synth test-real test-api
test-synth: build/test_block
	./build/test_block
test-real: build/test_real
	./build/test_real $(MODEL)
test-api: build/test_api
	./build/test_api $(MODEL)
bench: build/bench_block
	./build/bench_block
clean:
	rm -rf build
