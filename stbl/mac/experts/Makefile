# The experts module: SSD expert stream and cache for DeepSeek-V4.1-Flash-1214 on Metal.
#   make test        layout, cache (synthetic + real shards when present, Metal), simulator; TSan run of the cache
#   make bench       the SSD benchmark binary (run it by hand, see ssd_bench.mm)
#   make sim         the route-trace simulator binary
#   make all         also cache_replay: the real cache on the real shards driven by a trace (see replay_main.mm)
# Build products go to stbl/build/ (git-ignored).
BUILD := ../../build/mac/experts
TESTS := ../../../tests/mac/experts

CXX ?= clang++
CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter
OBJCFLAGS := $(CXXFLAGS) -fobjc-arc
METAL := -framework Metal -framework Foundation

LIB_SRCS := layout.cpp cache.mm
HDRS := layout.h experts.h

.PHONY: all test bench sim clean
all: $(BUILD)/test_layout $(BUILD)/test_cache $(BUILD)/test_sim $(BUILD)/ssd_bench $(BUILD)/expert_sim $(BUILD)/cache_replay

$(BUILD):
	@mkdir -p $@

$(BUILD)/test_layout: layout.cpp layout.h $(TESTS)/test_layout.cpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) layout.cpp $(TESTS)/test_layout.cpp -o $@

$(BUILD)/test_cache: $(LIB_SRCS) $(HDRS) sim.cpp sim.h $(TESTS)/test_cache.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) $(LIB_SRCS) sim.cpp $(TESTS)/test_cache.mm $(METAL) -o $@

$(BUILD)/test_cache_tsan: $(LIB_SRCS) $(HDRS) sim.cpp sim.h $(TESTS)/test_cache.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) -O1 -g -fsanitize=thread $(LIB_SRCS) sim.cpp $(TESTS)/test_cache.mm $(METAL) -o $@

$(BUILD)/test_sim: sim.cpp sim.h layout.h $(TESTS)/test_sim.cpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) sim.cpp $(TESTS)/test_sim.cpp -o $@

$(BUILD)/expert_sim: sim.cpp sim.h layout.h sim_main.cpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) sim.cpp sim_main.cpp -o $@

$(BUILD)/cache_replay: $(LIB_SRCS) $(HDRS) sim.cpp sim.h replay_main.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) $(LIB_SRCS) sim.cpp replay_main.mm $(METAL) -o $@

$(BUILD)/ssd_bench: ssd_bench.mm Makefile | $(BUILD)
	$(CXX) $(OBJCFLAGS) ssd_bench.mm $(METAL) -o $@

test: $(BUILD)/test_layout $(BUILD)/test_cache $(BUILD)/test_cache_tsan $(BUILD)/test_sim
	TMPDIR=$(BUILD) $(BUILD)/test_layout
	TMPDIR=$(BUILD) $(BUILD)/test_cache
	TMPDIR=$(BUILD) TSAN_OPTIONS=halt_on_error=1 $(BUILD)/test_cache_tsan
	$(BUILD)/test_sim

bench: $(BUILD)/ssd_bench
sim: $(BUILD)/expert_sim

clean:
	rm -rf $(BUILD)
