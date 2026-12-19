# stbl/mac/attn: the attention module. `make test` builds and runs the tests (tests/mac/attn); `make bench` the timings.
CXX ?= clang++
CXXFLAGS := -O2 -std=c++17 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I. -Ibuild
LDFLAGS := -framework Metal -framework Foundation -pthread
TESTS := ../../../tests/mac/attn
BUILD := build

LIB_OBJ := $(BUILD)/attn.o
TEST_BIN := $(BUILD)/test_attn

.PHONY: all test test-unit test-layers test-real bench clean

all: $(LIB_OBJ)

$(BUILD)/attn_metal_src.h: attn.metal
	@mkdir -p $(BUILD)
	cp attn.metal $(BUILD)/attn_metal && cd $(BUILD) && xxd -i attn_metal > attn_metal_src.h && rm attn_metal

$(LIB_OBJ): attn.mm attn.h attn_internal.h $(BUILD)/attn_metal_src.h
	$(CXX) $(CXXFLAGS) -c attn.mm -o $@

$(BUILD)/ref.o: $(TESTS)/ref.cpp $(TESTS)/ref.h
	@mkdir -p $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -c $(TESTS)/ref.cpp -o $@

$(TEST_BIN): $(TESTS)/test_attn.mm $(TESTS)/ref.h $(LIB_OBJ) $(BUILD)/ref.o
	$(CXX) $(CXXFLAGS) -I$(TESTS) $(TESTS)/test_attn.mm $(LIB_OBJ) $(BUILD)/ref.o $(LDFLAGS) -o $@

# unit tests of every piece + the layer stack with verify and rollback + one layer of real weights when its shard is in
test: $(TEST_BIN)
	./$(TEST_BIN) unit layers real

test-unit: $(TEST_BIN)
	./$(TEST_BIN) unit
test-layers: $(TEST_BIN)
	./$(TEST_BIN) layers
test-real: $(TEST_BIN)
	./$(TEST_BIN) real

# µs per layer at decode, contexts 1K / 8K / 32K (needs the GPU to itself)
bench: $(TEST_BIN)
	./$(TEST_BIN) bench

clean:
	rm -rf $(BUILD)
