# The block module's build pieces for any Makefile that links it (the engine's included): set BLK_DIR to this directory
# and BLK_BUILD to a build directory, then depend on $(BLK_OBJ). block.metal is embedded in the object (compiled at load).
BLK_SRC_H := $(BLK_BUILD)/block_metal_src.h
BLK_OBJ := $(BLK_BUILD)/block.o
BLK_CXXFLAGS := -O2 -std=c++17 -fobjc-arc -ffp-contract=off -Wall -Wextra -Wno-unused-parameter

$(BLK_SRC_H): $(BLK_DIR)/block.metal
	@mkdir -p $(BLK_BUILD)
	{ printf 'static const char kBlkMetalSrc[] = R"BLKSRC('; cat $<; printf ')BLKSRC";\n'; } > $@

$(BLK_OBJ): $(BLK_DIR)/block.mm $(BLK_DIR)/block.h $(BLK_SRC_H)
	$(CXX) $(BLK_CXXFLAGS) -iquote $(BLK_BUILD) -c $(BLK_DIR)/block.mm -o $@
