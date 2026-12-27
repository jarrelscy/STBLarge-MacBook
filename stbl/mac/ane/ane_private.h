// stbl/mac/ane: the private ANE route (STBL_MAC_ANE_BACKEND=private, docs/mac/ane.md "Private route").
//
// AppleNeuralEngine.framework (_ANEModel at a URL, _ANEClient) runs a MIL text program (scripts/ane/convert_dsv41_mil.py) on the ANE
// without Core AI: compile (cached by the ANE daemon, keyed by the program's path and a key), load, then one evaluate per
// call on IOSurfaces. Its per-call cost is 0.06-0.11 ms against Core AI's 0.23-0.35 ms (~/src/ane-mx-probe). Private API:
// loaded with dlopen at run time, opt-in, only in the helper process (ane_helper.mm).
#pragma once
#include <IOSurface/IOSurface.h>
#include <cstddef>
#include <string>
#include <vector>

namespace stbl::mac::ane::priv {

struct Prog;  // a compiled and loaded program
struct Req;   // a request: the program's inputs and outputs bound to IOSurfaces (reusable across programs of one shape)

bool available(std::string *err);  // the framework and its classes are there
// Loads the program in dir (dir/model.mil, dir/weights/weight.bin); compiles it first unless the daemon has it cached
// (compiled: set when it compiled).
Prog *load(const std::string &dir, std::string *err, bool *compiled = nullptr);
std::string attributes(Prog *p);  // the daemon's description of the loaded program (inputs, outputs, sizes)
// A function (procedure) of a loaded program: its index, and its inputs' and outputs' symbol indices and names (without
// the "@output" suffix), in the daemon's order (by name, not the program's return order). false: no such function.
struct Proc {
    int id = -1;
    std::vector<int> in_sym, out_sym;
    std::vector<std::string> in_names, out_names;
};
bool procedure(Prog *p, const std::string &name, Proc *out);
void free_prog(Prog *p);
// A request for function pr: in / out in pr's in_sym / out_sym order, each an IOSurface and a byte offset
struct Buf {
    IOSurfaceRef s;
    size_t off;
};
Req *request(const Proc &pr, const Buf *in, const Buf *out);
void free_req(Req *r);
bool run(Prog *p, Req *r, std::string *err);  // blocks until done

// A plain IOSurface of n bytes (global: another process can find it with IOSurfaceLookup(IOSurfaceGetID(s))).
IOSurfaceRef surface(size_t n, bool global);

}  // namespace stbl::mac::ane::priv
