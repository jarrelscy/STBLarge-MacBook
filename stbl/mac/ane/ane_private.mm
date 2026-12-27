// stbl/mac/ane: the private ANE route (ane_private.h). The calls follow ~/src/ane-mx-probe/src/anerun.m, with the program
// as a directory (_ANEModel at a URL) instead of _ANEInMemoryModel: the ANE daemon then keeps the compiled program in its
// cache across processes (an in-memory model compiled again at every start, 0.4-0.6 s a program, and wrote a copy of
// its weights to the temporary directory each time).
#include "ane_private.h"

#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#import <objc/message.h>
#import <objc/runtime.h>

namespace stbl::mac::ane::priv {

namespace {
const unsigned kQoS = 21;  // QOS_CLASS_USER_INITIATED's value, as the probe
struct Cls {
    Class model = nil, client = nil, req = nil, ios = nil;
    id conn = nil;  // _ANEClient sharedConnection
    std::string err;
};
Cls &cls() {
    static Cls c;
    static std::once_flag once;
    std::call_once(once, [] {
        if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
            c.err = std::string("ane private: dlopen AppleNeuralEngine: ") + dlerror();
            return;
        }
        c.model = NSClassFromString(@"_ANEModel"), c.client = NSClassFromString(@"_ANEClient");
        c.req = NSClassFromString(@"_ANERequest"), c.ios = NSClassFromString(@"_ANEIOSurfaceObject");
        if (!c.model || !c.client || !c.req || !c.ios) {
            c.err = "ane private: AppleNeuralEngine lacks _ANEModel / _ANEClient / _ANERequest / _ANEIOSurfaceObject";
            return;
        }
        c.conn = ((id(*)(id, SEL))objc_msgSend)(c.client, @selector(sharedConnection));
        if (!c.conn) c.err = "ane private: no _ANEClient connection";
    });
    return c;
}
std::string describe(NSError *e) { return e ? std::string(e.description.UTF8String) : std::string("(no error)"); }
}  // namespace

struct Prog {
    id model = nil;
};
struct Req {
    id req = nil;
};

bool available(std::string *err) {
    Cls &c = cls();
    if (!c.err.empty() && err) *err = c.err;
    return c.err.empty();
}

IOSurfaceRef surface(size_t n, bool global) {
    NSMutableDictionary *p = [@{(id)kIOSurfaceWidth: @(n), (id)kIOSurfaceHeight: @1, (id)kIOSurfaceBytesPerElement: @1,
                                (id)kIOSurfaceBytesPerRow: @(n), (id)kIOSurfaceAllocSize: @(n), (id)kIOSurfacePixelFormat: @0} mutableCopy];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (global) p[(id)kIOSurfaceIsGlobal] = @YES;  // the engine's chunks, found by the helper with IOSurfaceLookup
#pragma clang diagnostic pop
    return IOSurfaceCreate((__bridge CFDictionaryRef)p);
}

Prog *load(const std::string &dir, std::string *err, bool *compiled) {
    if (!available(err)) return nullptr;
    Cls &c = cls();
    @autoreleasepool {
        // the cache key: the files' sizes and times, so that a rewritten program is compiled again
        struct stat a{}, b{};
        if (stat((dir + "/model.mil").c_str(), &a) != 0 || stat((dir + "/weights/weight.bin").c_str(), &b) != 0) {
            if (err) *err = "ane private: " + dir + "/{model.mil,weights/weight.bin} missing (scripts/ane/convert_dsv41_mil.py)";
            return nullptr;
        }
        NSString *key = [NSString stringWithFormat:@"stbl-%llx-%lx-%llx-%lx", (unsigned long long)a.st_size, (long)a.st_mtimespec.tv_sec,
                                                   (unsigned long long)b.st_size, (long)b.st_mtimespec.tv_sec];
        id model = ((id(*)(id, SEL, id, id))objc_msgSend)(c.model, @selector(modelAtURL:key:), [NSURL fileURLWithPath:@(dir.c_str())], key);
        if (!model) {
            if (err) *err = "ane private: no _ANEModel for " + dir;
            return nullptr;
        }
        NSError *e = nil;
        const BOOL cached = ((BOOL(*)(id, SEL, id))objc_msgSend)(c.conn, @selector(compiledModelExistsFor:), model);
        if (compiled) *compiled = !cached;
        if (!cached && !((BOOL(*)(id, SEL, id, id, unsigned, NSError **))objc_msgSend)(
                           c.conn, @selector(compileModel:options:qos:error:), model, @{@"kANEFModelType": @"kANEFModelMIL"}, kQoS, &e)) {
            if (err) *err = "ane private: compile " + dir + ": " + describe(e);
            return nullptr;
        }
        auto ld = [&] {
            return ((BOOL(*)(id, SEL, id, id, unsigned, NSError **))objc_msgSend)(c.conn, @selector(loadModel:options:qos:error:), model, @{},
                                                                                kQoS, &e);
        };
        BOOL ok = ld();
        for (int i = 0; i < 5 && !ok; i++) {  // "no ANE resources" can be transient (docs/mac/ane.md): again, after a pause
            usleep(200000 << i);
            e = nil, ok = ld();
        }
        if (!ok) {
            if (err) *err = "ane private: load " + dir + ": " + describe(e);
            return nullptr;
        }
        Prog *p = new Prog;
        p->model = model;
        return p;
    }
}

std::string attributes(Prog *p) {
    @autoreleasepool {
        id at = ((id(*)(id, SEL))objc_msgSend)(p->model, @selector(modelAttributes));
        return at ? std::string([[at description] UTF8String]) : std::string();
    }
}

std::vector<std::string> output_names(Prog *p) {
    std::vector<std::string> r;
    @autoreleasepool {
        NSDictionary *at = ((id(*)(id, SEL))objc_msgSend)(p->model, @selector(modelAttributes));
        NSArray *outs = [at[@"ANEFModelDescription"] objectForKey:@"kANEFModelOutputSymbolsArrayKey"];
        for (NSString *s in outs) {
            std::string n = s.UTF8String;
            if (const size_t at_ = n.find('@'); at_ != std::string::npos) n.resize(at_);
            r.push_back(n);
        }
    }
    return r;
}

void free_prog(Prog *p) {
    if (!p) return;
    @autoreleasepool {
        NSError *e = nil;
        ((BOOL(*)(id, SEL, id, id, unsigned, NSError **))objc_msgSend)(cls().conn, @selector(unloadModel:options:qos:error:), p->model, @{},
                                                                       kQoS, &e);
        p->model = nil;
    }
    delete p;
}

Req *request(const Buf *in, int n_in, const Buf *out, int n_out) {
    if (!available(nullptr)) return nullptr;
    Cls &c = cls();
    @autoreleasepool {
        NSMutableArray *ins = [NSMutableArray array], *ii = [NSMutableArray array], *outs = [NSMutableArray array], *oi = [NSMutableArray array];
        auto obj = [&](const Buf &b) {
            return ((id(*)(id, SEL, IOSurfaceRef, id))objc_msgSend)(c.ios, @selector(objectWithIOSurface:startOffset:), b.s, @(b.off));
        };
        for (int i = 0; i < n_in; i++) [ins addObject:obj(in[i])], [ii addObject:@(i)];
        for (int i = 0; i < n_out; i++) [outs addObject:obj(out[i])], [oi addObject:@(i)];
        id r = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            c.req, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:), ins, ii, outs,
            oi, nil, nil, @0);
        if (!r) return nullptr;
        Req *q = new Req;
        q->req = r;
        return q;
    }
}

void free_req(Req *r) { delete r; }

bool run(Prog *p, Req *r, std::string *err) {
    @autoreleasepool {
        NSError *e = nil;
        const BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(
            cls().conn, @selector(evaluateWithModel:options:request:qos:error:), p->model, @{}, r->req, kQoS, &e);
        if (!ok && err) *err = "ane private: evaluate: " + describe(e);
        return ok;
    }
}

}  // namespace stbl::mac::ane::priv
