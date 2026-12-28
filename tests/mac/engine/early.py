"""STBL_MAC_EARLY (engine/api.mm, step.mm): the verify forward's row 0 started beside the drafter. Checks, with the model:

- exact: a drafted decode that verifies the token alone (the early forward taken), the token and 1 or 3 drafts (given up),
  with or without full logits, gives the tokens and top logits of plain one-token steps (no drafter call, so no early
  forward), and the same full logits;
- an early forward given up by another call (stbl_state_save, stbl_reset) leaves no pin, lease or extra Engram ticket, and
  the sequence goes on exactly;
- a failed expert or Engram read in a round with an early forward (in it, in the drafter or in the verify) fails that call
  with -1, leaves the store clean, and after stbl_reset the same sequence comes out again.

    STBL_MEM_CAP_GIB=90 python tests/mac/engine/early.py [--lib stbl/libstbl.dylib]

Takes the model (the engine lock on a shared machine). Exit status 0 when every case passes."""

import argparse
import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "stbl"))  # (model_registry imports its siblings)

IDLE = ["pinned", "reading", "leases", "engram_tickets", "round_open", "seq_bad", "pos"]
FAILS = []


def say(ok, name, msg):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        FAILS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(ROOT, "stbl", "libstbl.dylib"))
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()
    os.environ["STBL_DSPARK"] = "1"
    os.environ["STBL_MAC_EARLY"] = "1"
    os.environ["STBL_MAC_EARLY_MIN_P0"] = "0"  # every drafter round starts one
    os.environ.setdefault("STBL_MEM_CAP_GIB", "90")
    from stbl import model_registry

    lib = ctypes.CDLL(args.lib)
    V, I = ctypes.c_void_p, ctypes.c_int
    lib.stbl_open.restype, lib.stbl_open.argtypes = V, [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
    lib.stbl_error.restype, lib.stbl_error.argtypes = ctypes.c_char_p, [V]
    lib.stbl_step_n.argtypes = [V, V, I, V, V]
    lib.stbl_prefill.argtypes = [V, V, I, V]
    lib.stbl_draft.argtypes = [V, I, V, V]
    lib.stbl_rollback.argtypes = [V, I]
    lib.stbl_top1.argtypes = [V, V]
    lib.stbl_vocab.argtypes = [V]
    lib.stbl_state_size.restype, lib.stbl_state_size.argtypes = ctypes.c_size_t, [V]
    lib.stbl_state_save.restype, lib.stbl_state_save.argtypes = ctypes.c_int64, [V, V, ctypes.c_size_t]
    lib.stbl_reset.argtypes = lib.stbl_close.argtypes = [V]
    lib.stbl_mac_idle.argtypes = [V, ctypes.POINTER(ctypes.c_int64), I]
    lib.stbl_mac_fault.argtypes = [V, I, I]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(model_registry.default_dir().encode(), 4096, 0, err, 512)
    if not m:
        sys.exit(f"stbl_open: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)

    def idle():
        out = (ctypes.c_int64 * 7)()
        lib.stbl_mac_idle(m, out, 7)
        return dict(zip(IDLE, out))

    def clean(d, bad=0):
        return d["pinned"] == 0 and d["leases"] == 0 and d["engram_tickets"] <= 1 and d["seq_bad"] == bad

    def step(toks, logits=False):
        """(greedy next tokens, top logit per row, full logits or None); None on failure"""
        n = len(toks)
        nx = (I * n)()
        lg = np.empty((n, vocab), np.float32) if logits else None
        if lib.stbl_step_n(m, (I * n)(*toks), n, None if lg is None else V(lg.ctypes.data), nx) < 0:
            return None
        if logits:
            top = [float(lg[j, nx[j]]) for j in range(n)]
        else:
            t = (ctypes.c_float * 8)()
            k = lib.stbl_top1(m, t)
            top = list(t[:n]) if k == n else [float("nan")] * n
        return list(nx), top, lg

    def prompt(seed, n=48):
        return [(i * 7919 + seed * 104729 + 13) % 120000 + 100 for i in range(n)]

    def plain(ids, steps, logits=False):
        """the reference: one-token steps, no drafter call"""
        lib.stbl_reset(m)
        r = lib.stbl_prefill(m, (I * len(ids))(*ids), len(ids), None)
        out, tops, lgs = [r], [], []
        for _ in range(steps):
            s = step([out[-1]], logits)
            if s is None:
                return None, None, None
            out.append(s[0][0]), tops.append(s[1][0])
            if logits:
                lgs.append(s[2][0].copy())
        return out, tops, lgs

    def drafted(ids, steps, widths, logits=False, interrupt=None, fault_at=None):
        """drafter rounds verifying [token] + widths[i % len] - 1 of its drafts; the kept rows' tokens and top logits.
        interrupt(i): a call made between the draft and the verify of round i (the early forward given up by it).
        fault_at: the round whose early forward meets a failed expert read (returns the error then)."""
        lib.stbl_reset(m)
        r = lib.stbl_prefill(m, (I * len(ids))(*ids), len(ids), None)
        out, tops, lgs, i = [r], [], [], 0
        while len(out) - 1 < steps:
            d, conf = (I * 8)(), (ctypes.c_float * 8)()
            if fault_at is not None and i == fault_at[1]:  # armed from this round on, until a read fails
                lib.stbl_mac_fault(m, fault_at[0], 1)
            nb = lib.stbl_draft(m, out[-1], d, conf)
            if nb < 0:
                return None, None, None, "draft: " + lib.stbl_error(m).decode()
            if interrupt:
                interrupt(i)
            w = min(widths[i % len(widths)], nb + 1)
            toks = [out[-1]] + list(d)[:w - 1]
            s = step(toks, logits)
            if s is None:
                return None, None, None, "verify: " + lib.stbl_error(m).decode()
            g, top, lg = s
            k = 0
            while k < w - 1 and toks[k + 1] == g[k]:
                k += 1
            keep = min(k + 1, steps - (len(out) - 1))
            if lib.stbl_rollback(m, keep) < 0:
                return None, None, None, "rollback: " + lib.stbl_error(m).decode()
            out += g[:keep]
            tops += top[:keep]
            if logits:
                lgs += [lg[j].copy() for j in range(keep)]
            i += 1
        if fault_at is not None:
            lib.stbl_mac_fault(m, fault_at[0], 0)
        return out, tops, lgs, None

    ids = prompt(1)
    ref, rtop, _ = plain(ids, args.steps)
    say(ref is not None, "reference", f"{ref[:12]}...")
    for widths in ([1], [2], [4], [1, 2, 1, 4]):
        got, gtop, _, e = drafted(ids, args.steps, widths)
        d = idle()
        say(got == ref and gtop == rtop and clean(d), f"exact.widths{widths}",
            f"tokens {'equal' if got == ref else got[:12]}, top logits {'equal' if gtop == rtop else 'differ'}; {e or ''} {d}")

    # full logits (a sampling caller): taken forwards ran the screened head first (round 0) or the full one (later)
    ids2 = prompt(2)
    ref2, rtop2, rlg2 = plain(ids2, 16, logits=True)
    got2, gtop2, glg2, e = drafted(ids2, 16, [1, 1, 2, 1], logits=True)
    same = got2 == ref2 and len(glg2) == len(rlg2) and all(np.array_equal(a, b) for a, b in zip(glg2, rlg2))
    say(same, "exact.full_logits", f"tokens and every row's {vocab} logits {'equal' if same else 'differ'}; {e or ''}")

    # given up by other calls between the draft and the verify
    state = (ctypes.c_uint8 * max(1, lib.stbl_state_size(m) + (1 << 24)))()

    def save(i):
        if i % 2 == 0:
            lib.stbl_state_save(m, state, len(state))

    got, gtop, _, e = drafted(ids, args.steps, [1], interrupt=save)
    d = idle()
    say(got == ref and gtop == rtop and clean(d), "given_up.state_save", f"tokens {'equal' if got == ref else got[:12]}; {e or ''} {d}")
    lib.stbl_reset(m)
    lib.stbl_prefill(m, (I * len(ids))(*ids), len(ids), None)
    d, conf = (I * 8)(), (ctypes.c_float * 8)()
    lib.stbl_draft(m, ref[0], d, conf)
    lib.stbl_reset(m)
    d = idle()
    say(clean(d) and d["pos"] == 0, "given_up.reset", f"{d}")

    # a failed read inside the early forward: the verify that takes it, then one that gives it up
    for name, widths, kind in (("taken", [1], 0), ("given_up", [3], 0), ("engram_taken", [1], 1), ("engram_given_up", [3], 1)):
        got, _, _, e = drafted(prompt(3 + len(widths) + 7 * kind), args.steps, widths, fault_at=(kind, 0))
        lib.stbl_mac_fault(m, kind, 0)
        d = idle()
        # (the failed read may be the drafter's own, also through the store: then the draft fails, the sequence intact)
        say(got is None and e is not None and clean(dict(d, reading=0), d["seq_bad"]), f"fault.{name}.failed", f"{e!r}; right after: {d}")
        got, gtop, _, e = drafted(ids, args.steps, [1, 2])
        d = idle()
        say(got == ref and gtop == rtop and clean(d), f"fault.{name}.after", f"reset, the same tokens: {got == ref}; {e or ''} {d}")
    lib.stbl_close(m)
    print(f"early: {len(FAILS)} failed {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
