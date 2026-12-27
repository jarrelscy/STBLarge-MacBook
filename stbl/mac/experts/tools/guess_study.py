"""Offline study of the expert guesses (docs/mac/decode-small.md, "Earlier guesses: what the logs say").

Inputs: a bench run with STBL_MAC_ROUTE_LOG=OUT/NAME.routes and STBL_MAC_STEP_LOG=OUT/NAME.steps (and bench_suite's
OUT/NAME.ids.json); for `fit`, per-sample STBL_MAC_DUMP=DIR STBL_MAC_DUMP_MIN=1 dumps (SUITE_NOSPEC=1 STBL_MAC_PREFILL=0).

  python guess_study.py first-layers OUT name1,name2   layer 0-3 / 20 guesses from token tables, against the waited misses
  python guess_study.py oracle OUT name1,name2         the same with a token table built from the whole run (leave one out)
  python guess_study.py stalls OUT name1,name2         read wait by forward size, by reads pending, by layer
  python guess_study.py gates                          the routers' weights to ~/mk-runs/decode-predict/gates.npz
  python guess_study.py fit DUMPS train1,.. test1,.. [d,..] [lam,..]   learned guess maps against the routers' own guess
"""
import collections, json, os, struct, sys
import numpy as np

TOPK, LAYERS = 6, 40
GATES = os.path.expanduser('~/mk-runs/decode-predict/gates.npz')

def load_logs(d, name):
    """returns list of decode/forward() forwards: dict(tokens, pos0, routes{layer: [ids per pos]}, miss{layer:(pending,us,set)})
    plus prompt (fed ids) positions' routes when the prompt went layer-wise."""
    recs = collections.OrderedDict()
    with open(os.path.join(d, name + '.routes')) as f:
        f.readline()
        for line in f:
            p = line.split()
            fw, g, n = int(p[0]), int(p[1]), int(p[2])
            if g >= 40: continue
            ids = list(map(int, p[3:]))
            recs.setdefault(fw, {})[g] = [ids[j*TOPK:(j+1)*TOPK] for j in range(n)]
    F = []
    with open(os.path.join(d, name + '.steps')) as f:
        cur = None
        for line in f:
            p = line.split()
            if p[0] == 'F':
                cur = dict(pos0=int(p[1]), n=int(p[2]), tokens=list(map(int, p[3:])), miss={})
                F.append(cur)
            else:
                cur['miss'][int(p[1])] = (int(p[2]), float(p[3]), set(map(int, p[4:])))
    fws = list(recs.keys())
    i = 0; pre = []; started = False
    for fw in fws:
        r = recs[fw]
        if i < len(F) and len(r[0]) == F[i]['n']:
            F[i]['routes'] = r; i += 1; started = True
        elif not started:
            pre.append(r)
    assert i == len(F), (i, len(F))
    ids = json.load(open(os.path.join(d, name + '.ids.json')))
    fed = ids['fed_ids'][0]
    for f in F: f['prompt'] = f['pos0'] < len(fed)  # the first turn's prompt in forwards of 8 (short prompts)
    # prompt pass records: positions in order
    ptoks, proutes = [], {l: [] for l in range(40)}
    npre = sum(len(r[0]) for r in pre)
    if npre == len(fed):
        ptoks = fed
        for r in pre:
            for l in range(40): proutes[l] += r[l]
    return F, ptoks, proutes

def first_layers(D, names, TOP=6):
    LAYERS_ = [0, 1, 2, 3, 20]
    def run(name, glob_tab=None):
        F, ptoks, proutes = load_logs(D, name)
        tab = {l: {} for l in LAYERS_}       # token -> Counter of experts (online, this run)
        for j, t in enumerate(ptoks):
            for l in LAYERS_:
                tab[l].setdefault(t, collections.Counter()).update(proutes[l][j])
        st = collections.defaultdict(lambda: [0, 0, 0, 0])  # key -> [missed experts, covered, guessed, guessed&routed]
        waits = collections.Counter()
        prev = None
        for f in F[1:] if not ptoks else F:
            toks = f['tokens']
            for l in LAYERS_:
                A = set(e for pos in f['routes'][l] for e in pos)
                pend, us, M = f['miss'].get(l, (0, 0.0, set()))
                M = M & A
                waits[l] += us
                def guess_tok(ts, tb):
                    g = set()
                    for t in ts:
                        c = tb[l].get(t)
                        if c: g |= set(e for e, _ in c.most_common(TOP))
                    return g
                gs = {
                    'prev_fwd': set(e for pos in prev['routes'][l] for e in pos) if prev else set(),
                    'tok_pos0': guess_tok(toks[:1], tab),
                    'tok_all': guess_tok(toks, tab),
                }
                if glob_tab:
                    gs['glob_pos0'] = guess_tok(toks[:1], glob_tab)
                    gs['glob_all'] = guess_tok(toks, glob_tab)
                    gs['both_all'] = gs['tok_all'] | gs['glob_all']
                for k, g in gs.items():
                    s = st[(l, k)]
                    s[0] += len(M); s[1] += len(M & g); s[2] += len(g); s[3] += len(g & A)
            for j, t in enumerate(toks):
                for l in LAYERS_:
                    tab[l].setdefault(t, collections.Counter()).update(f['routes'][l][j])
            prev = f
        return st, waits, len(F), tab
    def build_glob(excl):
        tab = {l: {} for l in LAYERS_}
        for nm in names:
            if nm == excl: continue
            F, ptoks, proutes = load_logs(D, nm)
            for j, t in enumerate(ptoks):
                for l in LAYERS_: tab[l].setdefault(t, collections.Counter()).update(proutes[l][j])
            for f in F:
                for j, t in enumerate(f['tokens']):
                    for l in LAYERS_: tab[l].setdefault(t, collections.Counter()).update(f['routes'][l][j])
        return tab
    for nm in names:
        st, waits, nf, _ = run(nm, build_glob(nm))
        print(f'== {nm}: {nf} forwards; wait ms by layer ' + ' '.join(f'L{l}:{waits[l]/1e3:.0f}' for l in LAYERS_))
        for l in LAYERS_:
            row = []
            for k in ['prev_fwd', 'tok_pos0', 'tok_all', 'glob_pos0', 'glob_all', 'both_all']:
                s = st[(l, k)]
                if s[0] == 0 and s[2] == 0: continue
                row.append(f'{k} cov {s[1]/max(s[0],1)*100:4.1f}% prec {s[3]/max(s[2],1)*100:4.1f}% g/f {s[2]/nf:4.1f}')
            print(f' L{l:2d} missed/f {st[(l,"prev_fwd")][0]/nf:4.2f} | ' + ' | '.join(row))

def oracle(D, names):
    for nm in names:
        F, pt, pr = load_logs(D, nm)
        for l in [0, 1, 3]:
            tab = {}
            for f in F:
                for j, t in enumerate(f['tokens']): tab.setdefault(t, collections.Counter()).update(f['routes'][l][j])
            for TOP in (6, 12):
                M = cov = cov0 = g = gA = 0
                for f in F:
                    A = set(e for p in f['routes'][l] for e in p)
                    Ms = f['miss'].get(l, (0, 0, set()))[2] & A
                    gs = set(); g0 = set()
                    for j, t in enumerate(f['tokens']):
                        c = tab[t].copy(); c.subtract(f['routes'][l][j]); c = +c
                        s = set(e for e, _ in c.most_common(TOP)); gs |= s
                        if j == 0: g0 = s
                    M += len(Ms); cov += len(Ms & gs); cov0 += len(Ms & g0); g += len(gs); gA += len(gs & A)
                print(f'{nm:16s} L{l} top{TOP:2d}: oracle token table covers {cov/M*100:4.1f}% of misses (pos0 only {cov0/M*100:4.1f}%), precision {gA/g*100:4.1f}%, {g/len(F):.1f} guesses/fwd')

def stalls(D, names):
    for nm in names:
        F, pt, pr = load_logs(D, nm)
        F = [f for f in F if not f['prompt']]
        tot = sum(us for f in F for (p, us, M) in f['miss'].values())
        byn = collections.defaultdict(lambda: [0, 0.0, 0]); byp = collections.defaultdict(lambda: [0, 0.0]); byl = collections.defaultdict(lambda: [0, 0.0, 0])
        for f in F:
            for l, (p, us, M) in f['miss'].items():
                k = min(f['n'], 8); byn[k][0] += 1; byn[k][1] += us; byn[k][2] += p
                byp[min(p, 8)][0] += 1; byp[min(p, 8)][1] += us
                lk = 'L0' if l == 0 else ('L1-3' if l < 4 else 'L4-39'); byl[lk][0] += 1; byl[lk][1] += us; byl[lk][2] += p
        nf = collections.Counter(min(f['n'], 8) for f in F)
        print(f'== {nm}: total wait {tot/1e3:.0f} ms over {len(F)} forwards')
        print('  by forward size n: ' + ' '.join(f'n={k}: {nf[k]}f {v[1]/1e3:.0f}ms ({v[1]/tot*100:.0f}%) {v[1]/nf[k]/1e3:.2f}ms/f' for k, v in sorted(byn.items())))
        print('  by pending reads: ' + ' '.join(f'{k}: {v[0]}x {v[1]/v[0]/1e3:.2f}ms ({v[1]/tot*100:.0f}%)' for k, v in sorted(byp.items())))
        print('  by layer: ' + ' '.join(f'{k}: {v[0]} waits, {v[2]/v[0]:.2f} reads, {v[1]/v[0]/1e3:.2f} ms each, {v[1]/tot*100:.0f}%' for k, v in sorted(byl.items())))

def gates():
    M = os.path.expanduser('~/models/DeepSeek-V4.1-Flash-1214-Uncensored-OU')
    wm = json.load(open(f'{M}/model.safetensors.index.json'))['weight_map']
    out = {}
    def read(name):
        fn = f'{M}/{wm[name]}'
        with open(fn, 'rb') as f:
            hl = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(hl))
            e = h[name]; a, b = e['data_offsets']; f.seek(8 + hl + a); raw = f.read(b - a)
        dt = e['dtype']
        if dt == 'BF16': x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == 'F32': x = np.frombuffer(raw, np.float32)
        else: raise SystemExit(f'{name} {dt}')
        return x.reshape(e['shape']).astype(np.float32)
    for l in range(40):
        out[f'w{l}'] = read(f'layers.{l}.ffn.gate.weight')
        try: out[f'b{l}'] = read(f'layers.{l}.ffn.gate.bias')
        except KeyError: pass
    print({k: v.shape for k, v in list(out.items())[:4]})
    np.savez(GATES, **out)

def fit(root, tr, te, D_AHEAD, LAMS):
    L, E, DIM, MP, MT = 40, 384, 5120, None, None
    G = np.load(GATES)
    W = [G[f'w{l}'] for l in range(L)]; B = [G[f'b{l}'] for l in range(L)]
    
    def load2(names):
        X = [[] for _ in range(L)]; R = [[] for _ in range(L)]
        for nm in names:
            d = os.path.join(root, nm)
            pos = sorted({int(f.split('.')[0]) for f in os.listdir(d) if f.endswith('ffn.x_in.f32')})
            for p in pos:
                n = os.path.getsize(f'{d}/{p}.L00.ffn.x_in.f32') // (4 * DIM)
                for l in range(L):
                    X[l].append(np.fromfile(f'{d}/{p}.L{l:02d}.ffn.x_in.f32', np.float32).reshape(n, DIM))
                    ids = np.fromfile(f'{d}/{p}.L{l:02d}.gate.indices.i32', np.int32)
                    R[l].append(ids.reshape(KP, -1)[:n, :6])
        return [np.concatenate(x) for x in X], [np.concatenate(r) for r in R]
    
    KP = int(os.environ.get('KMAXPOS', '8'))
    Xtr, Rtr = load2(tr); Xte, Rte = load2(te)
    print('train', Xtr[0].shape[0], 'test', Xte[0].shape[0], flush=True)
    
    def keys(Wm, b, x):
        z = x @ Wm.T
        s = np.sqrt(np.where(z > 20, z, np.log1p(np.exp(np.minimum(z, 20)))))
        return s + b
    # sanity: own-layer routing reproduces the dump's
    k0 = np.argsort(-keys(W[5], B[5], Xte[5]), axis=1)[:, :6]
    print('own-layer check (layer 5): ', np.mean([len(set(a) & set(b)) / 6 for a, b in zip(k0, Rte[5])]))
    
    def recall(K, Rt, k):
        top = np.argpartition(-K, k, axis=1)[:, :k]
        return np.mean([len(set(a) & set(b)) / 6 for a, b in zip(top, Rt)])
    
    KS = [3, 4, 5, 6, 8]
    for d in D_AHEAD:
        res = {}
        for l in range(L - d):
            t = l + d
            res.setdefault('base', []).append([recall(keys(W[t], B[t], Xte[l]), Rte[t], k) for k in KS])
            X = Xtr[l].astype(np.float64); Y = (Xtr[t] @ W[t].T).astype(np.float64)
            XtX = X.T @ X; XtY = X.T @ Y; tr_ = np.trace(XtX) / DIM
            for lam in LAMS:
                Wp = np.linalg.solve(XtX + lam * tr_ * np.eye(DIM), XtY + lam * tr_ * W[t].T.astype(np.float64)).T.astype(np.float32)
                res.setdefault(f'fit{lam:g}', []).append([recall(keys(Wp, B[t], Xte[l]), Rte[t], k) for k in KS])
            print(f'd={d} l={l:2d}->{t:2d} ' + ' '.join(f'{m}:{v[-1][1]*100:4.1f}' for m, v in res.items()), flush=True)
        print(f'== d={d}: mean recall of the 6 routed experts at top-k guesses ' + ' '.join(f'k={k}' for k in KS))
        for m, v in res.items():
            a = np.array(v).mean(0)
            print(f'  {m:10s} ' + ' '.join(f'{x*100:5.1f}' for x in a))

if __name__ == '__main__':
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == 'first-layers': first_layers(a[0], a[1].split(','), int(a[2]) if len(a) > 2 else 6)
    elif cmd == 'oracle': oracle(a[0], a[1].split(','))
    elif cmd == 'stalls': stalls(a[0], a[1].split(','))
    elif cmd == 'gates': gates()
    elif cmd == 'fit':
        fit(a[0], a[1].split(','), a[2].split(','), [int(x) for x in a[3].split(',')] if len(a) > 3 else [1, 2],
            [float(x) for x in a[4].split(',')] if len(a) > 4 else [1.0, 3.0])
    else: sys.exit(__doc__)
