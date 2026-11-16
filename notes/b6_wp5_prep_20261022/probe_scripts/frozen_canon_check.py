"""Executed check of the grammar-impact inference: for each corpus reference label, rename features to the only
numbering the frozen grammar admits (per type, sequential in feature-list order), then test whether the frozen grammar
accepts it and whether the decoders' canonical check (canonicalize_v3(g) == g) accepts it."""
import json, re, sys
import importlib.util, types
U = "/tmp/b6-gsf-grammar-txnum/src/transgenic/utils/"
for pkg in ("transgenic", "transgenic.utils"):
    sys.modules[pkg] = types.ModuleType(pkg); sys.modules[pkg].__path__ = []
def load(name):
    spec = importlib.util.spec_from_file_location("transgenic.utils." + name, U + name + ".py")
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m); return m
gc = load("gsf_contract"); fg = load("gsf_grammar")
rows = [json.loads(l) for l in open(sys.argv[1])]
def vblocks(g, L):   # frozen validate_gsf is per gene block (numbering resets at <gene>)
    return [e for b in g.split("<gene>") for e in fg.validate_gsf(b, L)]
def frozen_rename(gsf):
    out = []
    for block in gsf.split("<gene>"):
        feats, _, txs = block.partition(">")
        cnt, m = {}, {}
        for f in feats.split(";"):
            name = f.split("|")[1]; t = re.match(r"[A-Za-z_']+", name).group(0)
            cnt[t] = cnt.get(t, 0) + 1; m[name] = f"{t}{cnt[t]}"
        nf = ";".join("|".join([p[0], m[p[1]]] + p[2:]) for p in (f.split("|") for f in feats.split(";")))
        ntx = re.sub(r"[A-Za-z_']+\d+", lambda x: m.get(x.group(0), x.group(0)), txs)
        out.append(nf + ">" + ntx)
    return "<gene>".join(out)
n = dict(genes=0, genes_renamed=0, genes_renamed_canon_ok=0, rows=0, orig_frozen_ok=0, orig_canon=0, renamed_frozen_ok=0, renamed_canon_ok=0, changed=0)
for r in rows:
    g = r["gff"]; L = r.get("window_len", 30720); n["rows"] += 1
    n["orig_frozen_ok"] += not vblocks(g, L)
    n["orig_canon"] += gc.canonicalize_v3(g) == g
    h = frozen_rename(g); n["changed"] += h != g
    ok = not vblocks(h, L); n["renamed_frozen_ok"] += ok
    try: c = gc.canonicalize_v3(h) == h
    except Exception as e: c = False
    n["renamed_canon_ok"] += c
    for b in g.split("<gene>"):
        n["genes"] += 1; hb = frozen_rename(b)
        if hb != b:
            n["genes_renamed"] += 1
            # a renamed block is canonical only if canonicalize_v3 maps it to itself
            n["genes_renamed_canon_ok"] += gc.canonicalize_v3(hb) == hb
    if h != g and not c: pass
    elif h != g: print("renamed but canonical?", r.get("rn"))
print(json.dumps(n))
if len(sys.argv) > 2:
    for r in rows[:40]:
        h = frozen_rename(r["gff"]); e = vblocks(h, r.get("window_len", 30720))
        if e: print(r["rn"], h[:160], e[:3]); 
