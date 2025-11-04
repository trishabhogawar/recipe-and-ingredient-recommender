#!/usr/bin/env python3
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from contextlib import nullcontext

DATA_CSV  = Path("data/recipes.csv")
IDX_JSON  = Path("data/graph/ing_index.json")
GRAPH_PT  = Path("data/graph/hetero_graph.pt")
OUT_JSON  = Path("data/graph/ing_stats.json")

def _norm(s: str) -> str:
    s = s.replace("_"," ").lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    return re.sub(r"\s+"," ", s)

# safe torch_geometric load (handles BaseStorage)
def _load_graph(path: Path):
    from torch_geometric.data.storage import BaseStorage
    cm = nullcontext()
    try:
        add_fn = getattr(torch.serialization, "add_safe_globals", None)
        if add_fn:
            cm2 = add_fn([BaseStorage])
            if cm2 is not None: cm = cm2
    except Exception:
        pass
    with cm:
        return torch.load(path, weights_only=False)

def main():
    assert DATA_CSV.exists(), "recipes.csv missing"
    assert IDX_JSON.exists(), "ing_index.json missing"
    assert GRAPH_PT.exists(), "hetero_graph.pt missing"

    # index mappings
    ing2id = {k:int(v) for k,v in json.load(open(IDX_JSON)).items()}
    id2ing = {v:k for k,v in ing2id.items()}
    n_ing = len(ing2id)

    # 1) recipe frequency (% of recipes containing ingredient)
    df = pd.read_csv(DATA_CSV)
    freq = np.zeros(n_ing, dtype=np.int64)
    total_recipes = 0
    for s in df["ingredients"].fillna(""):
        items = {_norm(x) for x in s.split(",") if x.strip()}
        idxs = [ing2id[i] for i in items if i in ing2id]
        if idxs:
            total_recipes += 1
            for i in idxs: freq[i] += 1
    freq_pct = (freq / max(1, total_recipes)).astype(float)

    # 2) degrees from graph
    data = _load_graph(GRAPH_PT)
    deg_co = np.zeros(n_ing, dtype=np.int64)
    deg_fl = np.zeros(n_ing, dtype=np.int64)

    for et in data.edge_types:
        if not (isinstance(et, tuple) and len(et)==3): continue
        if et[0]=="ingredient" and et[2]=="ingredient":
            ei = data[et].edge_index
            if ei is None or ei.numel()==0: continue
            s,t = ei[0].cpu().numpy(), ei[1].cpu().numpy()
            if et[1]=="cooccur":
                for u,v in zip(s,t): 
                    deg_co[u]+=1; deg_co[v]+=1
            elif et[1]=="flavor":
                for u,v in zip(s,t): 
                    deg_fl[u]+=1; deg_fl[v]+=1

    # 3) convert to percentiles for robust thresholds
    def to_pct(x):
        r = x.astype(float)
        ranks = r.argsort().argsort()
        return (ranks / max(1, len(ranks)-1)).astype(float)

    stats = {
        "freq": freq_pct.tolist(),
        "freq_pctl": to_pct(freq).tolist(),
        "deg_co": deg_co.tolist(),
        "deg_co_pctl": to_pct(deg_co).tolist(),
        "deg_fl": deg_fl.tolist(),
        "deg_fl_pctl": to_pct(deg_fl).tolist(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(stats, open(OUT_JSON, "w"))
    print(f"Saved stats → {OUT_JSON}  (N={n_ing}, recipes={total_recipes})")

if __name__ == "__main__":
    main()
