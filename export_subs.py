#!/usr/bin/env python3
import json, re, sys
from pathlib import Path
import torch

EMB_PT = Path("data/graph/ingredient_embeddings.pt")
IDX_JSON = Path("data/graph/ing_index.json")

def norm(s):
    s = s.replace("_"," ").lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]"," ", s)
    return re.sub(r"\s+"," ", s)

def main():
    emb = torch.load(EMB_PT)["emb"].float()
    with open(IDX_JSON) as f:
        ing2id = json.load(f)
    id2ing = {int(v):k for k,v in ing2id.items()}

    name = norm(" ".join(sys.argv[1:])) if len(sys.argv)>1 else None
    if not name or name not in ing2id:
        print("Usage: python export_subs.py <ingredient_in_graph>")
        return

    idx = ing2id[name]
    v = emb[idx:idx+1]
    sims = torch.nn.functional.cosine_similarity(v, emb)
    sims[idx] = -1.0
    topk = torch.topk(sims, 5)
    print(f"Nearest substitutes for '{name}':")
    for i,s in zip(topk.indices, topk.values):
        print(f" - {id2ing[int(i)]} (sim={float(s):.3f})")

if __name__=="__main__":
    main()
