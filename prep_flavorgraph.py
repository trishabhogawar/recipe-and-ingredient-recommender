#!/usr/bin/env python3
import re, json, math
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from torch_geometric.data import HeteroData

RECIPES = Path("data/recipes.csv")
FG_DIR  = Path("data/flavorgraph")
NODES   = FG_DIR / "nodes_191120.csv"
EDGES   = FG_DIR / "edges_191120.csv"
CATE    = FG_DIR / "dict_ingr2cate - Top300+FDB400+HyperFoods104=616.csv"  # optional
OUTDIR  = Path("data/graph"); OUTDIR.mkdir(parents=True, exist_ok=True)

def norm(s:str)->str:
    s = str(s).replace("_", " ").lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    return re.sub(r"\s+", " ", s)

def build_cooccur_edges(recipes_df, min_pair_count=5):
    rows, counts, ing_counts = [], {}, {}
    for s in recipes_df["ingredients"].fillna(""):
        items = sorted({norm(x) for x in s.split(",") if x.strip()})
        for a in items: ing_counts[a] = ing_counts.get(a,0)+1
        for i in range(len(items)):
            for j in range(i+1,len(items)):
                a,b = items[i], items[j]
                counts[(a,b)] = counts.get((a,b),0)+1
    N = max(1, len(recipes_df))
    for (a,b), c in counts.items():
        if c < min_pair_count: continue
        pa, pb = ing_counts[a]/N, ing_counts[b]/N
        pab = c/N
        pmi = math.log((pab+1e-9)/(pa*pb+1e-9))
        if pmi > 0: rows.append((a,b,pmi))
    return pd.DataFrame(rows, columns=["a","b","w"])

def main():
    assert RECIPES.exists(), "Run prep_recipenlg.py first to create data/recipes.csv."
    recipes = pd.read_csv(RECIPES)

    # ----- nodes -----
    nodes = pd.read_csv(NODES)
    # columns from your screenshot
    # ['node_id','name','id','node_type','is_hub']
    id_col   = "node_id" if "node_id" in nodes.columns else "id"
    name_col = "name"
    type_col = "node_type" if "node_type" in nodes.columns else None

    nodes["name_n"] = nodes[name_col].astype(str).apply(norm)
    nodes["typ"]    = nodes[type_col].astype(str).str.lower() if type_col else "ingredient"

    # Ingredient vs Compound split (FlavorGraph uses both)
    ingr_nodes = nodes[nodes["typ"].str.contains("ing|food|ingredient")][[id_col,"name_n"]]
    comp_nodes = nodes[nodes["typ"].str.contains("comp|molec|flavor")][[id_col,"name_n"]]
    ingr_nodes = ingr_nodes.drop_duplicates("name_n")
    comp_nodes = comp_nodes.drop_duplicates("name_n")

    # Optional categories (ingredient → category one-hot)
    cate_map = {}
    if CATE.exists():
        cdf = pd.read_csv(CATE)
        if {"ingredient","category"}.issubset(cdf.columns):
            for ing, cat in zip(cdf["ingredient"], cdf["category"]):
                cate_map[norm(ing)] = str(cat).strip()

    # ----- edges -----
    edges = pd.read_csv(EDGES)
    # ['id_1','id_2','score','edge_type']  (id_1/id_2 reference nodes.node_id)
    id_to_name = dict(zip(nodes[id_col], nodes["name_n"]))
    id_to_type = dict(zip(nodes[id_col], nodes["typ"]))

    def map_id(x): return id_to_name.get(x, None)
    def map_type(x): return id_to_type.get(x, "")

    edges["a"]     = edges["id_1"].map(map_id)
    edges["b"]     = edges["id_2"].map(map_id)
    edges["a_typ"] = edges["id_1"].map(map_type)
    edges["b_typ"] = edges["id_2"].map(map_type)
    edges["w"]     = pd.to_numeric(edges["score"], errors="coerce").fillna(1.0)

    # Split into ingredient–ingredient and ingredient–compound
    e_ii = edges[
        edges["a_typ"].str.contains("ing|food|ingredient") &
        edges["b_typ"].str.contains("ing|food|ingredient")
    ][["a","b","w"]].dropna()

    e_ic = edges[
        edges["a_typ"].str.contains("ing|food|ingredient") &
        edges["b_typ"].str.contains("comp|molec|flavor")
    ][["a","b"]].dropna()

    e_ci = edges[
        edges["a_typ"].str.contains("comp|molec|flavor") &
        edges["b_typ"].str.contains("ing|food|ingredient")
    ][["a","b"]].dropna()

    # Co-occurrence edges from your recipes (coverage)
    e_co = build_cooccur_edges(recipes, min_pair_count=5)

    # Merge vocab (include long-tail recipe ingredients)
    ingr_vocab = set(ingr_nodes["name_n"].tolist())
    for s in recipes["ingredients"].fillna(""):
        ingr_vocab.update(norm(x) for x in s.split(",") if x.strip())
    comp_vocab = set(comp_nodes["name_n"].tolist())

    ing2id = {n:i for i,n in enumerate(sorted(ingr_vocab))}
    cmp2id = {n:i for i,n in enumerate(sorted(comp_vocab))}

    # ----- node features -----
    ing_names = [n for n,_ in sorted(ing2id.items(), key=lambda x:x[1])]
    tf_ing    = TfidfVectorizer(ngram_range=(1,2))
    X_ing_txt = torch.tensor(tf_ing.fit_transform(ing_names).astype(np.float32).toarray())

    # optional category one-hots appended to TF-IDF
    if cate_map:
        cats = sorted(set(cate_map.values()))
        cat_to_idx = {c:i for i,c in enumerate(cats)}
        cat_feat = torch.zeros((len(ing_names), len(cats)), dtype=torch.float32)
        for i,name in enumerate(ing_names):
            c = cate_map.get(name)
            if c in cat_to_idx:
                cat_feat[i, cat_to_idx[c]] = 1.0
        X_ing = torch.cat([X_ing_txt, cat_feat], dim=1)
    else:
        X_ing = X_ing_txt

    if cmp2id:
        cmp_names = [n for n,_ in sorted(cmp2id.items(), key=lambda x:x[1])]
        tf_cmp    = TfidfVectorizer(ngram_range=(1,2))
        X_cmp     = torch.tensor(tf_cmp.fit_transform(cmp_names).astype(np.float32).toarray())
    else:
        X_cmp = torch.zeros((0,1), dtype=torch.float32)

    data = HeteroData()
    data["ingredient"].x = X_ing
    if X_cmp.shape[0] > 0:
        data["compound"].x = X_cmp

    # ----- edge builders -----
    def to_pairs_ii(df, weight_col=None):
        src, dst, w = [], [], []
        for row in df.itertuples(index=False):
            a, b = row[0], row[1]
            wt   = float(row[2]) if weight_col else 1.0
            if a in ing2id and b in ing2id and a != b:
                ia, ib = ing2id[a], ing2id[b]
                src += [ia, ib]; dst += [ib, ia]; w += [wt, wt]
        return torch.tensor([src,dst], dtype=torch.long), torch.tensor(w, dtype=torch.float32) if len(w) else torch.empty(0)

    EI_flv, EW_flv = to_pairs_ii(e_ii, weight_col="w") if not e_ii.empty else (torch.empty((2,0),dtype=torch.long), torch.empty(0))
    EI_co , EW_co  = to_pairs_ii(e_co,  weight_col="w") if not e_co.empty  else (torch.empty((2,0),dtype=torch.long), torch.empty(0))

    data["ingredient","flavor","ingredient"].edge_index  = EI_flv
    data["ingredient","flavor","ingredient"].edge_weight = EW_flv
    data["ingredient","cooccur","ingredient"].edge_index = EI_co
    data["ingredient","cooccur","ingredient"].edge_weight= EW_co

    # ingredient ↔ compound (bipartite), if present
    if not e_ic.empty and cmp2id:
        s = [ing2id[a] for a in e_ic["a"] if a in ing2id]
        t = [cmp2id[b] for b in e_ic["b"] if b in cmp2id]
        s = torch.tensor(s, dtype=torch.long); t = torch.tensor(t, dtype=torch.long)
        if s.numel() and t.numel():
            data["ingredient","has","compound"].edge_index = torch.stack([s,t], dim=0)
            data["compound","in","ingredient"].edge_index  = torch.stack([t,s], dim=0)

    # save
    torch.save(data, OUTDIR/"hetero_graph.pt")
    with open(OUTDIR/"ing_index.json","w") as f: json.dump(ing2id, f)

    print(f"Saved hetero graph → {OUTDIR}/hetero_graph.pt")
    print(f"|V_ing|={len(ing2id)} |E_flavor|={data['ingredient','flavor','ingredient'].edge_index.size(1)} |E_co|={data['ingredient','cooccur','ingredient'].edge_index.size(1)}")
    if "compound" in data.node_types:
        print(f"|V_comp|={data['compound'].x.size(0)} |E_ic|={(data['ingredient','has','compound'].edge_index.size(1) if ('ingredient','has','compound') in data.edge_types else 0)}")

if __name__ == "__main__":
    main()
