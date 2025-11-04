#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, math, random, re
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib import colormaps as mpl_cmaps  # modern colormap API

# --------- paths (match your project) ----------
GRAPH_PT   = Path("data/graph/hetero_graph.pt")
EMB_PT     = Path("data/graph/ingredient_embeddings.pt")
IDX_JSON   = Path("data/graph/ing_index.json")
CATE_CSV   = Path("data/flavorgraph/dict_ingr2cate - Top300+FDB400+HyperFoods104=616.csv")

OUTDIR = Path("eval"); OUTDIR.mkdir(parents=True, exist_ok=True)

# --------- safe load for torch/pytorch-geometric ----------
from contextlib import nullcontext
try:
    from torch_geometric.data import HeteroData
    from torch_geometric.data.storage import BaseStorage
except Exception:
    HeteroData = None
    BaseStorage = None

def safe_load_graph(p: Path):
    cm_ctx = nullcontext()
    try:
        add_fn = getattr(torch.serialization, "add_safe_globals", None)
        if add_fn is not None and BaseStorage is not None:
            maybe_cm = add_fn([BaseStorage])
            if maybe_cm is not None: cm_ctx = maybe_cm
    except Exception:
        pass
    with cm_ctx:
        return torch.load(p, weights_only=False)

# --------- utils ----------
def norm(s: str) -> str:
    s = s.replace("_", " ").lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    return re.sub(r"\s+"," ", s)

def sample_pairs(edge_index: torch.Tensor, num_nodes: int, n_pos: int = 50000):
    """
    Sample positive edges and equal number of random negatives.
    """
    ei = edge_index.cpu().numpy()
    m = ei.shape[1]
    if m == 0:
        return np.array([]), np.array([]), np.array([])
    pos_idx = np.random.choice(m, size=min(n_pos, m), replace=False)
    pos = ei[:, pos_idx]  # shape (2, n)
    pos = pos.T

    # negatives: random pairs not in the edge set
    existing = set((int(a), int(b)) for a,b in ei.T.tolist())
    neg = []
    tries = 0
    need = pos.shape[0]
    while len(neg) < need and tries < need*20:
        a = random.randrange(num_nodes)
        b = random.randrange(num_nodes)
        if a == b:
            tries += 1; continue
        if (a,b) in existing:
            tries += 1; continue
        neg.append((a,b))
        tries += 1
    neg = np.array(neg, dtype=int)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    X = np.vstack([pos, neg])
    return X[:,0], X[:,1], y

def pair_scores(emb: torch.Tensor, s_idx: np.ndarray, t_idx: np.ndarray, use_cosine=True):
    v1 = emb[s_idx]
    v2 = emb[t_idx]
    if use_cosine:
        return F.cosine_similarity(v1, v2).cpu().numpy()
    else:
        return (v1 * v2).sum(-1).cpu().numpy()

def macro_average(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")

# --------- evaluation ----------
def eval_link_prediction(data, emb):
    """
    Reconstruction AUC/AP for each relation using current embeddings.
    Also returns raw curves data to plot ROC/PR.
    """
    results = []
    curves = {}  # rel_name -> dict(y=..., scores=...)
    for rel in data.edge_types:
        if not isinstance(rel, tuple) or len(rel) != 3:
            continue
        store = data[rel]
        if not hasattr(store, "edge_index") or store.edge_index is None or store.edge_index.numel()==0:
            continue
        src, r, dst = rel
        if src not in data.node_types or dst not in data.node_types:
            continue
        # evaluate only ingredient↔ingredient with ingredient embeddings
        if not (src == "ingredient" and dst == "ingredient"):
            continue

        s_idx, t_idx, y = sample_pairs(store.edge_index, emb.size(0))
        if y.size == 0:
            continue
        scores = pair_scores(emb, s_idx, t_idx, use_cosine=True)
        try:
            auc = roc_auc_score(y, scores)
            ap  = average_precision_score(y, scores)
        except Exception:
            auc, ap = float("nan"), float("nan")

        rel_name = f"{src}-{r}-{dst}"
        curves[rel_name] = {"y": y, "scores": scores}

        results.append({
            "relation": rel_name,
            "n_eval": int(y.size),
            "roc_auc": float(auc),
            "avg_precision": float(ap),
        })

    df = pd.DataFrame(results).sort_values("relation")
    df.to_csv(OUTDIR/"link_pred_metrics.csv", index=False)
    return df, curves

def eval_category_consistency(emb, ing2id, k_list, cate_map):
    """
    % of top-k neighbors that share the same category.
    Macro-averaged across all ingredients that have a category.
    """
    inv = {v:k for k,v in ing2id.items()}
    names = [inv[i] for i in range(len(inv))]
    vec = emb / (emb.norm(dim=1, keepdim=True) + 1e-9)
    sims = vec @ vec.T
    np.fill_diagonal(sims.numpy(), -1.0)

    per_k_scores = {k: [] for k in k_list}
    covered = 0
    for i, name in enumerate(names):
        c = cate_map.get(name)
        if not c:
            continue
        covered += 1
        row = sims[i].cpu().numpy()
        order = np.argsort(-row)  # descending
        for k in k_list:
            topk = order[:k]
            same = 0
            for j in topk:
                nb = names[int(j)]
                if cate_map.get(nb) == c:
                    same += 1
            per_k_scores[k].append(same / float(k))

    out = []
    for k in k_list:
        out.append({"k": k, "category_consistency": float(np.mean(per_k_scores[k])) if per_k_scores[k] else float("nan"),
                    "n_with_category": covered})
    df = pd.DataFrame(out)
    df.to_csv(OUTDIR/"category_consistency.csv", index=False)
    return df

def dump_neighbors(emb, ing2id, cate_map, n=200, k=10, seed=0):
    random.seed(seed)
    inv = {v:k for k,v in ing2id.items()}
    all_ids = list(inv.keys())
    picks = random.sample(all_ids, min(n, len(all_ids)))
    vec = emb / (emb.norm(dim=1, keepdim=True) + 1e-9)
    sims = vec @ vec.T
    np.fill_diagonal(sims.numpy(), -1.0)

    rows = []
    for i in picks:
        name = inv[i]
        row = sims[i].cpu().numpy()
        order = np.argsort(-row)[:k]
        for j in order:
            nb = inv[int(j)]
            rows.append({
                "ingredient": name,
                "ingredient_category": cate_map.get(name, ""),
                "neighbor": nb,
                "neighbor_category": cate_map.get(nb, ""),
                "similarity": float(row[int(j)])
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUTDIR/"neighbors_sample.csv", index=False)
    return df

def load_categories():
    cate_map = {}
    if CATE_CSV.exists():
        cdf = pd.read_csv(CATE_CSV)
        if {"ingredient","category"}.issubset(cdf.columns):
            for ing, cat in zip(cdf["ingredient"], cdf["category"]):
                cate_map[norm(ing)] = str(cat)
    return cate_map

# --------- plotting ----------
def plot_2d(emb, ing2id, cate_map, method="tsne", max_points=2000, seed=0):
    # sample ids to plot
    inv = {v:k for k,v in ing2id.items()}
    ids = list(inv.keys())
    if len(ids) > max_points:
        random.seed(seed)
        ids = random.sample(ids, max_points)
    X = emb[ids].cpu().numpy()

    # 2D projection
    if method == "tsne":
        reducer = TSNE(n_components=2, random_state=seed, init="pca", perplexity=30)
        XY = reducer.fit_transform(X)
        out = OUTDIR/"tsne_ingredients.png"
    else:
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=seed)
            XY = reducer.fit_transform(X)
            out = OUTDIR/"umap_ingredients.png"
        except Exception:
            return None

    # color by CATEGORY (discrete palette)
    cats = [cate_map.get(inv[i], "unknown") for i in ids]
    uniq = sorted(set(cats))
    cat_to_idx = {c:i for i,c in enumerate(uniq)}
    colors = [cat_to_idx[c] for c in cats]

    plt.figure(figsize=(8,6))
    plt.scatter(XY[:,0], XY[:,1], c=colors, s=6, alpha=0.85, cmap="tab20")

    # legend (cap at 12 to keep readable)
    from matplotlib.lines import Line2D
    max_legend = min(len(uniq), 12)
    handles = []
    for c in uniq[:max_legend]:
        handles.append(Line2D([0],[0], marker='o', color='w',
                              markerfacecolor=mpl_cmaps['tab20'](cat_to_idx[c] % 20),
                              markersize=6, label=c))
    if handles:
        plt.legend(handles=handles, title="Category", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)

    plt.title(f"{method.upper()} of ingredient embeddings ({len(ids)} pts)")
    plt.xlabel("dim-1"); plt.ylabel("dim-2")
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()
    return out

def plot_metrics_bar(lp_df: pd.DataFrame):
    """Bar chart of ROC-AUC and AP by relation."""
    if lp_df.empty:
        return None
    rels = lp_df["relation"].tolist()
    aucs = lp_df["roc_auc"].tolist()
    aps  = lp_df["avg_precision"].tolist()

    x = np.arange(len(rels))
    w = 0.38

    plt.figure(figsize=(10, 4.5))
    plt.bar(x - w/2, aucs, width=w, label="ROC-AUC")
    plt.bar(x + w/2, aps,  width=w, label="Avg Precision")
    plt.xticks(x, rels, rotation=25, ha="right")
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Link prediction metrics by relation")
    plt.grid(axis="y", linestyle=":", alpha=0.3)
    plt.legend()
    out = OUTDIR/"metrics_bar.png"
    plt.tight_layout(); plt.savefig(out, dpi=180); plt.close()
    return out

def plot_roc_pr(rel_name: str, y: np.ndarray, scores: np.ndarray):
    """Save ROC and Precision-Recall curves for a relation."""
    # ROC
    fpr, tpr, _ = roc_curve(y, scores)
    plt.figure(figsize=(5.2, 4.5))
    plt.plot(fpr, tpr, linewidth=2)
    plt.plot([0,1], [0,1], linestyle="--", color="gray", alpha=0.6)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC — {rel_name}")
    plt.tight_layout()
    roc_out = OUTDIR/f"roc_{rel_name.replace(' ','_').replace('/','-')}.png"
    plt.savefig(roc_out, dpi=180); plt.close()

    # PR
    prec, rec, _ = precision_recall_curve(y, scores)
    plt.figure(figsize=(5.2, 4.5))
    plt.plot(rec, prec, linewidth=2)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision–Recall — {rel_name}")
    plt.tight_layout()
    pr_out = OUTDIR/f"pr_{rel_name.replace(' ','_').replace('/','-')}.png"
    plt.savefig(pr_out, dpi=180); plt.close()

    return roc_out, pr_out

# --------- main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k_list", type=str, default="1,3,5,10", help="comma-separated ks for category-consistency")
    parser.add_argument("--plots", action="store_true", help="write t-SNE/UMAP PNGs + metrics plots")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not (GRAPH_PT.exists() and EMB_PT.exists() and IDX_JSON.exists()):
        print("[error] Missing graph/embeddings/index. Train first.")
        return

    # load graph & embeddings
    data = safe_load_graph(GRAPH_PT)
    emb  = torch.load(EMB_PT)["emb"].float()
    with open(IDX_JSON) as f:
        ing2id = {k:int(v) for k,v in json.load(f).items()}

    # categories
    cate_map = load_categories()

    # 1) link prediction reconstruction (+ raw curves)
    lp_df, curves = eval_link_prediction(data, emb)
    print("\n[Link Prediction (reconstruction)]")
    print(lp_df.to_string(index=False))

    # 2) category consistency
    ks = [int(x) for x in args.k_list.split(",") if x.strip().isdigit()]
    cc_df = eval_category_consistency(emb, ing2id, ks, cate_map)
    print("\n[Category Consistency @k]")
    print(cc_df.to_string(index=False))

    # 3) neighbor dumps
    dump_neighbors(emb, ing2id, cate_map, n=200, k=10, seed=args.seed)
    print("\nWrote:")
    print(" - eval/link_pred_metrics.csv")
    print(" - eval/category_consistency.csv")
    print(" - eval/neighbors_sample.csv")

    # 4) plots
    if args.plots:
        # t-SNE / UMAP colored by category
        tsne_out = plot_2d(emb, ing2id, cate_map, method="tsne", max_points=2000, seed=args.seed)
        print(f" - {tsne_out}")
        umap_out = plot_2d(emb, ing2id, cate_map, method="umap", max_points=2000, seed=args.seed)
        if umap_out:
            print(f" - {umap_out}")

        # metrics bar chart
        mb_out = plot_metrics_bar(lp_df)
        if mb_out:
            print(f" - {mb_out}")

        # ROC & PR curves per relation
        for rel_name, d in curves.items():
            roc_out, pr_out = plot_roc_pr(rel_name, d["y"], d["scores"])
            print(f" - {roc_out}")
            print(f" - {pr_out}")

if __name__ == "__main__":
    main()
