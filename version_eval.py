#!/usr/bin/env python3
import argparse, json, shutil, time
from pathlib import Path
import pandas as pd

def read_eval(eval_dir: Path):
    lp = pd.read_csv(eval_dir/"link_pred_metrics.csv")
    cc = pd.read_csv(eval_dir/"category_consistency.csv")
    return lp, cc

def summarize(lp: pd.DataFrame, cc: pd.DataFrame):
    co_auc = lp[lp["relation"].str.contains("cooccur")]["roc_auc"].mean()
    fl_auc = lp[lp["relation"].str.contains("flavor")]["roc_auc"].mean()
    co_ap  = lp[lp["relation"].str.contains("cooccur")]["avg_precision"].mean()
    fl_ap  = lp[lp["relation"].str.contains("flavor")]["avg_precision"].mean()
    c1 = float(cc.loc[cc["k"]==1,  "category_consistency"].values[0])
    c3 = float(cc.loc[cc["k"]==3,  "category_consistency"].values[0])
    c5 = float(cc.loc[cc["k"]==5,  "category_consistency"].values[0])
    c10= float(cc.loc[cc["k"]==10, "category_consistency"].values[0])
    return dict(co_auc=co_auc, co_ap=co_ap, fl_auc=fl_auc, fl_ap=fl_ap, c1=c1, c3=c3, c5=c5, c10=c10)

def fmt(x): return "nan" if pd.isna(x) else f"{x:.4f}"

def write_model_card(out_dir: Path, tag: str, notes: str, cur: dict, prev: dict|None):
    md = []
    md.append(f"# Model card — {tag}\n")
    md.append("## Summary")
    md.append("- **Type**: Heterogeneous GNN (2×SAGEConv → 128-D)")
    md.append("- **Objective**: self-supervised link prediction (BCE + neg. sampling)")
    md.append(f"- **Notes**: {notes if notes else '—'}\n")
    md.append("## Metrics")
    md.append("| Metric | Current | Delta vs prev |")
    md.append("|---|---:|---:|")
    for k,label in [
        ("fl_auc","Flavor ROC-AUC"),
        ("fl_ap","Flavor AvgPrec"),
        ("co_auc","Co-occur ROC-AUC"),
        ("co_ap","Co-occur AvgPrec"),
        ("c1","Category@1"),
        ("c3","Category@3"),
        ("c5","Category@5"),
        ("c10","Category@10"),
    ]:
        curv = cur[k]; delt = ""
        if prev is not None and k in prev and pd.notna(prev[k]) and pd.notna(curv):
            delt = f"{(curv - prev[k]):+.4f}"
        md.append(f"| {label} | {fmt(curv)} | {delt} |")
    (out_dir/"model_card.md").write_text("\n".join(md), encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="eval", help="folder produced by eval_gnn.py")
    ap.add_argument("--prev_dir", default="", help="previous eval folder (optional)")
    ap.add_argument("--tag", default="", help="name for this run")
    ap.add_argument("--notes", default="", help="short notes about model")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    assert (eval_dir/"link_pred_metrics.csv").exists(), "Missing link_pred_metrics.csv"
    assert (eval_dir/"category_consistency.csv").exists(), "Missing category_consistency.csv"

    # create versioned snapshot folder
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path("models")/f"{args.tag or ('run_'+stamp)}"
    out.mkdir(parents=True, exist_ok=True)

    # copy eval artifacts (+ plots if exist)
    for fname in ["link_pred_metrics.csv","category_consistency.csv","neighbors_sample.csv","tsne_ingredients.png","umap_ingredients.png"]:
        f = eval_dir/fname
        if f.exists():
            shutil.copy2(f, out/fname)

    cur_lp, cur_cc = read_eval(eval_dir)
    cur = summarize(cur_lp, cur_cc)
    prev = None
    if args.prev_dir:
        prev_lp, prev_cc = read_eval(Path(args.prev_dir))
        prev = summarize(prev_lp, prev_cc)

    write_model_card(out, args.tag or ("run_"+stamp), args.notes, cur, prev)
    print(f"✅ Snapshot + model card saved to {out}")

if __name__ == "__main__":
    main()
