#!/usr/bin/env python3
# subs_helper.py — dynamic, category-aware substitutions with data-driven genericness filtering

from pathlib import Path
import json, re
from typing import List, Optional
import torch
import torch.nn.functional as F

try:
    import pandas as pd
except Exception:
    pd = None  # categories are optional; will still work without pandas

EMB_PT     = Path("data/graph/ingredient_embeddings.pt")
IDX_JSON   = Path("data/graph/ing_index.json")
CATE_CSV   = Path("data/flavorgraph/dict_ingr2cate - Top300+FDB400+HyperFoods104=616.csv")
STATS_JSON = Path("data/graph/ing_stats.json")  # built by build_stats.py

def _norm(s: str) -> str:
    s = s.replace("_"," ").lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    return re.sub(r"\s+"," ", s)

class Substituter:
    """
    Returns ingredient substitutes using learned embeddings + category-first search
    + dynamic genericness filtering (no brittle hard-coded bans).
    Works even if categories/stats files are missing (then falls back gracefully).
    """
    def __init__(self):
        # --- load embeddings + index ---
        if EMB_PT.exists() and IDX_JSON.exists():
            self.emb = torch.load(EMB_PT)["emb"].float()
            with open(IDX_JSON) as f:
                self.ing2id = {k:int(v) for k,v in json.load(f).items()}
            self.id2ing = {v:k for k,v in self.ing2id.items()}
        else:
            self.emb = None
            self.ing2id, self.id2ing = {}, {}

        # --- optional: categories ---
        self.cat_of = {}
        if pd is not None and CATE_CSV.exists():
            try:
                cdf = pd.read_csv(CATE_CSV)
                if {"ingredient","category"}.issubset(cdf.columns):
                    for ing, cat in zip(cdf["ingredient"], cdf["category"]):
                        self.cat_of[_norm(str(ing))] = str(cat)
            except Exception:
                pass

        # --- optional: data-driven stats (freq & degree percentiles) ---
        self.stats = {}
        if STATS_JSON.exists():
            try:
                with open(STATS_JSON) as f:
                    self.stats = json.load(f)
            except Exception:
                self.stats = {}

        # --- light aliasing for common names ---
        self.alias = {
            "parm": "parmesan", "parmigiano": "parmesan",
            "black pepper": "pepper", "table salt": "salt",
            "caster sugar": "sugar", "powdered sugar": "sugar",
        }

    # ---------- helpers ----------
    def available(self) -> bool:
        return self.emb is not None and len(self.ing2id) > 0

    def _category(self, name_norm: str) -> Optional[str]:
        return self.cat_of.get(name_norm)

    def _is_generic(self, name_norm: str, src_cat: Optional[str], score: float) -> bool:
        """
        Dynamic "genericness" gate:
          - suppress top-percentile generic ingredients by **recipe frequency** or **co-occur degree**
          - BUT allow them if they are same-category AND very similar (escape hatch)
        """
        if not self.stats or name_norm not in self.ing2id:
            return False
        idx = self.ing2id[name_norm]

        # tuneable thresholds (percentiles, dataset-agnostic):
        FREQ_PCTL_CUT   = 0.97   # top 3% most frequent in recipes
        DEGCO_PCTL_CUT  = 0.97   # top 3% highest co-occur degree
        ESCAPE_SIM      = 0.35   # allow if very similar AND same category

        freq_p = self._safe_list_get(self.stats.get("freq_pctl"), idx, default=0.0)
        degco_p = self._safe_list_get(self.stats.get("deg_co_pctl"), idx, default=0.0)

        too_common = (freq_p >= FREQ_PCTL_CUT) or (degco_p >= DEGCO_PCTL_CUT)
        if not too_common:
            return False

        # context escape: same category + strong similarity = keep
        if src_cat and self._category(name_norm) == src_cat and score >= ESCAPE_SIM:
            return False
        return True

    @staticmethod
    def _safe_list_get(lst, i, default=0.0):
        try:
            return float(lst[i])
        except Exception:
            return default

    # ---------- main API ----------
    def nearest(self, name: str, k: int = 5, min_sim: float = 0.18) -> List[str]:
        """
        Top-k substitutes using:
          1) same-category-first pass, then
          2) relaxed pass,
          with dynamic genericness filter and min similarity.
        """
        if not self.available():
            return []

        # normalize + alias
        q = _norm(self.alias.get(name, name))
        if q not in self.ing2id:
            # soft match: allow simple partial contains/prefix
            hits = [x for x in self.ing2id.keys() if q in x or x in q]
            if not hits:
                return []
            q = hits[0]

        idx = self.ing2id[q]
        vec = self.emb[idx:idx+1]
        sims = F.cosine_similarity(vec, self.emb)
        sims[idx] = -1.0  # exclude self

        order = torch.argsort(sims, descending=True).tolist()
        src_cat = self._category(q)

        def accept(cand_norm: str, score: float, same_cat_required: bool) -> bool:
            if score < min_sim:
                return False
            if same_cat_required and src_cat and self._category(cand_norm) != src_cat:
                return False
            if self._is_generic(cand_norm, src_cat, score):
                return False
            return True

        out, seen = [], set()

        # Pass 1: keep same category (if known)
        if src_cat:
            for j in order:
                cand = self.id2ing[j]
                sc = float(sims[j])
                if cand in seen: 
                    continue
                if accept(cand, sc, same_cat_required=True):
                    out.append(cand); seen.add(cand)
                    if len(out) >= k:
                        break

        # Pass 2: relaxed to fill remaining
        if len(out) < k:
            for j in order:
                cand = self.id2ing[j]
                sc = float(sims[j])
                if cand in seen: 
                    continue
                if accept(cand, sc, same_cat_required=False):
                    out.append(cand); seen.add(cand)
                    if len(out) >= k:
                        break

        return out[:k]
