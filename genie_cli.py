#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, re, textwrap
from typing import List
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

# ---- config ----
DATA_PATH = "data/recipes.csv"
TOP_K = 12
SUBS_TOPK = 5

# substitution helper (dynamic, category-aware)
from subs_helper import Substituter
subber = Substituter()

# ---- small helpers ----
def _norm(s: str) -> str:
    s = s.replace("_", " ").lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    return re.sub(r"\s+"," ", s)

def _tokenize_ingredients_cell(cell: str) -> List[str]:
    return [x.strip() for x in str(cell).split(",") if x.strip()]

# ---- core I/O + ranking ----
def load_df(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"[error] Could not find {path}. Run prep_recipenlg.py first.")
        sys.exit(1)
    df = pd.read_csv(path)
    for col in ["title", "ingredients", "instructions"]:
        if col not in df.columns:
            print(f"[error] {path} missing column: {col}")
            sys.exit(2)
    df["title"] = df["title"].astype(str).str.strip()
    df["ingredients"] = df["ingredients"].astype(str).str.strip()
    df["instructions"] = df["instructions"].astype(str).str.strip()
    return df

def build_index(ingredients_series: pd.Series):
    vec = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"[a-zA-Z]+",
        ngram_range=(1,2),
        min_df=2,
        stop_words="english",
        max_features=50000
    )
    X = vec.fit_transform(ingredients_series.fillna(""))
    return vec, X

def recommend(query: str, vec, X, df: pd.DataFrame, top_k: int) -> List[int]:
    if not query.strip():
        return []
    qv = vec.transform([query])
    sims = cosine_similarity(qv, X).ravel()
    order = sims.argsort()[::-1]
    ranked = [int(i) for i in order if sims[i] > 0]
    return ranked[:top_k]

# ---- UI printing ----
def print_menu(df: pd.DataFrame, idxs: List[int]):
    print("\n=== Recipe Options ===")
    if not idxs:
        print("No close matches. Try more common ingredients or add/remove a term.")
        return
    for i, idx in enumerate(idxs, 1):
        print(f"{i}. {df.loc[idx, 'title']}")

def print_recipe(df: pd.DataFrame, idx: int):
    row = df.loc[idx]
    print("\n" + "="*70)
    print(row['title'].upper())
    print("="*70)
    print("\nIngredients:\n")
    print(textwrap.fill(row['ingredients'], width=90))
    print("\nInstructions:\n")
    instr = row['instructions'] if row['instructions'] else "(no instructions available)"
    print(textwrap.fill(instr, width=90))
    print("="*70)

def substitution_loop(row: pd.Series):
    if not subber.available():
        print("\n[Substitutions unavailable] Train the GNN and ensure embeddings/index exist.")
        return
    print("\nEnter ONE ingredient from the list to substitute (blank to go back).")
    rec_ing = _tokenize_ingredients_cell(row["ingredients"])

    while True:
        missing = input("Ingredient to substitute (or blank to go back): ").strip()
        if missing == "":
            break
        if _norm(missing) not in {_norm(x) for x in rec_ing}:
            print("Note: that exact ingredient wasn’t found in this recipe list. Will still try.\n")

        alts = subber.nearest(missing, k=SUBS_TOPK, min_sim=0.18)
        if not alts:
            print("No strong substitutes found. Try a simpler name (e.g., 'parmesan' not 'parm cheese').\n")
            continue

        print("\nSubstitute suggestions:")
        for i, a in enumerate(alts, 1):
            print(f" {i}. {a.replace(' ', '_')}")
        print("")

# ---- main loop ----
def main():
    df = load_df(DATA_PATH)
    vec, X = build_index(df["ingredients"])

    print("Enter ingredients you have (comma/space separated).")
    if subber.available():
        print("[substitutions] Dynamic, category-aware substitutes are enabled.\n")
    else:
        print("[note] Substitution model not loaded yet. You can still browse recipes.\n")

    query = input("Ingredients: ").strip().lower()
    idxs = recommend(query, vec, X, df, TOP_K)
    print_menu(df, idxs)
    if not idxs:
        return

    while True:
        sel = input("\nPick option number (or 'q' to quit): ").strip().lower()
        if sel in ("q", "quit", "exit"):
            break
        if not sel.isdigit():
            print("Enter a valid number.")
            continue
        n = int(sel)
        if not (1 <= n <= len(idxs)):
            print("Out of range.")
            continue

        ridx = idxs[n-1]
        print_recipe(df, ridx)
        substitution_loop(df.loc[ridx])

        again = input("View another? (y/n): ").strip().lower()
        if again != "y":
            break

if __name__ == "__main__":
    main()
