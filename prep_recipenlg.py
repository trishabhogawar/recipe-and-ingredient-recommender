#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ast
from pathlib import Path
import pandas as pd
from tqdm import tqdm

IN_PATH  = Path("data/RecipeNLG_dataset.csv")
OUT_PATH = Path("data/recipes.csv")
SAMPLE_N = 5000  # change to a larger number later

def parse_maybe_list(x):
    """
    RecipeNLG sometimes stores lists as strings like "['a','b']".
    Try literal_eval, else return string.
    """
    if pd.isna(x):
        return []
    s = str(x).strip()
    # Quick guard: looks like a list?
    if (s.startswith('[') and s.endswith(']')) or (s.startswith('(') and s.endswith(')')):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, (list, tuple)):
                # flatten nested steps if needed
                flat = []
                for it in obj:
                    if isinstance(it, (list, tuple)):
                        flat.extend([str(u) for u in it])
                    else:
                        flat.append(str(it))
                return flat
        except Exception:
            pass
    return [s]  # treat raw string as a single item

def normalize_list_to_text(items):
    # dedupe while keeping order, lowercased
    seen, out = set(), []
    for it in items:
        t = " ".join(str(it).split()).strip().lower()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return ", ".join(out)

def main():
    assert IN_PATH.exists(), f"Missing {IN_PATH}. Put RecipeNLG_dataset.csv into data/"

    usecols = None  # load all, we'll pick safely
    df = pd.read_csv(IN_PATH, on_bad_lines='skip', low_memory=False, usecols=usecols)

    # pick best-available columns
    # many RecipeNLG variants have: title, NER (ingredients tokens), directions (steps), or ingredients
    title_col = next((c for c in df.columns if c.lower() == "title"), None)
    ner_col   = next((c for c in df.columns if c.lower() == "ner"), None)
    ingr_col  = next((c for c in df.columns if "ingredient" in c.lower()), None)
    dir_col   = next((c for c in df.columns if "direction" in c.lower() or "instruction" in c.lower()), None)

    if not title_col:
        raise ValueError("Could not find a 'title' column in RecipeNLG CSV.")

    # ingredients: prefer NER if present, else 'ingredients'
    if ner_col:
        ing_series = df[ner_col].apply(parse_maybe_list).apply(normalize_list_to_text)
    elif ingr_col:
        ing_series = df[ingr_col].apply(parse_maybe_list).apply(normalize_list_to_text)
    else:
        raise ValueError("Could not find ingredients/NER fields in RecipeNLG CSV.")

    # instructions: prefer directions/instructions list if present; else blank
    if dir_col:
        instr_series = df[dir_col].apply(parse_maybe_list).apply(lambda xs: " ".join(map(str, xs)))
    else:
        instr_series = pd.Series([""] * len(df))

    out = pd.DataFrame({
        "title": df[title_col].astype(str).str.strip(),
        "ingredients": ing_series,
        "instructions": instr_series.astype(str).str.strip()
    })

    # basic cleanup
    out = out.dropna(subset=["title", "ingredients"])
    out = out[out["ingredients"].str.len() > 0]
    out = out[out["title"].str.len() > 0]

    # sample for quick iteration
    if len(out) > SAMPLE_N:
        out = out.sample(SAMPLE_N, random_state=42).reset_index(drop=True)

    OUT_PATH.parent.mkdir(exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(out)} rows to {OUT_PATH}")

if __name__ == "__main__":
    main()
