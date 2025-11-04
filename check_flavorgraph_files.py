#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

FG = Path("data/flavorgraph")

def peek(name):
    p = FG/name
    df = pd.read_csv(p)
    print(f"\n== {name} ==")
    print("Columns:", list(df.columns))
    print(df.head(5))

def main():
    peek("nodes_191120.csv")
    peek("edges_191120.csv")
    # optional:
    if (FG/"dict_ingr2cate - Top300+FDB400+HyperFoods104=616.csv").exists():
        peek("dict_ingr2cate - Top300+FDB400+HyperFoods104=616.csv")
    if (FG/"node_classification_hub.csv").exists():
        peek("node_classification_hub.csv")

if __name__ == "__main__":
    main()
