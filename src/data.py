import pandas as pd

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def load(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :26]
    df.columns = COLS
    return df
def add_rul(train, cap=125):
    max_cycle = train.groupby("unit")["cycle"].transform("max")
    train["rul"] = (max_cycle - train["cycle"]).clip(upper=cap) 
    return train