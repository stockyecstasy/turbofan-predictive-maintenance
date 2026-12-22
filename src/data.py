# pandas handles tables; "pd" is its short name
import pandas as pd

# names for the 26 columns: engine id, flight number, 3 settings, 21 sensors
COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
# sensors that are flat in FD001, so they tell us nothing about wear
DROP = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
# the 14 sensors we keep as model inputs
SENSORS = [c for c in COLS if c.startswith("s") and c not in DROP]


def load(path):
    """Read one C-MAPSS text file into a table."""
    # values are separated by spaces and there is no header row
    df = pd.read_csv(path, sep=r"\s+", header=None)
    # keep only the first 26 columns, in case of trailing blanks
    df = df.iloc[:, :26]
    # attach the column names
    df.columns = COLS
    return df


def add_rul(train, cap=125):
    """Add the remaining useful life (RUL) label to training data."""
    # each engine's last flight, repeated on all of its rows
    max_cycle = train.groupby("unit")["cycle"].transform("max")
    # flights left = last flight - current flight, limited to the cap
    train["rul"] = (max_cycle - train["cycle"]).clip(upper=cap)
    return train