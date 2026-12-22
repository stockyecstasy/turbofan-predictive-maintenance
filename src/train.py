"""Linear regression baseline for RUL prediction on C-MAPSS FD001."""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from src.data import load, add_rul, SENSORS

# training engines run to failure, so RUL can be computed (capped at 125)
train = add_rul(load("data/train_FD001.txt"))

# learn a weight for each of the 14 sensors from the current cycle's readings
model = LinearRegression()
model.fit(train[SENSORS], train["rul"])

# error on data the model has seen: a sanity check, not the real score
pred = model.predict(train[SENSORS])
print("train RMSE:", np.sqrt(np.mean((train["rul"] - pred) ** 2)))

# test engines are cut off before failure; score only their last cycle
test = load("data/test_FD001.txt")
last = test.groupby("unit").tail(1)

# true RUL of each test engine, in engine order (not capped)
true_rul = pd.read_csv("data/RUL_FD001.txt", header=None)[0]

# predict only, never fit, so the test engines stay unseen
test_pred = model.predict(last[SENSORS])
print("test RMSE:", np.sqrt(np.mean((true_rul.values - test_pred) ** 2)))