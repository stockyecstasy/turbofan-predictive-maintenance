import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from src.data import load, add_rul, SENSORS

train = add_rul(load("data/train_FD001.txt"))

model = LinearRegression()
model.fit(train[SENSORS], train["rul"])

pred = model.predict(train[SENSORS])
print("train RMSE:", np.sqrt(np.mean((train["rul"] - pred) ** 2)))

test = load("data/test_FD001.txt")
last = test.groupby("unit").tail(1)

true_rul = pd.read_csv("data/RUL_FD001.txt", header=None)[0]

test_pred = model.predict(last[SENSORS])
print("test RMSE:", np.sqrt(np.mean((true_rul.values - test_pred) ** 2)))