import numpy as np
from sklearn.linear_model import LinearRegression
from src.data import load, add_rul, SENSORS

train = add_rul(load("data/train_FD001.txt"))

model = LinearRegression()
model.fit(train[SENSORS], train["rul"])

pred = model.predict(train[SENSORS])
print("train RMSE:", np.sqrt(np.mean((train["rul"] - pred) ** 2)))