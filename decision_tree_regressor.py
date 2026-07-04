import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import mglearn

import os
ram_prices = pd.read_csv(os.path.join(mglearn.datasets.DATA_PATH, "ram_price.csv"))

'''plt.yticks(fontname= "Arial")
plt.semilogy(ram_prices.date, ram_prices.price)
plt.xlabel("Year")
plt.ylabel("Price in $/Mbyte")
plt.show()'''

from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
data_train = ram_prices[ram_prices.date < 2000]
X_train = data_train.date.to_numpy().reshape(-1, 1)
y_train = np.log(data_train.price)
X_all = ram_prices.date.to_numpy().reshape(-1, 1)
tree = DecisionTreeRegressor()
tree.fit(X_train, y_train)
linear_reg = LinearRegression()
linear_reg.fit(X_train, y_train)

pred_tree = tree.predict(X_all)
pred_lr = linear_reg.predict(X_all)
pred_tree = np.exp(pred_tree)
pred_lr = np.exp(pred_lr)

plt.semilogy(ram_prices.date, ram_prices.price, label="data")
plt.semilogy(ram_prices.date, pred_tree, label="decision tree")
plt.semilogy(ram_prices.date, pred_lr, label="linear regression")
plt.xlabel("Year")
plt.ylabel("Price in $/Mbyte")
plt.legend()
plt.show()
