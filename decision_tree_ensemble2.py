import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import mglearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

X, y = make_moons(n_samples=100, noise=0.25, random_state=3)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

forest = RandomForestClassifier(n_estimators=5, random_state=42)
forest.fit(X_train, y_train)

fig, axes = plt.subplots(2, 3, figsize=(20, 10))
for i, (ax, tree) in enumerate(zip(axes.ravel(), forest.estimators_)):
    ax.set_title("Tree {}".format(i))
    mglearn.plots.plot_tree_partition(X_train, y_train, tree, ax=ax)

mglearn.plots.plot_2d_separator(forest, X_train, fill=True, ax=axes[-1, -1], alpha=.4)
axes[-1, -1].set_title("Random Forest")
mglearn.discrete_scatter(X_train[:, 0], X_train[:, 1], y_train)
plt.show()

fores100 = RandomForestClassifier(n_estimators=100, random_state=42)
fores100.fit(X_train, y_train)
print("Accuracy on training set (random forest, 100 trees): {:.3f}".format(fores100.score(X_train, y_train)))
print("Accuracy on test set (random forest, 100 trees): {:.3f}".format(fores100.score(X_test, y_test)))

bagging = BaggingClassifier(DecisionTreeClassifier(), n_estimators=5,n_jobs=-1, random_state=42)
bagging.fit(X_train, y_train)

fig, axes = plt.subplots(2, 3, figsize=(20, 10))
for i, (ax, tree) in enumerate(zip(axes.ravel(), bagging.estimators_)):
    ax.set_title("Tree {}".format(i))
    mglearn.plots.plot_tree_partition(X_train, y_train, tree, ax=ax)

mglearn.plots.plot_2d_separator(bagging, X_train, fill=True, ax=axes[-1, -1], alpha=.4)
axes[-1, -1].set_title("Bagging")
mglearn.discrete_scatter(X_train[:, 0], X_train[:, 1], y_train)
plt.show()

bagging100 = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100,n_jobs=-1, random_state=42)
bagging100.fit(X_train, y_train)
print("Accuracy on training set (bagging, 100 trees): {:.3f}".format(bagging100.score(X_train, y_train)))
print("Accuracy on test set (bagging, 100 trees): {:.3f}".format(bagging100.score(X_test, y_test)))

xtree = ExtraTreesClassifier(n_estimators=5, random_state=42)
xtree.fit(X_train, y_train)

fig, axes = plt.subplots(2, 3, figsize=(20, 10))
for i, (ax, tree) in enumerate(zip(axes.ravel(), xtree.estimators_)):
    ax.set_title("Tree {}".format(i))
    mglearn.plots.plot_tree_partition(X_train, y_train, tree, ax=ax)

mglearn.plots.plot_2d_separator(xtree, X_train, fill=True, ax=axes[-1, -1], alpha=.4)
axes[-1, -1].set_title("Extra Trees")
mglearn.discrete_scatter(X_train[:, 0], X_train[:, 1], y_train)
plt.show()

xtree100 = ExtraTreesClassifier(n_estimators=100, random_state=42)
xtree100.fit(X_train, y_train)
print("Accuracy on training set (extra trees, 100 trees): {:.3f}".format(xtree100.score(X_train, y_train)))
print("Accuracy on test set (extra trees, 100 trees): {:.3f}".format(xtree100.score(X_test, y_test)))

ada = AdaBoostClassifier(n_estimators=5, random_state=42)
ada.fit(X_train, y_train)
fig, axes = plt.subplots(2, 3, figsize=(20, 10))
for i, (ax, tree) in enumerate(zip(axes.ravel(), ada.estimators_)):
    ax.set_title("Tree {}".format(i))
    mglearn.plots.plot_tree_partition(X_train, y_train, tree, ax=ax)

mglearn.plots.plot_2d_separator(ada, X_train, fill=True, ax=axes[-1, -1], alpha=.4)
axes[-1, -1].set_title("AdaBoost")
mglearn.discrete_scatter(X_train[:, 0], X_train[:, 1], y_train)
plt.show()

ada100 = AdaBoostClassifier(n_estimators=100, random_state=42)
ada100.fit(X_train, y_train)
print("Accuracy on training set (AdaBoost, 100 trees): {:.3f}".format(ada100.score(X_train, y_train)))
print("Accuracy on test set (AdaBoost, 100 trees): {:.3f}".format(ada100.score(X_test, y_test)))

hgb = HistGradientBoostingClassifier(random_state=42)
hgb.fit(X_train, y_train)
print("Accuracy on training set (HistGradientBoosting): {:.3f}".format(hgb.score(X_train, y_train)))
print("Accuracy on test set (HistGradientBoosting): {:.3f}".format(hgb.score(X_test, y_test)))

mglearn.plots.plot_2d_separator(hgb, X_train, fill=True, alpha=.4)
plt.title("HistGradientBoosting")
mglearn.discrete_scatter(X_train[:, 0], X_train[:, 1], y_train)
plt.show()
