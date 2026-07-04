import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(cancer.data, cancer.target, stratify=cancer.target, random_state=0)

def plot_feature_importances_cancer(model):
    n_features = cancer.data.shape[1]
    plt.barh(range(n_features), model.feature_importances_, align='center')
    plt.yticks(np.arange(n_features), cancer.feature_names)
    plt.xlabel("Feature importance")
    plt.ylabel("Feature")
    plt.ylim(-1, n_features)

tree = DecisionTreeClassifier(random_state=0)
tree.fit(X_train, y_train)
print("Accuracy on training set: {:.3f}".format(tree.score(X_train, y_train)))
print("Accuracy on test set: {:.3f}".format(tree.score(X_test, y_test)))

tree4 = DecisionTreeClassifier(max_depth=4, random_state=0)
tree4.fit(X_train, y_train)
print("Accuracy on training set (max_depth=4): {:.3f}".format(tree4.score(X_train, y_train)))
print("Accuracy on test set (max_depth=4): {:.3f}".format(tree4.score(X_test, y_test)))

plot_feature_importances_cancer(tree4)
plt.show()

forest = RandomForestClassifier(n_estimators=100, random_state=0)
forest.fit(X_train, y_train)
print("Accuracy on training set (random forest): {:.3f}".format(forest.score(X_train, y_train)))
print("Accuracy on test set (random forest): {:.3f}".format(forest.score(X_test, y_test)))

plot_feature_importances_cancer(forest)
plt.show()

gbrt = GradientBoostingClassifier(random_state=0)
gbrt.fit(X_train, y_train)
print("Accuracy on training set (gradient boosting): {:.3f}".format(gbrt.score(X_train, y_train)))
print("Accuracy on test set (gradient boosting): {:.3f}".format(gbrt.score(X_test, y_test)))

plot_feature_importances_cancer(gbrt)
plt.show()

gbrt1 = GradientBoostingClassifier(random_state=0,max_depth=1)
gbrt1.fit(X_train, y_train)
print("Accuracy on training set (gradient boosting, max_depth=1): {:.3f}".format(gbrt1.score(X_train, y_train)))
print("Accuracy on test set (gradient boosting, max_depth=1): {:.3f}".format(gbrt1.score(X_test, y_test)))

plot_feature_importances_cancer(gbrt1)
plt.show()

gbrt2 = GradientBoostingClassifier(random_state=0,learning_rate=0.01)
gbrt2.fit(X_train, y_train)
print("Accuracy on training set (gradient boosting, learning_rate=0.01): {:.3f}".format(gbrt2.score(X_train, y_train)))
print("Accuracy on test set (gradient boosting, learning_rate=0.01): {:.3f}".format(gbrt2.score(X_test, y_test)))

plot_feature_importances_cancer(gbrt2)
plt.show()

ada = AdaBoostClassifier(n_estimators=100,random_state=0)
ada.fit(X_train, y_train)
print("Accuracy on training set (AdaBoost): {:.3f}".format(ada.score(X_train, y_train)))
print("Accuracy on test set (AdaBoost): {:.3f}".format(ada.score(X_test, y_test)))

plot_feature_importances_cancer(ada)
plt.show()

xtree = ExtraTreesClassifier(n_estimators=100,random_state=0)
xtree.fit(X_train, y_train)
print("Accuracy on training set (Extra Trees): {:.3f}".format(xtree.score(X_train, y_train)))
print("Accuracy on test set (Extra Trees): {:.3f}".format(xtree.score(X_test, y_test)))

plot_feature_importances_cancer(xtree)
plt.show()

hgb = HistGradientBoostingClassifier(random_state=0)
hgb.fit(X_train, y_train)
print("Accuracy on training set (HistGradientBoosting): {:.3f}".format(hgb.score(X_train, y_train)))
print("Accuracy on test set (HistGradientBoosting): {:.3f}".format(hgb.score(X_test, y_test)))

result = permutation_importance(hgb, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
n_features = cancer.data.shape[1]
plt.barh(range(n_features), result.importances_mean, align='center')
plt.yticks(np.arange(n_features), cancer.feature_names)
plt.xlabel("hgb Permutation importance")
plt.ylabel("Feature")
plt.ylim(-1, n_features)
plt.show()