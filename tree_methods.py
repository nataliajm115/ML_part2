import os
import polars as pl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import (
    DecisionTreeRegressor,
    DecisionTreeClassifier,
    plot_tree,
    export_text
)
from sklearn.metrics import (
    mean_squared_error,
    accuracy_score,
    confusion_matrix
)

 #=== Helper to auto-save figures ===
def save_fig(fig_name, folder="IMAGES", dpi=300):
    """
    Save the current matplotlib/seaborn figure into IMAGES/ folder.

    Parameters:
    - fig_name: str, filename like "plot1.png"
    - folder: str, default "IMAGES"
    - dpi: int, resolution (default 300)
    """
    os.makedirs(folder, exist_ok=True)  # ensure folder exists
    path = os.path.join(folder, fig_name)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Figure saved to {path}")

load_dotenv(".envrc")

ISLP_DATADIR = Path(
    getenv("ISLP_DATADIR")
    or "/home/natal/ML/ALL CSV FILES - 2nd Edition"
)

OJ_csv = ISLP_DATADIR / "OJ.csv"

df_pl = pl.read_csv(
    OJ_csv,
    null_values=["?", "NA", ""],
    infer_schema_length=1000,
)

# Inspect dtypes
print(df_pl.schema)
print(df_pl.null_count())

df = df_pl.to_pandas()

y = df["Purchase"]
X = df.drop(columns=["Purchase"])
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    train_size=800,
    random_state=123,
    stratify=y    # This keeps the proportions similar
)

# fit classification tree
tree_clf = DecisionTreeClassifier(random_state=123)
tree_clf.fit(X_train, y_train)

pred = tree_clf.predict(X_test)

accuracy = accuracy_score(y_test, pred)
print("Test accuracy:", accuracy)

# plot
plt.figure(figsize=(60, 30))
plot_tree(
    tree_clf,
    filled=True,
    feature_names=X.columns,
    class_names=["MM", "CH"],   # ← change to your labels
    rounded=True,
    fontsize=8
)
plt.title("Decision Tree (Full)")
save_fig("tree.png")

# terminal nodes
n_leaves = tree_clf.get_n_leaves()
print("Number of terminal nodes:", n_leaves)

# text summary
#tree_text = export_text(tree_clf, feature_names=list(X.columns))
#print(tree_text)

# confusion matrix
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

# pruning path
path = tree_clf.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas
impurities = path.impurities

# pruning curve
plt.plot(ccp_alphas[:-1], impurities[:-1], marker="o")
plt.xlabel("ccp_alpha")
plt.ylabel("Total Impurity")
plt.title("Classification: Cost-Complexity Pruning Path")
save_fig("pruning.png")

#select best alpha
param_grid = {"ccp_alpha": ccp_alphas}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=123),
    param_grid,
    cv=10
)
grid.fit(X_train, y_train)

best_alpha = grid.best_params_["ccp_alpha"]
print("Best α (classification):", best_alpha)

# fit best alpha
final_clf_tree = DecisionTreeClassifier(
    random_state=123,
    ccp_alpha=best_alpha
)
final_clf_tree.fit(X_train, y_train)

plt.figure(figsize=(28, 12))
plot_tree(
    final_clf_tree,
    filled=True,
    feature_names=X.columns,
    class_names=["MM", "CH"],
    rounded=True,
    fontsize=8
)
plt.title("Decision Tree (Pruned)")
save_fig("tree_pruning.png")

# comparisons
train_acc_unpruned = accuracy_score(y_train, tree_clf.predict(X_train))
train_acc_pruned   = accuracy_score(y_train, final_clf_tree.predict(X_train))

train_error_unpruned = 1 - train_acc_unpruned
train_error_pruned   = 1 - train_acc_pruned

print(f"Training error (unpruned): {train_error_unpruned: .3f}")
print(f"Training error (pruned): {train_error_pruned: .3f}")

test_acc_unpruned = accuracy_score(y_test, tree_clf.predict(X_test))
test_acc_pruned   = accuracy_score(y_test, final_clf_tree.predict(X_test))

test_error_unpruned = 1 - test_acc_unpruned
test_error_pruned   = 1 - test_acc_pruned

print(f"Test error (unpruned): {test_error_unpruned: .3f}")
print(f"Test error (pruned): {test_error_pruned: .3f}")
