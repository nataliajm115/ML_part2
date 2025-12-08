import os
import pandas as pd
import polars as pl
import numpy as np
import matplotlib.pyplot as plt

from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from sklearn.cluster import AgglomerativeClustering, KMeans
from ISLP.cluster import compute_linkage
from scipy.cluster.hierarchy import dendrogram, cut_tree, linkage
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# === Helper to auto-save figures ===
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
    getenv("ISLP_DATADIR") or "/home/natal/ML/ALL CSV FILES - 2nd Edition"
)

# EXERCISE 9

usArrest_csv = ISLP_DATADIR / "USArrests.csv"
df_pl = pl.read_csv(usArrest_csv, infer_schema_length=1000)

print(df_pl.schema)
print(df_pl.null_count())

df = df_pl.select(pl.exclude("rownames")).to_numpy()

hc = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=0,
    linkage="complete"
).fit(df)

# matrix
linkage_matrix = compute_linkage(hc)

# plot dendogram
plt.figure(figsize=(10, 8))
dendrogram(linkage_matrix, labels=df_pl["rownames"].to_list())
save_fig("dendogram.png")

clusters = cut_tree(linkage_matrix, n_clusters=3).reshape(-1)
cut_height = linkage_matrix[-3, 2]
print(cut_height)

plt.figure(figsize=(12, 7))
dendrogram(
    linkage_matrix,
    labels=df_pl["rownames"].to_list(),
)

# Plot the horizontal cut line
plt.axhline(y=cut_height, color='red', linestyle='--')
plt.title(f"Dendrogram with cut at height = {cut_height:.2f}")
save_fig("cut_dendogram.png")

X = df_pl.select(pl.exclude("rownames")).to_numpy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

linkage_matrix_scaled = linkage(X_scaled, method="complete", metric="euclidean")

labels = df_pl["rownames"].to_list()

plt.figure(figsize=(10, 8))
dendrogram(linkage_matrix_scaled, labels=labels)
plt.title("Dendrogram (Scaled Variables)")
save_fig("scaled.png")

#variance
# Compute variance for each numeric column
vars_df = (
    df_pl
    .select(pl.exclude("rownames"))
    .var()
)

print("📊 Variance of each variable:")
print(vars_df)

# EXERCISE 10
np.random.seed(123)   # for reproducibility

n_per_class = 20
p = 50   # number of variables

# ---- Mean vectors for each class (50-dimensional shifts) ----
mean_1 = np.zeros(p)                # class 1 centered at 0
mean_2 = np.ones(p) * 3             # class 2 centered at +3
mean_3 = np.ones(p) * -3            # class 3 centered at -3

# ---- Generate 20 observations for each class ----
class1 = np.random.normal(loc=mean_1, scale=1, size=(n_per_class, p))
class2 = np.random.normal(loc=mean_2, scale=1, size=(n_per_class, p))
class3 = np.random.normal(loc=mean_3, scale=1, size=(n_per_class, p))

# ---- Combine into one dataset ----
X = np.vstack([class1, class2, class3])

# ---- Create class labels ----
y = np.array([0]*n_per_class + [1]*n_per_class + [2]*n_per_class)

print("Shape of X:", X.shape)  # should be (60, 50)
print("Shape of y:", y.shape)  # should be (60,)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA()           # all components
pca.fit(X_scaled)
scores = pca.transform(X_scaled)      # PCA scores
loadings = pca.components_

# explained variance
explained_var = pd.DataFrame(
    pca.explained_variance_,
    columns=["Explained Variance (λ)"]
)
print(explained_var.to_string())


fig, ax = plt.subplots(1,2, figsize=(14,5))

# Scree plot
ax[0].plot(range(1, len(pca.explained_variance_ratio_)+1),
           pca.explained_variance_ratio_, marker='o')
ax[0].set_title("Scree Plot")
ax[0].set_xlabel("PC")
ax[0].set_ylabel("Explained Variance Ratio")
ax[0].grid(True)

# Cumulative plot
ax[1].plot(range(1, len(pca.explained_variance_ratio_)+1),
           np.cumsum(pca.explained_variance_ratio_), marker='o')
ax[1].set_title("Cumulative Explained Variance")
ax[1].set_xlabel("PC")
ax[1].set_ylabel("Cumulative Variance Ratio")
ax[1].grid(True)

save_fig("scree_and_cummulative.png")

# k-means
for K in [2, 3, 4]:
    print(f"\n==============================")
    print(f"💠 K-Means with K = {K}")
    print(f"==============================")

    km = KMeans(n_clusters=K, n_init=20, random_state=123)
    clusters = km.fit_predict(X_scaled)

    # Create a contingency table comparing true class vs. cluster assignment
    table = pd.crosstab(y, clusters, rownames=["True Class"], colnames=["Cluster"])
    print(table)

scores = pca.transform(X_scaled)   # PCA scores
PC1 = scores[:, 0]
PC2 = scores[:, 1]

K_values = [2, 3, 4]

for K in K_values:
    km = KMeans(n_clusters=K, n_init=20, random_state=123)
    clusters = km.fit_predict(X_scaled)

    # Plot
    plt.figure(figsize=(7, 5))
    plt.scatter(PC1, PC2, c=clusters, cmap="tab10", s=60)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"K-means Clustering on PCA Scores (K={K})")

    plt.grid(True)
    save_fig(f"kmeans_{K}.png")

# k = 3 on raw data
km_raw = KMeans(n_clusters=3, n_init=20, random_state=123)
clusters_raw = km_raw.fit_predict(X)   # X is raw, unscaled

# Compare true labels vs cluster assignments
table_raw = pd.crosstab(y, clusters_raw, rownames=["True Class"], colnames=["Cluster"])
print("K = 3 on RAW data:")
print(table_raw)

plt.figure(figsize=(7,5))
plt.scatter(PC1, PC2, c=clusters_raw, cmap="tab10", s=60)
plt.title("K-means (K=3) on RAW Data")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.grid(True)
save_fig("kmeans_raw_vs_pca.png")

# k means scaled
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

km_scaled = KMeans(n_clusters=3, n_init=20, random_state=123)
clusters_scaled = km_scaled.fit_predict(X_scaled)

# Compare with true labels
table_scaled = pd.crosstab(y, clusters_scaled,
                           rownames=["True Class"],
                           colnames=["Cluster"])
print("K = 3 on SCALED data:")
print(table_scaled)

PC1 = scores[:, 0]
PC2 = scores[:, 1]

plt.figure(figsize=(7, 5))
plt.scatter(PC1, PC2, c=clusters_scaled, cmap="tab10", s=70, edgecolor="k")

plt.title("K-means Clustering with K = 3 (Scaled Data)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.grid(True)
save_fig("kmeans_scaled.png")