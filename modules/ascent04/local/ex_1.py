# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT04 — Exercise 1: Clustering
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Compare K-means, spectral clustering, HDBSCAN, and GMM on
#   e-commerce customer data. Use ClusteringEngine to choose K automatically.
#
# TASKS:
#   1. Load and prepare e-commerce customer features
#   2. Run K-means, spectral, HDBSCAN, GMM clustering
#   3. Evaluate with silhouette, Calinski-Harabasz, Davies-Bouldin
#   4. Use ClusteringEngine to try several values of K in one call
#   5. Analyse cluster profiles
#   6. Visualise with ModelVisualizer
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import numpy as np
import polars as pl
# Reason for using sklearn directly: ClusteringEngine in kailash-ml has no HDBSCAN.
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.preprocessing import StandardScaler

from kailash_ml import ClusteringEngine, ModelVisualizer
from kailash_ml.interop import to_sklearn_input

from shared import ASCENTDataLoader


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
customers = loader.load("ascent04", "ecommerce_customers.parquet")

print(f"=== E-commerce Customer Data ===")
print(f"Shape: {customers.shape}")
print(f"Columns: {customers.columns}")

# Select numeric features for clustering
feature_cols = [
    c
    for c, d in zip(customers.columns, customers.dtypes)
    if d in (pl.Float64, pl.Float32, pl.Int64, pl.Int32) and c not in ("customer_id",)
]

print(f"Clustering features ({len(feature_cols)}): {feature_cols}")

# Prepare data
X, _, col_info = to_sklearn_input(
    customers.drop_nulls(subset=feature_cols),
    feature_columns=feature_cols,
)

# TODO: Standardise X (clustering needs zero mean / unit variance)
# Hint: StandardScaler().fit_transform(X)
scaler = ____
X_scaled = ____
print(f"Samples: {X_scaled.shape[0]:,}, Features: {X_scaled.shape[1]}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: K-means clustering
# ══════════════════════════════════════════════════════════════════════

# Elbow method: test K=2..10
inertias = []
sil_scores = []
for k in range(2, 11):
    # TODO: Create KMeans(n_clusters=k, random_state=42, n_init=10) and fit_predict
    km = ____
    labels = ____
    # TODO: Append the model's inertia_ attribute
    inertias.append(____)
    # TODO: Append silhouette_score(X_scaled, labels, sample_size=10_000, random_state=42)
    sil_scores.append(____)

best_k = range(2, 11)[np.argmax(sil_scores)]
print(f"\n=== K-means ===")
print(f"Best K by silhouette: {best_k} (score={max(sil_scores):.4f})")

# TODO: Fit final K-means model with best_k
km_best = ____
km_labels = ____


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Spectral, HDBSCAN, GMM
# ══════════════════════════════════════════════════════════════════════

# Spectral clustering — O(n³), so sample first 10K rows
n_spectral = best_k
# TODO: SpectralClustering(n_clusters=n_spectral, random_state=42, affinity="rbf")
spectral = ____
# TODO: fit_predict on X_scaled[:10_000]
spectral_labels = ____

# HDBSCAN — finds dense groups by itself, and labels everything else noise (-1)
# TODO: HDBSCAN(min_cluster_size=50, min_samples=10)
hdb = ____
# TODO: fit_predict on X_scaled[:10_000] (the same 10K rows, for speed)
hdbscan_labels = ____
n_hdbscan_clusters = len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
noise_pct = (hdbscan_labels == -1).mean()
print(f"\nHDBSCAN: {n_hdbscan_clusters} clusters, {noise_pct:.1%} noise")

# Gaussian Mixture Model — soft assignments
# TODO: GaussianMixture(n_components=best_k, random_state=42, covariance_type="full")
gmm = ____
# TODO: gmm.fit_predict(X_scaled)
gmm_labels = ____
# TODO: gmm.predict_proba(X_scaled) — soft assignment probabilities
gmm_probs = ____

print(f"\nGMM: {best_k} components, BIC={gmm.bic(X_scaled):.0f}")
print(f"  Max assignment probability: {gmm_probs.max(axis=1).mean():.3f} (avg)")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Evaluate all clustering methods
# ══════════════════════════════════════════════════════════════════════

results = {}
smallest = {}  # share of rows in the smallest cluster of each method
all_labels = {
    "K-means": km_labels,
    "Spectral": spectral_labels,
    "HDBSCAN": hdbscan_labels,
    "GMM": gmm_labels,
}

for name, labels in all_labels.items():
    # Filter noise points for HDBSCAN
    valid = labels != -1
    if valid.sum() < 2 or len(set(labels[valid])) < 2:
        print(f"{name}: found fewer than 2 clusters, so it cannot be scored")
        continue

    data = X_scaled[: len(labels)]
    if not valid.all():
        data_clean = data[valid]
        labels_clean = labels[valid]
    else:
        data_clean = data
        labels_clean = labels

    # TODO: Compute the three clustering quality metrics
    results[name] = {
        "n_clusters": len(set(labels_clean)),
        "silhouette": ____,  # Hint: silhouette_score(data_clean, labels_clean, sample_size=..., random_state=...), as in Task 1
        "calinski_harabasz": ____,  # Hint: calinski_harabasz_score(data_clean, labels_clean)
        "davies_bouldin": ____,  # Hint: davies_bouldin_score(data_clean, labels_clean)
    }
    _, sizes = np.unique(labels_clean, return_counts=True)
    smallest[name] = sizes.min() / len(labels)

print(f"\n=== Clustering Comparison ===")
print("(Spectral and HDBSCAN use the first 10,000 rows, and HDBSCAN is scored without noise)")
print(f"{'Method':<12} {'K':>4} {'Silhouette':>12} {'CH':>12} {'DB':>8} {'Smallest':>9}")
print("─" * 62)
for name, r in results.items():
    print(
        f"{name:<12} {r['n_clusters']:>4} {r['silhouette']:>12.4f} "
        f"{r['calinski_harabasz']:>12.0f} {r['davies_bouldin']:>8.4f} {smallest[name]:>9.2%}"
    )


# ══════════════════════════════════════════════════════════════════════
# TASK 4: ClusteringEngine — try several values of K in one call
# ══════════════════════════════════════════════════════════════════════
# In Task 1 you wrote a loop to compare values of K. ClusteringEngine from
# kailash-ml does the same work in one call and returns every result.
# (kailash-ml also has AutoMLEngine, but that one is for classification and
# regression, where there is a right answer to predict. Clustering has none.)

cluster_df = pl.DataFrame(X_scaled[:10_000], schema=feature_cols, orient="row")

# TODO: Create a ClusteringEngine (no arguments)
clustering = ____
# TODO: Call clustering.sweep_k on cluster_df with k_range=range(2, 7),
#       algorithm="kmeans" and criterion="silhouette"
sweep = ____

print(f"\n=== ClusteringEngine: K-means for K = 2 to 6 (10,000 rows) ===")
for r in sweep.results:
    print(f"  K={r.n_clusters}: silhouette={r.silhouette_score:.4f}")
print(f"Best K by {sweep.criterion}: {sweep.optimal_k}")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Cluster profile analysis
# ══════════════════════════════════════════════════════════════════════

# The highest silhouette alone can mislead. Spectral clustering scores best here,
# but it only separates 4 unusual customers from the other 9,996. That is a way
# to find outliers, not customer groups that a team can use. So we first keep the
# methods whose smallest cluster has at least 1% of the rows, then compare scores.
# The 1% is our own choice, not a fixed rule: ask how small a group is still useful.
top_score = max(results, key=lambda name: results[name]["silhouette"])
print(
    f"\nHighest silhouette: {top_score} "
    f"(smallest cluster: {smallest[top_score]:.2%} of the rows)"
)

usable = {name: r for name, r in results.items() if smallest[name] >= 0.01}
best_method = max(usable.items(), key=lambda x: x[1]["silhouette"])
print(
    f"Method for the profiles: {best_method[0]} "
    f"(silhouette={best_method[1]['silhouette']:.4f})"
)

best_labels = all_labels[best_method[0]]

clean_df = customers.drop_nulls(subset=feature_cols)
profiling_df = clean_df.head(len(best_labels))
# TODO: Attach the cluster labels as a new column called "cluster"
# Hint: profiling_df.with_columns(pl.Series("cluster", best_labels))
clustered = ____

print(f"\n=== Cluster Profiles ===")
for cluster_id in sorted(clustered["cluster"].unique().to_list()):
    if cluster_id == -1:
        continue
    # TODO: Filter clustered to rows where "cluster" == cluster_id
    subset = ____
    print(f"\nCluster {cluster_id} (n={subset.height:,}):")
    for col in feature_cols[:6]:
        # TODO: Mean for this cluster vs overall mean
        mean_val = ____  # Hint: subset[col].mean()
        overall_mean = ____  # Hint: clustered[col].mean()
        diff = (mean_val - overall_mean) / overall_mean * 100 if overall_mean else 0
        indicator = "▲" if diff > 10 else "▼" if diff < -10 else "─"
        print(f"  {col:<25} {mean_val:>10.2f} ({diff:+.1f}% vs avg) {indicator}")


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Visualise
# ══════════════════════════════════════════════════════════════════════

viz = ModelVisualizer()

# TODO: Build comparison chart with viz.metric_comparison(results)
fig = ____
fig.update_layout(title="Clustering Method Comparison")
fig.write_html("ex1_clustering_comparison.html")
print("\nSaved: ex1_clustering_comparison.html")

elbow_data = {"Silhouette": sil_scores}
# TODO: Build the curve with viz.training_history(elbow_data, x_label="K")
fig_elbow = ____
fig_elbow.update_traces(x=list(range(2, 11)))  # the real K values
fig_elbow.update_layout(title="K-means: Silhouette Score vs K")
fig_elbow.write_html("ex1_elbow.html")
print("Saved: ex1_elbow.html")

print("\n✓ Exercise 1 complete — clustering comparison with ClusteringEngine")
