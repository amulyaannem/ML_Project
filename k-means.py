import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
data = pd.read_csv('C:\\Users\\Amulya Annem\\OneDrive\\Desktop\\ml_project\\cleaned_test.csv')

# Use ALL features for clustering
X = data.copy()

# Standardize the features
scaler = StandardScaler()
scaled_data = scaler.fit_transform(X)

# ── Elbow Method ──────────────────────────────────────────────────────────────
inertia = []
k_range = range(1, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(scaled_data)
    inertia.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(k_range, inertia, marker='o', color='steelblue', linewidth=2, markersize=6)
plt.title('Elbow Method — Optimal K for LED Dataset')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia (Within-Cluster Sum of Squares)')
plt.xticks(k_range)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('elbow_method.png', dpi=150)
plt.show()

# ── Reduce to 2D with PCA for visualisation only ──────────────────────────────
# Clustering is done in full 24D space; PCA is used only for plotting
pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(scaled_data)
var_explained = pca.explained_variance_ratio_ * 100
print(f"PCA variance explained: PC1={var_explained[0]:.1f}%  PC2={var_explained[1]:.1f}%  "
      f"Total={sum(var_explained):.1f}%")

# ── Apply EM (Gaussian Mixture) algorithm ─────────────────────────────────────
em_model = GaussianMixture(n_components=4, random_state=42)
em_clusters = em_model.fit_predict(scaled_data)

# ── Apply K-Means algorithm ───────────────────────────────────────────────────
kmeans_model = KMeans(n_clusters=4, random_state=42, n_init=10)
kmeans_clusters = kmeans_model.fit_predict(scaled_data)

# ── Plot the results ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, clusters, title in zip(
    axes,
    [em_clusters, kmeans_clusters],
    ['EM Clustering (Gaussian Mixture)', 'K-Means Clustering']
):
    sc = ax.scatter(
        X_2d[:, 0], X_2d[:, 1],
        c=clusters, cmap='viridis',
        s=100, edgecolors='k', linewidths=0.5
    )
    plt.colorbar(sc, ax=ax, label='Cluster')
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(f'PC1 ({var_explained[0]:.1f}% variance)', fontsize=11)
    ax.set_ylabel(f'PC2 ({var_explained[1]:.1f}% variance)', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.4)

plt.suptitle('LED Dataset — EM vs K-Means (PCA 2D Projection of All 24 Features)',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('led_clustering_results.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Cluster summary ───────────────────────────────────────────────────────────
data['kmeans_cluster'] = kmeans_clusters
data['em_cluster']     = em_clusters

print("\n=== K-Means Cluster Sizes ===")
print(data['kmeans_cluster'].value_counts().sort_index())

print("\n=== EM Cluster Sizes ===")
print(data['em_cluster'].value_counts().sort_index())

print("\n=== K-Means Cluster Centroids (original scale) ===")
centroids_orig = scaler.inverse_transform(kmeans_model.cluster_centers_)
centroid_df = pd.DataFrame(centroids_orig, columns=X.columns)
centroid_df.index.name = 'Cluster'
print(centroid_df[['forward_voltage_v', 'forward_current_a',
                    'power_w', 'cct_k', 'viewing_angle_deg']].round(3))