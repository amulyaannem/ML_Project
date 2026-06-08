import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('C:\\Users\\Amulya Annem\\OneDrive\\Desktop\\ml_project\\Battery.csv')
data.columns = data.columns.str.strip()
# Convert TRUE/FALSE chemistry columns to 1/0
bool_cols = [c for c in data.columns if c.startswith('chem_')]
data[bool_cols] = data[bool_cols].replace({'TRUE': 1, 'FALSE': 0}).astype(int)

# Selecting features for clustering
features = ['capacity_ah', 'voltage_v', 'energy_wh', 'is_active', 'price_numeric'] + bool_cols
X = data[features]

# Standardize the features
scaler = StandardScaler()
scaled_data = scaler.fit_transform(X)

# Apply EM algorithm
em_model = GaussianMixture(n_components=5, random_state=42)
em_clusters = em_model.fit_predict(scaled_data)

# Apply K-Means algorithm
kmeans_model = KMeans(n_clusters=5, random_state=42)
kmeans_clusters = kmeans_model.fit_predict(scaled_data)

# Attach cluster labels to dataframe
data['kmeans_cluster'] = kmeans_clusters
data['em_cluster'] = em_clusters

# Plot the results
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.scatter(X['capacity_ah'], X['voltage_v'], c=em_clusters, cmap='viridis')
plt.title('EM Clustering')
plt.xlabel('Capacity (Ah)')
plt.ylabel('Voltage (V)')

plt.subplot(1, 2, 2)
plt.scatter(X['capacity_ah'], X['voltage_v'], c=kmeans_clusters, cmap='viridis')
plt.title('K-Means Clustering')
plt.xlabel('Capacity (Ah)')
plt.ylabel('Voltage (V)')

plt.tight_layout()
plt.show()

# Recommendation function
def recommend_battery(query: dict, top_n: int = 3):
    """
    Recommend similar batteries based on a partial spec.

    Example:
        recommend_battery({'voltage_v': 1.5, 'chem_Lithium Ceramic': 1})
    """
    import numpy as np

    query_vec = [[query.get(f, 0) for f in features]]
    query_scaled = scaler.transform(query_vec)

    cluster_label = kmeans_model.predict(query_scaled)[0]
    candidates = data[data['kmeans_cluster'] == cluster_label].copy()

    candidate_scaled = scaler.transform(candidates[features])
    distances = np.linalg.norm(candidate_scaled - query_scaled, axis=1)
    candidates['similarity_score'] = 1 / (1 + distances)

    result = candidates[['part_number', 'capacity_ah', 'voltage_v', 'energy_wh', 'price_numeric', 'similarity_score']]
    return result.sort_values('similarity_score', ascending=False).head(top_n)

# Example usage
print(recommend_battery({'voltage_v': 1.5, 'chem_Lithium Ceramic': 1}))
