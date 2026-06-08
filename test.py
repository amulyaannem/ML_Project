import pandas as pd
import re
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def parse_primary_value(x):
    x = str(x).strip()
    # handles '10.0*10^-6' AND '10.0*10??-6' (corrupted ^ symbol)
    match = re.match(r'([\d.]+)\s*\*\s*10[^0-9.\-]*([-\d]+)', x)
    if match:
        return float(match.group(1)) * (10 ** float(match.group(2)))
    try:
        return float(x)
    except:
        return None
    
# Load dataset
data = pd.read_csv('C:\\Users\\Amulya Annem\\OneDrive\\Desktop\\ml_project\\PROJECT.csv', encoding='latin-1')
data.columns = data.columns.str.strip()

# ── Clean primary_value: '10.0*10^-6' → 0.00001 ──────────────────────────────
def parse_primary_value(x):
    x = str(x).strip()
    match = re.match(r'([\d.]+)\s*\*\s*10\^([-\d]+)', x)
    if match:
        return float(match.group(1)) * (10 ** float(match.group(2)))
    try:
        return float(x)
    except:
        return None

data['primary_value'] = data['primary_value'].apply(parse_primary_value)
data['primary_value'] = data['primary_value'].fillna(data['primary_value'].mean())

# ── Clean power_rating: fill 100 NaN rows with column mean ───────────────────
data['power_rating'] = pd.to_numeric(data['power_rating'], errors='coerce')
data['power_rating'] = data['power_rating'].fillna(data['power_rating'].mean())

# ── One-hot encode component column (Capacitor, Inductor, Diode, Resistor, LED)
data = pd.get_dummies(data, columns=['component'], prefix='component')
component_cols = [c for c in data.columns if c.startswith('component_')]

# Selecting features for clustering
features = ['primary_value', 'voltage_value', 'current_rating', 'power_rating',
            'stability_metric', 'thermal_max', 'price', 'energy'] + component_cols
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
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, clusters, title in zip(axes,
                                [em_clusters, kmeans_clusters],
                                ['EM Clustering', 'K-Means Clustering']):
    scatter = ax.scatter(X['voltage_value'], X['current_rating'],
                         c=clusters, cmap='viridis',
                         alpha=0.5,        # transparency reveals overlapping points
                         edgecolors='k',   # black border separates touching points
                         linewidths=0.4,
                         s=60)
    plt.colorbar(scatter, ax=ax, label='Cluster')
    ax.set_title(title)
    ax.set_xlabel('Voltage (V)')
    ax.set_ylabel('Current Rating (A)')

    # zoom into where 90% of data lives, ignoring outliers
    ax.set_xlim(X['voltage_value'].quantile(0.01), X['voltage_value'].quantile(0.95))
    ax.set_ylim(X['current_rating'].quantile(0.01), X['current_rating'].quantile(0.95))

plt.tight_layout()
plt.show()

# Recommendation function
def recommend_component(query: dict, top_n: int = 3):
    import numpy as np
    query_vec = [[query.get(f, 0) for f in features]]
    query_scaled = scaler.transform(query_vec)

    cluster_label = kmeans_model.predict(query_scaled)[0]
    candidates = data[data['kmeans_cluster'] == cluster_label].copy()

    candidate_scaled = scaler.transform(candidates[features])
    distances = np.linalg.norm(candidate_scaled - query_scaled, axis=1)
    candidates['similarity_score'] = 1 / (1 + distances)

    result = candidates[['primary_value', 'voltage_value', 'current_rating',
                          'price', 'similarity_score']]
    return result.sort_values('similarity_score', ascending=False).head(top_n)

# Example usage
print(recommend_component({'voltage_value': 16, 'component_Capacitor': 1}))