import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
import pandas as pd
import skfuzzy as fuzz
from skfuzzy.cluster import cmeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from scipy.spatial.distance import cdist

# Function to compute Xie-Beni Index
def xie_beni_index(data, centers, labels):
    cluster_distances = cdist(centers, centers, metric='euclidean')
    min_dist = np.min(cluster_distances[np.nonzero(cluster_distances)])
    cluster_variance = np.sum([np.sum((data[labels == i] - centers[i]) ** 2) for i in range(len(centers))])
    return cluster_variance / (len(data) * min_dist**2)

# Load dataset
file_path = "C:/Users/hp/Downloads/updated_data.csv"
data = pd.read_csv(file_path)

# Extract relevant features
data_filtered = data[['SUBDIVISION', 'ANNUAL']].dropna()

# Load India's map
shapefile_path = "C:/Users/hp/Downloads/india-osm.geojson"
india_map = gpd.read_file(shapefile_path)

# ✅ Debug: Print available columns in the GeoJSON file
print("Available columns in shapefile:", india_map.columns)

# ✅ Find the correct column name for states
state_column = "name"  # Change if necessary
india_map[state_column] = india_map[state_column].str.strip().str.lower()
data_filtered["SUBDIVISION"] = data_filtered["SUBDIVISION"].str.strip().str.lower()

# Convert dictionary to DataFrame
state_coords = {
    "andaman & nicobar islands": [11.667, 92.736],
    "arunachal pradesh": [27.100, 93.616],
    "assam & meghalaya": [26.200, 91.700],
    "naga mani mizo tripura": [25.500, 93.700],
    "west bengal": [22.5726, 88.3639],
    "odisha": [20.9517, 85.0985],
    "jharkhand": [23.6102, 85.2799],
    "bihar": [25.0961, 85.3131],
    "uttar pradesh": [26.8467, 80.9462],
    "uttarakhand": [30.0668, 79.0193],
    "haryana": [28.6139, 77.2090],
    "delhi": [28.7041, 77.1025],
    "punjab": [31.1471, 75.3412],
    "himachal pradesh": [31.1048, 77.1734],
    "jammu & kashmir": [33.2778, 75.3412],
    "ladakh": [34.1526, 77.5770],
    "rajasthan": [26.9124, 75.7873],
    "madhya pradesh": [23.2599, 77.4126],
    "chhattisgarh": [21.2787, 81.8661],
    "gujarat": [22.2587, 71.1924],
    "maharashtra": [19.7515, 75.7139],
    "goa": [15.2993, 74.1240],
    "karnataka": [15.3173, 75.7139],
    "kerala": [10.8505, 76.2711],
    "tamil nadu": [11.1271, 78.6569],
    "telangana": [17.3850, 78.4867],
    "andhra pradesh": [15.9129, 79.7400],
    "lakshadweep": [10.3280, 72.7846],
    "puducherry": [11.9416, 79.8083],
    "daman & diu": [20.4283, 72.8397],
    "dadra & nagar haveli": [20.1809, 73.0169],
    "sikkim": [27.5320, 88.5122],
    "manipur": [24.6637, 93.9063],
    "mizoram": [23.1645, 92.9376],
    "nagaland": [26.1584, 94.5624],
    "tripura": [23.9408, 91.9882]
}

coords_df = pd.DataFrame(state_coords).T.reset_index()
coords_df.columns = ['SUBDIVISION', 'LATITUDE', 'LONGITUDE']

# Merge with rainfall data
data_filtered = data_filtered.merge(coords_df, on='SUBDIVISION', how='left')

# Convert to numerical array for clustering
X = data_filtered[['ANNUAL']].values

# Perform clustering
num_clusters = 3
X = data_filtered[['ANNUAL']].values.T  # Transpose required for skfuzzy

# Perform fuzzy c-means clustering
cntr, u, _, _, _, _, _ = cmeans(X, num_clusters, 2, error=0.005, maxiter=1000, init=None)

# Assign labels based on highest membership probability
labels = np.argmax(u, axis=0)

# Save results
data_filtered['Cluster'] = labels
centers = cntr  # Cluster centers


# ✅ Ensure the merge is correct
print("Before merge:", india_map.shape)
india_map = india_map.merge(data_filtered, left_on=state_column, right_on="SUBDIVISION", how="left")
print("After merge:", india_map.shape)

# Compute evaluation metrics
X=X.T
db_index = davies_bouldin_score(X, labels)
silhouette = silhouette_score(X, labels)
xb_index = xie_beni_index(X, centers, labels)

print(f"Davies-Bouldin Index: {db_index:.3f}")
print(f"Silhouette Score: {silhouette:.3f}")
print(f"Xie-Beni Index: {xb_index:.3f}")

# Plot the results
fig, ax = plt.subplots(1, 1, figsize=(12, 12))
india_map.boundary.plot(ax=ax, linewidth=1, color="black")
india_map.plot(column='Cluster', cmap='viridis', legend=True, ax=ax, alpha=0.7)

# Add cluster centers as scatter plot
for i, center in enumerate(centers):
    plt.scatter(state_coords[data_filtered['SUBDIVISION'][i]][1],  # Longitude
                state_coords[data_filtered['SUBDIVISION'][i]][0],  # Latitude
                color="red", marker="x", s=100, label=f"Cluster {i}")

plt.title('Rainfall Clustering by Indian States', fontsize=14, fontweight='bold')
plt.xlabel('Longitude')
plt.ylabel('Latitude')

plt.legend()
plt.show()