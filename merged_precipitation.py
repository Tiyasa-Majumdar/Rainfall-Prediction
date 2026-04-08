# Rainfall Analysis using Fuzzy Clustering as per Research Paper

# Required Libraries
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import stats
from skfuzzy import cmeans
import matplotlib.pyplot as plt

# 1. Load Dataset
# Change file path as per your dataset location
file_path = 'path/to/your/dataset.csv'
data = pd.read_csv(file_path)

# 2. Preprocess Data
# Standardize data for clustering
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data.iloc[:, 2:])  # Assuming first two columns are non-numeric

# 3. Principal Component Analysis (PCA)
pca = PCA(n_components=4)  # Retain 4 components as in paper
principal_components = pca.fit_transform(scaled_data)

# 4. Fuzzy C-Means Clustering
cntr, u, u0, d, jm, p, fpc = cmeans(principal_components.T, c=20, m=1.9, error=0.005, maxiter=1000)

# 5. Visualize Clusters
plt.figure(figsize=(10, 8))
plt.scatter(principal_components[:, 0], principal_components[:, 1], c=u[0], cmap='viridis')
plt.title('Fuzzy C-Means Clustering')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.colorbar()
plt.show()

# 6. Homogeneity Testing (L-Moments)
def l_moment(data, r):
    sorted_data = np.sort(data)
    n = len(sorted_data)
    return (np.sum([(i/(n+1))**r for i in range(1, n+1)]) / n) * np.mean(sorted_data)

l_moment_ratios = [l_moment(data[col], 2) for col in data.columns[2:]]  # Using 2nd L-moment ratio
print('L-Moment Ratios:', l_moment_ratios)

# 7. Frequency Distribution Fitting
dists = ['genlogistic', 'genextreme', 'genpareto', 'gennorm', 'pearson3']
for dist_name in dists:
    dist = getattr(stats, dist_name)
    params = dist.fit(data['ANNUAL'])  # Assuming 'ANNUAL' is the total rainfall column
    print(f'{dist_name} parameters:', params)

# 8. Quantile Prediction using Index Flood Method
quantiles = [0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98]
index_flood = np.mean(data['ANNUAL'])
predicted_quantiles = {q: index_flood * dist.ppf(q, *params) for q in quantiles}
print('Predicted Quantiles:', predicted_quantiles)

# 9. Performance Metrics
observed_quantiles = np.quantile(data['ANNUAL'], quantiles)
r_bias = np.mean((observed_quantiles - list(predicted_quantiles.values())) / observed_quantiles) * 100
r_rmse = np.sqrt(np.mean((observed_quantiles - list(predicted_quantiles.values()))**2))
print(f'Average R-Bias: {r_bias}%')
print(f'R-RMSE: {r_rmse}')

# End of Code