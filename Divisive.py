import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import warnings

warnings.filterwarnings('ignore')

# Step 1: Import dataset
df = pd.read_csv("student.csv")

print("Dataset Preview:")
print(df.head())

# Step 2: Select first two columns
data = df.iloc[:, :2]

# Step 3: Start with one cluster
clusters = {0: data}

final_clusters = {}

cluster_id = 0
max_clusters = 3

# Step 4: Divisive splitting
while len(final_clusters) + len(clusters) < max_clusters:

    new_clusters = {}

    for key, subset in clusters.items():

        if len(subset) > 1:

            model = KMeans(n_clusters=2)
            labels = model.fit_predict(subset)

            cluster1 = subset[labels == 0]
            cluster2 = subset[labels == 1]

            new_clusters[cluster_id] = cluster1
            cluster_id += 1

            new_clusters[cluster_id] = cluster2
            cluster_id += 1

        else:
            final_clusters[key] = subset

    clusters = new_clusters

final_clusters.update(clusters)

# Step 5: Assign cluster labels
result = pd.DataFrame()

cluster_label = 0

for key, subset in final_clusters.items():
    subset['Cluster'] = cluster_label
    result = pd.concat([result, subset])
    cluster_label += 1

print("\nClustered Data:")
print(result)

# Step 6: Visualization
plt.scatter(result.iloc[:,0], result.iloc[:,1], c=result['Cluster'])

plt.xlabel(result.columns[0])
plt.ylabel(result.columns[1])

plt.title("Divisive Hierarchical Clustering")

plt.show()