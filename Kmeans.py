
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import warnings

warnings.filterwarnings('ignore')

# Step 1: Import dataset
df = pd.read_csv("student.csv")

print("Dataset Preview:")
print(df.head())

# Step 2: Select first two columns automatically
df = df.iloc[:, :2]

# Step 3: Apply K-Means
model = KMeans(n_clusters=3)
model.fit(df)

# Step 4: Add cluster labels
df['Clusters'] = model.labels_

# Step 5: Centroids
centroids = model.cluster_centers_
print("Centroids:", centroids)

# Step 6: Prediction using mean values
sample = df.iloc[:, :2].mean().values.reshape(1, -1)
prediction = model.predict(sample)

print("Cluster:", prediction[0])

# Step 7: Visualization
plt.scatter(df.iloc[:,0], df.iloc[:,1], c=df['Clusters'])

plt.scatter(centroids[:,0], centroids[:,1], marker='X', s=200)

plt.xlabel(df.columns[0])
plt.ylabel(df.columns[1])

plt.title("K-Means Clustering")

plt.show()