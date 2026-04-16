import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings

warnings.filterwarnings("ignore")

# Step 1: Load Dataset
df = pd.read_csv("student.csv")

print("Dataset Preview:")
print(df.head())

# Step 2: Handle Missing Values
df.ffill(inplace=True)
df.dropna(inplace=True)

# Step 3: Encode categorical columns
le = LabelEncoder()

for column in df.columns:
    if df[column].dtype == 'object':
        df[column] = le.fit_transform(df[column])

# Step 4: Features
X = df.iloc[:, :-1]

# Step 5: Hierarchical Clustering
model = AgglomerativeClustering(n_clusters=3)

clusters = model.fit_predict(X)

# Step 6: Silhouette Score
score = silhouette_score(X, clusters)

print("Silhouette Score:", score)

# Step 7: Dendrogram
linked = linkage(X, method='ward')

plt.figure(figsize=(8,5))
dendrogram(linked)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Students")
plt.ylabel("Distance")

plt.show()