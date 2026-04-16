import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split            
from sklearn.cluster import AgglomerativeClustering
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("student.csv")
print("Dataset Preview:")
print(df.head())    
df.fillna(method="ffill",inplace=True) 
df.dropna(inplace=True)
le=LabelEncoder()
for column in df.columns:
    if df[column].dtype=="object":
        df[column]=le.fit_transform(df[column])

X=df.iloc[:,:-1]

model=AgglomerativeClustering(n_clusters=3)
clusters=model.fit_predict(X)
score=silhouette_score(X,clusters)

print("Silhouette Score:",score)
#plot using dendrogram
from scipy.cluster.hierarchy import dendrogram,linkage
linked=linkage(X,method='ward')
plt.figure(figsize=(8,5))
dendrogram(linked)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Students")
plt.ylabel("Distance")
plt.show()




