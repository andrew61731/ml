import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
import warnings 

warnings.filterwarnings('ignore')

df = pd.read_csv("student.csv")

print(df.head())

# select features
df = df[['StudyHours','Attendance']]

# model
model = GaussianMixture(n_components=3)
model.fit(df)

# cluster labels
df['Clusters'] = model.predict(df)

# centroids (means)
centroids = model.means_
print("Centroids:", centroids)

# prediction
prediction = model.predict([[2, 2]])
print("Cluster:", prediction[0])

# plot
plt.scatter(df['StudyHours'], df['Attendance'], c=df['Clusters'])
plt.scatter(centroids[:,0], centroids[:,1], marker='X', s=200)

plt.xlabel("StudyHours")
plt.ylabel("Attendance")
plt.title("Gaussian Mixture Model")
plt.show()