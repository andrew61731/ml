from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# Step 1: Import dataset
df = pd.read_csv("student.csv")

print("Dataset Preview:")

print(df.head())

# Step 2: Handle missing values
df.fillna(method='ffill', inplace=True)
df.dropna(inplace=True)

# Step 3: Convert categorical columns (if any)
df = pd.get_dummies(df)

# Step 4: Standardization
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

print("Standardized Data:\n", scaled_data)

# Step 5: Apply PCA (reduce to 2 components for visualization)
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)

print("Explained Variance Ratio:\n", pca.explained_variance_ratio_)
print("Reduced Data:\n", reduced_data)

print("Eigen Values:", pca.explained_variance_)
print("Eigen Vectors:\n", pca.components_)

# Step 6: Visualization of original data (first two features)
plt.scatter(df.iloc[:,0], df.iloc[:,1])

plt.title("Original Data")
plt.xlabel(df.columns[0])
plt.ylabel(df.columns[1])

plt.show()

# Step 7: PCA Visualization
plt.scatter(reduced_data[:,0], reduced_data[:,1])

plt.title("PCA Reduced Data")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.show()

# Step 8: Scree Plot
pca2 = PCA()
pca2.fit(scaled_data)

plt.figure()
plt.plot(pca2.explained_variance_ratio_, marker='o')

plt.title("Scree Plot")
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")

plt.show()