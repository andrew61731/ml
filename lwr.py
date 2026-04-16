import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings("ignore")

# Step 1: Import dataset
df = pd.read_csv("student.csv")

print("Dataset Preview:")
print(df.head())
df['Result'] = df['Result'].map({'Fail':0, 'Pass':1})

# Step 2: Handle missing values
df.ffill(inplace=True)
df.dropna(inplace=True)

# Step 3: Select feature and target
# Using first column as feature and last column as target
X = df.iloc[:,0].values
Y = df.iloc[:,-1].values

# Step 4: Train-Test Split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

# Step 5: Locally Weighted Regression Function
def lwr(X_query, X, Y, tau):
    weights = np.exp(-((X - X_query) ** 2) / (2 * tau ** 2))
    y_pred = np.sum(weights * Y) / np.sum(weights)
    return y_pred

# Step 6: Bandwidth parameter
tau = 1

# Step 7: Generate smooth curve
X_curve = np.linspace(X.min(), X.max(), 100)
Y_pred = [lwr(x, X, Y, tau) for x in X_curve]

# Step 8: Predict new value
X_new = X.mean()
Y_new = lwr(X_new, X, Y, tau)

print("Input value:", X_new)
print("Predicted output:", Y_new)

# Step 9: Visualization
plt.scatter(X, Y, label="Actual Data")

plt.plot(X_curve, Y_pred, label="LWR Curve", color='red')

plt.scatter(X_new, Y_new, color='green', label="Predicted Value")

plt.xlabel(df.columns[0])
plt.ylabel(df.columns[-1])

plt.title("Locally Weighted Regression")

plt.legend()

plt.show()