from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
import warnings

warnings.filterwarnings('ignore')

# Step 1: Import dataset
df = pd.read_csv("student.csv")   # replace with your dataset file

print("Dataset Preview:")
print(df.head())

# Step 2: Handle missing values
df.fillna(method='ffill', inplace=True)
df.dropna(inplace=True)

# Step 3: Encoding categorical columns
label_encoders = {}

for column in df.columns:
    if df[column].dtype == 'object':
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# Step 4: Split features and target
X = df.iloc[:, :-1]   # all columns except last
y = df.iloc[:, -1]    # last column as target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Model
model = LogisticRegression()

# Step 6: Train
model.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(y_test, model.predict(X_test))
print("Accuracy:", accuracy)

# Step 7: Prediction (example using first test sample)
sample = X_test.iloc[0].values.reshape(1,-1)
prediction = model.predict(sample)

print("Prediction:", prediction[0])

# Step 8: Visualization (first two features)
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=y)

plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.title("Logistic Regression Visualization")

plt.show()

# Step 9: Probability
y_prob = model.predict_proba(X_test)[:,1]

r2 = r2_score(y_test, y_prob)
print("R2 score:", r2)

rmse = np.sqrt(mean_squared_error(y_test, y_prob))
print("RMSE:", rmse)