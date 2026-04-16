from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings('ignore')

# Step 1: Import dataset
df = pd.read_csv("student.csv")   # replace with your dataset file

print("Dataset Preview:")
print(df.head())

# Step 2: Handle missing values
df.fillna(method='ffill', inplace=True)
df.dropna(inplace=True)

# Step 3: Encode categorical columns
label_encoders = {}

for column in df.columns:
    if df[column].dtype == 'object':
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# Step 4: Split features and target
# Assume last column is target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Model
model = LinearRegression()

# Step 6: Train
model.fit(X_train, y_train)

# Step 7: Accuracy (convert regression output to class)
y_pred = model.predict(X_test)
y_pred_class = [1 if i > 0.5 else 0 for i in y_pred]

accuracy = accuracy_score(y_test, y_pred_class)
print("Accuracy:", accuracy)

# Step 8: Example Prediction
sample = X_test.iloc[0].values.reshape(1,-1)
pred = model.predict(sample)

print("Raw Output:", pred[0])

if pred[0] > 0.5:
    print("Prediction: Yes")
else:
    print("Prediction: No")

# Step 9: Visualization (first two features)
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=y)

plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.title("Linear Regression Visualization")

plt.show()