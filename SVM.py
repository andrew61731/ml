# from sklearn.svm import SVC
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score
# import pandas as pd
# import warnings

# warnings.filterwarnings("ignore")

# # Step 1: Import dataset
# df = pd.read_csv("diabetes.csv")

# print("Dataset Preview:")
# print(df.head())

# # Step 2: Handle missing values
# df.fillna(method='ffill', inplace=True)
# df.dropna(inplace=True)

# # Step 3: Encode categorical columns automatically
# label_encoders = {}

# for column in df.columns:
#     if df[column].dtype == 'object':
#         le = LabelEncoder()
#         df[column] = le.fit_transform(df[column])
#         label_encoders[column] = le

# # Step 4: Split features and target
# # Assume last column is target
# X = df.iloc[:, :-1]
# y = df.iloc[:, -1]

# # Step 5: Train-Test Split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Step 6: Model
# model = SVC(kernel='linear')

# # Step 7: Train model
# model.fit(X_train, y_train)

# # Step 8: Accuracy
# y_pred = model.predict(X_test)
# accuracy = accuracy_score(y_test, y_pred)

# print("Accuracy:", accuracy)

# # Step 9: Prediction (example using first test sample)
# sample = X_test.iloc[0].values.reshape(1, -1)
# prediction = model.predict(sample)

# print("Prediction:", prediction[0])

# if prediction[0] == 1:
#     print("Result: YES (diabetes positive)")
# else:
#     print("Result: NO (No Diabetes)")


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score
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

# Step 4: Features and Target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Step 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train SVM Model
model = SVC(kernel='linear', probability=True)
model.fit(X_train, y_train)

# Step 7: Prediction
y_pred = model.predict(X_test)

# Step 8: Evaluation
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])

print("Accuracy:", accuracy)
print("ROC-AUC:", roc_auc)

# Step 9: Decision Boundary Visualization (first 2 features only)
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=y)

plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])

plt.title("SVM Decision Boundary")

plt.show()