# Random Forest with ALL Trees Visualization

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import warnings
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, roc_auc_score

warnings.filterwarnings("ignore")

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

# Step 4: Split data
# Assume last column is target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 5: Create model
model = RandomForestClassifier(n_estimators=5)

# Step 6: Train model
model.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(y_test, model.predict(X_test))
print("Accuracy:", accuracy)

# Step 7: Example Prediction
sample = X_test.iloc[0].values.reshape(1,-1)
prediction = model.predict(sample)

print("Prediction:", prediction[0])

# Step 8: Visualize ALL trees
for i in range(len(model.estimators_)):
    plt.figure(figsize=(6,4))

    plot_tree(model.estimators_[i],
              feature_names=X.columns,
              class_names=[str(c) for c in y.unique()],
              filled=True)

    plt.title(f"Tree {i+1}")
    plt.show()

# Step 9: Predictions
y_pred = model.predict(X_test)

# F1 Score
f1 = f1_score(y_test, y_pred, average='weighted')
print("F1 Score:", f1)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# Step 10: ROC Curve (only for binary classification)
try:
    y_prob = model.predict_proba(X_test)[:,1]

    roc = roc_auc_score(y_test, y_prob)
    print("ROC Score:", roc)

    fpr, tpr, threshold = roc_curve(y_test, y_prob)

    plt.plot(fpr, tpr, label="ROC Curve")
    plt.plot([0,1], [0,1], linestyle='--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    plt.show()

except:
    print("ROC curve works only for binary classification.")