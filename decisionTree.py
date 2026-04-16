from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import warnings
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.metrics import precision_score, recall_score

warnings.filterwarnings('ignore')

# Step 1: Import dataset
df = pd.read_csv("student.csv")   # replace with your dataset file

print("Dataset Preview:")
print(df.head())

# Step 2: Handle missing values
df.fillna(method='ffill', inplace=True)
df.dropna(inplace=True)

# Step 3: Encode categorical columns automatically
label_encoders = {}

for column in df.columns:
    if df[column].dtype == 'object':
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# Step 4: Separate features and target
# Assume last column is target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Create model
model = DecisionTreeClassifier()

# Step 7: Train model
model.fit(X_train, y_train)

# Step 8: Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Step 9: Metrics
f1 = f1_score(y_test, y_pred, average='weighted')
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')

print("F1 Score:", f1)
print("Precision:", precision)
print("Recall:", recall)

# Step 10: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# Step 11: ROC Curve (for binary classification)
try:
    y_prob = model.predict_proba(X_test)[:,1]
    roc = roc_auc_score(y_test, y_prob)
    print("ROC Score:", roc)

    fpr, tpr, threshold = roc_curve(y_test, y_prob)

    plt.plot(fpr, tpr, label="ROC Curve")
    plt.plot([0,1],[0,1], linestyle='--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()
except:
    print("ROC curve only works for binary classification.")

# Step 12: Decision Tree Visualization
plt.figure(figsize=(10,7))
plot_tree(model,
          feature_names=X.columns,
          class_names=[str(c) for c in y.unique()],
          filled=True)

plt.title("Decision Tree Visualization")
plt.show()