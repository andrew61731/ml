import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("student.csv")   # change file name


X = df.drop("Result", axis=1)   # change 'target' column name
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = MLPClassifier(
    hidden_layer_sizes=(200, 100),  # more neurons
    activation='relu',              # best activation
    solver='adam',                  # optimizer
    alpha=0.01,                     # reduce overfitting
    max_iter=500,                   # more training
    random_state=42
)


model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)


print("\nActual:", y_test.iloc[0])
print("Predicted:", model.predict([X_test[0]])[0])