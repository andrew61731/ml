import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination

df=pd.read_csv("diabetes.csv")
print(df.head())

model=DiscreteBayesianNetwork([
    ('Pregnancies','Outcome'),
    ('Glucose','HeartDisease')
])

model.fit(df,estimator=MaximumLikelihoodEstimator)

infer=VariableElimination(model)

age_input=input("Enter the Pregnancies:").capitalize()
chol_input=input('Enter the Glucose:').capitalize()

# result=infer.query(
#     variables=['HeartDisease'],
#     evidence={'Age': age_input,'Cholesterol':chol_input}

# )

# print(result)

# if result.values[1]>result.values[0]:
#     print("High risk")
# else:
#     print("Low risk")


from sklearn.metrics import confusion_matrix

y_true = []
y_pred = []

for i in range(len(df)):
    age = df['Pregnancies'][i]
    chol = df['Glucose'][i]

    # actual value
    y_true.append(df['Outcome'][i])

    # prediction using inference
    result = infer.query(
        variables=['HeartDisease'],
        evidence={'Age': age, 'Cholesterol': chol}
    )

    if result.values[1] > result.values[0]:
        y_pred.append('High')
    else:
        y_pred.append('Low')

# confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:\n", cm)

G=nx.DiGraph()
G.add_edges_from([
    ('Age','HeartDisease'),
    ('Cholesterol','HeartDisease')
])

plt.figure()
nx.draw(G,with_labels=True)
plt.title("Bayesian Network")
plt.show()
