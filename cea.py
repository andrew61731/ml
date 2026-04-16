import pandas as pd

# Step 1: Import dataset
df = pd.read_csv("EnjoySport.csv")

print("Dataset:")
print(df)

# Step 2: Separate features and target
X = df.iloc[:, :-1].values
Y = df.iloc[:, -1].values

# Step 3: Initialize Specific and General Hypothesis
S = ['0'] * len(X[0])
G = [['?'] * len(X[0])]

# Step 4: Candidate Elimination Algorithm
for i in range(len(X)):

    if Y[i] == 'Yes':   # Positive example

        for j in range(len(S)):
            if S[j] == '0':
                S[j] = X[i][j]

            elif S[j] != X[i][j]:
                S[j] = '?'

        # Remove inconsistent hypotheses from G
        G = [g for g in G if all(g[j] == '?' or g[j] == S[j] for j in range(len(S)))]

    else:   # Negative example

        new_G = []

        for g in G:
            for j in range(len(S)):
                if g[j] == '?':
                    if S[j] != X[i][j]:
                        new_h = g.copy()
                        new_h[j] = S[j]
                        new_G.append(new_h)

        G = new_G

# Step 5: Output
print("\nSpecific Hypothesis (S):", S)
print("General Hypothesis (G):", G)