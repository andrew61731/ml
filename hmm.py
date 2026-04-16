import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

# Hidden states
states = ['Healthy', 'Diabetic']

# Observations
observations = ['NormalSugar', 'HighSugar']

# Initial probabilities
start_prob = np.array([0.6, 0.4])

# Transition probabilities
trans_prob = np.array([
    [0.7, 0.3],   # Healthy → Healthy, Diabetic
    [0.4, 0.6]    # Diabetic → Healthy, Diabetic
])

# Emission probabilities
emit_prob = np.array([
    [0.8, 0.2],   # Healthy → Normal, High
    [0.3, 0.7]    # Diabetic → Normal, High
])

# Observation sequence (e.g., High, High, Normal)
obs_seq = [1, 1, 0]

# Forward Algorithm
alpha = start_prob * emit_prob[:, obs_seq[0]]

for t in range(1, len(obs_seq)):
    alpha = (alpha @ trans_prob) * emit_prob[:, obs_seq[t]]

prob = sum(alpha)
print("Probability of observation sequence:", prob)


import matplotlib.pyplot as plt
import networkx as nx


G=nx.DiGraph()

G.add_node("Healthy")
G.add_node("Diabetic")

G.add_edge("Healthy","Healthy",weight=0.7)
G.add_edge("Healthy","Diabetic",weight=0.3)
G.add_edge("Diabetic","Healthy",weight=0.4)
G.add_edge("Diabetic","Diabetic",weight=0.6)

pos=nx.spring_layout(G)
plt.figure()

nx.draw(G,pos,with_labels=True)

labels=nx.get_edge_attributes(G,"weight")
nx.draw_networkx_edge_labels(G,pos,edge_labels=labels)
plt.show()