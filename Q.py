import numpy as np
import random

# States: 0 = Normal, 1 = Fraud
# Actions: 0 = Approve, 1 = Block

Q = np.zeros((2, 2))

alpha = 0.1
gamma = 0.9
epsilon = 0.2

# Dataset: 0 = normal, 1 = fraud
transactions = [0, 0, 1, 0, 1, 1, 0, 0, 1]

# Step 1: Training
for episode in range(100):

    for t in transactions:

        state = t

        # ε-greedy policy
        if random.uniform(0, 1) < epsilon:
            action = random.choice([0, 1])
        else:
            action = np.argmax(Q[state])

        # Reward system
        if state == 1 and action == 1:   # fraud & block
            reward = 1
        elif state == 0 and action == 0: # normal & approve
            reward = 1
        else:
            reward = -1

        next_state = state

        # Q-learning update
        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * np.max(Q[next_state]) - Q[state, action]
        )

print("Q-table:\n", Q)

# Step 2: Final decision (ONLY ONE OUTPUT PER STATE)
print("\nFinal Learned Policy:")

actions = {0: "Approve Transaction", 1: "Block Transaction"}

for state in range(2):
    best_action = np.argmax(Q[state])
    print(f"State {state} -> {actions[best_action]}")