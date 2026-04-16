import numpy as np
import random
import matplotlib.pyplot as plt

# Step 1: Number of actions (K arms)
k = 5

# Step 2: Initialize values
Q = np.zeros(k)
N = np.zeros(k)

# Step 3: Parameters
epsilon = 0.2

# Step 4: True rewards (unknown to agent)
true_rewards = [1, 2, 3, 2, 1]

# Store rewards
rewards = []
avg_rewards = []

# Step 5: Training
total_reward = 0

for step in range(100):

    # ε-greedy
    rand=random.uniform(0,1)
    if rand < epsilon:
        action = random.choice(range(k))
    else:
        action = np.argmax(Q)

    # Get reward
    reward = true_rewards[action]

    # Update total reward
    total_reward += reward
    rewards.append(reward)

    # Average reward
    avg_rewards.append(total_reward / (step + 1))

    # Update count
    N[action] += 1

    # Update Q value
    old_value=Q[action]
    new_value= old_value + (1 / N[action]) * (reward - old_value)
    Q[action]=new_value
    print("Step:", step, "Action:", action, "Reward:", reward)

# Final output
print("\nEstimated Values:", Q)
print("Best Action:", np.argmax(Q))

# -----------------------------
# 📊 Visualization
# -----------------------------
plt.plot(avg_rewards)
plt.xlabel("Iterations")
plt.ylabel("Average Reward")
plt.title("Average Reward vs Iterations")
plt.show()