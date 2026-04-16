import numpy as np
from hmmlearn import hmm

# Observations:
# 0 = NormalSugar, 1 = HighSugar
obs_seq = np.array([[1], [1], [0]])

# Create HMM model (2 hidden states: Healthy, Diabetic)
model = hmm.MultinomialHMM(n_components=2, n_iter=10, random_state=42)

# Initial probabilities (can be random or set manually)
model.startprob_ = np.array([0.6, 0.4])

# Transition probabilities
model.transmat_ = np.array([
    [0.7, 0.3],
    [0.4, 0.6]
])

# Emission probabilities
model.emissionprob_ = np.array([
    [0.8, 0.2],   # Healthy
    [0.3, 0.7]    # Diabetic
])

# =========================
# 🔹 Baum-Welch (Training)
# =========================
model.fit(obs_seq)

print("Updated Start Prob:", model.startprob_)
print("Updated Transition Prob:\n", model.transmat_)
print("Updated Emission Prob:\n", model.emissionprob_)

# =========================
# 🔹 Viterbi (Decoding)
# =========================
logprob, states = model.decode(obs_seq)

print("Most likely states:", states)