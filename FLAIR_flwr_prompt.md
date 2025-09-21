# Implementing FLAIRStrategy with Flower (flwr)

## 🎯 Goal
Implement a custom `FLAIRStrategy` class based on the Flower (flwr) framework to reproduce the FLAIR (Federated Learning Adversary Identification and Reputation) defense mechanism. The strategy should detect malicious clients based on their model update directions (Flip-score) and apply a reputation-based weighted aggregation mechanism.

---

## ⚙️ Requirements

**Framework:**  
- Use the `flwr` library (`flwr.server.strategy.Strategy` or inherit from `FedAvg`/`Krum` as a base class).

**Core Features to Implement:**

1. **Client Update Extraction**
   - Collect each client's model update \(\Delta \theta_i = \theta_i^{local} - \theta^{global}\).
   - Keep the previous global update direction \(s_g^{(t)}\) for reference.

2. **Flip-Score Calculation**
   - For each client \(i\), compute:
     ```math
     FS_i = \sum_j (\Delta \theta_{i}(j)^2 \cdot \mathbf{1}[\text{sign}(\Delta \theta_i(j)) \neq \text{sign}(s_g(j))])
     ```
   - Store all clients' Flip-scores each round.

3. **Outlier Filtering**
   - Sort clients by Flip-score.
   - Mark the top \(c_{max}\) highest and \(c_{max}\) lowest as “punished”.
   - The remaining clients are “rewarded”.

4. **Reputation Score Update**
   - Maintain a reputation \(RS_i\) for each client \(i\):
     ```math
     RS_i^{(t+1)} = \mu \cdot RS_i^{(t)} + W_i^{(t)}
     ```
   - Where \(W_i^{(t)}\) is negative for punished clients and positive for rewarded ones.

5. **Softmax-based Weighted Aggregation**
   - Convert reputations to weights:
     ```math
     w_i = \frac{e^{RS_i}}{\sum_j e^{RS_j}}
     ```
   - Aggregate local updates:
     ```math
     \theta^{global}_{t+1} = \theta^{global}_{t} + \sum_i w_i \cdot \Delta \theta_i
     ```

6. **Direction Update**
   - After aggregation, update global direction:
     ```math
     s_g^{(t+1)} = \text{sign}(\theta^{global}_{t+1} - \theta^{global}_{t})
     ```

7. **Integration with Flower**
   - Implement these steps inside `aggregate_fit()`.
   - Convert model parameters between `Parameters` and NumPy arrays using Flower utilities.
   - Optionally override `evaluate()` to log performance and save the best model.

**Additional Details:**
- Initialize all reputations to zero.
- Use configurable `c_max`, `mu`, and learning rate.
- Save per-round Flip-scores and reputations for visualization.

---

## 📁 Expected Structure

```
flair_strategy/
├── flair_strategy.py       # FLAIRStrategy implementation
├── model.py                # Simple DNN model (for testing)
├── client.py               # Flower client definition
├── server.py               # Flower server with FLAIRStrategy
└── utils.py                # helper: flip-score, reputation update, conversions
```

---

## ✅ Deliverables

- A runnable implementation of `FLAIRStrategy`.
- Works with `flwr` simulation using PyTorch clients.
- Supports non-IID client data.
- Includes inline comments explaining each FLAIR step.

---

## 📌 Prompt

**Give this to the agent:**

> Implement a custom `FLAIRStrategy` class in Python using the Flower (`flwr`) federated learning framework. This strategy must replicate the FLAIR defense mechanism: compute flip-scores of client updates, punish top and bottom `c_max` clients, maintain reputation scores, and aggregate updates with softmax-weighted reputations. Implement this logic in the `aggregate_fit()` method. Also include utilities for parameter conversion, reputation updates, and direction tracking. Provide a complete runnable example with `server.py` and `client.py`. Use PyTorch models. Include detailed comments explaining each step of the FLAIR algorithm.
