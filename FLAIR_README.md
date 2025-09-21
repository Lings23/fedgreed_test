# FLAIR Strategy Implementation

## Overview

This implementation provides a complete **FLAIR (Federated Learning Adversary Identification and Reputation)** strategy for the Flower federated learning framework. FLAIR is a defense mechanism that detects and mitigates malicious clients by:

1. Computing flip-scores based on client update directions
2. Identifying outlier clients (punishing top and bottom performers)
3. Maintaining reputation scores for all clients
4. Using reputation-weighted aggregation via softmax

## Files Created

### Core Implementation
- **`src/strategies/flair_strategy.py`** - Main FLAIR strategy class
- **`src/strategies/flair_utils.py`** - Utility functions for analysis and visualization

### Configuration & Examples
- **`configs/config_flair.yaml`** - FLAIR-specific configuration file
- **`examples/flair_example.py`** - Standalone example demonstrating FLAIR usage

### Integration
- **`src/server_app.py`** - Updated to include FLAIR strategy option

## Key Features

### 🎯 Core FLAIR Algorithm
- **Flip-Score Calculation**: `FS_i = Σ(Δθ_i(j)² × 1[sign(Δθ_i(j)) ≠ sign(s_g(j))])`
- **Outlier Detection**: Punish top `c_max` and bottom `c_max` clients by flip-score
- **Reputation Updates**: `RS_i^(t+1) = μ × RS_i^(t) + W_i^(t)`
- **Weighted Aggregation**: `w_i = exp(RS_i) / Σexp(RS_j)`
- **Direction Tracking**: `s_g^(t+1) = sign(θ^global_(t+1) - θ^global_t)`

### 📊 Analysis & Monitoring
- Detailed flip-score computation with mismatch analysis
- Client behavior tracking over time
- Reputation score evolution monitoring
- Punishment/reward statistics
- Visualization plots for metrics

### 🔧 Configuration Options
```yaml
server:
  strategy: "FLAIR"
  c_max: 2              # Clients to punish from each end
  mu: 0.9               # Reputation decay factor
  punishment_weight: -1.0  # Weight for punished clients
  reward_weight: 1.0       # Weight for rewarded clients
```

## Usage

### 1. Standard Workflow (Recommended)

**Step 1: Partition Dataset**
```bash
python -m scripts.partition_dataset CIFAR10 --num_clients 10 --type heterogeneous --alpha 0.5
```

**Step 2: Set Configuration**
```bash
# Windows
set config_file_name=config_flair

# Linux/Mac
export config_file_name=config_flair
```

**Step 3: Run Simulation**
```bash
python -m scripts.run_simulation
```

### 2. Configuration File Setup
Create or modify your config file with FLAIR parameters:
```yaml
server:
  strategy: "FLAIR"
  c_max: 2              # Clients to punish from each end
  mu: 0.9               # Reputation decay factor
  punishment_weight: -1.0  # Weight for punished clients
  reward_weight: 1.0       # Weight for rewarded clients
  # ... other server parameters
```

### 3. Testing Integration
```bash
python test_flair_integration.py
```

### 4. Standalone Example (Optional)
```bash
python examples/flair_example.py
```

## Algorithm Details

### Step 1: Client Update Extraction
For each client `i`, compute the model update:
```
Δθ_i = θ_i^local - θ^global
```

### Step 2: Flip-Score Calculation
Measure alignment with global direction:
```python
def _compute_flip_score(self, client_update, global_direction):
    sign_mismatch = np.sign(client_update) != np.sign(global_direction)
    flip_score = np.sum(client_update**2 * sign_mismatch)
    return flip_score
```

### Step 3: Client Classification
- Sort clients by flip-score
- Punish top `c_max` and bottom `c_max` clients
- Reward remaining clients

### Step 4: Reputation Update
```python
def _update_reputation_scores(self, punished_clients, rewarded_clients):
    for client_id in punished_clients:
        self.reputation_scores[client_id] = (
            self.mu * self.reputation_scores[client_id] + self.punishment_weight
        )
    # Similar for rewarded clients...
```

### Step 5: Weighted Aggregation
```python
def _compute_aggregation_weights(self, client_ids):
    reputations = np.array([self.reputation_scores[cid] for cid in client_ids])
    exp_reputations = np.exp(reputations - np.max(reputations))
    weights = exp_reputations / np.sum(exp_reputations)
    return dict(zip(client_ids, weights))
```

## Analysis Features

### Client Behavior Analysis
```python
from src.strategies.flair_utils import analyze_client_behavior

analysis = analyze_client_behavior(
    strategy.flip_scores_history,
    strategy.reputation_history,
    strategy.client_rankings_history
)
```

### Visualization
```python
from src.strategies.flair_utils import plot_flair_metrics

plot_flair_metrics(
    strategy.flip_scores_history,
    strategy.reputation_history,
    save_path="outputs/flair_plots"
)
```

## Expected Behavior

### Honest Clients
- Low flip-scores (aligned with global direction)
- Positive reputation scores over time
- Higher aggregation weights

### Malicious Clients
- High flip-scores (misaligned updates)
- Negative reputation scores
- Lower aggregation weights
- Reduced influence on global model

## Integration with Existing Framework

The FLAIR strategy integrates seamlessly with the existing FedGreed framework:

1. **Inherits from `FedAvg`** - Compatible with Flower's strategy interface
2. **Uses existing model configs** - Works with CNN, MLP, ResNet18
3. **Supports all datasets** - CIFAR10, MNIST, Fashion-MNIST
4. **Compatible with attacks** - Label Flip, Sign Flip, Gaussian Noise
5. **Logging & W&B integration** - Full monitoring support

## Performance Considerations

- **Memory**: Stores flip-score and reputation history for analysis
- **Computation**: O(n log n) sorting for client ranking per round
- **Storage**: Saves detailed metrics and analysis results

## Hyperparameter Guidelines

- **`c_max`**: Start with 10-20% of total clients
- **`mu`**: Use 0.8-0.95 for good memory retention
- **`punishment_weight`**: Negative values (-1.0 to -2.0)
- **`reward_weight`**: Positive values (0.5 to 1.0)

## Testing

The implementation includes comprehensive testing via the example script:
- Mock client simulation
- Malicious behavior injection
- Reputation score validation
- Analysis pipeline verification

Run the example to verify the implementation works correctly in your environment.
