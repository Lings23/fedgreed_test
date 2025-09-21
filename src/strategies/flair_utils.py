"""
Utility functions for FLAIR (Federated Learning Adversary Identification and Reputation) strategy.

This module provides helper functions for:
- Parameter conversion and manipulation
- Flip-score computation
- Reputation score management
- Analysis and visualization utilities
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
import json
from pathlib import Path


def flatten_parameters(params: List[np.ndarray]) -> np.ndarray:
    """
    Flatten a list of parameter arrays into a single vector.
    
    Args:
        params: List of numpy arrays representing model parameters
        
    Returns:
        Flattened parameter vector
    """
    return np.concatenate([param.flatten() for param in params])


def unflatten_parameters(flat_params: np.ndarray, shapes: List[Tuple]) -> List[np.ndarray]:
    """
    Unflatten a parameter vector back to original shapes.
    
    Args:
        flat_params: Flattened parameter vector
        shapes: List of original parameter shapes
        
    Returns:
        List of parameter arrays with original shapes
    """
    params = []
    start_idx = 0
    
    for shape in shapes:
        param_size = np.prod(shape)
        param = flat_params[start_idx:start_idx + param_size].reshape(shape)
        params.append(param)
        start_idx += param_size
    
    return params


def compute_parameter_difference(params1: List[np.ndarray], params2: List[np.ndarray]) -> List[np.ndarray]:
    """
    Compute element-wise difference between two parameter sets.
    
    Args:
        params1: First parameter set
        params2: Second parameter set
        
    Returns:
        Parameter difference (params1 - params2)
    """
    if len(params1) != len(params2):
        raise ValueError("Parameter sets must have the same length")
    
    return [p1 - p2 for p1, p2 in zip(params1, params2)]


def compute_flip_score_detailed(client_update: np.ndarray, global_direction: np.ndarray) -> Dict:
    """
    Compute detailed flip-score analysis for a client's update.
    
    Args:
        client_update: Flattened client parameter update vector
        global_direction: Flattened global direction vector
        
    Returns:
        Dictionary containing flip-score and additional analysis
    """
    if len(client_update) != len(global_direction):
        raise ValueError("Client update and global direction must have same length")
    
    # Compute sign mismatch indicator
    sign_mismatch = np.sign(client_update) != np.sign(global_direction)
    
    # Compute flip-score components
    squared_updates = client_update**2
    flip_contributions = squared_updates * sign_mismatch
    
    # Total flip-score
    flip_score = np.sum(flip_contributions)
    
    # Additional analysis
    total_parameters = len(client_update)
    mismatched_parameters = np.sum(sign_mismatch)
    mismatch_ratio = mismatched_parameters / total_parameters
    
    # Average contribution per mismatched parameter
    avg_flip_contribution = np.mean(flip_contributions[sign_mismatch]) if mismatched_parameters > 0 else 0.0
    
    return {
        "flip_score": float(flip_score),
        "total_parameters": total_parameters,
        "mismatched_parameters": int(mismatched_parameters),
        "mismatch_ratio": float(mismatch_ratio),
        "avg_flip_contribution": float(avg_flip_contribution),
        "max_flip_contribution": float(np.max(flip_contributions)),
        "update_magnitude": float(np.linalg.norm(client_update)),
        "direction_alignment": float(np.dot(client_update, global_direction) / 
                                   (np.linalg.norm(client_update) * np.linalg.norm(global_direction) + 1e-8))
    }


def update_reputation_batch(
    reputation_scores: Dict[str, float],
    punished_clients: List[str],
    rewarded_clients: List[str],
    mu: float = 0.9,
    punishment_weight: float = -1.0,
    reward_weight: float = 1.0
) -> Dict[str, float]:
    """
    Update reputation scores for a batch of clients.
    
    Args:
        reputation_scores: Current reputation scores
        punished_clients: List of client IDs to punish
        rewarded_clients: List of client IDs to reward
        mu: Decay factor for reputation scores
        punishment_weight: Weight for punished clients
        reward_weight: Weight for rewarded clients
        
    Returns:
        Updated reputation scores
    """
    updated_scores = reputation_scores.copy()
    
    # Update punished clients
    for client_id in punished_clients:
        current_score = updated_scores.get(client_id, 0.0)
        updated_scores[client_id] = mu * current_score + punishment_weight
    
    # Update rewarded clients
    for client_id in rewarded_clients:
        current_score = updated_scores.get(client_id, 0.0)
        updated_scores[client_id] = mu * current_score + reward_weight
    
    return updated_scores


def compute_softmax_weights(scores: Dict[str, float], temperature: float = 1.0) -> Dict[str, float]:
    """
    Compute softmax weights from reputation scores.
    
    Args:
        scores: Dictionary of client scores
        temperature: Temperature parameter for softmax (higher = more uniform)
        
    Returns:
        Dictionary of softmax weights
    """
    if not scores:
        return {}
    
    client_ids = list(scores.keys())
    score_values = np.array([scores[cid] for cid in client_ids])
    
    # Apply temperature scaling
    scaled_scores = score_values / temperature
    
    # Compute softmax with numerical stability
    exp_scores = np.exp(scaled_scores - np.max(scaled_scores))
    weights = exp_scores / np.sum(exp_scores)
    
    return {client_id: float(weight) for client_id, weight in zip(client_ids, weights)}


def analyze_client_behavior(
    flip_scores_history: List[Dict[str, float]],
    reputation_history: List[Dict[str, float]],
    client_rankings_history: List[Dict]
) -> Dict:
    """
    Analyze client behavior patterns over time.
    
    Args:
        flip_scores_history: History of flip-scores per round
        reputation_history: History of reputation scores per round
        client_rankings_history: History of client rankings per round
        
    Returns:
        Analysis results dictionary
    """
    if not flip_scores_history or not reputation_history:
        return {"error": "Insufficient data for analysis"}
    
    # Get all unique client IDs
    all_clients = set()
    for round_scores in flip_scores_history:
        all_clients.update(round_scores.keys())
    
    analysis = {
        "total_clients": len(all_clients),
        "total_rounds": len(flip_scores_history),
        "client_statistics": {}
    }
    
    # Analyze each client
    for client_id in all_clients:
        client_flip_scores = []
        client_reputations = []
        times_punished = 0
        times_rewarded = 0
        
        # Collect data across rounds
        for i, round_scores in enumerate(flip_scores_history):
            if client_id in round_scores:
                client_flip_scores.append(round_scores[client_id])
            
            if i < len(reputation_history) and client_id in reputation_history[i]:
                client_reputations.append(reputation_history[i][client_id])
        
        # Count punishment/reward history
        for round_data in client_rankings_history:
            if client_id in round_data.get("punished", []):
                times_punished += 1
            elif client_id in round_data.get("rewarded", []):
                times_rewarded += 1
        
        # Compute statistics
        client_stats = {
            "avg_flip_score": float(np.mean(client_flip_scores)) if client_flip_scores else 0.0,
            "std_flip_score": float(np.std(client_flip_scores)) if client_flip_scores else 0.0,
            "final_reputation": client_reputations[-1] if client_reputations else 0.0,
            "avg_reputation": float(np.mean(client_reputations)) if client_reputations else 0.0,
            "times_punished": times_punished,
            "times_rewarded": times_rewarded,
            "participation_rounds": len(client_flip_scores),
            "punishment_ratio": times_punished / len(flip_scores_history) if flip_scores_history else 0.0
        }
        
        analysis["client_statistics"][client_id] = client_stats
    
    return analysis


def save_flair_analysis(
    analysis_data: Dict,
    flip_scores_history: List[Dict[str, float]],
    reputation_history: List[Dict[str, float]],
    client_rankings_history: List[Dict],
    save_path: Path
) -> None:
    """
    Save FLAIR analysis results to files.
    
    Args:
        analysis_data: Client behavior analysis results
        flip_scores_history: History of flip-scores
        reputation_history: History of reputation scores
        client_rankings_history: History of client rankings
        save_path: Directory to save results
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Save analysis results
    with open(save_path / "flair_analysis.json", "w") as f:
        json.dump(analysis_data, f, indent=2)
    
    # Save raw history data
    history_data = {
        "flip_scores_history": flip_scores_history,
        "reputation_history": reputation_history,
        "client_rankings_history": client_rankings_history
    }
    
    with open(save_path / "flair_history.json", "w") as f:
        json.dump(history_data, f, indent=2)


def plot_flair_metrics(
    flip_scores_history: List[Dict[str, float]],
    reputation_history: List[Dict[str, float]],
    save_path: Optional[Path] = None
) -> None:
    """
    Create visualization plots for FLAIR metrics.
    
    Args:
        flip_scores_history: History of flip-scores per round
        reputation_history: History of reputation scores per round
        save_path: Optional path to save plots
    """
    if not flip_scores_history or not reputation_history:
        print("Insufficient data for plotting")
        return
    
    # Get all unique client IDs
    all_clients = set()
    for round_scores in flip_scores_history:
        all_clients.update(round_scores.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Flip-scores over time
    ax1 = axes[0, 0]
    rounds = range(1, len(flip_scores_history) + 1)
    
    for client_id in sorted(all_clients):
        client_scores = []
        for round_scores in flip_scores_history:
            client_scores.append(round_scores.get(client_id, np.nan))
        ax1.plot(rounds, client_scores, marker='o', label=client_id, alpha=0.7)
    
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Flip-Score")
    ax1.set_title("Client Flip-Scores Over Time")
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Reputation scores over time
    ax2 = axes[0, 1]
    
    for client_id in sorted(all_clients):
        client_reps = []
        for round_reps in reputation_history:
            client_reps.append(round_reps.get(client_id, np.nan))
        ax2.plot(rounds[:len(client_reps)], client_reps, marker='s', label=client_id, alpha=0.7)
    
    ax2.set_xlabel("Round")
    ax2.set_ylabel("Reputation Score")
    ax2.set_title("Client Reputation Scores Over Time")
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Average flip-score per round
    ax3 = axes[1, 0]
    avg_flip_scores = [np.mean(list(round_scores.values())) for round_scores in flip_scores_history]
    ax3.plot(rounds, avg_flip_scores, marker='o', color='red', linewidth=2)
    ax3.set_xlabel("Round")
    ax3.set_ylabel("Average Flip-Score")
    ax3.set_title("Average Flip-Score Per Round")
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Reputation distribution (final round)
    ax4 = axes[1, 1]
    if reputation_history:
        final_reps = list(reputation_history[-1].values())
        ax4.hist(final_reps, bins=10, alpha=0.7, color='blue', edgecolor='black')
        ax4.set_xlabel("Reputation Score")
        ax4.set_ylabel("Number of Clients")
        ax4.set_title("Final Reputation Score Distribution")
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path / "flair_metrics.png", dpi=300, bbox_inches='tight')
        print(f"Plots saved to {save_path / 'flair_metrics.png'}")
    
    plt.show()


def validate_flair_parameters(c_max: int, mu: float, num_clients: int) -> bool:
    """
    Validate FLAIR hyperparameters.
    
    Args:
        c_max: Number of clients to punish from each end
        mu: Reputation decay factor
        num_clients: Total number of clients
        
    Returns:
        True if parameters are valid, False otherwise
    """
    if c_max < 0:
        print(f"Error: c_max must be non-negative, got {c_max}")
        return False
    
    if c_max * 2 >= num_clients:
        print(f"Warning: c_max * 2 ({c_max * 2}) >= num_clients ({num_clients})")
        print("This will punish most or all clients")
    
    if not (0 < mu < 1):
        print(f"Error: mu must be in (0, 1), got {mu}")
        return False
    
    return True
