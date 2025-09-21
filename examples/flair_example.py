"""
Example script demonstrating how to use the FLAIR strategy with Flower.

This script shows:
1. How to initialize and run FLAIR strategy
2. How to analyze FLAIR results
3. How to visualize client behavior and reputation scores

Run this example with:
    python examples/flair_example.py
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg

from strategies.flair_strategy import FLAIRStrategy
from strategies.flair_utils import (
    analyze_client_behavior,
    plot_flair_metrics,
    save_flair_analysis,
    validate_flair_parameters
)


class MockModelConfig:
    """Mock model configuration for testing."""
    def __init__(self):
        # Simple 2-layer neural network for demonstration
        self.model = torch.nn.Sequential(
            torch.nn.Linear(10, 5),
            torch.nn.ReLU(),
            torch.nn.Linear(5, 1)
        )


class MockFitRes:
    """Mock FitRes for testing."""
    def __init__(self, parameters, num_examples=100, metrics=None):
        self.parameters = parameters
        self.num_examples = num_examples
        self.metrics = metrics or {}


class MockClientProxy:
    """Mock ClientProxy for testing."""
    def __init__(self, cid):
        self.cid = cid


def create_mock_client_updates(num_clients: int, model_params: list, add_noise: bool = False):
    """Create mock client updates for testing."""
    results = []
    
    for i in range(num_clients):
        # Create slightly modified parameters
        client_params = []
        for param in model_params:
            if add_noise and i < 2:  # Make first 2 clients malicious
                # Add significant noise to simulate malicious behavior
                noise = torch.randn_like(param) * 0.5
                client_param = param + noise
            else:
                # Add small random updates for honest clients
                noise = torch.randn_like(param) * 0.01
                client_param = param + noise
            
            client_params.append(client_param.numpy())
        
        # Convert to Parameters object
        parameters = ndarrays_to_parameters(client_params)
        fit_res = MockFitRes(parameters, num_examples=100)
        client_proxy = MockClientProxy(f"client_{i}")
        
        results.append((client_proxy, fit_res))
    
    return results


def run_flair_simulation():
    """Run a simple FLAIR simulation with mock data."""
    print("🚀 Starting FLAIR Strategy Simulation")
    print("=" * 50)
    
    # Configuration
    num_clients = 8
    num_rounds = 5
    c_max = 2
    mu = 0.9
    
    # Validate parameters
    if not validate_flair_parameters(c_max, mu, num_clients):
        return
    
    # Initialize model and strategy
    model_config = MockModelConfig()
    initial_params = [param.numpy() for param in model_config.model.parameters()]
    
    strategy = FLAIRStrategy(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        initial_parameters=ndarrays_to_parameters(initial_params),
        model_config=model_config,
        c_max=c_max,
        mu=mu,
        punishment_weight=-1.0,
        reward_weight=1.0
    )
    
    print(f"📊 Configuration:")
    print(f"   - Clients: {num_clients}")
    print(f"   - Rounds: {num_rounds}")
    print(f"   - c_max: {c_max}")
    print(f"   - mu: {mu}")
    print()
    
    # Simulate federated learning rounds
    current_params = initial_params
    
    for round_num in range(1, num_rounds + 1):
        print(f"🔄 Round {round_num}")
        print("-" * 30)
        
        # Create mock client results
        # Add malicious behavior starting from round 2
        add_malicious = round_num >= 2
        results = create_mock_client_updates(num_clients, 
                                           [torch.tensor(p) for p in current_params],
                                           add_noise=add_malicious)
        
        # Aggregate using FLAIR
        aggregated_params, metrics = strategy.aggregate_fit(
            server_round=round_num,
            results=results,
            failures=[]
        )
        
        if aggregated_params is not None:
            current_params = parameters_to_ndarrays(aggregated_params)
            
            # Print round summary
            print(f"✅ Round {round_num} completed")
            if hasattr(strategy, 'reputation_scores'):
                print("📈 Current reputation scores:")
                for client_id, score in strategy.reputation_scores.items():
                    print(f"   {client_id}: {score:.3f}")
            print()
        else:
            print(f"❌ Round {round_num} failed - no aggregated parameters")
            break
    
    return strategy


def analyze_results(strategy: FLAIRStrategy):
    """Analyze and visualize FLAIR results."""
    print("📊 Analyzing FLAIR Results")
    print("=" * 50)
    
    if not strategy.flip_scores_history:
        print("⚠️  No flip-score history available for analysis")
        return
    
    # Perform client behavior analysis
    analysis = analyze_client_behavior(
        strategy.flip_scores_history,
        strategy.reputation_history,
        strategy.client_rankings_history
    )
    
    print(f"📋 Analysis Summary:")
    print(f"   - Total clients: {analysis['total_clients']}")
    print(f"   - Total rounds: {analysis['total_rounds']}")
    print()
    
    print("👥 Client Statistics:")
    for client_id, stats in analysis['client_statistics'].items():
        print(f"   {client_id}:")
        print(f"      Avg flip-score: {stats['avg_flip_score']:.4f}")
        print(f"      Final reputation: {stats['final_reputation']:.3f}")
        print(f"      Times punished: {stats['times_punished']}")
        print(f"      Times rewarded: {stats['times_rewarded']}")
        print(f"      Punishment ratio: {stats['punishment_ratio']:.2f}")
        print()
    
    # Save analysis results
    save_path = Path("outputs") / "flair_analysis"
    save_flair_analysis(
        analysis,
        strategy.flip_scores_history,
        strategy.reputation_history,
        strategy.client_rankings_history,
        save_path
    )
    
    print(f"💾 Analysis results saved to: {save_path}")
    
    # Create visualization plots
    try:
        plot_flair_metrics(
            strategy.flip_scores_history,
            strategy.reputation_history,
            save_path
        )
        print("📈 Visualization plots created")
    except Exception as e:
        print(f"⚠️  Could not create plots: {e}")


def main():
    """Main function to run the FLAIR example."""
    print("🎯 FLAIR Strategy Example")
    print("This example demonstrates the FLAIR defense mechanism")
    print("for federated learning with malicious clients.")
    print()
    
    try:
        # Run simulation
        strategy = run_flair_simulation()
        
        if strategy is None:
            print("❌ Simulation failed")
            return
        
        print("✅ Simulation completed successfully!")
        print()
        
        # Analyze results
        analyze_results(strategy)
        
        print("🎉 FLAIR example completed!")
        print()
        print("Key observations:")
        print("- Clients with high flip-scores are punished (negative reputation)")
        print("- Clients with low flip-scores are rewarded (positive reputation)")
        print("- Reputation scores influence aggregation weights via softmax")
        print("- Malicious clients should have lower final reputation scores")
        
    except Exception as e:
        print(f"❌ Error running FLAIR example: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
