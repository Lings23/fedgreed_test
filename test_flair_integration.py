#!/usr/bin/env python3
"""
Test script to verify FLAIR integration with the standard FedGreed workflow.

This script tests:
1. Data partitioning with partition_dataset.py
2. FLAIR strategy execution with run_simulation.py
3. Configuration validation

Usage:
    python test_flair_integration.py
"""

import os
import sys
import subprocess
from pathlib import Path

def test_flair_integration():
    """Test FLAIR integration with the standard workflow."""
    print("🧪 Testing FLAIR Integration with Standard Workflow")
    print("=" * 60)
    
    # Set environment variable to use FLAIR config
    os.environ['config_file_name'] = 'config_flair'
    
    try:
        # Step 1: Test configuration loading
        print("📋 Step 1: Testing configuration loading...")
        sys.path.append(str(Path(__file__).parent / "src"))
        from src.settings import settings
        
        print(f"✅ Configuration loaded successfully")
        print(f"   - Strategy: {settings.server.strategy}")
        print(f"   - c_max: {settings.server.c_max}")
        print(f"   - mu: {settings.server.mu}")
        print(f"   - Clients: {settings.client.num_clients}")
        print(f"   - Rounds: {settings.server.num_rounds}")
        print()
        
        # Step 2: Test data partitioning
        print("📊 Step 2: Testing data partitioning...")
        partition_cmd = [
            sys.executable, "-m", "scripts.partition_dataset",
            "CIFAR10",
            "--num_clients", str(settings.client.num_clients),
            "--type", "heterogeneous",
            "--alpha", "0.5"
        ]
        
        result = subprocess.run(partition_cmd, capture_output=True, text=True, cwd=Path(__file__).parent)
        
        if result.returncode == 0:
            print("✅ Data partitioning completed successfully")
        else:
            print(f"❌ Data partitioning failed: {result.stderr}")
            return False
        
        # Step 3: Test FLAIR strategy import
        print("🔧 Step 3: Testing FLAIR strategy import...")
        try:
            from src.strategies.flair_strategy import FLAIRStrategy
            from src.server_app import get_server_fn
            print("✅ FLAIR strategy imported successfully")
        except ImportError as e:
            print(f"❌ Failed to import FLAIR strategy: {e}")
            return False
        
        # Step 4: Test server app creation with FLAIR
        print("🖥️  Step 4: Testing server app creation...")
        try:
            server_app = get_server_fn()
            print("✅ Server app created successfully with FLAIR strategy")
        except Exception as e:
            print(f"❌ Failed to create server app: {e}")
            return False
        
        # Step 5: Test client app creation
        print("👥 Step 5: Testing client app creation...")
        try:
            from src.client_app import get_client_fn
            import random
            random.seed(settings.general.random_seed)
            malicious_ids = random.sample(range(settings.client.num_clients), settings.attack.num_malicious_clients)
            client_app = get_client_fn(malicious_ids)
            print(f"✅ Client app created successfully with malicious clients: {malicious_ids}")
        except Exception as e:
            print(f"❌ Failed to create client app: {e}")
            return False
        
        print()
        print("🎉 All integration tests passed!")
        print()
        print("📝 To run FLAIR with the standard workflow:")
        print("   1. Partition data: python -m scripts.partition_dataset CIFAR10 --num_clients 10 --type heterogeneous")
        print("   2. Set config: export config_file_name=config_flair")
        print("   3. Run simulation: python -m scripts.run_simulation")
        print()
        print("🔍 FLAIR-specific features:")
        print("   - Flip-score calculation based on update directions")
        print("   - Reputation-based client ranking and punishment/reward")
        print("   - Softmax-weighted aggregation using reputation scores")
        print("   - Detailed logging and analysis capabilities")
        
        return True
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_quick_simulation():
    """Run a quick FLAIR simulation to verify everything works."""
    print("\n🚀 Running Quick FLAIR Simulation")
    print("=" * 40)
    
    # Set environment variable
    os.environ['config_file_name'] = 'config_flair'
    
    try:
        # Import and run simulation
        from scripts.run_simulation import simulate
        
        print("Starting FLAIR simulation with 3 rounds...")
        
        # Temporarily modify settings for quick test
        sys.path.append(str(Path(__file__).parent / "src"))
        from src.settings import settings
        original_rounds = settings.server.num_rounds
        settings.server.num_rounds = 3  # Quick test with 3 rounds
        
        simulate()
        
        # Restore original settings
        settings.server.num_rounds = original_rounds
        
        print("✅ FLAIR simulation completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Simulation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🎯 FLAIR Integration Test Suite")
    print("Testing FLAIR strategy integration with FedGreed framework")
    print()
    
    # Run integration tests
    integration_success = test_flair_integration()
    
    if integration_success:
        # Ask user if they want to run a quick simulation
        try:
            response = input("\n🤔 Would you like to run a quick FLAIR simulation? (y/n): ").lower().strip()
            if response in ['y', 'yes']:
                run_quick_simulation()
        except KeyboardInterrupt:
            print("\n👋 Test interrupted by user")
    
    print("\n✨ Test suite completed!")
