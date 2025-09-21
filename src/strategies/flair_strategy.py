import json
import numpy as np
from logging import INFO, WARNING
from typing import Optional, Union, Dict, List, Tuple
import torch
import wandb
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.logger import log
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from src.models import set_weights
from src.settings import PROJECT_NAME, settings
from src.task import create_run_dir


class FLAIRStrategy(FedAvg):
    """
    FLAIR (Federated Learning Adversary Identification and Reputation) Strategy.
    
    This strategy implements the FLAIR defense mechanism that:
    1. Computes flip-scores for each client's model updates
    2. Identifies and punishes outlier clients (top and bottom c_max)
    3. Maintains reputation scores for all clients
    4. Aggregates updates using softmax-weighted reputation scores
    5. Tracks global update direction for flip-score calculation
    """

    def __init__(
        self,
        *args,
        c_max: int = 2,
        mu: float = 0.9,
        punishment_weight: float = -1.0,
        reward_weight: float = 1.0,
        **kwargs
    ):
        """
        Initialize FLAIR strategy.
        
        Args:
            c_max: Number of clients to punish from top and bottom of flip-score ranking
            mu: Decay factor for reputation scores (0 < mu < 1)
            punishment_weight: Weight applied to punished clients (negative)
            reward_weight: Weight applied to rewarded clients (positive)
        """
        model_config = kwargs.pop("model_config", None)
        self.model = model_config.model if model_config else None
        super().__init__(*args, **kwargs)

        # FLAIR hyperparameters
        self.c_max = c_max
        self.mu = mu
        self.punishment_weight = punishment_weight
        self.reward_weight = reward_weight

        # Initialize reputation scores and tracking variables
        self.reputation_scores: Dict[str, float] = {}
        self.global_direction: Optional[np.ndarray] = None
        self.previous_global_params: Optional[List[np.ndarray]] = None
        
        # Storage for analysis
        self.flip_scores_history: List[Dict[str, float]] = []
        self.reputation_history: List[Dict[str, float]] = []
        self.client_rankings_history: List[Dict] = []

        # Create a directory where to save results from this run
        self.save_path, self.run_dir = create_run_dir()
        
        # Initialize W&B if set
        if settings.general.use_wandb:
            self._init_wandb_project()

        # Keep track of best acc
        self.best_acc_so_far = 0.0

        # A dictionary to store results as they come
        self.results = {}

    def _init_wandb_project(self):
        """Initialize Weights & Biases project for logging."""
        if settings.attack.type is not None:
            match settings.attack.type:
                case "Label Flip":
                    name = (
                        f"{str(self.run_dir)}-{settings.model.name}-FLAIR-"
                        f"{settings.attack.type}"
                    )
                case "Sign Flip":
                    name = (
                        f"{str(self.run_dir)}-{settings.model.name}-FLAIR-"
                        f"{settings.attack.type}"
                    )
                case "Gaussian Noise":
                    name = (
                        f"{str(self.run_dir)}-{settings.model.name}-FLAIR-"
                        f"{settings.attack.type}: mean={settings.attack.mean}, std={settings.attack.std}"
                    )
                case _:
                    raise ValueError(f"Invalid attack type: {settings.attack.type}")
            wandb.init(project=PROJECT_NAME, name=name)
        else:
            wandb.init(
                project=PROJECT_NAME,
                name=f"{str(self.run_dir)}-{settings.model.name}-FLAIR-No attack",
            )

    def _flatten_parameters(self, params: List[np.ndarray]) -> np.ndarray:
        """Flatten list of parameter arrays into a single vector."""
        return np.concatenate([param.flatten() for param in params])

    def _compute_flip_score(self, client_update: np.ndarray, global_direction: np.ndarray) -> float:
        """
        Compute flip-score for a client's update.
        
        FS_i = sum_j (Δθ_i(j)^2 * 1[sign(Δθ_i(j)) ≠ sign(s_g(j))])
        
        Args:
            client_update: Flattened client parameter update vector
            global_direction: Flattened global direction vector
            
        Returns:
            Flip-score value
        """
        # Compute sign mismatch indicator
        sign_mismatch = np.sign(client_update) != np.sign(global_direction)
        
        # Compute flip-score: sum of squared updates where signs don't match
        flip_score = np.sum(client_update**2 * sign_mismatch)
        
        return float(flip_score)

    def _update_global_direction(self, new_global_params: List[np.ndarray]) -> None:
        """
        Update the global direction vector.
        
        s_g^(t+1) = sign(θ^global_(t+1) - θ^global_t)
        """
        if self.previous_global_params is not None:
            # Compute parameter difference
            param_diff = []
            for new_param, old_param in zip(new_global_params, self.previous_global_params):
                param_diff.append(new_param - old_param)
            
            # Flatten and compute sign
            flattened_diff = self._flatten_parameters(param_diff)
            self.global_direction = np.sign(flattened_diff)
        
        # Update previous parameters
        self.previous_global_params = [param.copy() for param in new_global_params]

    def _classify_clients(self, flip_scores: Dict[str, float]) -> Tuple[List[str], List[str]]:
        """
        Classify clients into punished and rewarded based on flip-scores.
        
        Args:
            flip_scores: Dictionary mapping client IDs to flip-scores
            
        Returns:
            Tuple of (punished_clients, rewarded_clients)
        """
        # Sort clients by flip-score
        sorted_clients = sorted(flip_scores.items(), key=lambda x: x[1])
        client_ids = [client_id for client_id, _ in sorted_clients]
        
        # Determine punishment boundaries
        n_clients = len(client_ids)
        c_max_actual = min(self.c_max, n_clients // 2)  # Ensure we don't punish more than half
        
        # Punish lowest c_max and highest c_max clients
        punished_clients = client_ids[:c_max_actual] + client_ids[-c_max_actual:]
        rewarded_clients = client_ids[c_max_actual:-c_max_actual] if c_max_actual > 0 else client_ids
        
        return punished_clients, rewarded_clients

    def _update_reputation_scores(self, punished_clients: List[str], rewarded_clients: List[str]) -> None:
        """
        Update reputation scores for all clients.
        
        RS_i^(t+1) = μ * RS_i^(t) + W_i^(t)
        """
        all_clients = punished_clients + rewarded_clients
        
        for client_id in all_clients:
            # Initialize reputation if new client
            if client_id not in self.reputation_scores:
                self.reputation_scores[client_id] = 0.0
            
            # Apply reputation update
            current_reputation = self.reputation_scores[client_id]
            
            if client_id in punished_clients:
                weight = self.punishment_weight
            else:
                weight = self.reward_weight
            
            self.reputation_scores[client_id] = self.mu * current_reputation + weight

    def _compute_aggregation_weights(self, client_ids: List[str]) -> Dict[str, float]:
        """
        Compute softmax-based aggregation weights from reputation scores.
        
        w_i = exp(RS_i) / sum_j exp(RS_j)
        """
        # Get reputation scores for participating clients
        reputations = np.array([self.reputation_scores.get(client_id, 0.0) for client_id in client_ids])
        
        # Apply softmax to convert to weights
        exp_reputations = np.exp(reputations - np.max(reputations))  # Numerical stability
        weights = exp_reputations / np.sum(exp_reputations)
        
        return {client_id: weight for client_id, weight in zip(client_ids, weights)}

    def _weighted_average(self, weights_results: List[Tuple[List[np.ndarray], int]], 
                         aggregation_weights: Dict[str, float], 
                         client_ids: List[str]) -> List[np.ndarray]:
        """
        Perform weighted average of client parameters using reputation-based weights.
        """
        if not weights_results:
            raise ValueError("No client results to aggregate")
        
        # Initialize aggregated parameters
        aggregated_params = []
        for i, (params, _) in enumerate(weights_results):
            if i == 0:
                # Initialize with zeros of the same shape and dtype as float64
                aggregated_params = [np.zeros_like(param, dtype=np.float64) for param in params]
            
            # Add weighted contribution from this client
            client_id = client_ids[i]
            weight = np.float64(aggregation_weights[client_id])
            
            for j, param in enumerate(params):
                # Ensure consistent dtype for the operation
                aggregated_params[j] += weight * param.astype(np.float64)
        
        # Convert back to original dtype
        for i, (params, _) in enumerate(weights_results):
            if i == 0:
                for j, param in enumerate(params):
                    aggregated_params[j] = aggregated_params[j].astype(param.dtype)
                break
        
        return aggregated_params

    def _store_results(self, tag: str, results_dict) -> None:
        """Store results in dictionary, then save as JSON."""
        # Update results dict
        if tag in self.results:
            self.results[tag].append(results_dict)
        else:
            self.results[tag] = [results_dict]

        # Save results to disk
        with open(f"{self.save_path}/results.json", "w", encoding="utf-8") as fp:
            json.dump(self.results, fp)

    def _update_best_acc(self, server_round: int, accuracy, parameters: Parameters) -> None:
        """
        Determines if a new best global model has been found. If so, the model checkpoint is saved to disk.
        """
        if accuracy > self.best_acc_so_far:
            self.best_acc_so_far = accuracy
            log(INFO, "💡 New best global model found: %f", accuracy)
            
            if self.model is not None:
                # Apply parameters to PyTorch model and save the state dict
                model = self.model
                set_weights(model, parameters_to_ndarrays(parameters))
                # Save the PyTorch model
                file_name = f"model_state_acc_{accuracy}_round_{server_round}.pth"
                torch.save(model.state_dict(), self.save_path / file_name)

    def _store_results_and_log(self, server_round: int, tag: str, results_dict) -> None:
        """A helper method that stores results and logs them to W&B if enabled."""
        # Store results
        self._store_results(tag=tag, results_dict={"round": server_round, **results_dict})

        if settings.general.use_wandb:
            # Log centralized loss and metrics to W&B
            wandb.log(results_dict, step=server_round)

    def evaluate(self, server_round: int, parameters: Parameters):
        """Run centralized evaluation if callback was passed to strategy init."""
        loss, metrics = super().evaluate(server_round, parameters)

        if loss is not None and metrics is not None:
            # Save model if new best central accuracy is found
            if "centralized_accuracy" in metrics:
                self._update_best_acc(server_round, metrics["centralized_accuracy"], parameters)

            # Store and log
            self._store_results_and_log(
                server_round=server_round,
                tag="centralized_evaluate",
                results_dict={"centralized_loss": loss, **metrics},
            )
        
        return loss, metrics

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Aggregate fit results using FLAIR algorithm.
        
        This method implements the core FLAIR algorithm:
        1. Extract client updates
        2. Compute flip-scores
        3. Classify clients (punish/reward)
        4. Update reputation scores
        5. Aggregate using reputation-weighted average
        6. Update global direction
        """
        if not results:
            return None, {}
        
        # Do not aggregate if there are failures and failures are not accepted
        if not self.accept_failures and failures:
            return None, {}

        log(INFO, f"🔍 FLAIR aggregation for round {server_round} with {len(results)} clients")

        # Extract client parameters and create client IDs
        weights_results = []
        client_ids = []
        
        for i, (client_proxy, fit_res) in enumerate(results):
            client_params = parameters_to_ndarrays(fit_res.parameters)
            weights_results.append((client_params, fit_res.num_examples))
            client_ids.append(f"client_{i}")  # Simple client ID generation

        # Step 1: Compute client updates (if we have previous global parameters)
        current_flip_scores = {}
        
        if self.global_direction is not None and self.previous_global_params is not None:
            log(INFO, "📊 Computing flip-scores for client updates")
            
            for i, (client_params, _) in enumerate(weights_results):
                client_id = client_ids[i]
                
                # Compute client update: Δθ_i = θ_i^local - θ^global
                client_update = []
                for client_param, global_param in zip(client_params, self.previous_global_params):
                    client_update.append(client_param - global_param)
                
                # Flatten update and compute flip-score
                flattened_update = self._flatten_parameters(client_update)
                flip_score = self._compute_flip_score(flattened_update, self.global_direction)
                current_flip_scores[client_id] = flip_score
            
            # Step 2: Classify clients based on flip-scores
            punished_clients, rewarded_clients = self._classify_clients(current_flip_scores)
            
            log(INFO, f"👎 Punished clients ({len(punished_clients)}): {punished_clients}")
            log(INFO, f"👍 Rewarded clients ({len(rewarded_clients)}): {rewarded_clients}")
            
            # Step 3: Update reputation scores
            self._update_reputation_scores(punished_clients, rewarded_clients)
            
            # Store analysis data
            self.flip_scores_history.append(current_flip_scores.copy())
            self.reputation_history.append(self.reputation_scores.copy())
            self.client_rankings_history.append({
                "round": server_round,
                "punished": punished_clients,
                "rewarded": rewarded_clients,
                "flip_scores": current_flip_scores.copy()
            })
            
        else:
            log(INFO, "🏁 First round: initializing reputation scores")
            # First round: initialize all reputation scores to 0
            for client_id in client_ids:
                if client_id not in self.reputation_scores:
                    self.reputation_scores[client_id] = 0.0

        # Step 4: Compute aggregation weights from reputation scores
        aggregation_weights = self._compute_aggregation_weights(client_ids)
        
        log(INFO, f"⚖️  Aggregation weights: {aggregation_weights}")

        # Step 5: Perform weighted aggregation
        aggregated_params = self._weighted_average(weights_results, aggregation_weights, client_ids)
        
        # Step 6: Update global direction for next round
        self._update_global_direction(aggregated_params)

        # Convert back to Parameters object
        parameters_aggregated = ndarrays_to_parameters(aggregated_params)

        # Log FLAIR-specific metrics
        flair_metrics = {
            "avg_flip_score": np.mean(list(current_flip_scores.values())) if current_flip_scores else 0.0,
            "max_flip_score": np.max(list(current_flip_scores.values())) if current_flip_scores else 0.0,
            "min_flip_score": np.min(list(current_flip_scores.values())) if current_flip_scores else 0.0,
            "avg_reputation": np.mean(list(self.reputation_scores.values())),
            "max_reputation": np.max(list(self.reputation_scores.values())),
            "min_reputation": np.min(list(self.reputation_scores.values())),
            "num_punished": len(punished_clients) if 'punished_clients' in locals() else 0,
            "num_rewarded": len(rewarded_clients) if 'rewarded_clients' in locals() else len(client_ids),
        }

        # Store and log FLAIR metrics
        self._store_results_and_log(
            server_round=server_round,
            tag="flair_metrics",
            results_dict=flair_metrics
        )

        # Aggregate custom metrics if aggregation fn was provided
        metrics_aggregated = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:  # Only log this warning once
            log(WARNING, "No fit_metrics_aggregation_fn provided")

        return parameters_aggregated, metrics_aggregated
