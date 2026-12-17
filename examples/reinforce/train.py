
from __future__ import annotations

import random
import numpy as np
import torch
import copy

from tsp.env import TSPEnv

from .config import ReinforceConfig
from .policy import SoftmaxPolicy, MLPSoftmaxPolicy
from .trajectory import EpisodeTrajectory
from .reinforce import (
    reinforce_update,
    reinforce_baseline_update,
)

from .value_function import (
    LinearValueFunction,
    MLPValueFunction,
)
from .returns import calculate_returns
from .evaluate import evaluate_policy


def train_reinforce(
    env: TSPEnv,
    config: ReinforceConfig,
    start_city: int,
    policy_type: str = "linear",
    algorithm: str = "reinforce",
):
    """Train a selected policy architecture using REINFORCE."""
    if algorithm not in {"reinforce", "reinforce-baseline"}:
        raise ValueError(
            "algorithm must be 'reinforce' or 'reinforce-baseline'."
        )
    if policy_type not in {"linear", "mlp"}:
        raise ValueError(
            "policy_type must be either 'linear' or 'mlp'."
        )

    if not 0 <= start_city < env.instance.num_cities:
        raise ValueError("start_city is outside the valid range.")
    
    # Seed training-side randomness before creating the policy.
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    num_cities = env.instance.num_cities
    if env.instance.width is None or env.instance.height is None:
        raise ValueError(
            "Grid-based reward normalization requires width and height."
        )
    
    reward_scale = float(
        np.hypot(env.instance.width, env.instance.height)
    )
    
    if not np.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("Invalid reward normalization scale.")

    # Select the policy architecture without changing the training loop.
    if policy_type == "linear":
        policy = SoftmaxPolicy(num_cities)
        
    else:
            # Extract original pickup-node coordinates from the TSP instance.
            pickup_node_locations = np.asarray(
                [
                    city["pickup"]["location"]
                    for city in env.instance.cities
                ],
                dtype=np.float32,
            )
    
            if pickup_node_locations.shape != (num_cities, 2):
                raise ValueError(
                    "Pickup-node locations must have shape (num_cities, 2)."
                )
    
            policy = MLPSoftmaxPolicy(
                num_cities=num_cities,
                pickup_node_locations=pickup_node_locations,
                start_city=start_city,
                hidden_sizes=(128, 64),
                grid_width=env.instance.width,
                grid_height=env.instance.height,
            )    
    # TEMPORARY DIAGNOSTIC: save initial policy parameters
    initial_policy_state = copy.deepcopy(policy.state_dict())
    # ============================================================
    # INITIALIZE VALUE FUNCTION ONLY FOR REINFORCE WITH BASELINE
    # ============================================================
    
    value_function = None
    
    if algorithm == "reinforce-baseline":
    
        if policy_type == "linear":
            value_function = LinearValueFunction(
                num_features=policy.num_features
            )
    
        else:
            value_function = MLPValueFunction(
                num_features=policy.num_features,
                hidden_sizes=(128, 64),
            )
    # Save initial value-function parameters before training.
    initial_value_state = (
        copy.deepcopy(value_function.state_dict())
        if value_function is not None
        else None
    )
    # ============================================================
    # END VALUE FUNCTION INITIALIZATION
    # ============================================================

    # END TEMPORARY DIAGNOSTIC  
    
    history: list[dict[str, int | float]] = []

    # Stores evaluation results at periodic training checkpoints.
    evaluation_history: list[dict[str, int | float]] = []
    
    print("\n========== TRAINING CONFIG DEBUG ==========")
    print(f"num_episodes : {config.num_episodes}")
    print(f"log_interval : {config.log_interval}")
    print(f"learning_rate: {config.learning_rate}")
    print(f"value_learning_rate: {config.value_learning_rate}")
    print(f"algorithm    : {algorithm}")
    print(f"seed         : {config.seed}")
    print("===========================================\n", flush=True)
    
    for episode in range(1, config.num_episodes + 1):
    
        observation, info = env.reset(start_city=start_city)
        trajectory = EpisodeTrajectory()
        terminated = False
        # ============================================================
        # DIAGNOSTIC: POLICY ENTROPY DURING EPISODE GENERATION
        # ============================================================
        
        episode_entropies = []

        while not terminated:
            available_actions = info["available_actions"]
            # ============================================================
            # DIAGNOSTIC: MEASURE ENTROPY BEFORE SAMPLING THE ACTION
            # ============================================================
            
            distribution = policy.get_distribution(
                observation,
                available_actions,
            )
            
            # Exclude forced decisions (only one legal action).
            if len(available_actions) > 1:
                episode_entropies.append(
                    float(distribution.entropy().item())
                )
            
            intended_action = int(distribution.sample().item())

            next_observation, reward, terminated, truncated, info = (
                env.step(intended_action)
            )

            if truncated:
                raise RuntimeError(
                    "The TSP episode was truncated unexpectedly; "
                    "REINFORCE requires a complete episode here."
                )

            trajectory.add_step(
                observation,
                available_actions,
                intended_action,
                reward,
            )

            observation = next_observation

        # Preserve original rewards for reporting and evaluation.
        original_rewards = list(trajectory.rewards)
        
        # Normalize rewards only for policy-gradient training.
        trajectory.rewards = [
            reward / reward_scale
            for reward in original_rewards
        ]

        # ============================================================
        # SELECT THE POLICY UPDATE ALGORITHM
        # ============================================================
        
        if algorithm == "reinforce":
        
            diagnostics = reinforce_update(
                policy=policy,
                trajectory=trajectory,
                step_size=config.learning_rate,
                gamma=config.gamma,
            )
        
        else:
        
            diagnostics = reinforce_baseline_update(
                policy=policy,
                value_function=value_function,
                trajectory=trajectory,
                policy_step_size=config.learning_rate,
                value_step_size=config.value_learning_rate,
                gamma=config.gamma,
            )
        
        # ============================================================
        # END ALGORITHM SELECTION
        # ============================================================

       
        # ============================================================
        # EPISODE RETURN AND COST STATISTICS
        # ============================================================
        
        # Original, unnormalized returns for reporting.
        original_returns = calculate_returns(
            original_rewards,
            config.gamma,
        )
        
        # Normalized returns used for training diagnostics.
        normalized_returns = calculate_returns(
            trajectory.rewards,
            config.gamma,
        )
        
        if not original_returns:
            raise RuntimeError("Training produced an empty episode.")
        
        episode_return = float(original_returns[0])
        normalized_episode_return = float(normalized_returns[0])
        
        mean_entropy = (
            float(np.mean(episode_entropies))
            if episode_entropies
            else 0.0
        )
        
        # Original environment cost.
        total_cost = float(info["total_cost"])
        
        # Sum of normalized step rewards used for policy training.
        total_reward = float(sum(trajectory.rewards))

        episode_record: dict[str, int | float] = {
            "episode": episode,
            "total_reward": total_reward,
            "total_cost": total_cost,
            "mean_gradient_norm": diagnostics["mean_gradient_norm"],
            "num_updates": diagnostics["num_updates"],
        
            # Episodic objective
            "episode_return": episode_return,
        
            # Diagnostic measurement
            "policy_entropy": mean_entropy,
        }
        
        if algorithm == "reinforce-baseline":
            episode_record["mean_value_gradient_norm"] = (
                diagnostics["mean_value_gradient_norm"]
            )
            episode_record["mean_absolute_advantage"] = (
                diagnostics["mean_absolute_advantage"]
            )
            episode_record["mean_value_mse_before"] = (
                diagnostics["mean_value_mse_before"]
            )
            episode_record["mean_value_mse_after"] = (
                diagnostics["mean_value_mse_after"]
            )
            episode_record["value_mse_reduction"] = (
                diagnostics["value_mse_reduction"]
            )
         
        history.append(episode_record)

        # ============================================================
        # PERIODIC POLICY EVALUATION
        # ============================================================
        
        should_evaluate = (
            episode % config.log_interval == 0
            or episode == config.num_episodes
        )
        
        if should_evaluate:
        
            # Use a separate environment so evaluation does not consume
            # the training environment's random transition sequence.
            eval_env = TSPEnv(
                env.instance,
                seed=config.seed + 1,
            )
        
            # Preserve training's PyTorch random-number sequence.
            training_rng_state = torch.random.get_rng_state()
        
            try:
                evaluation = evaluate_policy(
                    env=eval_env,
                    policy=policy,
                    start_city=start_city,
                    num_episodes=config.eval_episodes,
                    seed=config.seed + 1,
                    gamma=config.gamma,
                )
            finally:
                torch.random.set_rng_state(training_rng_state)
        
            evaluation_record: dict[str, int | float] = {
                "episode": episode,
                "mean_cost": float(evaluation["mean_cost"]),
                "std_cost": float(evaluation["std_cost"]),
                "mean_return": float(evaluation["mean_return"]),
            }
        
            evaluation_history.append(evaluation_record)
        
            print(
                f"\nEvaluation | "
                f"Episode: {episode:4d}/{config.num_episodes} | "
                f"Mean cost: {evaluation_record['mean_cost']:.4f} | "
                f"Std cost: {evaluation_record['std_cost']:.4f} | "
                f"Mean return: {evaluation_record['mean_return']:.4f}",
                flush=True,
            )
        
        # ============================================================
        # END PERIODIC POLICY EVALUATION
        # ============================================================
        
        should_log = (
            episode % config.log_interval == 0
            or episode == 1
            or episode == config.num_episodes
        )
        
        if should_log:
            print(
                f"Algorithm: {algorithm:<18} | "
                f"Policy: {policy_type:<6} | "
                f"Episode {episode:4d}/{config.num_episodes} | "
                f"Cost: {total_cost:9.4f} | "
                f"Normalized Reward: {total_reward:9.4f} | "
                f"Mean grad norm: {diagnostics['mean_gradient_norm']:9.4f} | "
                f"Updates: {int(diagnostics['num_updates'])} | "
                f"G0: {episode_return:9.4f} | "
                f"Entropy: {mean_entropy:.4f}"
                + (
                    f" | Value MSE: "
                    f"{diagnostics['mean_value_mse_before']:.3f}"
                    f" -> {diagnostics['mean_value_mse_after']:.3f}"
                    f" | Value grad norm: "
                    f"{diagnostics['mean_value_gradient_norm']:.3f}"
                    f" | Mean |Advantage|: "
                    f"{diagnostics['mean_absolute_advantage']:.3f}"
                    if algorithm == "reinforce-baseline"
                    else ""
                ),
                flush=True,
            )    
    # FINAL TRAINING SUMMARY
    # ============================================================
        
    print("\n========== TRAINING SUMMARY ==========")
        
    for entry in history:
        print(
            f"Algorithm: {algorithm:<18} | "
            f"Policy: {policy_type:<6} | "
            f"Episode {entry['episode']:4d}/{config.num_episodes} | "
            f"Cost: {entry['total_cost']:9.4f} | "
            f"Normalized Reward: {entry['total_reward']:9.4f} | "
            f"Mean grad norm: {entry['mean_gradient_norm']:9.4f} | "
            f"Updates: {int(entry['num_updates'])} | "
            f"G0: {entry['episode_return']:9.4f} | "
            f"Entropy: {entry['policy_entropy']:.4f}"
        )
        
    print("======================================\n", flush=True)      

    # ============================================================
    # SAVE INITIAL AND FINAL MODEL PARAMETERS
    # ============================================================
    
    policy.initial_policy_state = initial_policy_state
    policy.final_policy_state = copy.deepcopy(policy.state_dict())
    
    if algorithm == "reinforce-baseline":
        policy.initial_value_state = initial_value_state
        policy.final_value_state = copy.deepcopy(
            value_function.state_dict()
        )
    
    # ============================================================
    # END DIAGNOSTIC
    # ============================================================

    return policy, history, evaluation_history
