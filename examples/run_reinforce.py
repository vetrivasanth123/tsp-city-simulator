from __future__ import annotations
import csv

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tsp.city_generator import CityLocationGenerator
from tsp.instance import TSPInstance
from tsp.env import TSPEnv
from tsp.cost import transition_cost, city_internal_cost
import tsp.visualization as visualization
from examples.reinforce.plot_learning_curve import plot_learning_curves

from examples.reinforce.config import ReinforceConfig
from examples.reinforce.train import train_reinforce
from examples.reinforce.returns import calculate_returns
INSTANCE_SEED = 42

def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate REINFORCE on the TSP environment."
    )

    # Reuse the Random runner's instance-generation arguments.
    parser.add_argument("--width", type=float, required=True)
    parser.add_argument("--height", type=float, required=True)
    parser.add_argument("--n-cities", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--city-shape",
        choices=["circle", "square", "rectangle"],
        required=True,
    )
    parser.add_argument("--user-nodes", type=int, required=True)
    parser.add_argument("--city-radius", type=float)
    parser.add_argument("--city-size", type=float)
    parser.add_argument("--city-width", type=float)
    parser.add_argument("--city-height", type=float)
    parser.add_argument(
        "--policy",
        choices=["linear", "mlp"],
        default="linear",
        help="Policy architecture: linear softmax or MLP softmax.",
    )
    parser.add_argument(
        "--algorithm",
        choices=["reinforce", "reinforce-baseline"],
        default="reinforce",
        help="Training algorithm: vanilla REINFORCE or REINFORCE with baseline.",
    )

    # REINFORCE-specific settings.
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--value-learning-rate",
        type=float,
        default=1e-3,
        help="Learning rate for the state-value function (used only with baseline).",
    )
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument(
        "--log-interval",
        type=int,
        default=5,
        help="Frequency of console logging and periodic policy evaluation.",
    )
    # Optuna settings
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--study-seed", type=int, default=42)
    
    # Learning-rate search ranges
    parser.add_argument("--policy-lr-min", type=float, default=1e-5)
    parser.add_argument("--policy-lr-max", type=float, default=1e-2)
    parser.add_argument("--value-lr-min", type=float, default=1e-5)
    parser.add_argument("--value-lr-max", type=float, default=1e-1)
    args = parser.parse_args()
    
    if args.trials > 0:
        from examples.reinforce.optuna.tune_learning_rates import run_optuna
    
        print("\nStarting Optuna learning-rate optimization...")
    
        best_params = run_optuna(args)
    
        # Use the best learning rates found by Optuna.
        args.learning_rate = best_params["learning_rate"]
    
        if args.algorithm == "reinforce-baseline":
            args.value_learning_rate = best_params["value_learning_rate"]
    
        print("\n========== FINAL TRAINING WITH BEST LEARNING RATES ==========")
        print("Best policy learning rate:", args.learning_rate)
    
        if args.algorithm == "reinforce-baseline":
            print("Best value learning rate:", args.value_learning_rate)
    
        print("============================================================\n")

    # 1. Generate the instance using the existing project module.
    generator = CityLocationGenerator(
        width=args.width,
        height=args.height,
        n_cities=args.n_cities,
        seed=INSTANCE_SEED,
        user_nodes_per_city=args.user_nodes,
        city_shape=args.city_shape,
        city_radius=args.city_radius,
        city_size=args.city_size,
        city_width=args.city_width,
        city_height=args.city_height,
    )

    coordinates = generator.generate()
    cities = generator.get_cities()

    instance = TSPInstance(
        coordinates,
        name="generated_tsp",
        width=args.width,
        height=args.height,
        cities=cities,
    )

    # Keep the same environment-construction behavior as the Random runner.
    env = TSPEnv(instance, seed=args.seed)
    
    print("\nREINFORCE experiment")
    print("--------------------")
    print("Algorithm:", args.algorithm)
    print("Policy architecture:", args.policy)
    print_instance_details(instance, cities, PROJECT_ROOT)
    
    # Match the Random runner's start-city selection rule.
    start_city = random.Random(args.seed).randrange(instance.num_cities)

    config = ReinforceConfig(
        learning_rate=args.learning_rate,
        value_learning_rate=args.value_learning_rate,
        gamma=args.gamma,
        num_episodes=args.episodes,
        eval_episodes=args.eval_episodes,
        log_interval=args.log_interval,
        seed=args.seed,
    )

    # 2. Train on the existing TSP environment.
    policy, training_history, evaluation_history = train_reinforce(
        env=env,
        config=config,
        start_city=start_city,
        policy_type=args.policy,
        algorithm=args.algorithm,
    )
    
    # ============================================================
    # SAVE RESULTS AND PLOT LEARNING CURVES
    # ============================================================
    
    results_dir = PROJECT_ROOT / "results" / (
        f"{args.algorithm}_{args.policy}_seed_{args.seed}"
    )
    
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save training history.
    training_csv = results_dir / "training_history.csv"
    
    with open(training_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(training_history[0].keys()),
        )
        writer.writeheader()
        writer.writerows(training_history)
    
    # Save evaluation history.
    evaluation_csv = results_dir / "evaluation_history.csv"
    
    with open(evaluation_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(evaluation_history[0].keys()),
        )
        writer.writeheader()
        writer.writerows(evaluation_history)
    
    # Generate learning curves.
    plot_learning_curves(
        training_history=training_history,
        evaluation_history=evaluation_history,
        window=20,
        save_path=str(results_dir / "learning_curves.png"),
    )
    
    print("\nResults saved in:", results_dir)
    print("Training history:", training_csv)
    print("Evaluation history:", evaluation_csv)
    
    # ============================================================
    # END RESULTS AND LEARNING CURVES
    # ============================================================

    # 3. Display the final periodic evaluation result.
    if evaluation_history:
        final_evaluation = evaluation_history[-1]
    
        print("\nFinal evaluation results")
        print("------------------------")
        print("Evaluation episode:", final_evaluation["episode"])
        print("Mean discounted cost:", final_evaluation["mean_cost"])
        print("Std discounted cost:", final_evaluation["std_cost"])
        print("Mean discounted return:", final_evaluation["mean_return"])
        

    # 4. Generate one complete policy rollout for visualization.
    # This is one tour, not the mean evaluation result.
    torch.manual_seed(config.seed + 1)
    policy.eval()

    observation, info = env.reset(start_city=start_city)
    trajectory = []
    rollout_rewards = []
    terminated = False

    while not terminated:
        current_city = int(info["current_city"])
        coordinate = instance.coordinates[current_city]
        available_actions = list(info["available_actions"])

        intended_action = policy.select_action(
            observation,
            available_actions,
        )

        next_observation, reward, terminated, truncated, next_info = (
            env.step(intended_action)
        )

        if truncated:
            raise RuntimeError("The visualization episode was truncated.")
        rollout_rewards.append(float(reward))

        if intended_action == env.close_action:
            # Preserve the existing runner's CLOSE record structure.
            trajectory.append({
                "current_city": current_city,
                "current_coordinate": [
                    float(coordinate[0]),
                    float(coordinate[1]),
                ],
                "city": {
                    **cities[current_city],
                    "pickup": {
                        "location": [
                            float(cities[current_city]["pickup"]["location"][0]),
                            float(cities[current_city]["pickup"]["location"][1]),
                        ],
                        "type": cities[current_city]["pickup"]["type"],
                    },
                },
                "action": "CLOSE",
                "transition_cost": float(
                    transition_cost(
                        instance,
                        current_city,
                        env.simulator.start_city,
                    )
                ),
                "internal_cost": float(
                    city_internal_cost(instance, current_city)
                ),
                "step_cost": float(-reward),
                "reward": float(reward),
            })
        else:
            # Reuse the transition details supplied by the existing environment.
            transition = next_info["transition"]
            actual_action = int(transition["actual_action"])

            trajectory.append({
                "current_city": current_city,
                "current_coordinate": [
                    float(coordinate[0]),
                    float(coordinate[1]),
                ],
                "city": {
                    **cities[current_city],
                    "pickup": {
                        "location": [
                            float(cities[current_city]["pickup"]["location"][0]),
                            float(cities[current_city]["pickup"]["location"][1]),
                        ],
                        "type": cities[current_city]["pickup"]["type"],
                    },
                },
                "available_actions": list(available_actions),
                "intended_action": int(intended_action),
                "transition_probabilities": {
                    str(k): float(v)
                    for k, v in transition[
                        "transition_probabilities"
                    ].items()
                },
                "slip_probabilities": {
                    str(k): float(v)
                    for k, v in transition["slip_probabilities"].items()
                },
                "actual_action": actual_action,
                "slipped": bool(transition["slipped"]),
                "transition_cost": float(
                    transition_cost(instance, current_city, actual_action)
                ),
                "internal_cost": float(
                    city_internal_cost(instance, current_city)
                ),
                "step_cost": float(-reward),
                "reward": float(reward),
                "visited_mask": next_observation["visited_mask"].tolist(),
            })

        observation, info = next_observation, next_info

    simulator = env.simulator
    closed_tour = simulator.tour + [simulator.start_city]
    
    rollout_returns = calculate_returns(
        rollout_rewards,
        config.gamma,
    )
    
    if not rollout_returns:
        raise RuntimeError("The visualization rollout produced no rewards.")
    
    # Discounted total reward and corresponding discounted tour cost.
    total_reward = float(rollout_returns[0])
    total_cost = -total_reward


    print("\nSaved visualization rollout")
    print("---------------------------")
    print("Start city:", simulator.start_city)
    print("Tour:", closed_tour)
    print("Total reward:", total_reward)
    print("Total tour cost:", total_cost)
    
    print("\nInitial state")
    print("-------------")
    print("Start city:", simulator.start_city)
    print("Current city:", simulator.start_city)
    print("Visited:", [simulator.start_city])
    print(
        "Available actions:",
        [
            i for i in range(instance.num_cities)
            if i != simulator.start_city
        ],
    )

    print("\nAction sequence")
    print("---------------")
    for step in trajectory:
        current = step["current_city"]
        x, y = step["current_coordinate"]

        if step.get("action") == "CLOSE":
            print(f"Current city: {current} ({x:.4f}, {y:.4f}) | Action: CLOSE")
        else:
            print(
                f"Current city: {current} ({x:.4f}, {y:.4f}) | "
                f"Available actions: {step['available_actions']} | "
                f"Intended: {step['intended_action']} | "
                f"Actual: {step['actual_action']} | "
                f"Slip: {step['slipped']} | "
                f"P(actual): "
                f"{step['transition_probabilities'].get(str(step['actual_action']), 0.0):.4f}"
            )

    print("\nInternal cost")
    print("-------------")
    
    total_internal_cost = 0.0
    
    for city in cities:
        city_id = city["city_id"]
        pickup = city["pickup"]["location"]
    
        internal_cost = city_internal_cost(instance, city_id)
        total_internal_cost += internal_cost
    
        print(
            f"City {city_id} | Pickup: {pickup} | "
            f"Total internal cost: {internal_cost:.6f}"
        )
    
        # Show each user's distance to the pickup point.
        for user_idx, node in enumerate(city["user_nodes"]):
            distance = float(np.linalg.norm(
                np.asarray(node, dtype=float)
                - np.asarray(pickup, dtype=float)
            ))
    
            print(f"  User {user_idx} → Pickup: {distance:.6f}")
    
    print(f"\nTotal internal cost: {total_internal_cost}")


    # 5. Use the existing visualization serializer and schema.
    visualization.save_simulation(
        simulator,
        PROJECT_ROOT,
        trajectory,
        total_cost,
        total_reward=total_reward,
        gamma=config.gamma,
    )

    print("\nSimulation saved:", PROJECT_ROOT / ".simulation.json")


def print_instance_details(instance, cities, project_root):

    print(f"Project root: {project_root}")
    print(f"Instance: {instance.name}")
    print(f"Grid: {instance.width} x {instance.height}")
    print(f"Number of cities: {instance.num_cities}")
    print(f"City shape: {cities[0]['shape']}")
    print(f"User nodes per city: {len(cities[0]['user_nodes'])}")

    print("\nCities:")
    for city in cities:
        print(city)

    cost_matrix = np.array([
        [
            transition_cost(instance, i, j)
            for j in range(instance.num_cities)
        ]
        for i in range(instance.num_cities)
    ])

    print("\nCost matrix:")
    print(cost_matrix)

if __name__ == "__main__":
    main()
