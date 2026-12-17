
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import optuna

# ------------------------------------------------------------
# PROJECT PATH
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from tsp.city_generator import CityLocationGenerator
from tsp.instance import TSPInstance
from tsp.env import TSPEnv

from examples.reinforce.config import ReinforceConfig
from examples.reinforce.train import train_reinforce


# Keep the same instance-generation seed as run_reinforce.py.
INSTANCE_SEED = 42


def create_environment(args):
    """Create the same TSP instance used by the existing runner."""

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

    env = TSPEnv(instance, seed=args.seed)

    start_city = random.Random(args.seed).randrange(
        instance.num_cities
    )

    return env, start_city


def objective(trial, args):
    """Optuna objective: minimize mean discounted evaluation cost."""

    # Only tune the learning rates.
    learning_rate = trial.suggest_float(
        "learning_rate",
        args.policy_lr_min,
        args.policy_lr_max,
        log=True,
    )

    if args.algorithm == "reinforce-baseline":
        value_learning_rate = trial.suggest_float(
            "value_learning_rate",
            args.value_lr_min,
            args.value_lr_max,
            log=True,
        )
    else:
        # Value learning rate is unused by vanilla REINFORCE.
        value_learning_rate = args.value_learning_rate

    # Recreate the same environment for every trial.
    env, start_city = create_environment(args)

    config = ReinforceConfig(
        learning_rate=learning_rate,
        value_learning_rate=value_learning_rate,
        gamma=args.gamma,
        num_episodes=args.episodes,
        eval_episodes=args.eval_episodes,

        # Evaluate once at the end of training.
        # This does not change the training update procedure.
        log_interval=args.episodes,

        seed=args.seed,
    )

    print("\n" + "=" * 60)
    print(f"OPTUNA TRIAL: {trial.number}")
    print(f"Policy learning rate: {learning_rate}")
    if args.algorithm == "reinforce-baseline":
        print(f"Value learning rate: {value_learning_rate}")
    print(f"Gamma: {args.gamma}")
    print("=" * 60)

    policy, training_history, evaluation_history = train_reinforce(
        env=env,
        config=config,
        start_city=start_city,
        policy_type=args.policy,
        algorithm=args.algorithm,
    )

    if not evaluation_history:
        raise RuntimeError(
            "Training did not produce an evaluation result."
        )

    # This is the mean discounted cost, calculated using args.gamma.
    final_evaluation = evaluation_history[-1]
    objective_cost = float(final_evaluation["mean_cost"])

    if not np.isfinite(objective_cost):
        raise FloatingPointError(
            "Optuna received a non-finite evaluation cost."
        )

    trial.set_user_attr(
        "mean_discounted_return",
        float(final_evaluation["mean_return"]),
    )
    trial.set_user_attr(
        "std_discounted_cost",
        float(final_evaluation["std_cost"]),
    )

    print(f"\nTrial {trial.number} result")
    print(f"Mean discounted cost: {objective_cost:.8f}")
    print(f"Mean discounted return: {final_evaluation['mean_return']:.8f}")

    return objective_cost


def main():
    parser = argparse.ArgumentParser(
        description="Tune REINFORCE learning rates using Optuna."
    )

    # TSP instance settings.
    parser.add_argument("--width", type=float, required=True)
    parser.add_argument("--height", type=float, required=True)
    parser.add_argument("--n-cities", type=int, required=True)
    parser.add_argument("--city-shape", choices=[
        "circle", "square", "rectangle"
    ], required=True)
    parser.add_argument("--user-nodes", type=int, required=True)

    parser.add_argument("--city-radius", type=float)
    parser.add_argument("--city-size", type=float)
    parser.add_argument("--city-width", type=float)
    parser.add_argument("--city-height", type=float)

    # Fixed training configuration.
    parser.add_argument(
        "--policy",
        choices=["linear", "mlp"],
        default="mlp",
    )
    parser.add_argument(
        "--algorithm",
        choices=["reinforce", "reinforce-baseline"],
        default="reinforce-baseline",
    )
    parser.add_argument("--episodes", type=int, default=1700)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)

    # Optuna settings.
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--study-seed", type=int, default=42)

    # Learning-rate search ranges.
    parser.add_argument("--policy-lr-min", type=float, default=1e-5)
    parser.add_argument("--policy-lr-max", type=float, default=1e-2)
    parser.add_argument("--value-lr-min", type=float, default=1e-5)
    parser.add_argument("--value-lr-max", type=float, default=1e-1)

    args = parser.parse_args()

    if args.policy_lr_min <= 0 or args.policy_lr_max <= args.policy_lr_min:
        parser.error("Invalid policy learning-rate range.")

    if args.value_lr_min <= 0 or args.value_lr_max <= args.value_lr_min:
        parser.error("Invalid value learning-rate range.")

    if args.trials < 1:
        parser.error("--trials must be at least 1.")

    # Create the Optuna study.
    sampler = optuna.samplers.TPESampler(
        seed=args.study_seed
    )

    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name=(
            f"{args.algorithm}_{args.policy}_gamma_{args.gamma}"
        ),
    )

    print("\n========== OPTUNA CONFIGURATION ==========")
    print(f"Algorithm: {args.algorithm}")
    print(f"Policy: {args.policy}")
    print(f"Gamma: {args.gamma}")
    print(f"Training episodes: {args.episodes}")
    print(f"Evaluation episodes: {args.eval_episodes}")
    print(f"Trials: {args.trials}")
    print(f"Instance seed: {INSTANCE_SEED}")
    print(f"Training seed: {args.seed}")
    print("Tuned parameters: learning rates only")
    print("==========================================\n")

    study.optimize(
        lambda trial: objective(trial, args),
        n_trials=args.trials,
    )

    # Save results separately from the existing training results.
    results_dir = (
        PROJECT_ROOT
        / "results"
        / "optuna"
        / f"{args.algorithm}_{args.policy}_gamma_{args.gamma}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    trials_csv = results_dir / "optuna_trials.csv"
    study.trials_dataframe().to_csv(
        trials_csv,
        index=False,
    )

    best_params_file = results_dir / "best_learning_rates.txt"

    with open(best_params_file, "w", encoding="utf-8") as file:
        file.write(f"Best discounted evaluation cost: {study.best_value}\n")
        file.write(f"Gamma: {args.gamma}\n")
        file.write(f"Algorithm: {args.algorithm}\n")
        file.write(f"Policy: {args.policy}\n")
        file.write(f"Best learning rates: {study.best_params}\n")

    print("\n========== OPTUNA BEST RESULT ==========")
    print(f"Best discounted evaluation cost: {study.best_value:.8f}")
    print("Best learning rates:")
    for name, value in study.best_params.items():
        print(f"{name}: {value:.10f}")

    print("\nResults saved:")
    print(trials_csv)
    print(best_params_file)
    print("========================================\n")


if __name__ == "__main__":
    main()

