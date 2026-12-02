
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_learning_curves(
    training_history: list[dict[str, int | float]],
    evaluation_history: list[dict[str, int | float]],
    window: int = 20,
    save_path: str | None = None,
) -> None:
    """
    Plot training cost, evaluation cost, and policy entropy.

    Training and evaluation costs retain the discounted-cost
    definition used by the training and evaluation functions.
    """

    if not training_history:
        raise ValueError("training_history cannot be empty.")

    if window <= 0:
        raise ValueError("window must be a positive integer.")

    episodes = np.asarray(
        [entry["episode"] for entry in training_history],
        dtype=int,
    )

    training_costs = np.asarray(
        [entry["total_cost"] for entry in training_history],
        dtype=float,
    )

    entropies = np.asarray(
        [entry["policy_entropy"] for entry in training_history],
        dtype=float,
    )

    # ------------------------------------------------------------
    # MOVING AVERAGE OF TRAINING COST
    # ------------------------------------------------------------

    moving_average = np.asarray([
        np.mean(training_costs[max(0, i - window + 1):i + 1])
        for i in range(len(training_costs))
    ])

    # ------------------------------------------------------------
    # FIGURE 1: TRAINING COST
    # ------------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        episodes,
        training_costs,
        alpha=0.3,
        label="Training cost",
    )

    plt.plot(
        episodes,
        moving_average,
        linewidth=2,
        label=f"{window}-episode moving average",
    )

    plt.xlabel("Episode")
    plt.ylabel("Discounted cost")
    plt.title("REINFORCE Training Cost")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path.replace(".png", "_training_cost.png"),
            dpi=300,
        )

    plt.show()

    # ------------------------------------------------------------
    # FIGURE 2: EVALUATION COST
    # ------------------------------------------------------------

    if evaluation_history:

        eval_episodes = np.asarray(
            [entry["episode"] for entry in evaluation_history],
            dtype=int,
        )

        mean_costs = np.asarray(
            [entry["mean_cost"] for entry in evaluation_history],
            dtype=float,
        )

        std_costs = np.asarray(
            [entry["std_cost"] for entry in evaluation_history],
            dtype=float,
        )

        plt.figure(figsize=(10, 5))

        plt.plot(
            eval_episodes,
            mean_costs,
            marker="o",
            linewidth=2,
            label="Evaluation mean cost",
        )

        plt.fill_between(
            eval_episodes,
            mean_costs - std_costs,
            mean_costs + std_costs,
            alpha=0.2,
            label="±1 standard deviation",
        )

        plt.xlabel("Training episode")
        plt.ylabel("Mean discounted cost")
        plt.title("REINFORCE Evaluation Performance")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(
                save_path.replace(".png", "_evaluation_cost.png"),
                dpi=300,
            )

        plt.show()

    # ------------------------------------------------------------
    # FIGURE 3: POLICY ENTROPY
    # ------------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        episodes,
        entropies,
        alpha=0.4,
        label="Policy entropy",
    )

    plt.xlabel("Episode")
    plt.ylabel("Entropy")
    plt.title("Policy Entropy During Training")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path.replace(".png", "_entropy.png"),
            dpi=300,
        )

    plt.show()
