"""Run reproducible training & evaluation experiments and generate figures for the paper."""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dont_trust_the_floor.game import DontTrustTheFloorEnv
from dont_trust_the_floor.neuroevolution import NeuralNet, NeuroevolutionPopulation

PAPER_DIR = Path(__file__).resolve().parent
DATA_CSV = PAPER_DIR / "training_metrics.csv"
EVAL_CSV = PAPER_DIR / "eval_comparison.csv"


def run_logged_training(generations: int = 30, pop_size: int = 60, seed: int = 42) -> list[dict]:
    pop = NeuroevolutionPopulation(
        pop_size=pop_size,
        layer_sizes=(DontTrustTheFloorEnv.OBS_SIZE, 24, 12, DontTrustTheFloorEnv.ACTION_SIZE),
        elitism=max(2, pop_size // 12),
        mutation_rate=0.15,
        mutation_sigma=0.25,
        seed=seed,
    )

    rows: list[dict] = []
    t0 = time.perf_counter()

    for gen in range(1, generations + 1):
        env = DontTrustTheFloorEnv(num_agents=pop_size, seed=seed + gen)
        running = True
        while running:
            obs = env.get_all_observations()
            actions = pop.act_all(obs)
            running = env.step(actions)

        fitnesses = [a.fitness for a in env.agents]
        steps = [a.steps_survived for a in env.agents]
        coins = [a.coins_collected for a in env.agents]
        stats = pop.evolve(fitnesses, steps, coins)
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "generation": stats.generation,
                "best_fitness": round(stats.best_fitness, 2),
                "mean_fitness": round(stats.mean_fitness, 2),
                "max_steps": stats.max_steps,
                "max_coins": stats.max_coins,
                "elapsed_sec": round(elapsed, 2),
            }
        )

    with open(DATA_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best_path = Path("models/best_ai.npz")
    if pop.best_ever_genome is not None:
        pop.best_ever_genome.save(best_path)

    return rows


def evaluate_models(model_path: Path, test_seeds: range = range(201, 211)) -> dict:
    net = NeuralNet.load(model_path)
    rng = random.Random(999)

    ai_results = []
    rand_results = []

    for s in test_seeds:
        # Neuroevolution AI
        env = DontTrustTheFloorEnv(num_agents=1, seed=s)
        alive = True
        while alive:
            obs = env.get_observation(env.agents[0])
            act = net.forward(obs).tolist()
            alive = env.step([act])
        a = env.agents[0]
        ai_results.append((a.steps_survived, a.coins_collected, a.fitness))

        # Random baseline
        env_r = DontTrustTheFloorEnv(num_agents=1, seed=s)
        alive = True
        while alive:
            act = [rng.random(), rng.random(), rng.random()]
            alive = env_r.step([act])
        ar = env_r.agents[0]
        rand_results.append((ar.steps_survived, ar.coins_collected, ar.fitness))

    ai_arr = np.array(ai_results, dtype=np.float64)
    rand_arr = np.array(rand_results, dtype=np.float64)

    summary = {
        "ai_mean_steps": float(ai_arr[:, 0].mean()),
        "ai_std_steps": float(ai_arr[:, 0].std()),
        "ai_mean_coins": float(ai_arr[:, 1].mean()),
        "ai_mean_fitness": float(ai_arr[:, 2].mean()),
        "ai_std_fitness": float(ai_arr[:, 2].std()),
        "rand_mean_steps": float(rand_arr[:, 0].mean()),
        "rand_std_steps": float(rand_arr[:, 0].std()),
        "rand_mean_coins": float(rand_arr[:, 1].mean()),
        "rand_mean_fitness": float(rand_arr[:, 2].mean()),
        "rand_std_fitness": float(rand_arr[:, 2].std()),
    }

    with open(EVAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow({k: round(v, 2) for k, v in summary.items()})

    return summary


def plot_figures(rows: list[dict], eval_summary: dict) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    gens = [r["generation"] for r in rows]
    best_f = [r["best_fitness"] for r in rows]
    mean_f = [r["mean_fitness"] for r in rows]
    max_s = [r["max_steps"] for r in rows]

    # Figure 1: Fitness Curve
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)
    ax.plot(gens, best_f, marker="o", markersize=4, linewidth=2.0, color="#2563eb", label="Best Fitness (當代最佳適應度)")
    ax.plot(gens, mean_f, marker="s", markersize=3.5, linewidth=1.8, color="#10b981", label="Mean Fitness (族群平均適應度)")
    z = np.polyfit(gens, mean_f, 1)
    ax.plot(gens, np.polyval(z, gens), linestyle="--", linewidth=1.4, color="#047857", alpha=0.8, label="Mean Trend (平均趨勢線)")
    ax.set_title("Neuroevolution Fitness Progression (30 Generations, N=60)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Generation (世代)", fontsize=10)
    ax.set_ylabel("Fitness Score (適應度分數)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig1_fitness_curve.png", dpi=300)
    plt.close(fig)

    # Figure 2: Survival Steps & Unseen Test Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.6), dpi=300)

    ax1.plot(gens, max_s, color="#f59e0b", linewidth=1.8, marker="^", markersize=3.5)
    ax1.set_title("Max Survival Steps per Gen", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Generation (世代)", fontsize=9.5)
    ax1.set_ylabel("Steps (存活步數, 60 FPS)", fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.5)

    labels = ["Random Baseline\n(隨機基準)", "Neuroevolution AI\n(演化模型)"]
    means = [eval_summary["rand_mean_fitness"], eval_summary["ai_mean_fitness"]]
    stds = [eval_summary["rand_std_fitness"], eval_summary["ai_std_fitness"]]
    bars = ax2.bar(labels, means, yerr=stds, capsize=5, color=["#94a3b8", "#2563eb"], width=0.52)
    ax2.set_title("Unseen Test Seeds (n=10)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Mean Fitness (平均適應度)", fontsize=9.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 6, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig2_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    rows = run_logged_training(generations=30, pop_size=60, seed=42)
    summary = evaluate_models(Path("models/best_ai.npz"))
    plot_figures(rows, summary)
    print("Training rows:", len(rows))
    print("Last gen:", rows[-1])
    print("Eval summary:", summary)


if __name__ == "__main__":
    main()
