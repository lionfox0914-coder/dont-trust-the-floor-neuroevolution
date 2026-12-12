"""Train an AI to play Don't Trust the Floor using Neuroevolution."""

from __future__ import annotations

import argparse
from pathlib import Path

from dont_trust_the_floor.game import DontTrustTheFloorEnv, PygameRenderer
from dont_trust_the_floor.neuroevolution import NeuroevolutionPopulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Neuroevolution AI for Don't Trust the Floor"
    )
    parser.add_argument("--generations", type=int, default=30, help="Number of generations")
    parser.add_argument("--pop-size", type=int, default=60, help="Population size")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without Pygame window for maximum training speed",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=Path("models/best_ai.npz"),
        help="Where to save the best evolved neural network",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    return parser.parse_args()


def run_training(
    generations: int = 30,
    pop_size: int = 60,
    headless: bool = False,
    save_path: Path = Path("models/best_ai.npz"),
    seed: int = 42,
) -> float:
    population = NeuroevolutionPopulation(
        pop_size=pop_size,
        layer_sizes=(DontTrustTheFloorEnv.OBS_SIZE, 24, 12, DontTrustTheFloorEnv.ACTION_SIZE),
        elitism=max(2, pop_size // 12),
        mutation_rate=0.15,
        mutation_sigma=0.25,
        seed=seed,
    )

    renderer = None if headless else PygameRenderer("Don't Trust the Floor - Neuroevolution")
    user_quit = False

    try:
        for gen in range(1, generations + 1):
            if user_quit:
                break

            env = DontTrustTheFloorEnv(num_agents=pop_size, seed=seed + gen)
            running = True
            while running:
                obs = env.get_all_observations()
                actions = population.act_all(obs)
                running = env.step(actions)

                if renderer is not None:
                    win_open, keys = renderer.poll_events()
                    if not win_open:
                        user_quit = True
                        break

                    fast_mode = bool(keys.get("fast"))
                    # In fast-forward mode, render every 8th frame for much higher throughput
                    if not fast_mode or (env.step_count % 8 == 0):
                        best_now = env.best_agent()
                        fps = 0 if fast_mode else 60
                        hud = [
                            f"Gen {gen}/{generations} | Alive: {env.alive_count()}/{pop_size} | Time: {env.elapsed_time:4.1f}s",
                            f"Best Fitness: {best_now.fitness:6.1f} | Coins: {best_now.coins_collected} | Hold [F] Fast-Forward | [ESC] Quit",
                        ]
                        renderer.render(env, hud_lines=hud, fps=fps, highlight_best=True)

            fitnesses = [a.fitness for a in env.agents]
            steps = [a.steps_survived for a in env.agents]
            coins = [a.coins_collected for a in env.agents]
            prev_best = population.best_ever_fitness
            stats = population.evolve(fitnesses, steps, coins)

            print(
                f"Gen {stats.generation:3d} | "
                f"Best: {stats.best_fitness:7.2f} | "
                f"Mean: {stats.mean_fitness:7.2f} | "
                f"MaxSteps: {stats.max_steps:4d} | "
                f"MaxCoins: {stats.max_coins:2d}"
            )

            if population.best_ever_genome is not None and population.best_ever_fitness > prev_best:
                population.best_ever_genome.save(save_path)
    finally:
        if renderer is not None:
            renderer.close()

    if population.best_ever_genome is not None:
        population.best_ever_genome.save(save_path)
        print(f"\nSaved best genome (fitness={population.best_ever_fitness:.2f}) to {save_path}")

    return population.best_ever_fitness


def main() -> None:
    args = parse_args()
    run_training(
        generations=args.generations,
        pop_size=args.pop_size,
        headless=args.headless,
        save_path=args.save_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
