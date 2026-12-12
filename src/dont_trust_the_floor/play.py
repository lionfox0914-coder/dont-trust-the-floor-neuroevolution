"""Play Don't Trust the Floor manually or watch the trained Neuroevolution AI."""

from __future__ import annotations

import argparse
from pathlib import Path

from dont_trust_the_floor.game import DontTrustTheFloorEnv, PygameRenderer
from dont_trust_the_floor.neuroevolution import NeuralNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play or watch AI in Don't Trust the Floor")
    parser.add_argument(
        "--mode",
        choices=("ai", "human"),
        default="ai",
        help="Control mode: 'ai' watches saved model, 'human' uses keyboard",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/best_ai.npz"),
        help="Path to saved AI genome (.npz)",
    )
    parser.add_argument("--seed", type=int, default=100, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    brain: NeuralNet | None = None

    if args.mode == "ai":
        if not args.model.exists():
            raise FileNotFoundError(
                f"Model not found at '{args.model}'. Run training first: "
                "uv run python -m dont_trust_the_floor.train"
            )
        brain = NeuralNet.load(args.model)

    renderer = PygameRenderer(f"Don't Trust the Floor - {args.mode.upper()} Mode")
    episode = 1
    try:
        keep_playing = True
        while keep_playing:
            env = DontTrustTheFloorEnv(num_agents=1, seed=args.seed + episode)
            alive = True
            while alive:
                win_open, keys = renderer.poll_events()
                if not win_open:
                    keep_playing = False
                    break

                if args.mode == "human":
                    action = [
                        1.0 if keys.get("left") else 0.0,
                        1.0 if keys.get("right") else 0.0,
                        1.0 if keys.get("jump") else 0.0,
                    ]
                else:
                    obs = env.get_observation(env.agents[0])
                    action = brain.forward(obs).tolist()  # type: ignore[union-attr]

                alive = env.step([action])
                agent = env.agents[0]
                controls = (
                    "Move: A/D or Left/Right | Jump: W/Up/Space"
                    if args.mode == "human"
                    else f"Model: {args.model.name} | [ESC] Quit"
                )
                hud = [
                    f"Episode {episode} | Time: {env.elapsed_time:4.1f}s | Coins: {agent.coins_collected} | Fitness: {agent.fitness:6.1f}",
                    controls,
                ]
                renderer.render(env, hud_lines=hud, fps=60, highlight_best=False)

            episode += 1
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
