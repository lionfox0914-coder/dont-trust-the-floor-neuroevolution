"""Don't Trust the Floor - Neuroevolution AI Game."""

from dont_trust_the_floor.game import DontTrustTheFloorEnv, PygameRenderer
from dont_trust_the_floor.neuroevolution import NeuroevolutionPopulation, NeuralNet

__all__ = [
    "DontTrustTheFloorEnv",
    "PygameRenderer",
    "NeuralNet",
    "NeuroevolutionPopulation",
    "main",
]


def main() -> None:
    from dont_trust_the_floor.train import main as train_main

    train_main()
