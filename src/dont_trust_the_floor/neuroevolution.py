"""Neuroevolution (Genetic Algorithm + Feedforward Neural Network) engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class GenerationStats:
    generation: int
    best_fitness: float
    mean_fitness: float
    max_steps: int
    max_coins: int


class NeuralNet:
    """Feedforward MLP whose parameters are evolved via neuroevolution."""

    def __init__(
        self,
        layer_sizes: Sequence[int] = (15, 24, 12, 3),
        rng: np.random.Generator | None = None,
        weights: list[np.ndarray] | None = None,
        biases: list[np.ndarray] | None = None,
    ) -> None:
        self.layer_sizes = tuple(layer_sizes)
        rng = rng or np.random.default_rng()

        if weights is not None and biases is not None:
            self.weights = [w.copy() for w in weights]
            self.biases = [b.copy() for b in biases]
        else:
            self.weights = []
            self.biases = []
            for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
                scale = np.sqrt(2.0 / (fan_in + fan_out))
                self.weights.append(
                    rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float32)
                )
                self.biases.append(np.zeros((fan_out,), dtype=np.float32))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute action scores in [0, 1] for a single observation vector."""
        h = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.tanh(h @ w + b)
        logits = h @ self.weights[-1] + self.biases[-1]
        # Sigmoid output in (0, 1); threshold > 0.5 triggers action
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))

    def clone(self) -> NeuralNet:
        return NeuralNet(
            layer_sizes=self.layer_sizes,
            weights=self.weights,
            biases=self.biases,
        )

    def to_flat(self) -> np.ndarray:
        parts = [w.ravel() for w in self.weights] + [b.ravel() for b in self.biases]
        return np.concatenate(parts)

    @classmethod
    def from_flat(cls, flat: np.ndarray, layer_sizes: Sequence[int]) -> NeuralNet:
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        idx = 0
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            size = fan_in * fan_out
            weights.append(flat[idx : idx + size].reshape(fan_in, fan_out).copy())
            idx += size
        for fan_out in layer_sizes[1:]:
            biases.append(flat[idx : idx + fan_out].copy())
            idx += fan_out
        return cls(layer_sizes=layer_sizes, weights=weights, biases=biases)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            layer_sizes=np.array(self.layer_sizes, dtype=np.int32),
            flat=self.to_flat(),
        )

    @classmethod
    def load(cls, path: str | Path) -> NeuralNet:
        data = np.load(Path(path))
        layer_sizes = tuple(int(v) for v in data["layer_sizes"])
        flat = data["flat"].astype(np.float32)
        return cls.from_flat(flat, layer_sizes)


class NeuroevolutionPopulation:
    """Manages a population of NeuralNet genomes and evolves them."""

    def __init__(
        self,
        pop_size: int = 60,
        layer_sizes: Sequence[int] = (15, 24, 12, 3),
        elitism: int = 4,
        mutation_rate: float = 0.15,
        mutation_sigma: float = 0.25,
        crossover_rate: float = 0.75,
        seed: int | None = None,
    ) -> None:
        self.pop_size = pop_size
        self.layer_sizes = tuple(layer_sizes)
        self.elitism = min(elitism, pop_size)
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.crossover_rate = crossover_rate
        self.rng = np.random.default_rng(seed)

        self.generation = 1
        self.genomes: list[NeuralNet] = [
            NeuralNet(self.layer_sizes, rng=self.rng) for _ in range(pop_size)
        ]
        self.best_ever_genome: NeuralNet | None = None
        self.best_ever_fitness: float = -1e9
        self._w_batches: list[np.ndarray] = []
        self._b_batches: list[np.ndarray] = []
        self._rebuild_batch_cache()

    def _rebuild_batch_cache(self) -> None:
        num_layers = len(self.layer_sizes) - 1
        self._w_batches = [
            np.stack([g.weights[i] for g in self.genomes], axis=0) for i in range(num_layers)
        ]
        self._b_batches = [
            np.stack([g.biases[i] for g in self.genomes], axis=0) for i in range(num_layers)
        ]

    def act_all(self, observations: np.ndarray) -> np.ndarray:
        """Compute actions for all genomes in one vectorized batch pass."""
        h = observations
        num_layers = len(self._w_batches)
        for layer_idx in range(num_layers):
            z = np.einsum("ni,nio->no", h, self._w_batches[layer_idx]) + self._b_batches[layer_idx]
            if layer_idx < num_layers - 1:
                h = np.tanh(z)
            else:
                return 1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0)))
        return h

    def _tournament_select(
        self, scored: list[tuple[float, NeuralNet]], k: int = 4
    ) -> NeuralNet:
        indices = self.rng.integers(0, len(scored), size=min(k, len(scored)))
        best_idx = max(indices, key=lambda idx: scored[idx][0])
        return scored[best_idx][1]

    def _crossover(self, parent_a: NeuralNet, parent_b: NeuralNet) -> NeuralNet:
        if self.rng.random() > self.crossover_rate:
            return parent_a.clone()
        fa = parent_a.to_flat()
        fb = parent_b.to_flat()
        mask = self.rng.random(fa.shape) < 0.5
        child_flat = np.where(mask, fa, fb)
        return NeuralNet.from_flat(child_flat, self.layer_sizes)

    def _mutate(self, genome: NeuralNet) -> NeuralNet:
        flat = genome.to_flat()
        mut_mask = self.rng.random(flat.shape) < self.mutation_rate
        noise = self.rng.normal(0.0, self.mutation_sigma, size=flat.shape).astype(np.float32)
        flat = flat + mut_mask * noise

        # Rare larger perturbation to help escape local optima
        big_mask = self.rng.random(flat.shape) < 0.015
        big_noise = self.rng.normal(0.0, 0.8, size=flat.shape).astype(np.float32)
        flat = flat + big_mask * big_noise

        np.clip(flat, -5.0, 5.0, out=flat)
        return NeuralNet.from_flat(flat, self.layer_sizes)

    def evolve(
        self, fitnesses: Sequence[float], steps: Sequence[int], coins: Sequence[int]
    ) -> GenerationStats:
        """Create the next generation from evaluated fitnesses."""
        scored = sorted(
            zip(fitnesses, self.genomes),
            key=lambda item: item[0],
            reverse=True,
        )

        best_fit, best_genome = scored[0]
        if best_fit > self.best_ever_fitness:
            self.best_ever_fitness = float(best_fit)
            self.best_ever_genome = best_genome.clone()

        stats = GenerationStats(
            generation=self.generation,
            best_fitness=float(best_fit),
            mean_fitness=float(np.mean(fitnesses)),
            max_steps=int(max(steps)),
            max_coins=int(max(coins)),
        )

        next_genomes: list[NeuralNet] = []
        # Preserve top elites unchanged
        for i in range(self.elitism):
            next_genomes.append(scored[i][1].clone())

        # Breed the rest
        while len(next_genomes) < self.pop_size:
            p1 = self._tournament_select(scored, k=4)
            p2 = self._tournament_select(scored, k=4)
            child = self._crossover(p1, p2)
            child = self._mutate(child)
            next_genomes.append(child)

        self.genomes = next_genomes
        self.generation += 1
        self._rebuild_batch_cache()
        return stats
