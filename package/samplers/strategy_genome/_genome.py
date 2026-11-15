"""Parameter encoding, SBX crossover and polynomial mutation.

Trimmed copy of ``strategy_genome.genome`` from strategy-genome 0.1.0 (MIT),
keeping only what ``GeneticStrategySampler`` uses.
"""

from __future__ import annotations

from enum import auto
from enum import Enum
import math
import random
from typing import Any


class ParamType(Enum):
    CONTINUOUS = auto()  # float in [low, high]
    INTEGER = auto()  # int in [low, high]
    CATEGORICAL = auto()  # one of a set of choices
    LOG_SCALE = auto()  # float on a log scale


class ParamRange:
    """Descriptor for a single evolvable parameter."""

    def __init__(
        self,
        name: str,
        param_type: ParamType,
        low: float = 0.0,
        high: float = 1.0,
        step: float | None = None,
        choices: list[Any] | None = None,
    ) -> None:
        self.name = name
        self.param_type = param_type
        self.low = low
        self.high = high
        self.step = step
        self.choices: list[Any] = choices or []

    def clip(self, value: Any) -> Any:
        """Clip a value to the valid range for this parameter."""
        if self.param_type == ParamType.CATEGORICAL:
            if value not in self.choices:
                return self.choices[0]
            return value
        if self.param_type == ParamType.LOG_SCALE:
            log_low = math.log(self.low) if self.low > 0 else -20.0
            log_high = math.log(self.high)
            log_val = math.log(max(value, 1e-300))
            log_val = max(log_low, min(log_high, log_val))
            return math.exp(log_val)
        value = max(self.low, min(self.high, value))
        if self.step:
            k = round((value - self.low) / self.step)
            value = self.low + k * self.step
            if value > self.high + 1e-12:
                value -= self.step
            value = max(self.low, min(self.high, value))
        if self.param_type == ParamType.INTEGER:
            return int(round(value))
        return float(value)

    def encode_float(self, value: Any) -> float:
        """Encode a value as a float in [0, 1] for crossover arithmetic."""
        if self.param_type == ParamType.CATEGORICAL:
            idx = self.choices.index(value) if value in self.choices else 0
            return idx / max(len(self.choices) - 1, 1)
        if self.param_type == ParamType.LOG_SCALE:
            log_low = math.log(self.low) if self.low > 0 else -10.0
            log_high = math.log(self.high)
            log_val = math.log(max(value, 1e-300))
            return (log_val - log_low) / max(log_high - log_low, 1e-10)
        span = self.high - self.low
        if span == 0:
            return 0.0
        return (value - self.low) / span

    def decode_float(self, encoded: float) -> Any:
        """Decode a [0, 1] float back to a parameter value."""
        encoded = max(0.0, min(1.0, encoded))
        if self.param_type == ParamType.CATEGORICAL:
            idx = int(round(encoded * (len(self.choices) - 1)))
            idx = max(0, min(len(self.choices) - 1, idx))
            return self.choices[idx]
        if self.param_type == ParamType.LOG_SCALE:
            log_low = math.log(self.low) if self.low > 0 else -10.0
            log_high = math.log(self.high)
            log_val = log_low + encoded * (log_high - log_low)
            return math.exp(log_val)
        value = self.low + encoded * (self.high - self.low)
        return self.clip(value)


class Gene:
    """A single parameter value with its descriptor."""

    def __init__(self, param: ParamRange, value: Any) -> None:
        self.param = param
        self.value = value

    def as_float(self) -> float:
        return self.param.encode_float(self.value)


class Chromosome:
    """An ordered sequence of genes, one per parameter."""

    def __init__(self, genes: list[Gene], rng: random.Random) -> None:
        self.genes = genes
        self._rng = rng
        self._param_index = {g.param.name: i for i, g in enumerate(genes)}

    @classmethod
    def from_dict(
        cls, params: list[ParamRange], values: dict[str, Any], rng: random.Random
    ) -> Chromosome:
        return cls([Gene(p, p.clip(values[p.name])) for p in params], rng)

    @classmethod
    def from_float_vector(
        cls, params: list[ParamRange], vector: list[float], rng: random.Random
    ) -> Chromosome:
        return cls([Gene(p, p.decode_float(x)) for p, x in zip(params, vector)], rng)

    def __getitem__(self, name: str) -> Any:
        return self.genes[self._param_index[name]].value

    def to_float_vector(self) -> list[float]:
        return [g.as_float() for g in self.genes]

    def clone(self) -> Chromosome:
        genes = [Gene(g.param, g.value) for g in self.genes]
        return Chromosome(genes, random.Random(self._rng.random()))


def polynomial_mutation(
    chromosome: Chromosome, mutation_rate: float, eta: float, rng: random.Random
) -> Chromosome:
    """Polynomial mutation (NSGA-II style). Higher ``eta`` gives smaller perturbations."""
    child = chromosome.clone()
    for gene in child.genes:
        if rng.random() < mutation_rate:
            if gene.param.param_type == ParamType.CATEGORICAL:
                gene.value = rng.choice(gene.param.choices)
                continue
            # Work in encoded [0, 1] space
            x = gene.as_float()
            u = rng.random()
            if u <= 0.5:
                delta_q = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0
            else:
                delta_q = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
            x_new = max(0.0, min(1.0, x + delta_q))
            gene.value = gene.param.decode_float(x_new)
    return child


def simulated_binary_crossover(
    parent1: Chromosome, parent2: Chromosome, eta: float, rng: random.Random
) -> tuple[Chromosome, Chromosome]:
    """Simulated binary crossover (SBX). Higher ``eta`` keeps children closer to parents."""
    v1 = parent1.to_float_vector()
    v2 = parent2.to_float_vector()
    params = [g.param for g in parent1.genes]

    c1_vec = []
    c2_vec = []
    for x1, x2 in zip(v1, v2):
        if abs(x1 - x2) < 1e-10:
            c1_vec.append(x1)
            c2_vec.append(x2)
            continue
        if x1 > x2:
            x1, x2 = x2, x1
        u = rng.random()
        # Spread factor
        if u <= 0.5:
            beta = (2.0 * u) ** (1.0 / (eta + 1.0))
        else:
            beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))
        c1 = 0.5 * ((1 + beta) * x1 + (1 - beta) * x2)
        c2 = 0.5 * ((1 - beta) * x1 + (1 + beta) * x2)
        c1_vec.append(max(0.0, min(1.0, c1)))
        c2_vec.append(max(0.0, min(1.0, c2)))

    return (
        Chromosome.from_float_vector(params, c1_vec, random.Random(rng.random())),
        Chromosome.from_float_vector(params, c2_vec, random.Random(rng.random())),
    )
