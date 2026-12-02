"""Determinant-resolved spatial-configuration analysis for Auger final states."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfigurationWeights:
    """Wave-function norm resolved into 2h and higher excitation ranks."""

    dominant_two_hole_orbitals: tuple[int, ...]
    dominant_two_hole_weight: float
    total_two_hole_weight: float
    dominant_two_hole_conditional_weight: float
    total_three_hole_one_particle_weight: float
    total_four_hole_two_particle_weight: float
    total_higher_excitation_weight: float


def summarize_spatial_configuration_weights(
    occupation_weights: Mapping[tuple[int, ...], float],
    *,
    spatial_orbitals: Sequence[int],
    reference_occupations: Sequence[int],
) -> ConfigurationWeights:
    """Resolve normalized spatial-occupation weights by excitation rank."""

    orbitals = tuple(int(orbital) for orbital in spatial_orbitals)
    reference = tuple(int(occupation) for occupation in reference_occupations)
    if len(orbitals) != len(reference):
        raise ValueError("spatial_orbitals and reference_occupations must have equal lengths")
    if any(occupation not in {0, 1, 2} for occupation in reference):
        raise ValueError("reference spatial occupations must be 0, 1, or 2")

    norm = float(sum(float(weight) for weight in occupation_weights.values()))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("spatial-configuration weights must have positive finite norm")

    rank_weights: defaultdict[int, float] = defaultdict(float)
    two_hole_weights: defaultdict[tuple[int, ...], float] = defaultdict(float)
    for occupations_raw, weight_raw in occupation_weights.items():
        occupations = tuple(int(occupation) for occupation in occupations_raw)
        if len(occupations) != len(reference):
            raise ValueError("spatial occupation pattern has an unexpected length")
        if any(occupation not in {0, 1, 2} for occupation in occupations):
            raise ValueError("spatial occupations must be 0, 1, or 2")
        probability = float(weight_raw) / norm
        if probability < 0.0 or not np.isfinite(probability):
            raise ValueError("spatial-configuration weights must be finite and non-negative")
        if probability == 0.0:
            continue

        excitation_rank = sum(
            max(0, occupation - reference_occupation)
            for occupation, reference_occupation in zip(occupations, reference)
        )
        rank_weights[int(excitation_rank)] += probability
        if excitation_rank != 0:
            continue
        holes = tuple(
            full_orbital
            for full_orbital, occupation, reference_occupation in zip(
                orbitals,
                occupations,
                reference,
            )
            for _ in range(max(0, reference_occupation - occupation))
        )
        if len(holes) != 2:
            raise ValueError("zero-particle DIP configuration does not contain exactly two holes")
        two_hole_weights[holes] += probability

    total_two_hole_weight = float(rank_weights[0])
    if two_hole_weights:
        dominant_holes, dominant_weight = min(
            two_hole_weights.items(),
            key=lambda item: (-item[1], item[0]),
        )
        conditional_weight = float(dominant_weight / total_two_hole_weight)
    else:
        dominant_holes = ()
        dominant_weight = 0.0
        conditional_weight = 0.0
    return ConfigurationWeights(
        dominant_two_hole_orbitals=dominant_holes,
        dominant_two_hole_weight=float(dominant_weight),
        total_two_hole_weight=total_two_hole_weight,
        dominant_two_hole_conditional_weight=conditional_weight,
        total_three_hole_one_particle_weight=float(rank_weights[1]),
        total_four_hole_two_particle_weight=float(rank_weights[2]),
        total_higher_excitation_weight=float(
            sum(weight for rank, weight in rank_weights.items() if rank >= 3)
        ),
    )


def resolve_statevector_configuration_weights(
    statevector: np.ndarray,
    *,
    spatial_orbital_count: int,
    reference_occupations: Sequence[int],
) -> ConfigurationWeights:
    """Resolve an interleaved-spin JW statevector by spatial configuration."""

    orbital_count = int(spatial_orbital_count)
    state = np.asarray(statevector, dtype=complex).reshape(-1)
    expected_dimension = 1 << (2 * orbital_count)
    if state.size != expected_dimension:
        raise ValueError(
            f"statevector dimension {state.size} does not match "
            f"spatial_orbital_count={orbital_count}"
        )
    probabilities = np.abs(state) ** 2
    occupation_weights: defaultdict[tuple[int, ...], float] = defaultdict(float)
    for basis_index in np.flatnonzero(probabilities):
        occupations = tuple(
            ((int(basis_index) >> (2 * orbital)) & 1)
            + ((int(basis_index) >> (2 * orbital + 1)) & 1)
            for orbital in range(orbital_count)
        )
        occupation_weights[occupations] += float(probabilities[basis_index])
    return summarize_spatial_configuration_weights(
        occupation_weights,
        spatial_orbitals=tuple(range(orbital_count)),
        reference_occupations=reference_occupations,
    )


__all__ = [
    "ConfigurationWeights",
    "resolve_statevector_configuration_weights",
    "summarize_spatial_configuration_weights",
]
