"""FCI implementation for the Auger workflow."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qsceom_spectroscopy.auger.configuration_analysis import (
    ConfigurationWeights,
    summarize_spatial_configuration_weights,
)
from qsceom_spectroscopy.auger.diagnostics import DipStateDiagnostics
from qsceom_spectroscopy.auger.selection import resolve_selected_initial_state
from qsceom_spectroscopy.errors import InputValidationError
from qsceom_spectroscopy.fci.active_space import (
    build_fci_active_space_integrals,
    build_fci_space_integrals,
    compute_fci_energy_offset_hartree,
    compute_fci_space_energy_offset_hartree,
)
from qsceom_spectroscopy.flow import (
    ChannelStateSet,
    EomStateSet,
    IrrepStateBlock,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
    TransitionRdm2,
    TransitionRdm2Block,
    validate_eom_state_set,
    validate_spatial_rdm1,
    validate_transition_rdm2,
)
from qsceom_spectroscopy.run_config import AugerTaskConfig, RunConfig


def _build_spin_targeted_double_ionized_solver(
    *,
    template_cisolver,
    s2_target: float,
):
    from pyscf import fci
    from pyscf.fci import addons

    solver = fci.direct_spin1.FCI()
    for attribute_name in ("conv_tol", "max_cycle", "max_space", "lindep"):
        if hasattr(template_cisolver, attribute_name) and hasattr(solver, attribute_name):
            setattr(solver, attribute_name, getattr(template_cisolver, attribute_name))

    # Davidson roots from plain direct_spin1 can be noticeably spin contaminated
    # for larger root batches. Apply a spin penalty so the subsequent strict
    # S^2 filter sees the intended spin manifold.
    addons.fix_spin_(solver, ss=float(s2_target), shift=0.5)
    return solver


def _compute_corefilled_double_ionized_states(
    *,
    cisolver,
    h1e_mo: np.ndarray,
    eri_mo: np.ndarray,
    spatial_orbital_count: int,
    active_electron_counts_double_ionized: tuple[int, int],
    state_count: int,
    s2_target: float,
    s2_tolerance: float,
    core_hole_active_index: int,
) -> tuple[np.ndarray, tuple[object, ...]]:
    """Solve and strictly filter core-filled double-ionized CASCI roots.

    A spin-penalized solver generates candidate CI vectors; accepted roots are
    re-evaluated with the physical Hamiltonian before their Hartree energies and
    CI vectors are returned.
    """

    from qsceom_spectroscopy.fci.fci_utils import corefilled_fci

    spin_targeted_cisolver = _build_spin_targeted_double_ionized_solver(
        template_cisolver=cisolver,
        s2_target=s2_target,
    )
    energies_raw, ci_vectors_raw = corefilled_fci(
        spin_targeted_cisolver,
        h1e_mo,
        eri_mo,
        active_electron_counts_double_ionized,
        core_orb=core_hole_active_index,
        nroots=state_count,
        max_cycle=160,
    )
    energies_all = np.atleast_1d(np.asarray(energies_raw, dtype=float))
    if isinstance(ci_vectors_raw, np.ndarray):
        ci_candidates = (ci_vectors_raw,)
    elif isinstance(ci_vectors_raw, (list, tuple)):
        ci_candidates = tuple(ci_vectors_raw)
    else:
        ci_candidates = (ci_vectors_raw,)

    kept_energies: list[float] = []
    kept_cis: list[object] = []
    for energy_hartree, ci_vector in zip(energies_all, ci_candidates):
        s2_value, _ = spin_targeted_cisolver.spin_square(
            ci_vector,
            spatial_orbital_count,
            active_electron_counts_double_ionized,
        )
        if abs(float(s2_value) - s2_target) >= s2_tolerance:
            continue

        physical_energy_hartree = float(
            cisolver.energy(
                h1e_mo,
                eri_mo,
                ci_vector,
                spatial_orbital_count,
                active_electron_counts_double_ionized,
            )
        )
        kept_energies.append(physical_energy_hartree)
        kept_cis.append(ci_vector)

    if not kept_energies:
        raise InputValidationError(
            "No double-ionized states remain after spin filtering in the "
            "core-filled CASCI space"
        )
    return np.asarray(kept_energies, dtype=float), tuple(kept_cis)


@dataclass(frozen=True)
class FCIGroundEnergyDiagnostics:
    """Frozen-core FCI energy decomposition used for solver comparison."""

    active_spatial_orbitals: tuple[int, ...]
    active_electron_counts: tuple[int, int]
    frozen_core_spatial_orbitals: tuple[int, ...]
    active_electronic_energy_hartree: float
    energy_offset_hartree: float
    total_energy_hartree: float


def _compute_emitter_core_frozen_ground_energy(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
) -> FCIGroundEnergyDiagnostics:
    """Compute the exact ground energy in the GQE-style frozen-core space."""

    from pyscf import fci

    comparison_frozen_orbitals = tuple(
        sorted(
            {
                *orbital_space.frozen_core_spatial_orbitals,
                orbital_space.core_hole_spatial_orbital,
            }
        )
    )
    for frozen_orbital in comparison_frozen_orbitals:
        occupation = float(molecule_setup.mo_occupation_numbers[frozen_orbital])
        if abs(occupation - 2.0) > 1.0e-8:
            raise InputValidationError(
                "FCI emitter-core-frozen comparison requires doubly occupied "
                f"orbitals; orbital {frozen_orbital} has occupation {occupation:.8f}"
            )

    active_spatial_orbitals = tuple(
        orbital
        for orbital in range(molecule_setup.full_spatial_orbital_count)
        if orbital not in comparison_frozen_orbitals
    )
    frozen_count = len(comparison_frozen_orbitals)
    active_electron_counts = (
        molecule_setup.electron_counts_full[0] - frozen_count,
        molecule_setup.electron_counts_full[1] - frozen_count,
    )
    if not active_spatial_orbitals or min(active_electron_counts) < 0:
        raise InputValidationError("FCI emitter-core-frozen comparison has no valid active space")

    h1e_mo, eri_mo, _, _ = build_fci_space_integrals(
        molecule_setup,
        active_spatial_orbitals=active_spatial_orbitals,
        active_electron_counts=active_electron_counts,
        frozen_core_spatial_orbitals=comparison_frozen_orbitals,
    )
    energy_raw, _ = fci.direct_spin1.FCI().kernel(
        h1e_mo,
        eri_mo,
        len(active_spatial_orbitals),
        active_electron_counts,
        nroots=1,
    )
    active_electronic_energy_hartree = float(np.asarray(energy_raw).reshape(-1)[0])
    energy_offset_hartree = compute_fci_space_energy_offset_hartree(
        molecule_setup,
        active_spatial_orbitals=active_spatial_orbitals,
        frozen_core_spatial_orbitals=comparison_frozen_orbitals,
    )
    return FCIGroundEnergyDiagnostics(
        active_spatial_orbitals=active_spatial_orbitals,
        active_electron_counts=active_electron_counts,
        frozen_core_spatial_orbitals=comparison_frozen_orbitals,
        active_electronic_energy_hartree=active_electronic_energy_hartree,
        energy_offset_hartree=energy_offset_hartree,
        total_energy_hartree=(active_electronic_energy_hartree + energy_offset_hartree),
    )


@dataclass
class FCIAugerPayload:
    """Mutable FCI solver state shared across the staged Auger calculation."""

    cisolver: object
    ground_state_ci: object
    active_spatial_orbitals: tuple[int, ...]
    active_electron_counts: tuple[int, int]
    ground_state_electronic_energy_hartree: float
    ground_state_energy_offset_hartree: float
    ground_state_total_energy_hartree: float
    emitter_core_frozen_comparison: FCIGroundEnergyDiagnostics
    core_ionized_energies_hartree: np.ndarray = field(default_factory=lambda: np.zeros(0))
    core_ionized_cis: tuple[object, ...] = ()
    singlet_energies_hartree: np.ndarray = field(default_factory=lambda: np.zeros(0))
    singlet_cis: tuple[object, ...] = ()
    triplet_energies_hartree: np.ndarray = field(default_factory=lambda: np.zeros(0))
    triplet_cis: tuple[object, ...] = ()


def _resolve_ci_configuration_weights(
    ci_vector: np.ndarray,
    *,
    active_spatial_orbitals: tuple[int, ...],
    reference_occupations: tuple[int, ...],
    electron_counts: tuple[int, int],
) -> ConfigurationWeights:
    """Resolve determinant norm by excitation rank and dominant 2h holes."""

    from pyscf.fci import cistring

    orbital_count = len(active_spatial_orbitals)
    alpha_strings = np.asarray(
        cistring.make_strings(range(orbital_count), electron_counts[0]),
        dtype=np.int64,
    )
    beta_strings = np.asarray(
        cistring.make_strings(range(orbital_count), electron_counts[1]),
        dtype=np.int64,
    )
    coefficients = np.asarray(ci_vector, dtype=complex).reshape(
        len(alpha_strings),
        len(beta_strings),
    )
    norm = float(np.sum(np.abs(coefficients) ** 2))
    if norm <= 0.0:
        raise ValueError("FCI CI vector must have nonzero norm")

    occupation_weights: dict[tuple[int, ...], float] = {}
    for alpha_address, alpha_string in enumerate(alpha_strings):
        for beta_address, beta_string in enumerate(beta_strings):
            probability = float(abs(coefficients[alpha_address, beta_address]) ** 2) / norm
            if probability <= 0.0:
                continue
            occupations = tuple(
                ((int(alpha_string) >> orbital) & 1)
                + ((int(beta_string) >> orbital) & 1)
                for orbital in range(orbital_count)
            )
            occupation_weights[occupations] = (
                occupation_weights.get(occupations, 0.0) + probability
            )
    return summarize_spatial_configuration_weights(
        occupation_weights,
        spatial_orbitals=active_spatial_orbitals,
        reference_occupations=reference_occupations,
    )


def _build_fci_dip_diagnostics(
    *,
    molecule_setup: MoleculeSetup,
    payload: FCIAugerPayload,
    hole_threshold: float,
) -> tuple[DipStateDiagnostics, ...]:
    """Build spin and occupation diagnostics directly from CASCI vectors."""

    from qsceom_spectroscopy.auger.spin_policy import spin_contamination

    spatial_orbital_count = len(payload.active_spatial_orbitals)
    double_ionized_electron_counts = (
        payload.active_electron_counts[0] - 1,
        payload.active_electron_counts[1] - 1,
    )
    active_index_by_full = {
        full_index: active_index
        for active_index, full_index in enumerate(payload.active_spatial_orbitals)
    }
    occupied_spatial_orbitals = tuple(
        full_index
        for full_index in payload.active_spatial_orbitals
        if float(molecule_setup.mo_occupation_numbers[full_index]) > 1.0e-8
    )
    for full_index in occupied_spatial_orbitals:
        reference_occupation = float(molecule_setup.mo_occupation_numbers[full_index])
        if abs(reference_occupation - 2.0) > 1.0e-8:
            raise InputValidationError(
                "FCI Auger hole diagnostics currently require a closed-shell reference; "
                f"orbital {full_index} has occupation {reference_occupation:.8f}"
            )

    reference_occupations = tuple(
        int(round(float(molecule_setup.mo_occupation_numbers[full_index])))
        for full_index in payload.active_spatial_orbitals
    )

    diagnostics: list[DipStateDiagnostics] = []
    for block_label, spin_label, multiplicity, energies, ci_vectors in (
        (
            "singlet",
            "Singlet",
            1,
            payload.singlet_energies_hartree,
            payload.singlet_cis,
        ),
        (
            "triplet",
            "Triplet",
            3,
            payload.triplet_energies_hartree,
            payload.triplet_cis,
        ),
    ):
        if not ci_vectors:
            continue
        state_count = len(ci_vectors)
        occupations = np.zeros(
            (state_count, len(occupied_spatial_orbitals)),
            dtype=float,
        )
        s2_values = np.zeros(state_count, dtype=float)
        dominant_two_hole_orbitals: list[tuple[int, ...]] = []
        dominant_two_hole_weights = np.zeros(state_count, dtype=float)
        total_two_hole_weights = np.zeros(state_count, dtype=float)
        dominant_two_hole_conditional_weights = np.zeros(state_count, dtype=float)
        total_three_hole_one_particle_weights = np.zeros(state_count, dtype=float)
        total_four_hole_two_particle_weights = np.zeros(state_count, dtype=float)
        total_higher_excitation_weights = np.zeros(state_count, dtype=float)
        for state_index, ci_vector in enumerate(ci_vectors):
            rdm1 = np.asarray(
                payload.cisolver.make_rdm1(
                    ci_vector,
                    spatial_orbital_count,
                    double_ionized_electron_counts,
                )
            )
            if rdm1.shape != (spatial_orbital_count, spatial_orbital_count):
                raise ValueError(
                    f"FCI one-particle RDM has shape {rdm1.shape}, expected "
                    f"({spatial_orbital_count}, {spatial_orbital_count})"
                )
            diagonal = np.diag(rdm1)
            if np.max(np.abs(np.imag(diagonal)), initial=0.0) > 1.0e-10:
                raise ValueError("FCI orbital occupations are unexpectedly complex")
            diagonal = np.asarray(np.real(diagonal), dtype=float)
            occupations[state_index] = [
                diagonal[active_index_by_full[full_index]]
                for full_index in occupied_spatial_orbitals
            ]
            s2_value, _ = payload.cisolver.spin_square(
                ci_vector,
                spatial_orbital_count,
                double_ionized_electron_counts,
            )
            s2_values[state_index] = float(s2_value)
            configuration_weights = _resolve_ci_configuration_weights(
                np.asarray(ci_vector),
                active_spatial_orbitals=payload.active_spatial_orbitals,
                reference_occupations=reference_occupations,
                electron_counts=double_ionized_electron_counts,
            )
            dominant_two_hole_orbitals.append(
                configuration_weights.dominant_two_hole_orbitals
            )
            dominant_two_hole_weights[state_index] = (
                configuration_weights.dominant_two_hole_weight
            )
            total_two_hole_weights[state_index] = configuration_weights.total_two_hole_weight
            dominant_two_hole_conditional_weights[state_index] = (
                configuration_weights.dominant_two_hole_conditional_weight
            )
            total_three_hole_one_particle_weights[state_index] = (
                configuration_weights.total_three_hole_one_particle_weight
            )
            total_four_hole_two_particle_weights[state_index] = (
                configuration_weights.total_four_hole_two_particle_weight
            )
            total_higher_excitation_weights[state_index] = (
                configuration_weights.total_higher_excitation_weight
            )

        hole_orbitals = tuple(
            tuple(
                full_index
                for full_index, occupation in zip(
                    occupied_spatial_orbitals,
                    state_occupations,
                )
                if 2.0 - float(occupation) > float(hole_threshold)
            )
            for state_occupations in occupations
        )
        diagnostics.append(
            DipStateDiagnostics(
                irrep_label=block_label,
                s2_expectation_values=s2_values,
                state_energies_hartree=np.asarray(energies, dtype=float),
                spin_labels=tuple(spin_label for _ in range(state_count)),
                spin_multiplicities=tuple(multiplicity for _ in range(state_count)),
                occupations=occupations,
                occupied_spatial_orbitals=occupied_spatial_orbitals,
                hole_orbitals=hole_orbitals,
                spin_contamination=spin_contamination(s2_values),
                dominant_two_hole_orbitals=tuple(dominant_two_hole_orbitals),
                dominant_two_hole_weights=dominant_two_hole_weights,
                total_two_hole_weights=total_two_hole_weights,
                dominant_two_hole_conditional_weights=(
                    dominant_two_hole_conditional_weights
                ),
                total_three_hole_one_particle_weights=(
                    total_three_hole_one_particle_weights
                ),
                total_four_hole_two_particle_weights=(
                    total_four_hole_two_particle_weights
                ),
                total_higher_excitation_weights=total_higher_excitation_weights,
            )
        )
    return tuple(diagnostics)


class _FCIAugerCalculation:
    """Stage the FCI Auger reference, ionic states, and transition data."""

    def prepare_reference_state(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        config: RunConfig,
    ) -> PreparedReferenceState:
        """Solve the active-space neutral reference and retain its CI vector."""

        from pyscf import fci

        h1e_mo, eri_mo, active_electron_counts, active_spatial_orbitals = (
            build_fci_active_space_integrals(molecule_setup, orbital_space)
        )
        cisolver = fci.direct_spin1.FCI()
        ground_state_energy_raw, ground_state_ci = cisolver.kernel(
            h1e_mo,
            eri_mo,
            len(active_spatial_orbitals),
            active_electron_counts,
            nroots=1,
        )
        if isinstance(ground_state_energy_raw, np.ndarray):
            ground_state_energy_hartree = float(ground_state_energy_raw[0])
        else:
            ground_state_energy_hartree = float(ground_state_energy_raw)
        energy_offset_hartree = compute_fci_energy_offset_hartree(
            molecule_setup,
            orbital_space,
        )
        ground_state_total_energy_hartree = (
            ground_state_energy_hartree + energy_offset_hartree
        )
        print(
            "  FCI reference total energy: "
            f"{ground_state_total_energy_hartree:.12f} Ha "
            f"(active electronic={ground_state_energy_hartree:.12f} Ha, "
            f"offset={energy_offset_hartree:.12f} Ha)"
        )
        emitter_core_frozen_comparison = _compute_emitter_core_frozen_ground_energy(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
        )
        print(
            "  FCI emitter-core-frozen comparison energy: "
            f"{emitter_core_frozen_comparison.total_energy_hartree:.12f} Ha "
            f"({len(emitter_core_frozen_comparison.active_spatial_orbitals)} orbitals, "
            f"{sum(emitter_core_frozen_comparison.active_electron_counts)} electrons)"
        )
        reference_rdm1_spatial = cisolver.make_rdm1(
            ground_state_ci,
            len(active_spatial_orbitals),
            active_electron_counts,
        )
        validate_spatial_rdm1(
            np.asarray(reference_rdm1_spatial, dtype=float),
            expected_electron_count=sum(active_electron_counts),
        )
        return PreparedReferenceState(
            solver_name="fci",
            reference_energy_hartree=ground_state_energy_hartree,
            reference_active_spatial_orbital_count=len(active_spatial_orbitals),
            reference_active_electron_counts=active_electron_counts,
            reference_rdm1_spatial=np.asarray(reference_rdm1_spatial, dtype=float),
            solver_state_payload=FCIAugerPayload(
                cisolver=cisolver,
                ground_state_ci=ground_state_ci,
                active_spatial_orbitals=active_spatial_orbitals,
                active_electron_counts=active_electron_counts,
                ground_state_electronic_energy_hartree=ground_state_energy_hartree,
                ground_state_energy_offset_hartree=energy_offset_hartree,
                ground_state_total_energy_hartree=ground_state_total_energy_hartree,
                emitter_core_frozen_comparison=emitter_core_frozen_comparison,
            ),
        )

    def compute_eom_states(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        reference_state: PreparedReferenceState,
        config: RunConfig,
    ) -> EomStateSet:
        """Compute core-ionized and spin-filtered double-ionized FCI roots."""

        from qsceom_spectroscopy.fci.fci_utils import (
            corehole_fci,
            filter_fci_roots_by_s2,
        )

        task = config.task
        if not isinstance(task, AugerTaskConfig):
            raise TypeError("Auger FCI calculation requires AugerTaskConfig")

        payload = reference_state.solver_state_payload
        if not isinstance(payload, FCIAugerPayload):
            raise TypeError("Auger FCI calculation requires FCIAugerPayload")

        h1e_mo, eri_mo, active_electron_counts, _ = build_fci_active_space_integrals(
            molecule_setup,
            orbital_space,
        )
        core_hole_active_index = orbital_space.core_hole_eom_active_index
        requested_final_blocks = set(task.eom.final_irreps)

        core_ionized_energies_hartree, core_ionized_cis = corehole_fci(
            payload.cisolver,
            h1e_mo,
            eri_mo,
            active_electron_counts,
            core_orb=core_hole_active_index,
            nroots=task.eom.core_ionized_state_count,
            max_cycle=160,
            hole_spin="beta",
        )
        core_ionized_energies_hartree, core_ionized_cis = filter_fci_roots_by_s2(
            payload.cisolver,
            core_ionized_energies_hartree,
            core_ionized_cis,
            spatial_orbital_count=len(payload.active_spatial_orbitals),
            electron_counts=(active_electron_counts[0], active_electron_counts[1] - 1),
            target_s2=0.75,
            tolerance=0.2,
            state_label="core-ionized doublet",
        )
        double_ionized_electron_counts = (
            active_electron_counts[0] - 1,
            active_electron_counts[1] - 1,
        )
        if "singlet" in requested_final_blocks:
            singlet_energies_hartree, singlet_cis = _compute_corefilled_double_ionized_states(
                cisolver=payload.cisolver,
                h1e_mo=h1e_mo,
                eri_mo=eri_mo,
                spatial_orbital_count=len(payload.active_spatial_orbitals),
                active_electron_counts_double_ionized=double_ionized_electron_counts,
                state_count=task.eom.double_ionized_state_count,
                s2_target=0.0,
                s2_tolerance=task.eom.double_ionized_s2_tolerance,
                core_hole_active_index=core_hole_active_index,
            )
        else:
            singlet_energies_hartree, singlet_cis = np.zeros(0), ()
        if "triplet" in requested_final_blocks:
            triplet_energies_hartree, triplet_cis = _compute_corefilled_double_ionized_states(
                cisolver=payload.cisolver,
                h1e_mo=h1e_mo,
                eri_mo=eri_mo,
                spatial_orbital_count=len(payload.active_spatial_orbitals),
                active_electron_counts_double_ionized=double_ionized_electron_counts,
                state_count=task.eom.double_ionized_state_count,
                s2_target=2.0,
                s2_tolerance=task.eom.double_ionized_s2_tolerance,
                core_hole_active_index=core_hole_active_index,
            )
        else:
            triplet_energies_hartree, triplet_cis = np.zeros(0), ()

        payload.core_ionized_energies_hartree = np.asarray(
            core_ionized_energies_hartree, dtype=float
        )
        payload.core_ionized_cis = tuple(core_ionized_cis)
        payload.singlet_energies_hartree = np.asarray(singlet_energies_hartree, dtype=float)
        payload.singlet_cis = tuple(singlet_cis)
        payload.triplet_energies_hartree = np.asarray(triplet_energies_hartree, dtype=float)
        payload.triplet_cis = tuple(triplet_cis)

        final_state_blocks: list[IrrepStateBlock] = []
        if payload.singlet_cis:
            final_state_blocks.append(
                IrrepStateBlock(
                    irrep_label="singlet",
                    excitation_operators=(),
                    state_energies_hartree=payload.singlet_energies_hartree,
                    eigenvectors=None,
                    spin_labels=tuple(
                        "Singlet" for _ in range(len(payload.singlet_energies_hartree))
                    ),
                    spin_multiplicities=tuple(
                        1 for _ in range(len(payload.singlet_energies_hartree))
                    ),
                )
            )
        if payload.triplet_cis:
            final_state_blocks.append(
                IrrepStateBlock(
                    irrep_label="triplet",
                    excitation_operators=(),
                    state_energies_hartree=payload.triplet_energies_hartree,
                    eigenvectors=None,
                    spin_labels=tuple(
                        "Triplet" for _ in range(len(payload.triplet_energies_hartree))
                    ),
                    spin_multiplicities=tuple(
                        3 for _ in range(len(payload.triplet_energies_hartree))
                    ),
                )
            )

        return EomStateSet(
            channels=(
                ChannelStateSet(
                    channel_label="core_ionized",
                    electron_count_change=-1,
                    active_spatial_orbitals=payload.active_spatial_orbitals,
                    state_blocks=(
                        IrrepStateBlock(
                            irrep_label="core_ionized",
                            excitation_operators=(),
                            state_energies_hartree=payload.core_ionized_energies_hartree,
                            eigenvectors=None,
                            spin_labels=tuple(
                                "Doublet" for _ in range(len(payload.core_ionized_energies_hartree))
                            ),
                            spin_multiplicities=tuple(
                                2 for _ in range(len(payload.core_ionized_energies_hartree))
                            ),
                        ),
                    ),
                ),
                ChannelStateSet(
                    channel_label="double_ionized",
                    electron_count_change=-2,
                    active_spatial_orbitals=payload.active_spatial_orbitals,
                    state_blocks=tuple(final_state_blocks),
                ),
            )
        )

    def compute_transition_data(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        reference_state: PreparedReferenceState,
        eom_states: EomStateSet,
        config: RunConfig,
    ) -> TransitionRdm2:
        """Build spatial Auger transition matrices for the selected initial root."""

        from qsceom_spectroscopy.fci.fci_utils import compute_auger_rdm_fci

        payload = reference_state.solver_state_payload
        if not isinstance(payload, FCIAugerPayload):
            raise TypeError("Auger FCI calculation requires FCIAugerPayload")
        initial_irrep_label, initial_state_index, _ = resolve_selected_initial_state(
            config,
            {"core_ionized": payload.core_ionized_energies_hartree},
        )
        if initial_irrep_label != "core_ionized":
            raise ValueError(
                "Auger FCI requires task.eom.selected_initial_state.irrep='core_ionized'"
            )

        valence_spatial_orbitals = orbital_space.eom_valence_spatial_orbitals
        valence_active_indices = tuple(
            orbital_space.full_to_eom_active[spatial_orbital]
            for spatial_orbital in valence_spatial_orbitals
        )
        singlet_rdm_values = np.zeros(
            (
                1,
                len(payload.singlet_cis),
                len(valence_spatial_orbitals),
                len(valence_spatial_orbitals),
            ),
            dtype=float,
        )
        triplet_rdm_values = np.zeros(
            (
                1,
                len(payload.triplet_cis),
                len(valence_spatial_orbitals),
                len(valence_spatial_orbitals),
            ),
            dtype=float,
        )

        singlet_rdm_full = compute_auger_rdm_fci(
            payload.core_ionized_cis[initial_state_index],
            list(payload.singlet_cis),
            len(payload.active_spatial_orbitals),
            payload.active_electron_counts[0],
            payload.active_electron_counts[1],
            core_idx=orbital_space.core_hole_eom_active_index,
        )
        triplet_rdm_full = compute_auger_rdm_fci(
            payload.core_ionized_cis[initial_state_index],
            list(payload.triplet_cis),
            len(payload.active_spatial_orbitals),
            payload.active_electron_counts[0],
            payload.active_electron_counts[1],
            core_idx=orbital_space.core_hole_eom_active_index,
        )

        for final_state_index, spatial_matrix in enumerate(singlet_rdm_full):
            singlet_rdm_values[0, final_state_index] = np.asarray(spatial_matrix)[
                np.ix_(valence_active_indices, valence_active_indices)
            ]
        for final_state_index, spatial_matrix in enumerate(triplet_rdm_full):
            triplet_rdm_values[0, final_state_index] = np.asarray(spatial_matrix)[
                np.ix_(valence_active_indices, valence_active_indices)
            ]

        transition_blocks: list[TransitionRdm2Block] = []
        if payload.singlet_cis:
            transition_blocks.append(
                TransitionRdm2Block(
                    initial_irrep_label="core_ionized",
                    final_irrep_label="singlet",
                    initial_state_energies_hartree=np.asarray(
                        [payload.core_ionized_energies_hartree[initial_state_index]],
                        dtype=float,
                    ),
                    final_state_energies_hartree=payload.singlet_energies_hartree,
                    values=singlet_rdm_values,
                    final_state_spin_labels=tuple(
                        "Singlet" for _ in range(len(payload.singlet_energies_hartree))
                    ),
                    final_state_spin_multiplicities=tuple(
                        1 for _ in range(len(payload.singlet_energies_hartree))
                    ),
                )
            )
        if payload.triplet_cis:
            transition_blocks.append(
                TransitionRdm2Block(
                    initial_irrep_label="core_ionized",
                    final_irrep_label="triplet",
                    initial_state_energies_hartree=np.asarray(
                        [payload.core_ionized_energies_hartree[initial_state_index]],
                        dtype=float,
                    ),
                    final_state_energies_hartree=payload.triplet_energies_hartree,
                    values=triplet_rdm_values,
                    final_state_spin_labels=tuple(
                        "Triplet" for _ in range(len(payload.triplet_energies_hartree))
                    ),
                    final_state_spin_multiplicities=tuple(
                        3 for _ in range(len(payload.triplet_energies_hartree))
                    ),
                )
            )

        return TransitionRdm2(
            source_label="core_ionized",
            target_label="double_ionized",
            core_hole_spatial_orbital=orbital_space.core_hole_spatial_orbital,
            valence_spatial_orbitals=valence_spatial_orbitals,
            blocks=tuple(transition_blocks),
        )


def run_fci_auger(
    *,
    config: RunConfig,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
):
    """Run the complete FCI Auger calculation in scientific stage order."""

    from qsceom_spectroscopy.auger.workflow import assemble_auger_result

    calculation = _FCIAugerCalculation()
    reference_state = calculation.prepare_reference_state(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        config=config,
    )
    eom_states = calculation.compute_eom_states(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        config=config,
    )
    validate_eom_state_set(eom_states)
    transition_rdm2 = calculation.compute_transition_data(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        config=config,
    )
    validate_transition_rdm2(transition_rdm2)
    payload = reference_state.solver_state_payload
    if not isinstance(payload, FCIAugerPayload):
        raise TypeError("Auger FCI calculation requires FCIAugerPayload")
    dip_diagnostics = _build_fci_dip_diagnostics(
        molecule_setup=molecule_setup,
        payload=payload,
        hole_threshold=float(config.task.eom.hole_threshold),
    )
    reference_diagnostics = {
        "solver": "fci",
        "energy_convention": (
            "total_energy_hartree = active_electronic_energy_hartree "
            "+ energy_offset_hartree"
        ),
        "active_electronic_energy_hartree": (
            payload.ground_state_electronic_energy_hartree
        ),
        "energy_offset_hartree": payload.ground_state_energy_offset_hartree,
        "total_energy_hartree": payload.ground_state_total_energy_hartree,
        "nuclear_repulsion_energy_hartree": (
            molecule_setup.nuclear_repulsion_energy_hartree
        ),
        "active_spatial_orbitals": payload.active_spatial_orbitals,
        "active_spatial_orbital_count": len(payload.active_spatial_orbitals),
        "active_electron_counts": payload.active_electron_counts,
        "frozen_core_spatial_orbitals": orbital_space.frozen_core_spatial_orbitals,
        "emitter_core_frozen_comparison": {
            "active_electronic_energy_hartree": (
                payload.emitter_core_frozen_comparison.active_electronic_energy_hartree
            ),
            "energy_offset_hartree": (
                payload.emitter_core_frozen_comparison.energy_offset_hartree
            ),
            "total_energy_hartree": (
                payload.emitter_core_frozen_comparison.total_energy_hartree
            ),
            "active_spatial_orbitals": (
                payload.emitter_core_frozen_comparison.active_spatial_orbitals
            ),
            "active_spatial_orbital_count": len(
                payload.emitter_core_frozen_comparison.active_spatial_orbitals
            ),
            "active_electron_counts": (
                payload.emitter_core_frozen_comparison.active_electron_counts
            ),
            "frozen_core_spatial_orbitals": (
                payload.emitter_core_frozen_comparison.frozen_core_spatial_orbitals
            ),
        },
    }
    return assemble_auger_result(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        transition_rdm2=transition_rdm2,
        reference_diagnostics=reference_diagnostics,
        dip_diagnostics=dip_diagnostics,
    )


__all__ = ["run_fci_auger"]
