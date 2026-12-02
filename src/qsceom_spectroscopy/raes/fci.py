"""FCI implementation for the RAES workflow."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qsceom_spectroscopy.fci.active_space import build_fci_active_space_integrals
from qsceom_spectroscopy.flow import (
    ChannelStateSet,
    EomStateSet,
    IrrepStateBlock,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
    StateLocator,
    TransitionRdm2,
    TransitionRdm2Block,
    validate_eom_state_set,
    validate_spatial_rdm1,
    validate_transition_rdm2,
)
from qsceom_spectroscopy.run_config import RaesTaskConfig, RunConfig


@dataclass
class FCIRaesPayload:
    """Mutable FCI solver state shared across the staged RAES calculation."""

    cisolver: object
    ground_state_ci: object
    active_spatial_orbitals: tuple[int, ...]
    active_electron_counts: tuple[int, int]
    core_excited_energies_hartree: np.ndarray = field(default_factory=lambda: np.zeros(0))
    core_excited_cis: tuple[object, ...] = ()
    valence_ionized_energies_hartree: np.ndarray = field(default_factory=lambda: np.zeros(0))
    valence_ionized_cis: tuple[object, ...] = ()


class _FCIRaesCalculation:
    """Stage the FCI RAES reference, state manifolds, and transition data."""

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
            solver_state_payload=FCIRaesPayload(
                cisolver=cisolver,
                ground_state_ci=ground_state_ci,
                active_spatial_orbitals=active_spatial_orbitals,
                active_electron_counts=active_electron_counts,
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
        """Compute core-excited and valence-ionized FCI state manifolds."""

        from qsceom_spectroscopy.fci.fci_utils import core_excitation_fci, ip_fci

        task = config.task
        if not isinstance(task, RaesTaskConfig):
            raise TypeError("RAES FCI calculation requires RaesTaskConfig")

        payload = reference_state.solver_state_payload
        if not isinstance(payload, FCIRaesPayload):
            raise TypeError("RAES FCI calculation requires FCIRaesPayload")
        h1e_mo, eri_mo, active_electron_counts, _ = build_fci_active_space_integrals(
            molecule_setup,
            orbital_space,
        )
        core_hole_active_index = orbital_space.core_hole_eom_active_index

        core_excited_energies_raw, core_excited_cis_raw = core_excitation_fci(
            payload.cisolver,
            h1e_mo,
            eri_mo,
            active_electron_counts,
            core_orb=core_hole_active_index,
            nroots=task.eom.core_excited_state_count,
            max_cycle=120,
        )
        singlet_roots_by_irrep: dict[str, list[tuple[float, object]]] = {}
        if molecule_setup.use_symmetry:
            from pyscf.fci import addons

            active_irrep_ids = np.asarray(molecule_setup.spatial_irrep_ids_full, dtype=int)[
                list(payload.active_spatial_orbitals)
            ]
            irrep_name_by_id = dict(
                zip(
                    molecule_setup.pyscf_molecule.irrep_id,
                    molecule_setup.pyscf_molecule.irrep_name,
                )
            )
        for energy_hartree, ci_vector in zip(
            np.atleast_1d(np.asarray(core_excited_energies_raw, dtype=float)),
            core_excited_cis_raw,
        ):
            s2_value, _ = payload.cisolver.spin_square(
                ci_vector,
                len(payload.active_spatial_orbitals),
                active_electron_counts,
            )
            if abs(float(s2_value)) >= 1.0e-4:
                continue
            if molecule_setup.use_symmetry:
                irrep_id = int(
                    addons.guess_wfnsym(
                        ci_vector,
                        len(payload.active_spatial_orbitals),
                        active_electron_counts,
                        active_irrep_ids,
                    )
                )
                irrep_label = str(irrep_name_by_id.get(irrep_id, f"id={irrep_id}"))
            else:
                irrep_label = "A"
            singlet_roots_by_irrep.setdefault(irrep_label, []).append(
                (float(energy_hartree), ci_vector)
            )
        for roots in singlet_roots_by_irrep.values():
            roots.sort(key=lambda item: item[0])
        if not singlet_roots_by_irrep:
            raise ValueError(
                "RAES FCI produced no singlet core-excited roots; increase "
                "task.eom.core_excited_state_count"
            )

        requested_irrep = task.eom.selected_core_excited_irrep
        if molecule_setup.use_symmetry and requested_irrep is not None:
            selected_irrep = str(requested_irrep)
        else:
            selected_irrep = min(
                singlet_roots_by_irrep,
                key=lambda label: singlet_roots_by_irrep[label][0][0],
            )
        if selected_irrep not in singlet_roots_by_irrep:
            raise ValueError(
                f"selected_core_excited_irrep {selected_irrep!r} has no singlet FCI roots; "
                f"available irreps: {sorted(singlet_roots_by_irrep)!r}"
            )
        selected_roots = singlet_roots_by_irrep[selected_irrep]
        core_excited_energies_hartree = np.asarray(
            [energy for energy, _ci in selected_roots],
            dtype=float,
        )
        core_excited_cis = tuple(ci for _energy, ci in selected_roots)
        valence_ionized_energies_hartree, valence_ionized_cis = ip_fci(
            h1e_mo,
            eri_mo,
            len(payload.active_spatial_orbitals),
            active_electron_counts,
            cisolver=payload.cisolver,
            nroots=task.eom.valence_ionized_state_count,
            s2_target=0.75,
            s2_tol=0.2,
        )
        payload.core_excited_energies_hartree = np.asarray(
            core_excited_energies_hartree, dtype=float
        )
        payload.core_excited_cis = tuple(core_excited_cis)
        payload.valence_ionized_energies_hartree = np.asarray(
            valence_ionized_energies_hartree, dtype=float
        )
        payload.valence_ionized_cis = tuple(valence_ionized_cis)

        selected_state = StateLocator(
            channel_label="core_excited",
            irrep_label=selected_irrep,
            state_index=int(task.eom.selected_core_excited_root),
        )
        if selected_state.state_index < 0 or selected_state.state_index >= len(
            payload.core_excited_energies_hartree
        ):
            raise ValueError(
                "selected_core_excited_root is outside the available core-excited state range"
            )

        return EomStateSet(
            channels=(
                ChannelStateSet(
                    channel_label="core_excited",
                    electron_count_change=0,
                    active_spatial_orbitals=payload.active_spatial_orbitals,
                    state_blocks=(
                        IrrepStateBlock(
                            irrep_label=selected_irrep,
                            excitation_operators=(),
                            state_energies_hartree=payload.core_excited_energies_hartree,
                            eigenvectors=None,
                            spin_labels=tuple(
                                "Singlet"
                                for _ in range(len(payload.core_excited_energies_hartree))
                            ),
                            spin_multiplicities=tuple(
                                1 for _ in range(len(payload.core_excited_energies_hartree))
                            ),
                        ),
                    ),
                    selected_state=selected_state,
                ),
                ChannelStateSet(
                    channel_label="valence_ionized",
                    electron_count_change=-1,
                    active_spatial_orbitals=payload.active_spatial_orbitals,
                    state_blocks=(
                        IrrepStateBlock(
                            irrep_label="doublet",
                            excitation_operators=(),
                            state_energies_hartree=payload.valence_ionized_energies_hartree,
                            eigenvectors=None,
                            spin_labels=tuple(
                                "Doublet"
                                for _ in range(len(payload.valence_ionized_energies_hartree))
                            ),
                            spin_multiplicities=tuple(
                                2 for _ in range(len(payload.valence_ionized_energies_hartree))
                            ),
                        ),
                    ),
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
        """Build selected-core-excited to valence-ionized transition matrices."""

        from pyscf.fci import addons

        payload = reference_state.solver_state_payload
        if not isinstance(payload, FCIRaesPayload):
            raise TypeError("RAES FCI calculation requires FCIRaesPayload")

        selected_state = eom_states.channel("core_excited").selected_state
        if selected_state is None:
            raise ValueError("RAES requires one selected core-excited state")
        selected_state_index = int(selected_state.state_index)
        excited_state_ci = payload.core_excited_cis[selected_state_index]
        valence_spatial_orbitals = orbital_space.eom_valence_spatial_orbitals
        valence_active_indices = tuple(
            orbital_space.full_to_eom_active[spatial_orbital]
            for spatial_orbital in valence_spatial_orbitals
        )

        neleca, nelecb = payload.active_electron_counts
        core_index = orbital_space.core_hole_eom_active_index
        bbb_sign = -1.0 if (neleca % 2 == 1) else 1.0
        values = np.zeros(
            (
                1,
                len(payload.valence_ionized_cis),
                len(valence_spatial_orbitals),
                len(valence_spatial_orbitals),
            ),
            dtype=float,
        )
        for final_state_index, final_state_ci in enumerate(payload.valence_ionized_cis):
            spatial_transition_rdm = np.zeros(
                (len(payload.active_spatial_orbitals), len(payload.active_spatial_orbitals)),
                dtype=float,
            )
            for p in range(len(payload.active_spatial_orbitals)):
                for q in range(len(payload.active_spatial_orbitals)):
                    aab_1 = addons.des_a(
                        excited_state_ci,
                        len(payload.active_spatial_orbitals),
                        payload.active_electron_counts,
                        p,
                    )
                    aab_2 = addons.des_b(
                        aab_1, len(payload.active_spatial_orbitals), (neleca - 1, nelecb), q
                    )
                    aab_3 = addons.cre_a(
                        aab_2,
                        len(payload.active_spatial_orbitals),
                        (neleca - 1, nelecb - 1),
                        core_index,
                    )

                    bbb_1 = addons.des_b(
                        excited_state_ci,
                        len(payload.active_spatial_orbitals),
                        payload.active_electron_counts,
                        p,
                    )
                    bbb_2 = addons.des_b(
                        bbb_1, len(payload.active_spatial_orbitals), (neleca, nelecb - 1), q
                    )
                    bbb_3 = addons.cre_b(
                        bbb_2,
                        len(payload.active_spatial_orbitals),
                        (neleca, nelecb - 2),
                        core_index,
                    )

                    amplitude = np.vdot(final_state_ci.ravel(), aab_3.ravel()) + bbb_sign * np.vdot(
                        final_state_ci.ravel(), bbb_3.ravel()
                    )
                    spatial_transition_rdm[p, q] = float(np.real(amplitude))
            values[0, final_state_index] = spatial_transition_rdm[
                np.ix_(valence_active_indices, valence_active_indices)
            ]

        return TransitionRdm2(
            source_label="core_excited",
            target_label="valence_ionized",
            core_hole_spatial_orbital=orbital_space.core_hole_spatial_orbital,
            valence_spatial_orbitals=valence_spatial_orbitals,
            blocks=(
                TransitionRdm2Block(
                    initial_irrep_label=selected_state.irrep_label,
                    final_irrep_label="doublet",
                    initial_state_energies_hartree=np.asarray(
                        [payload.core_excited_energies_hartree[selected_state_index]],
                        dtype=float,
                    ),
                    final_state_energies_hartree=payload.valence_ionized_energies_hartree,
                    values=values,
                    final_state_spin_labels=tuple(
                        "Doublet" for _ in range(len(payload.valence_ionized_energies_hartree))
                    ),
                    final_state_spin_multiplicities=tuple(
                        2 for _ in range(len(payload.valence_ionized_energies_hartree))
                    ),
                ),
            ),
        )


def run_fci_raes(
    *,
    config: RunConfig,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
):
    """Run the complete FCI RAES calculation in scientific stage order."""

    from qsceom_spectroscopy.raes.workflow import assemble_raes_result

    calculation = _FCIRaesCalculation()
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
    return assemble_raes_result(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        transition_rdm2=transition_rdm2,
    )


__all__ = ["run_fci_raes"]
