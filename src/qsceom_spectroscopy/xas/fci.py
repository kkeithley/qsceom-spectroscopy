"""FCI implementation for the XAS workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsceom_spectroscopy.errors import InputValidationError
from qsceom_spectroscopy.fci.active_space import build_fci_active_space_integrals
from qsceom_spectroscopy.flow import (
    ChannelStateSet,
    EomStateSet,
    IrrepStateBlock,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
    TransitionRdm1,
    TransitionRdm1Block,
    validate_eom_state_set,
    validate_spatial_rdm1,
    validate_transition_rdm1,
)
from qsceom_spectroscopy.run_config import RunConfig, XasTaskConfig


@dataclass
class FCIXasPayload:
    """Mutable FCI solver state shared across the staged XAS calculation."""

    cisolver: object
    ground_state_ci: object
    excited_state_cis_by_irrep: dict[str, tuple[object, ...]]
    active_spatial_orbitals: tuple[int, ...]
    active_electron_counts: tuple[int, int]


class _FCIXasCalculation:
    """Stage the FCI XAS reference, core-excited states, and transition data."""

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
            solver_state_payload=FCIXasPayload(
                cisolver=cisolver,
                ground_state_ci=ground_state_ci,
                excited_state_cis_by_irrep={},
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
        """Compute core-excited FCI roots and package their absolute energies."""

        from qsceom_spectroscopy.fci.fci_utils import core_excitation_fci

        task = config.task
        if not isinstance(task, XasTaskConfig):
            raise TypeError("FCI XAS calculation requires XasTaskConfig")

        payload = reference_state.solver_state_payload
        if not isinstance(payload, FCIXasPayload):
            raise TypeError("FCI XAS calculation received a non-FCI reference payload")
        h1e_mo, eri_mo, active_electron_counts, active_spatial_orbitals = (
            build_fci_active_space_integrals(molecule_setup, orbital_space)
        )
        core_hole_active_index = orbital_space.core_hole_eom_active_index
        if core_hole_active_index < 0:
            raise InputValidationError(
                "core_hole_spatial_orbital must be present in the EOM active space"
            )

        excited_state_energies_raw, excited_state_cis_raw = core_excitation_fci(
            payload.cisolver,
            h1e_mo,
            eri_mo,
            active_electron_counts,
            core_hole_active_index,
            nroots=task.eom.state_count,
            max_cycle=120,
        )
        singlet_roots_by_irrep: dict[str, list[tuple[float, object]]] = {}
        if molecule_setup.use_symmetry:
            from pyscf.fci import addons

            active_irrep_ids = np.asarray(molecule_setup.spatial_irrep_ids_full, dtype=int)[
                list(active_spatial_orbitals)
            ]
            irrep_name_by_id = dict(
                zip(
                    molecule_setup.pyscf_molecule.irrep_id,
                    molecule_setup.pyscf_molecule.irrep_name,
                )
            )
        for energy_hartree, ci_vector in zip(
            np.atleast_1d(np.asarray(excited_state_energies_raw, dtype=float)),
            excited_state_cis_raw,
        ):
            s2_value, _ = payload.cisolver.spin_square(
                ci_vector,
                len(active_spatial_orbitals),
                active_electron_counts,
            )
            if abs(float(s2_value)) >= 1.0e-4:
                continue
            if molecule_setup.use_symmetry:
                irrep_id = int(
                    addons.guess_wfnsym(
                        ci_vector,
                        len(active_spatial_orbitals),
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

        requested_irreps = (
            tuple(task.eom.target_irreps)
            if molecule_setup.use_symmetry
            else ("A",)
        )
        missing_irreps = sorted(set(requested_irreps) - set(singlet_roots_by_irrep))
        if missing_irreps:
            raise ValueError(
                "FCI XAS produced no singlet roots for requested irreps "
                f"{missing_irreps!r}; increase task.eom.state_count"
            )
        state_blocks: list[IrrepStateBlock] = []
        payload.excited_state_cis_by_irrep = {}
        for irrep_label in requested_irreps:
            roots = sorted(singlet_roots_by_irrep[irrep_label], key=lambda item: item[0])
            energies = np.asarray([energy for energy, _ci in roots], dtype=float)
            payload.excited_state_cis_by_irrep[irrep_label] = tuple(
                ci for _energy, ci in roots
            )
            state_blocks.append(
                IrrepStateBlock(
                    irrep_label=irrep_label,
                    excitation_operators=(),
                    state_energies_hartree=energies,
                    eigenvectors=None,
                    spin_labels=tuple("Singlet" for _ in energies),
                    spin_multiplicities=tuple(1 for _ in energies),
                )
            )
        payload.active_spatial_orbitals = active_spatial_orbitals
        payload.active_electron_counts = active_electron_counts
        return EomStateSet(
            channels=(
                ChannelStateSet(
                    channel_label="core_excited",
                    electron_count_change=0,
                    active_spatial_orbitals=active_spatial_orbitals,
                    state_blocks=tuple(state_blocks),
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
    ) -> TransitionRdm1:
        """Build ground-to-core-excited spatial transition one-body RDMs."""

        from qsceom_spectroscopy.fci.fci_utils import compute_transition_rdm1

        payload = reference_state.solver_state_payload
        if not isinstance(payload, FCIXasPayload):
            raise TypeError("FCI XAS calculation received a non-FCI reference payload")

        orbital_count = len(payload.active_spatial_orbitals)
        transition_blocks: list[TransitionRdm1Block] = []
        for block in eom_states.channel("core_excited").state_blocks:
            excited_cis = payload.excited_state_cis_by_irrep[block.irrep_label]
            values = np.zeros((len(excited_cis), orbital_count, orbital_count), dtype=float)
            for state_index, excited_state_ci in enumerate(excited_cis):
                values[state_index] = compute_transition_rdm1(
                    payload.ground_state_ci,
                    excited_state_ci,
                    orbital_count,
                    payload.active_electron_counts,
                )
            transition_blocks.append(
                TransitionRdm1Block(
                    irrep_label=block.irrep_label,
                    state_energies_hartree=block.state_energies_hartree,
                    values=values,
                )
            )
        return TransitionRdm1(
            source_label="reference_state",
            target_label="core_excited",
            active_spatial_orbitals=payload.active_spatial_orbitals,
            blocks=tuple(transition_blocks),
        )


def run_fci_xas(
    *,
    config: RunConfig,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
):
    """Run the complete FCI XAS calculation in scientific stage order."""

    from qsceom_spectroscopy.xas.workflow import assemble_xas_result

    calculation = _FCIXasCalculation()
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
    transition_rdm1 = calculation.compute_transition_data(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        config=config,
    )
    validate_transition_rdm1(transition_rdm1)
    return assemble_xas_result(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        transition_rdm1=transition_rdm1,
    )


__all__ = ["run_fci_xas"]
