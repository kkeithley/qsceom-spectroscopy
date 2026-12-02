"""FCI implementation for the XPS workflow."""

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
    validate_eom_state_set,
    validate_spatial_rdm1,
)
from qsceom_spectroscopy.run_config import RunConfig, XpsTaskConfig


@dataclass
class FCIXpsPayload:
    """Mutable FCI solver state shared across the staged XPS calculation."""

    cisolver: object
    ground_state_ci: object
    core_ionized_cis: tuple[object, ...]
    active_spatial_orbitals: tuple[int, ...]
    active_electron_counts: tuple[int, int]


class _FCIXpsCalculation:
    """Stage the FCI XPS reference and core-ionized state calculation."""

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
            solver_state_payload=FCIXpsPayload(
                cisolver=cisolver,
                ground_state_ci=ground_state_ci,
                core_ionized_cis=(),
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
        """Compute core-ionized FCI roots and package their absolute energies."""

        from qsceom_spectroscopy.fci.fci_utils import (
            corehole_fci,
            filter_fci_roots_by_s2,
        )

        task = config.task
        if not isinstance(task, XpsTaskConfig):
            raise TypeError("FCI XPS calculation requires XpsTaskConfig")

        payload = reference_state.solver_state_payload
        if not isinstance(payload, FCIXpsPayload):
            raise TypeError("FCI XPS calculation received a non-FCI reference payload")

        h1e_mo, eri_mo, active_electron_counts, active_spatial_orbitals = (
            build_fci_active_space_integrals(molecule_setup, orbital_space)
        )
        core_hole_active_index = orbital_space.core_hole_eom_active_index
        if core_hole_active_index < 0:
            raise InputValidationError(
                "core_hole_spatial_orbital must be present in the EOM active space"
            )

        state_energies_hartree, core_ionized_cis = corehole_fci(
            payload.cisolver,
            h1e_mo,
            eri_mo,
            active_electron_counts,
            core_hole_active_index,
            nroots=task.eom.core_ionized_state_count,
            max_cycle=120,
            hole_spin="beta",
        )
        state_energies_hartree, core_ionized_cis = filter_fci_roots_by_s2(
            payload.cisolver,
            state_energies_hartree,
            core_ionized_cis,
            spatial_orbital_count=len(active_spatial_orbitals),
            electron_counts=(active_electron_counts[0], active_electron_counts[1] - 1),
            target_s2=0.75,
            tolerance=0.2,
            state_label="core-ionized doublet",
        )
        payload.core_ionized_cis = tuple(core_ionized_cis)
        payload.active_spatial_orbitals = active_spatial_orbitals
        payload.active_electron_counts = active_electron_counts

        if task.eom.target_irreps and "core_ionized" not in task.eom.target_irreps:
            raise ValueError("FCI XPS exposes the synthetic irrep label 'core_ionized' only")

        state_block = IrrepStateBlock(
            irrep_label="core_ionized",
            excitation_operators=(),
            state_energies_hartree=np.asarray(state_energies_hartree, dtype=float),
            eigenvectors=None,
            spin_labels=tuple("Doublet" for _ in range(len(state_energies_hartree))),
            spin_multiplicities=tuple(2 for _ in range(len(state_energies_hartree))),
        )
        return EomStateSet(
            channels=(
                ChannelStateSet(
                    channel_label="core_ionized",
                    electron_count_change=-1,
                    active_spatial_orbitals=active_spatial_orbitals,
                    state_blocks=(state_block,),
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
    ) -> None:
        """Return no transition tensor because XPS currently uses unit sticks."""

        return None


def run_fci_xps(
    *,
    config: RunConfig,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
):
    """Run the complete FCI XPS calculation in scientific stage order."""

    from qsceom_spectroscopy.xps.workflow import assemble_xps_result

    calculation = _FCIXpsCalculation()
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
    return assemble_xps_result(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
    )


__all__ = ["run_fci_xps"]
