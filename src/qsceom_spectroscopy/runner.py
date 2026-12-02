"""Unified workflow runner."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qsceom_spectroscopy.flow import (
    build_molecule_setup,
    build_orbital_space,
    validate_eom_state_set,
    validate_transition_rdm1,
    validate_transition_rdm2,
)
from qsceom_spectroscopy.run_config import RunConfig

if TYPE_CHECKING:
    from qsceom_spectroscopy.auger.workflow import AugerWorkflowResult
    from qsceom_spectroscopy.raes.workflow import RaesWorkflowResult
    from qsceom_spectroscopy.xas.workflow import XasWorkflowResult
    from qsceom_spectroscopy.xps.workflow import XpsWorkflowResult

    WorkflowResult = (
        AugerWorkflowResult | XasWorkflowResult | RaesWorkflowResult | XpsWorkflowResult
    )


def _prepare_quantum_reference(*, config, molecule_setup, orbital_space, checkpoint=None):
    """Build the canonical Hamiltonians and one solver-specific reference."""

    from qsceom_spectroscopy.solvers import get_quantum_reference_provider
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import build_quantum_hamiltonians

    hamiltonians = build_quantum_hamiltonians(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
    )
    if checkpoint is None:
        provider = get_quantum_reference_provider(config.solver)
    else:
        from qsceom_spectroscopy.solvers.gqe_reference import GQEReferenceProvider

        provider = GQEReferenceProvider(checkpoint)
    reference = provider.prepare(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        config=config,
    )
    return hamiltonians, reference


def _run_quantum_auger(
    *,
    config: RunConfig,
    molecule_setup,
    orbital_space,
    checkpoint=None,
):
    """Compose a solver-specific reference provider with the common Auger engine."""

    from qsceom_spectroscopy.auger.qsceom import AugerQsceomEngine
    from qsceom_spectroscopy.auger.workflow import assemble_auger_result
    from qsceom_spectroscopy.run_config import AugerTaskConfig

    task = config.task
    if not isinstance(task, AugerTaskConfig):
        raise TypeError("quantum Auger execution requires AugerTaskConfig")

    hamiltonians, reference = _prepare_quantum_reference(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        checkpoint=checkpoint,
    )
    electronic_result = AugerQsceomEngine().run(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        reference=reference,
        config=task.eom,
    )
    validate_eom_state_set(electronic_result.eom_states)
    validate_transition_rdm2(electronic_result.transition_rdm2)
    return assemble_auger_result(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference.state,
        eom_states=electronic_result.eom_states,
        transition_rdm2=electronic_result.transition_rdm2,
        reference_diagnostics=reference.diagnostics,
        dip_diagnostics=electronic_result.dip_diagnostics,
        sector_diagnostics=electronic_result.sector_diagnostics,
        timings_seconds=electronic_result.timings_seconds,
    )


def _run_quantum_xas(
    *,
    config: RunConfig,
    molecule_setup,
    orbital_space,
    checkpoint=None,
):
    """Compose a solver-specific reference provider with the common XAS engine."""

    from qsceom_spectroscopy.run_config import XasTaskConfig
    from qsceom_spectroscopy.xas.qsceom import XasQsceomEngine
    from qsceom_spectroscopy.xas.workflow import assemble_xas_result

    task = config.task
    if not isinstance(task, XasTaskConfig):
        raise TypeError("quantum XAS execution requires XasTaskConfig")

    hamiltonians, reference = _prepare_quantum_reference(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        checkpoint=checkpoint,
    )
    electronic_result = XasQsceomEngine().run(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        reference=reference,
        config=task.eom,
    )
    validate_eom_state_set(electronic_result.eom_states)
    validate_transition_rdm1(electronic_result.transition_rdm1)
    return assemble_xas_result(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference.state,
        eom_states=electronic_result.eom_states,
        transition_rdm1=electronic_result.transition_rdm1,
    )


def _run_quantum_xps(
    *,
    config: RunConfig,
    molecule_setup,
    orbital_space,
    checkpoint=None,
):
    """Compose a quantum reference provider with the common XPS engine."""

    from qsceom_spectroscopy.run_config import XpsTaskConfig
    from qsceom_spectroscopy.xps.qsceom import XpsQsceomEngine
    from qsceom_spectroscopy.xps.workflow import assemble_xps_result

    task = config.task
    if not isinstance(task, XpsTaskConfig):
        raise TypeError("quantum XPS execution requires XpsTaskConfig")

    hamiltonians, reference = _prepare_quantum_reference(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        checkpoint=checkpoint,
    )
    electronic_result = XpsQsceomEngine().run(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        reference=reference,
        config=task.eom,
    )
    validate_eom_state_set(electronic_result.eom_states)
    return assemble_xps_result(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference.state,
        eom_states=electronic_result.eom_states,
    )


def _run_quantum_raes(
    *,
    config: RunConfig,
    molecule_setup,
    orbital_space,
):
    """Compose a quantum reference provider with the common RAES engine."""

    from qsceom_spectroscopy.raes.qsceom import RaesQsceomEngine
    from qsceom_spectroscopy.raes.workflow import assemble_raes_result
    from qsceom_spectroscopy.run_config import RaesTaskConfig

    task = config.task
    if not isinstance(task, RaesTaskConfig):
        raise TypeError("quantum RAES execution requires RaesTaskConfig")

    hamiltonians, reference = _prepare_quantum_reference(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
    )
    electronic_result = RaesQsceomEngine().run(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        reference=reference,
        config=task.eom,
    )
    validate_eom_state_set(electronic_result.eom_states)
    validate_transition_rdm2(electronic_result.transition_rdm2)
    return assemble_raes_result(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference.state,
        eom_states=electronic_result.eom_states,
        transition_rdm2=electronic_result.transition_rdm2,
    )


def _run_fci(*, config: RunConfig, molecule_setup, orbital_space):
    """Dispatch to the ordinary FCI implementation for one workflow."""

    if config.workflow == "auger":
        from qsceom_spectroscopy.auger.fci import run_fci_auger

        return run_fci_auger(
            config=config,
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
        )
    if config.workflow == "xas":
        from qsceom_spectroscopy.xas.fci import run_fci_xas

        return run_fci_xas(
            config=config,
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
        )
    if config.workflow == "xps":
        from qsceom_spectroscopy.xps.fci import run_fci_xps

        return run_fci_xps(
            config=config,
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
        )

    from qsceom_spectroscopy.raes.fci import run_fci_raes

    return run_fci_raes(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
    )


def run(config: RunConfig) -> WorkflowResult:
    """Execute one validated spectroscopy workflow.

    The function builds a single canonical molecular-orbital basis, partitions
    the reference and EOM orbital spaces, and dispatches to the requested FCI,
    VQE, or GQE implementation.  It performs no configuration-file parsing;
    use :func:`qsceom_spectroscopy.load_run_config` for YAML input.

    Args:
        config: Validated runtime configuration.  Programmatically constructed
            instances should first be passed to ``validate_run_config``.

    Returns:
        The workflow-specific result object for Auger, XAS, XPS, or RAES.

    Raises:
        ValueError: If the workflow/solver combination is unsupported.
    """

    checkpoint = None
    checkpoint_path = config.reference_state.gqe_checkpoint_path if config.solver == "gqe" else None
    if checkpoint_path is not None:
        from qsceom_spectroscopy.solvers.gqe_checkpoint import load_gqe_checkpoint

        checkpoint = load_gqe_checkpoint(checkpoint_path)

    build_openfermion_molecule = config.solver in {"vqe", "gqe"}
    molecule_setup = build_molecule_setup(
        geometry=config.molecule.geometry,
        basis=config.molecule.basis,
        charge=config.molecule.charge,
        multiplicity=config.molecule.multiplicity,
        use_symmetry=config.orbital_space.use_symmetry,
        point_group=config.orbital_space.point_group,
        build_openfermion_molecule=build_openfermion_molecule,
        scf_checkpoint_path=getattr(config.molecule, "scf_checkpoint_path", None),
        training_inputs=checkpoint["training_inputs"] if checkpoint is not None else None,
    )
    orbital_space = build_orbital_space(
        full_spatial_orbital_count=molecule_setup.full_spatial_orbital_count,
        electron_counts_full=molecule_setup.electron_counts_full,
        mo_occupation_numbers=molecule_setup.mo_occupation_numbers,
        spatial_irrep_labels_full=molecule_setup.spatial_irrep_labels_full,
        frozen_core_spatial_orbitals=config.orbital_space.frozen_core_spatial_orbitals,
        core_hole_spatial_orbital=config.orbital_space.core_hole_spatial_orbital,
        restore_frozen_core_for_eom=config.orbital_space.restore_frozen_core_for_eom,
    )

    if config.solver == "fci":
        return _run_fci(
            config=config,
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
        )

    if config.workflow == "auger" and config.solver in {"vqe", "gqe"}:
        return _run_quantum_auger(
            config=config,
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            checkpoint=checkpoint,
        )

    if config.workflow == "xas" and config.solver in {"vqe", "gqe"}:
        return _run_quantum_xas(
            config=config,
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            checkpoint=checkpoint,
        )

    if config.workflow == "xps" and config.solver in {"vqe", "gqe"}:
        return _run_quantum_xps(
            config=config,
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            checkpoint=checkpoint,
        )

    if config.workflow == "raes" and config.solver == "vqe":
        return _run_quantum_raes(
            config=config,
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
        )

    raise ValueError(f"unsupported workflow/solver combination: {config.workflow}/{config.solver}")


__all__ = ["run"]
