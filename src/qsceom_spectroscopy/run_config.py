"""Unified runtime configuration for spectroscopy workflows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from qsceom_spectroscopy.flow.config_helpers import (
    load_yaml_sections,
    parse_bool,
    parse_geometry,
    parse_int_list,
    require_mapping,
    resolve_config_relative_path,
)
from qsceom_spectroscopy.types import HARTREE_TO_EV

WorkflowName = Literal["auger", "xps", "xas", "raes"]
SolverName = Literal["fci", "vqe", "gqe"]

SUPPORTED_SOLVERS_BY_WORKFLOW: dict[str, tuple[str, ...]] = {
    "auger": ("fci", "vqe", "gqe"),
    "xps": ("fci", "vqe", "gqe"),
    "xas": ("fci", "vqe", "gqe"),
    "raes": ("fci", "vqe"),
}


@dataclass(frozen=True)
class MoleculeConfig:
    """Molecular geometry and electronic state used to build the PySCF molecule."""

    geometry: tuple[tuple[str, tuple[float, float, float]], ...]
    basis: str
    charge: int
    multiplicity: int
    scf_checkpoint_path: str | None = None


@dataclass(frozen=True)
class OrbitalSpaceConfig:
    """Full-space orbital indices and symmetry options for reference/EOM partitioning.

    Spatial-orbital indices are zero-based indices in the canonical MO basis.
    """

    core_element: str | None
    core_hole_spatial_orbital: int
    frozen_core_spatial_orbitals: tuple[int, ...]
    restore_frozen_core_for_eom: bool
    use_symmetry: bool
    point_group: str | None
    spectroscopic_orbital_labels: tuple[str, ...] | None = None
    core_atom_index: int | None = None


@dataclass(frozen=True)
class ReferenceStateConfig:
    """Solver and backend options used to prepare the neutral reference state."""

    target_ground_state_irrep: str
    optimization_method: str
    max_iterations: int
    trial_count: int
    seed: int | None
    cudaq_target: str
    cudaq_option: str | None
    verify_energy_tolerance_hartree: float
    matrix_backend: str = "auto"
    statevector_max_qubits: int = 20
    initial_parameters_path: str | None = None
    reuse_optimized_parameters: bool = False
    save_parameters: bool = True
    gqe_checkpoint_path: str | None = None


@dataclass(frozen=True)
class ExportConfig:
    """Output paths and optional plotting controls for one workflow run."""

    output_directory: str
    plot: bool
    plot_window_ev: tuple[float, float] | None
    bundle_output_path: str | None


@dataclass(frozen=True)
class SelectedStateConfig:
    """Locate one EOM state by symmetry label and zero-based root index."""

    irrep: str
    root: int


@dataclass(frozen=True)
class AugerEomConfig:
    """State counts, excitation manifolds, and spin filters for Auger q-sc-EOM."""

    core_ionized_state_count: int
    double_ionized_state_count: int
    initial_irreps: tuple[str, ...]
    final_irreps: tuple[str, ...]
    selected_initial_state: SelectedStateConfig
    include_2h1p: bool
    include_3h1p: bool
    target_ms_double_ionized: float
    double_ionized_s2_tolerance: float
    spin_purification: Literal["none", "sector"]
    hole_threshold: float
    sector_diagnostics: bool = False


@dataclass(frozen=True)
class AugerSpectrumConfig:
    """Broadening, energy-axis, multiplicity, and OCA options for Auger spectra."""

    gaussian_hwhm_hartree: float
    binding_energy_axis: bool
    apply_multiplicity_scale: bool
    oca_table_path: str | None


@dataclass(frozen=True)
class AugerTaskConfig:
    """Electronic-state and spectrum configuration for an Auger calculation."""

    eom: AugerEomConfig
    spectrum: AugerSpectrumConfig


@dataclass(frozen=True)
class XpsEomConfig:
    """Core-ionized q-sc-EOM state-space options for XPS."""

    core_ionized_state_count: int
    target_irreps: tuple[str, ...]
    include_2h1p: bool = True


@dataclass(frozen=True)
class XpsSpectrumConfig:
    """Line-broadening configuration for XPS spectra."""

    gaussian_hwhm_hartree: float


@dataclass(frozen=True)
class XpsTaskConfig:
    """Electronic-state and spectrum configuration for an XPS calculation."""

    eom: XpsEomConfig
    spectrum: XpsSpectrumConfig


@dataclass(frozen=True)
class XasEomConfig:
    """Core-excited q-sc-EOM state-space options for XAS."""

    state_count: int
    target_irreps: tuple[str, ...]
    include_singles: bool
    include_doubles: bool


@dataclass(frozen=True)
class XasSpectrumConfig:
    """Broadening, energy window, and sampling options for XAS spectra."""

    gaussian_hwhm_hartree: float
    window_hartree: tuple[float, float] | None
    point_count: int


@dataclass(frozen=True)
class XasTaskConfig:
    """Electronic-state and spectrum configuration for an XAS calculation."""

    eom: XasEomConfig
    spectrum: XasSpectrumConfig


@dataclass(frozen=True)
class RaesEomConfig:
    """Core-excited and valence-ionized q-sc-EOM options for RAES."""

    core_excited_state_count: int
    valence_ionized_state_count: int
    selected_core_excited_irrep: str | None
    selected_core_excited_root: int
    include_2h1p: bool
    include_2h2p: bool


@dataclass(frozen=True)
class RaesSpectrumConfig:
    """Broadening, energy-axis, and OCA options for RAES spectra."""

    gaussian_hwhm_hartree: float
    binding_energy_axis: bool
    oca_table_path: str | None


@dataclass(frozen=True)
class RaesTaskConfig:
    """Electronic-state and spectrum configuration for a RAES calculation."""

    eom: RaesEomConfig
    spectrum: RaesSpectrumConfig


TaskConfig = AugerTaskConfig | XpsTaskConfig | XasTaskConfig | RaesTaskConfig


@dataclass(frozen=True)
class RunConfig:
    """Validated, path-resolved configuration consumed by :func:`runner.run`."""

    workflow: WorkflowName
    solver: SolverName
    molecule: MoleculeConfig
    orbital_space: OrbitalSpaceConfig
    reference_state: ReferenceStateConfig
    task: TaskConfig
    export: ExportConfig


def _parse_plot_window_ev(raw_value) -> tuple[float, float] | None:
    if raw_value is None:
        return None
    if not isinstance(raw_value, (list, tuple)):
        raise ValueError("export.plot_window_ev must be a two-element list")
    if len(raw_value) != 2:
        raise ValueError("export.plot_window_ev must have exactly two elements")
    minimum_ev = float(raw_value[0])
    maximum_ev = float(raw_value[1])
    if not math.isfinite(minimum_ev) or not math.isfinite(maximum_ev):
        raise ValueError("export.plot_window_ev values must be finite")
    if minimum_ev >= maximum_ev:
        raise ValueError("export.plot_window_ev must satisfy min < max")
    return (minimum_ev, maximum_ev)


def _parse_window_hartree(raw_value) -> tuple[float, float] | None:
    if raw_value is None:
        return None
    if not isinstance(raw_value, (list, tuple)):
        raise ValueError("task.spectrum.window_ev must be a two-element list")
    if len(raw_value) != 2:
        raise ValueError("task.spectrum.window_ev must have exactly two elements")
    minimum_hartree = float(raw_value[0]) / HARTREE_TO_EV
    maximum_hartree = float(raw_value[1]) / HARTREE_TO_EV
    if not math.isfinite(minimum_hartree) or not math.isfinite(maximum_hartree):
        raise ValueError("task.spectrum.window_ev values must be finite")
    if minimum_hartree >= maximum_hartree:
        raise ValueError("task.spectrum.window_ev must satisfy min < max")
    return (minimum_hartree, maximum_hartree)


def _parse_spectroscopic_orbital_labels(
    raw_value,
) -> tuple[str, ...] | None:
    if raw_value is None:
        return None
    if not isinstance(raw_value, list):
        raise ValueError("orbital_space.spectroscopic_orbital_labels must be a list")
    labels = tuple(str(value).strip() for value in raw_value)
    if not labels or any(not label for label in labels):
        raise ValueError("orbital_space.spectroscopic_orbital_labels must contain non-empty labels")
    return labels


def _resolve_optional_path(config_path: str, raw_path) -> str | None:
    if raw_path is None:
        return None
    return resolve_config_relative_path(config_path, str(raw_path))


def _parse_selected_state(section: dict, *, section_key: str) -> SelectedStateConfig:
    if not isinstance(section, dict):
        raise ValueError(f"{section_key} must be a mapping")
    irrep = str(section.get("irrep", "")).strip()
    if not irrep:
        raise ValueError(f"{section_key}.irrep must be provided")
    return SelectedStateConfig(
        irrep=irrep,
        root=int(section.get("root", 0)),
    )


def _resolve_basis(config_path: str, value: object) -> str:
    """Resolve custom basis files relative to their YAML configuration."""

    basis = str(value)
    candidate = Path(config_path).resolve().parent / basis
    return str(candidate) if candidate.is_file() else basis


def _parse_common_run_config(
    config_path: str,
) -> tuple[
    dict,
    WorkflowName,
    SolverName,
    MoleculeConfig,
    OrbitalSpaceConfig,
    ReferenceStateConfig,
    ExportConfig,
]:
    """Parse workflow-independent YAML sections and resolve their input paths."""

    sections = load_yaml_sections(config_path)
    molecule_section = require_mapping(sections, "molecule")
    orbital_space_section = require_mapping(sections, "orbital_space")
    export_section = require_mapping(sections, "export")
    reference_state_section = sections.get("reference_state", {})
    if not isinstance(reference_state_section, dict):
        raise ValueError("config section 'reference_state' must be a mapping")
    if {"gqe_circuit_path", "gqe_hamiltonian_path"} & reference_state_section.keys():
        raise ValueError("GQE JSON inputs are no longer supported; set reference_state.gqe_checkpoint_path")

    workflow = str(sections.get("workflow", "")).strip().lower()
    if workflow not in SUPPORTED_SOLVERS_BY_WORKFLOW:
        raise ValueError(
            f"workflow must be one of: {', '.join(sorted(SUPPORTED_SOLVERS_BY_WORKFLOW))}"
        )

    solver = str(sections.get("solver", "")).strip().lower()
    if solver not in SUPPORTED_SOLVERS_BY_WORKFLOW[workflow]:
        allowed = ", ".join(SUPPORTED_SOLVERS_BY_WORKFLOW[workflow])
        raise ValueError(f"solver must be one of: {allowed}")

    return (
        sections,
        workflow,  # type: ignore[return-value]
        solver,  # type: ignore[return-value]
        MoleculeConfig(
            geometry=parse_geometry(molecule_section.get("geometry")),
            basis=_resolve_basis(
                config_path,
                molecule_section.get("basis", "sto-3g"),
            ),
            charge=int(molecule_section.get("charge", 0)),
            multiplicity=int(molecule_section.get("multiplicity", 1)),
            scf_checkpoint_path=_resolve_optional_path(
                config_path, molecule_section.get("scf_checkpoint_path")
            ),
        ),
        OrbitalSpaceConfig(
            core_element=(
                None
                if orbital_space_section.get("core_element") is None
                else str(orbital_space_section.get("core_element"))
            ),
            core_hole_spatial_orbital=int(
                orbital_space_section.get("core_hole_spatial_orbital", 0)
            ),
            frozen_core_spatial_orbitals=parse_int_list(
                orbital_space_section.get("frozen_core_spatial_orbitals", []),
                section_key="orbital_space.frozen_core_spatial_orbitals",
            ),
            restore_frozen_core_for_eom=parse_bool(
                orbital_space_section.get("restore_frozen_core_for_eom", True),
                section_key="orbital_space.restore_frozen_core_for_eom",
            ),
            use_symmetry=parse_bool(
                orbital_space_section.get("use_symmetry", True),
                section_key="orbital_space.use_symmetry",
            ),
            point_group=orbital_space_section.get("point_group"),
            spectroscopic_orbital_labels=_parse_spectroscopic_orbital_labels(
                orbital_space_section.get("spectroscopic_orbital_labels")
            ),
            core_atom_index=(
                None
                if orbital_space_section.get("core_atom_index") is None
                else int(orbital_space_section.get("core_atom_index"))
            ),
        ),
        ReferenceStateConfig(
            target_ground_state_irrep=str(
                reference_state_section.get("target_ground_state_irrep", "A1")
            ),
            optimization_method=str(reference_state_section.get("optimization_method", "COBYLA")),
            max_iterations=int(reference_state_section.get("max_iterations", 500)),
            trial_count=int(reference_state_section.get("trial_count", 1)),
            seed=reference_state_section.get("seed"),
            cudaq_target=str(reference_state_section.get("cudaq_target", "qpp-cpu")),
            cudaq_option=reference_state_section.get("cudaq_option"),
            matrix_backend=str(reference_state_section.get("matrix_backend", "auto")),
            statevector_max_qubits=int(reference_state_section.get("statevector_max_qubits", 20)),
            initial_parameters_path=_resolve_optional_path(
                config_path,
                reference_state_section.get("initial_parameters_path"),
            ),
            reuse_optimized_parameters=parse_bool(
                reference_state_section.get("reuse_optimized_parameters", False),
                section_key="reference_state.reuse_optimized_parameters",
            ),
            save_parameters=parse_bool(
                reference_state_section.get("save_parameters", True),
                section_key="reference_state.save_parameters",
            ),
            gqe_checkpoint_path=_resolve_optional_path(
                config_path, reference_state_section.get("gqe_checkpoint_path")
            ),
            verify_energy_tolerance_hartree=float(
                reference_state_section.get("verify_energy_tolerance_hartree", 1.0e-6)
            ),
        ),
        ExportConfig(
            output_directory=resolve_config_relative_path(
                config_path,
                str(export_section.get("output_directory", "results")),
            ),
            plot=parse_bool(export_section.get("plot", True), section_key="export.plot"),
            plot_window_ev=_parse_plot_window_ev(export_section.get("plot_window_ev")),
            bundle_output_path=_resolve_optional_path(
                config_path,
                export_section.get("bundle_output_path"),
            ),
        ),
    )


def _load_auger_task(task_section: dict, *, config_path: str) -> AugerTaskConfig:
    eom_section = require_mapping(task_section, "eom")
    spectrum_section = require_mapping(task_section, "spectrum")
    gaussian_hwhm_hartree = float(spectrum_section.get("gaussian_hwhm_ev", 1.0)) / HARTREE_TO_EV
    if not math.isfinite(gaussian_hwhm_hartree) or gaussian_hwhm_hartree <= 0.0:
        raise ValueError("task.spectrum.gaussian_hwhm_ev must be positive")

    return AugerTaskConfig(
        eom=AugerEomConfig(
            core_ionized_state_count=int(eom_section.get("core_ionized_state_count", 20)),
            double_ionized_state_count=int(eom_section.get("double_ionized_state_count", 100)),
            initial_irreps=tuple(str(value) for value in eom_section.get("initial_irreps", ["A1"])),
            final_irreps=tuple(str(value) for value in eom_section.get("final_irreps", ["A1"])),
            selected_initial_state=_parse_selected_state(
                eom_section.get("selected_initial_state"),
                section_key="task.eom.selected_initial_state",
            ),
            include_2h1p=parse_bool(
                eom_section.get("include_2h1p", True), section_key="task.eom.include_2h1p"
            ),
            include_3h1p=parse_bool(
                eom_section.get("include_3h1p", True), section_key="task.eom.include_3h1p"
            ),
            target_ms_double_ionized=float(eom_section.get("target_ms_double_ionized", 0.0)),
            double_ionized_s2_tolerance=float(
                eom_section.get("double_ionized_s2_tolerance", 1.0e-4)
            ),
            spin_purification=str(eom_section.get("spin_purification", "sector")).strip().lower(),  # type: ignore[arg-type]
            hole_threshold=float(eom_section.get("hole_threshold", 0.5)),
            sector_diagnostics=parse_bool(
                eom_section.get("sector_diagnostics", False),
                section_key="task.eom.sector_diagnostics",
            ),
        ),
        spectrum=AugerSpectrumConfig(
            gaussian_hwhm_hartree=gaussian_hwhm_hartree,
            binding_energy_axis=parse_bool(
                spectrum_section.get("binding_energy_axis", False),
                section_key="task.spectrum.binding_energy_axis",
            ),
            apply_multiplicity_scale=parse_bool(
                spectrum_section.get("apply_multiplicity_scale", True),
                section_key="task.spectrum.apply_multiplicity_scale",
            ),
            oca_table_path=_resolve_optional_path(
                config_path,
                spectrum_section.get("oca_table_path"),
            ),
        ),
    )


def _load_xps_task(task_section: dict) -> XpsTaskConfig:
    eom_section = require_mapping(task_section, "eom")
    spectrum_section = require_mapping(task_section, "spectrum")
    gaussian_hwhm_hartree = float(spectrum_section.get("gaussian_hwhm_ev", 1.0)) / HARTREE_TO_EV
    if not math.isfinite(gaussian_hwhm_hartree) or gaussian_hwhm_hartree <= 0.0:
        raise ValueError("task.spectrum.gaussian_hwhm_ev must be positive")

    return XpsTaskConfig(
        eom=XpsEomConfig(
            core_ionized_state_count=int(eom_section.get("core_ionized_state_count", 20)),
            target_irreps=tuple(str(value) for value in eom_section.get("target_irreps", [])),
            include_2h1p=parse_bool(
                eom_section.get("include_2h1p", True), section_key="task.eom.include_2h1p"
            ),
        ),
        spectrum=XpsSpectrumConfig(
            gaussian_hwhm_hartree=gaussian_hwhm_hartree,
        ),
    )


def _load_xas_task(task_section: dict) -> XasTaskConfig:
    eom_section = require_mapping(task_section, "eom")
    spectrum_section = require_mapping(task_section, "spectrum")
    gaussian_hwhm_hartree = float(spectrum_section.get("gaussian_hwhm_ev", 0.4)) / HARTREE_TO_EV
    if not math.isfinite(gaussian_hwhm_hartree) or gaussian_hwhm_hartree <= 0.0:
        raise ValueError("task.spectrum.gaussian_hwhm_ev must be positive")

    return XasTaskConfig(
        eom=XasEomConfig(
            state_count=int(eom_section.get("state_count", 50)),
            target_irreps=tuple(str(value) for value in eom_section.get("target_irreps", ["A1"])),
            include_singles=parse_bool(
                eom_section.get("include_singles", True),
                section_key="task.eom.include_singles",
            ),
            include_doubles=parse_bool(
                eom_section.get("include_doubles", True),
                section_key="task.eom.include_doubles",
            ),
        ),
        spectrum=XasSpectrumConfig(
            gaussian_hwhm_hartree=gaussian_hwhm_hartree,
            window_hartree=_parse_window_hartree(spectrum_section.get("window_ev")),
            point_count=int(spectrum_section.get("point_count", 4000)),
        ),
    )


def _load_raes_task(task_section: dict, *, config_path: str) -> RaesTaskConfig:
    eom_section = require_mapping(task_section, "eom")
    spectrum_section = require_mapping(task_section, "spectrum")
    gaussian_hwhm_hartree = float(spectrum_section.get("gaussian_hwhm_ev", 0.5)) / HARTREE_TO_EV
    if not math.isfinite(gaussian_hwhm_hartree) or gaussian_hwhm_hartree <= 0.0:
        raise ValueError("task.spectrum.gaussian_hwhm_ev must be positive")

    return RaesTaskConfig(
        eom=RaesEomConfig(
            core_excited_state_count=int(eom_section.get("core_excited_state_count", 30)),
            valence_ionized_state_count=int(eom_section.get("valence_ionized_state_count", 50)),
            selected_core_excited_irrep=eom_section.get("selected_core_excited_irrep"),
            selected_core_excited_root=int(eom_section.get("selected_core_excited_root", 0)),
            include_2h1p=parse_bool(
                eom_section.get("include_2h1p", True), section_key="task.eom.include_2h1p"
            ),
            include_2h2p=parse_bool(
                eom_section.get("include_2h2p", True), section_key="task.eom.include_2h2p"
            ),
        ),
        spectrum=RaesSpectrumConfig(
            gaussian_hwhm_hartree=gaussian_hwhm_hartree,
            binding_energy_axis=parse_bool(
                spectrum_section.get("binding_energy_axis", True),
                section_key="task.spectrum.binding_energy_axis",
            ),
            oca_table_path=_resolve_optional_path(
                config_path,
                spectrum_section.get("oca_table_path"),
            ),
        ),
    )


def _is_contiguous_prefix(indices: tuple[int, ...]) -> bool:
    return indices == tuple(range(len(indices)))


def validate_run_config(config: RunConfig) -> None:
    """Validate cross-field and workflow-specific runtime constraints.

    The YAML loaders validate individual value types and local ranges.  This
    function checks constraints that depend on a workflow/solver combination,
    such as restored core orbitals, supported spin sectors, and required saved
    circuits.  It returns ``None`` and raises ``TypeError`` or ``ValueError``
    with the offending configuration key when a constraint is violated.
    """

    frozen = tuple(int(index) for index in config.orbital_space.frozen_core_spatial_orbitals)
    core_orb = int(config.orbital_space.core_hole_spatial_orbital)
    core_atom = config.orbital_space.core_atom_index
    core_element = config.orbital_space.core_element

    if config.molecule.multiplicity <= 0:
        raise ValueError("molecule.multiplicity must be positive")

    if core_atom is not None:
        if core_atom < 0 or core_atom >= len(config.molecule.geometry):
            raise ValueError("orbital_space.core_atom_index is outside molecule.geometry")
        atom_element = str(config.molecule.geometry[core_atom][0]).strip().upper()
        if core_element is not None and str(core_element).strip().upper() != atom_element:
            raise ValueError(
                "orbital_space.core_element does not match the element at core_atom_index"
            )
    if config.workflow in {"auger", "raes"}:
        if core_element is None and core_atom is None:
            raise ValueError("auger/raes requires core_element or core_atom_index")
        resolved_element = (
            str(config.molecule.geometry[core_atom][0]).strip().upper()
            if core_atom is not None
            else str(core_element).strip().upper()
        )
        matching_atoms = [
            index
            for index, (element, _coords) in enumerate(config.molecule.geometry)
            if str(element).strip().upper() == resolved_element
        ]
        if core_atom is None and len(matching_atoms) != 1:
            raise ValueError(
                "orbital_space.core_atom_index is required when core_element occurs "
                "more than once"
            )

    if config.export.bundle_output_path is not None and Path(
        config.export.bundle_output_path
    ).suffix.lower() != ".npz":
        raise ValueError("export.bundle_output_path must end with .npz")

    if config.solver in {"vqe", "gqe"}:
        if config.reference_state.matrix_backend not in {"auto", "observe", "statevector"}:
            raise ValueError(
                "reference_state.matrix_backend must be one of: auto, observe, statevector"
            )
        if config.reference_state.statevector_max_qubits <= 0:
            raise ValueError("reference_state.statevector_max_qubits must be positive")
        if (
            not math.isfinite(config.reference_state.verify_energy_tolerance_hartree)
            or config.reference_state.verify_energy_tolerance_hartree <= 0
        ):
            raise ValueError("reference_state.verify_energy_tolerance_hartree must be positive")

    if config.solver == "vqe":
        if config.reference_state.max_iterations <= 0:
            raise ValueError("reference_state.max_iterations must be positive")
        if config.reference_state.trial_count <= 0:
            raise ValueError("reference_state.trial_count must be positive")
        if config.reference_state.seed is None:
            raise ValueError(f"{config.workflow} VQE requires reference_state.seed")
        if (
            config.reference_state.reuse_optimized_parameters
            and config.reference_state.initial_parameters_path is None
        ):
            raise ValueError(
                "reference_state.reuse_optimized_parameters requires initial_parameters_path"
            )

    reference = config.reference_state
    checkpoint = reference.gqe_checkpoint_path
    if checkpoint is not None:
        if config.solver != "gqe":
            raise ValueError("gqe_checkpoint_path requires solver: gqe")
        if config.molecule.scf_checkpoint_path is not None:
            raise ValueError("A GQE checkpoint cannot be combined with scf_checkpoint_path")

    if config.solver == "gqe":
        if checkpoint is None:
            raise ValueError(f"{config.workflow} GQE requires reference_state.gqe_checkpoint_path")
        if not frozen:
            raise ValueError(f"{config.workflow} GQE requires frozen_core_spatial_orbitals")
        if not _is_contiguous_prefix(frozen):
            raise ValueError(
                f"{config.workflow} GQE requires frozen_core_spatial_orbitals "
                "to be a contiguous prefix"
            )
        if core_orb not in frozen:
            raise ValueError(
                f"{config.workflow} GQE requires the core-hole spatial orbital "
                "to be frozen in the reference"
            )

    if config.workflow == "xas":
        if not isinstance(config.task, XasTaskConfig):
            raise TypeError("xas workflow requires XasTaskConfig")
        eom = config.task.eom
        if config.molecule.multiplicity != 1:
            raise ValueError("XAS currently requires molecule.multiplicity=1")
        if eom.state_count <= 0:
            raise ValueError("task.eom.state_count must be positive")
        if not eom.target_irreps:
            raise ValueError("task.eom.target_irreps must not be empty")
        if not (eom.include_singles or eom.include_doubles):
            raise ValueError(
                "xas requires at least one of task.eom.include_singles or task.eom.include_doubles"
            )
        if config.task.spectrum.point_count < 10:
            raise ValueError("task.spectrum.point_count must be at least 10")
        if config.solver == "fci" and not (eom.include_singles and eom.include_doubles):
            raise ValueError(
                "FCI XAS uses the full core-excited determinant space and requires "
                "include_singles=true and include_doubles=true"
            )
        if config.solver in {"vqe", "gqe"}:
            if not frozen:
                raise ValueError(
                    "xas requires at least one frozen core spatial orbital for VQE/GQE"
                )
            if core_orb not in frozen:
                raise ValueError(
                    "xas requires the core-hole spatial orbital to be frozen in the reference"
                )
            if not config.orbital_space.restore_frozen_core_for_eom:
                raise ValueError("xas requires restore_frozen_core_for_eom=true for VQE/GQE")

    if config.workflow == "auger":
        if not isinstance(config.task, AugerTaskConfig):
            raise TypeError("auger workflow requires AugerTaskConfig")
        eom = config.task.eom
        if config.molecule.multiplicity != 1:
            raise ValueError("Auger currently requires molecule.multiplicity=1")
        if eom.sector_diagnostics and config.solver not in {"vqe", "gqe"}:
            raise ValueError(
                "task.eom.sector_diagnostics is supported only for Auger VQE/GQE"
            )
        if eom.spin_purification not in {"none", "sector"}:
            raise ValueError("task.eom.spin_purification must be one of: none, sector")
        if not 0.0 < eom.hole_threshold < 2.0:
            raise ValueError("task.eom.hole_threshold must be in (0, 2)")
        if eom.core_ionized_state_count <= 0:
            raise ValueError("task.eom.core_ionized_state_count must be positive")
        if eom.double_ionized_state_count <= 0:
            raise ValueError("task.eom.double_ionized_state_count must be positive")
        if not math.isfinite(eom.target_ms_double_ionized):
            raise ValueError("task.eom.target_ms_double_ionized must be finite")
        if (
            not math.isfinite(eom.double_ionized_s2_tolerance)
            or eom.double_ionized_s2_tolerance <= 0.0
        ):
            raise ValueError("task.eom.double_ionized_s2_tolerance must be positive and finite")
        selected_irrep = eom.selected_initial_state.irrep
        if eom.initial_irreps and selected_irrep not in eom.initial_irreps:
            raise ValueError(
                "task.eom.selected_initial_state.irrep must be included in task.eom.initial_irreps"
            )
        if eom.selected_initial_state.root < 0:
            raise ValueError("task.eom.selected_initial_state.root must be non-negative")
        if config.solver == "fci" and abs(eom.target_ms_double_ionized) > 1.0e-12:
            raise ValueError(
                "Auger FCI currently requires task.eom.target_ms_double_ionized=0.0"
            )
        if config.solver == "fci":
            if not (eom.include_2h1p and eom.include_3h1p):
                raise ValueError(
                    "Auger FCI uses full determinant spaces and requires "
                    "include_2h1p=true and include_3h1p=true"
                )
            if eom.initial_irreps and set(eom.initial_irreps) != {"core_ionized"}:
                raise ValueError(
                    "Auger FCI exposes the synthetic initial irrep 'core_ionized' only"
                )
            if not eom.final_irreps or not set(eom.final_irreps).issubset(
                {"singlet", "triplet"}
            ):
                raise ValueError(
                    "Auger FCI final_irreps must contain singlet and/or triplet"
                )
        if config.solver in {"vqe", "gqe"}:
            if abs(eom.target_ms_double_ionized) > 1.0e-12:
                raise ValueError(
                    "quantum Auger currently requires "
                    "task.eom.target_ms_double_ionized=0.0 for the SDA channel"
                )
            if not frozen:
                raise ValueError("auger VQE/GQE requires at least one frozen core spatial orbital")
            if core_orb not in frozen:
                raise ValueError(
                    "auger VQE/GQE requires the core-hole spatial orbital to be "
                    "frozen in the reference"
                )
            if not config.orbital_space.restore_frozen_core_for_eom:
                raise ValueError("auger VQE/GQE requires restore_frozen_core_for_eom=true")

    if config.workflow == "xps":
        if not isinstance(config.task, XpsTaskConfig):
            raise TypeError("xps workflow requires XpsTaskConfig")
        if config.molecule.multiplicity != 1:
            raise ValueError("XPS currently requires molecule.multiplicity=1")
        if config.task.eom.core_ionized_state_count <= 0:
            raise ValueError("task.eom.core_ionized_state_count must be positive")
        if config.solver == "fci" and not config.task.eom.include_2h1p:
            raise ValueError(
                "FCI XPS uses the full core-ionized determinant space and requires "
                "include_2h1p=true"
            )
        if config.solver in {"vqe", "gqe"}:
            if not frozen:
                raise ValueError(
                    "xps requires at least one frozen core spatial orbital for VQE/GQE"
                )
            if not _is_contiguous_prefix(frozen):
                raise ValueError(
                    "xps requires frozen_core_spatial_orbitals to be a contiguous prefix"
                )
            if core_orb not in frozen:
                raise ValueError(
                    "xps requires the core-hole spatial orbital to be frozen in the reference"
                )
            if not config.orbital_space.restore_frozen_core_for_eom:
                raise ValueError("xps requires restore_frozen_core_for_eom=true for VQE/GQE")

    if config.workflow == "raes":
        if not isinstance(config.task, RaesTaskConfig):
            raise TypeError("raes workflow requires RaesTaskConfig")
        if config.task.eom.core_excited_state_count <= 0:
            raise ValueError("task.eom.core_excited_state_count must be positive")
        if config.task.eom.valence_ionized_state_count <= 0:
            raise ValueError("task.eom.valence_ionized_state_count must be positive")
        if config.task.eom.selected_core_excited_root < 0:
            raise ValueError("task.eom.selected_core_excited_root must be non-negative")
        if config.molecule.multiplicity != 1:
            raise ValueError("RAES currently requires molecule.multiplicity=1")
        if config.solver == "fci" and not (
            config.task.eom.include_2h1p and config.task.eom.include_2h2p
        ):
            raise ValueError(
                "FCI RAES uses full determinant spaces and requires "
                "include_2h1p=true and include_2h2p=true"
            )
        if config.solver == "vqe":
            if not frozen:
                raise ValueError("raes VQE requires at least one frozen core spatial orbital")
            if core_orb not in frozen:
                raise ValueError(
                    "raes VQE requires the core-hole spatial orbital to be frozen in the reference"
                )
            if not config.orbital_space.restore_frozen_core_for_eom:
                raise ValueError("raes VQE requires restore_frozen_core_for_eom=true")


def load_run_config(config_path: str) -> RunConfig:
    """Load, resolve, and validate a workflow YAML file.

    Relative paths in the YAML file are resolved against its parent directory.
    User-facing energies specified in eV are converted to Hartree before the
    immutable :class:`RunConfig` is returned.

    Args:
        config_path: Path to the workflow YAML file.

    Returns:
        A validated configuration ready for :func:`qsceom_spectroscopy.run`.
    """

    (
        sections,
        workflow,
        solver,
        molecule,
        orbital_space,
        reference_state,
        export,
    ) = _parse_common_run_config(config_path)
    task_section = require_mapping(sections, "task")

    if workflow == "auger":
        task = _load_auger_task(task_section, config_path=config_path)
    elif workflow == "xps":
        task = _load_xps_task(task_section)
    elif workflow == "xas":
        task = _load_xas_task(task_section)
    else:
        task = _load_raes_task(task_section, config_path=config_path)

    config = RunConfig(
        workflow=workflow,
        solver=solver,
        molecule=molecule,
        orbital_space=orbital_space,
        reference_state=reference_state,
        task=task,
        export=export,
    )
    validate_run_config(config)
    return config


__all__ = [
    "AugerEomConfig",
    "AugerSpectrumConfig",
    "AugerTaskConfig",
    "ExportConfig",
    "MoleculeConfig",
    "OrbitalSpaceConfig",
    "RaesEomConfig",
    "RaesSpectrumConfig",
    "RaesTaskConfig",
    "ReferenceStateConfig",
    "RunConfig",
    "SUPPORTED_SOLVERS_BY_WORKFLOW",
    "SelectedStateConfig",
    "SolverName",
    "TaskConfig",
    "WorkflowName",
    "XpsEomConfig",
    "XpsSpectrumConfig",
    "XpsTaskConfig",
    "XasEomConfig",
    "XasSpectrumConfig",
    "XasTaskConfig",
    "load_run_config",
    "validate_run_config",
]
