"""Common OCA table loading and MBS projection helpers."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from math import factorial, sqrt
from pathlib import Path

import numpy as np

from qsceom_spectroscopy.spectroscopy.auger_basis import (
    build_mbs_projection_matrix,
    slice_mbs_by_element,
)
from qsceom_spectroscopy.spectroscopy.auger_oca import _id2ao, load_oca_table


@dataclass(frozen=True)
class OcaShellScheme:
    """MBS orbital ordering and table convention for one core shell."""

    name: str
    target_orbitals: tuple[str, ...]
    valence_labels: tuple[str, ...]
    table_layout: str = "canonical"
    max_l_phi: int = 2


_K_SHELL_SCHEME = OcaShellScheme(
    name="k_shell",
    target_orbitals=("1s", "2s", "2pz", "2px", "2py"),
    valence_labels=("2s", "2pz", "2px", "2py"),
)

_L23_SHELL_SCHEME = OcaShellScheme(
    name="upper_l",
    target_orbitals=("2s", "2pz", "2px", "2py", "3s", "3pz", "3px", "3py"),
    valence_labels=("3s", "3pz", "3px", "3py"),
)

_L23_P_CORE_SCHEME = OcaShellScheme(
    name="upper_l_p_core",
    target_orbitals=("2s", "2pz", "2px", "2py", "3s", "3pz", "3px", "3py"),
    valence_labels=("3s", "3pz", "3px", "3py"),
    table_layout="p_core",
    max_l_phi=3,
)

_MNN_CHANNEL_SCHEME = OcaShellScheme(
    name="mnn_channel",
    target_orbitals=(
        "3dxy",
        "3dyz",
        "3dz^2",
        "3dxz",
        "3dx2-y2",
        "4s",
        "4px",
        "4py",
        "4pz",
        "4dxy",
        "4dyz",
        "4dz^2",
        "4dxz",
        "4dx2-y2",
    ),
    valence_labels=(
        "4s",
        "4px",
        "4py",
        "4pz",
        "4dxy",
        "4dyz",
        "4dz^2",
        "4dxz",
        "4dx2-y2",
    ),
    table_layout="channel",
    max_l_phi=6,
)

# "Main" MNN scheme without the 4d shake-up channels.  Used when the molecular
# basis lacks 4d AOs so the EOM-DIP active space stays closed-shell (e.g. Rb+
# STO-3G truncated at 4p).  Only 3d core + 4s/4p valence MBS rows are required.
_MNN_MAIN_SCHEME = OcaShellScheme(
    name="mnn_main",
    target_orbitals=(
        "3dxy",
        "3dyz",
        "3dz^2",
        "3dxz",
        "3dx2-y2",
        "4s",
        "4px",
        "4py",
        "4pz",
    ),
    valence_labels=(
        "4s",
        "4px",
        "4py",
        "4pz",
    ),
    table_layout="channel",
    max_l_phi=6,
)

_NOO_CHANNEL_SCHEME = OcaShellScheme(
    name="noo_channel",
    target_orbitals=(
        "4dxy",
        "4dyz",
        "4dz^2",
        "4dxz",
        "4dx2-y2",
        "5s",
        "5px",
        "5py",
        "5pz",
    ),
    valence_labels=(
        "5s",
        "5px",
        "5py",
        "5pz",
    ),
    table_layout="channel",
    max_l_phi=4,
)

_UPPER_L_ELEMENTS = frozenset({"MG", "AL", "P", "S", "CL", "AR"})
_NAMED_OCA_SCHEMES = {
    _K_SHELL_SCHEME.name: _K_SHELL_SCHEME,
    _L23_SHELL_SCHEME.name: _L23_SHELL_SCHEME,
    _L23_P_CORE_SCHEME.name: _L23_P_CORE_SCHEME,
    _MNN_CHANNEL_SCHEME.name: _MNN_CHANNEL_SCHEME,
    _MNN_MAIN_SCHEME.name: _MNN_MAIN_SCHEME,
    _NOO_CHANNEL_SCHEME.name: _NOO_CHANNEL_SCHEME,
}
_SCHEME_ALIASES = {
    "k": _K_SHELL_SCHEME.name,
    "k_shell": _K_SHELL_SCHEME.name,
    "k-shell": _K_SHELL_SCHEME.name,
    "upper_l": _L23_SHELL_SCHEME.name,
    "upper-l": _L23_SHELL_SCHEME.name,
    "l23": _L23_SHELL_SCHEME.name,
    "l23_shell": _L23_SHELL_SCHEME.name,
    "upper_l23": _L23_SHELL_SCHEME.name,
    "upper_l_p_core": _L23_P_CORE_SCHEME.name,
    "upper-l-p-core": _L23_P_CORE_SCHEME.name,
    "l23_p_core": _L23_P_CORE_SCHEME.name,
    "mnn_channel": _MNN_CHANNEL_SCHEME.name,
    "mnn-channel": _MNN_CHANNEL_SCHEME.name,
    "mnn": _MNN_CHANNEL_SCHEME.name,
    "mnn_main": _MNN_MAIN_SCHEME.name,
    "mnn-main": _MNN_MAIN_SCHEME.name,
    "noo_channel": _NOO_CHANNEL_SCHEME.name,
    "noo-channel": _NOO_CHANNEL_SCHEME.name,
    "noo": _NOO_CHANNEL_SCHEME.name,
    "n45oo": _NOO_CHANNEL_SCHEME.name,
}


@dataclass(frozen=True)
class LoadedOcaTable:
    """Element-specific OCA entries together with their layout metadata."""

    element: str
    scheme: OcaShellScheme
    table: dict[tuple, float]
    source_format: str


def _oca_scheme_for_element(core_element: str) -> OcaShellScheme:
    element = str(core_element).upper()
    if element in _UPPER_L_ELEMENTS:
        return _L23_SHELL_SCHEME
    return _K_SHELL_SCHEME


def _normalize_scheme_name(name: str) -> str:
    normalized = str(name).strip().lower()
    if normalized in _SCHEME_ALIASES:
        return _SCHEME_ALIASES[normalized]
    if normalized in _NAMED_OCA_SCHEMES:
        return normalized
    raise ValueError(
        f"unsupported OCA scheme {name!r}; supported schemes are {sorted(_NAMED_OCA_SCHEMES)}"
    )


def _ao_label_for_mbs_entry(pyscf_molecule, ao_index: int) -> str:
    _, _, nl, xyz = pyscf_molecule.sph_labels(fmt=None)[int(ao_index)]
    return nl.lower() + xyz.strip()


def _load_single_element_oca_table(path: str, core_element: str) -> dict | None:
    raw = []
    for line in Path(path).read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) != 5:
            continue
        raw.append(
            (
                int(parts[0]),
                int(parts[1]),
                int(parts[2]),
                int(parts[3]),
                float(parts[4]),
            )
        )
    if len(raw) != 84:
        return None
    tbl = {}
    for i, j, l_phi, m_phi, value in raw:
        tbl[(_id2ao(i), _id2ao(j), l_phi, m_phi)] = value
    return tbl


def _is_csv_oca_path(path: str) -> bool:
    suffix = Path(path).suffix.lower()
    return suffix == ".csv"


def _filtered_csv_lines(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.strip() and not line.lstrip().startswith("#")]


def _load_csv_oca_table(path: str, core_element: str) -> LoadedOcaTable:
    """Parse one element and shell scheme from a documented OCA CSV table."""

    csv_path = Path(path)
    filtered_lines = _filtered_csv_lines(csv_path)
    if not filtered_lines:
        raise ValueError(f"OCA CSV file {path!r} does not contain any data rows")

    reader = csv.DictReader(filtered_lines)
    common_required_columns = {"element", "scheme"}
    if reader.fieldnames is None or not common_required_columns.issubset(reader.fieldnames):
        raise ValueError(
            f"OCA CSV file {path!r} must define columns {sorted(common_required_columns)}; "
            f"found {reader.fieldnames!r}"
        )

    element = str(core_element).upper()
    rows = [row for row in reader if str(row["element"]).strip().upper() == element]
    if not rows:
        raise ValueError(f"OCA CSV file {path!r} does not contain rows for element {element!r}")

    scheme_names = {_normalize_scheme_name(row["scheme"]) for row in rows}
    if len(scheme_names) != 1:
        raise ValueError(
            f"OCA CSV file {path!r} contains multiple schemes for element {element!r}: "
            f"{sorted(scheme_names)}"
        )
    scheme_name = next(iter(scheme_names))
    scheme = _NAMED_OCA_SCHEMES[scheme_name]

    if scheme.table_layout == "canonical":
        required_columns = {"left_label", "right_label", "l_phi", "m_phi", "value"}
    elif scheme.table_layout == "p_core":
        required_columns = {"core_label", "left_label", "right_label", "l_phi", "m_phi", "value"}
    elif scheme.table_layout == "channel":
        required_columns = {"core_label", "left_label", "right_label", "K", "cont_l", "rk"}
    else:
        raise ValueError(f"unsupported OCA table layout {scheme.table_layout!r}")

    if not required_columns.issubset(reader.fieldnames):
        raise ValueError(
            f"OCA CSV file {path!r} for scheme {scheme.name!r} must define columns "
            f"{sorted(required_columns)}; found {reader.fieldnames!r}"
        )

    table: dict[tuple, float] = {}
    for row in rows:
        if scheme.table_layout == "canonical":
            key = (
                str(row["left_label"]).strip(),
                str(row["right_label"]).strip(),
                int(row["l_phi"]),
                int(row["m_phi"]),
            )
            table[key] = float(row["value"])
        elif scheme.table_layout == "p_core":
            key = (
                str(row["core_label"]).strip(),
                str(row["left_label"]).strip(),
                str(row["right_label"]).strip(),
                int(row["l_phi"]),
                int(row["m_phi"]),
            )
            table[key] = float(row["value"])
        else:
            key = (
                str(row["core_label"]).strip(),
                str(row["left_label"]).strip(),
                str(row["right_label"]).strip(),
                int(row["K"]),
                int(row["cont_l"]),
            )
            table[key] = float(row["rk"])

    return LoadedOcaTable(
        element=element,
        scheme=scheme,
        table=table,
        source_format="csv",
    )


def load_bundled_oca_spec(core_element: str) -> LoadedOcaTable:
    """Load bundled OCA entries and the shell scheme inferred for an element."""

    element = str(core_element).upper()
    oca_path = resources.files("qsceom_spectroscopy.spectroscopy.data") / "OCA.dat"
    oca_tables = load_oca_table(str(oca_path))
    if element not in oca_tables:
        raise ValueError(f"no bundled OCA table is available for core element {element!r}")
    return LoadedOcaTable(
        element=element,
        scheme=_oca_scheme_for_element(element),
        table=oca_tables[element],
        source_format="legacy_dat",
    )


def load_oca_spec_for_element(
    core_element: str, oca_table_path: str | None = None
) -> LoadedOcaTable:
    """Load an element-specific bundled or user-supplied OCA table.

    CSV inputs declare their shell scheme in the table metadata.  Legacy
    ``OCA.dat`` inputs use the scheme inferred from ``core_element``.
    """

    element = str(core_element).upper()
    if oca_table_path is None:
        return load_bundled_oca_spec(element)

    if _is_csv_oca_path(oca_table_path):
        return _load_csv_oca_table(oca_table_path, element)

    oca_tables = load_oca_table(str(oca_table_path))
    if element in oca_tables and oca_tables[element]:
        return LoadedOcaTable(
            element=element,
            scheme=_oca_scheme_for_element(element),
            table=oca_tables[element],
            source_format="legacy_dat",
        )

    single_element_table = _load_single_element_oca_table(str(oca_table_path), element)
    if single_element_table is not None:
        return LoadedOcaTable(
            element=element,
            scheme=_oca_scheme_for_element(element),
            table=single_element_table,
            source_format="legacy_dat",
        )

    raise ValueError(
        f"OCA table for element {element!r} is missing in custom file {oca_table_path!r}"
    )


def build_element_mbs_projection(
    *,
    pyscf_molecule,
    pyscf_mean_field,
    core_element: str,
    core_atom_index: int | None = None,
    spatial_mo_indices: tuple[int, ...],
    oca_scheme: OcaShellScheme | None = None,
    projection_mode: str = "dual",
    row_scales: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Project selected canonical MOs onto an element-centered minimal basis.

    Args:
        spatial_mo_indices: Zero-based full-space spatial-MO indices.  Column
            order in the returned array follows this tuple.
        projection_mode: ``dual``, ``overlap``, or ``lowdin``, optionally with
            the ``-row-normalized`` suffix.

    Returns:
        A real array with shape ``(n_scheme_orbitals, n_selected_mos)``.  Rows
        follow ``oca_scheme.target_orbitals`` rather than PySCF AO order.
    """

    scheme = oca_scheme or _oca_scheme_for_element(core_element)
    normalized_mode = str(projection_mode)
    row_normalized = normalized_mode.endswith("-row-normalized")
    base_mode = normalized_mode.removesuffix("-row-normalized")
    S, T, U, C, dual_projection, minimal_basis_indices = build_mbs_projection_matrix(
        pyscf_mean_field,
        restrict_to=None,
        target_orbitals=scheme.target_orbitals,
        active_mo_idx=list(spatial_mo_indices),
    )
    del S, C
    if base_mode == "dual":
        full_projection = dual_projection
    else:
        covariant = U @ np.asarray(pyscf_mean_field.mo_coeff, dtype=float)
        covariant = covariant[:, list(spatial_mo_indices)]
        if base_mode == "overlap":
            full_projection = covariant
        elif base_mode == "lowdin":
            eigvals, eigvecs = np.linalg.eigh(np.asarray(T, dtype=float))
            if float(np.min(eigvals)) <= 1.0e-12:
                raise ValueError("MBS overlap matrix is singular in lowdin projection mode")
            t_inv_sqrt = (eigvecs * (eigvals**-0.5)) @ eigvecs.T
            full_projection = t_inv_sqrt @ covariant
        else:
            raise ValueError(f"unsupported MBS projection mode {projection_mode!r}")
    element_rows = slice_mbs_by_element(
        pyscf_molecule,
        minimal_basis_indices,
        element=str(core_element).upper(),
        atom_index=core_atom_index,
    )
    element_projection = np.asarray(full_projection[element_rows, :], dtype=float)

    row_by_label = {
        _ao_label_for_mbs_entry(pyscf_molecule, minimal_basis_indices[row]): local_row
        for local_row, row in enumerate(element_rows)
    }
    missing = [label for label in scheme.target_orbitals if label not in row_by_label]
    if missing:
        raise ValueError(
            f"element {str(core_element).upper()!r} is missing required MBS orbitals: {missing}"
        )
    ordered_rows = [row_by_label[label] for label in scheme.target_orbitals]
    projection = np.asarray(element_projection[ordered_rows, :], dtype=float)
    if row_normalized:
        norms = np.linalg.norm(projection, axis=1)
        for row, norm in enumerate(norms):
            if float(norm) > 1.0e-14:
                projection[row, :] /= float(norm)
    if row_scales:
        normalized_scales = {
            str(label).strip().lower(): float(value) for label, value in row_scales.items()
        }
        for row, label in enumerate(scheme.target_orbitals):
            projection[row, :] *= normalized_scales.get(str(label).strip().lower(), 1.0)
    return projection


def compute_oca_intensity_from_spatial_transition_rdm(
    *,
    valence_transition_rdm: np.ndarray,
    element_mbs_projection: np.ndarray,
    oca_table: dict,
    core_element: str,
    oca_scheme: OcaShellScheme | None = None,
    l_phi_max: int | None = None,
    core_mbs_projection: np.ndarray | None = None,
) -> float:
    """Contract one spatial transition-RDM with an OCA coefficient table.

    ``valence_transition_rdm`` is a square complex matrix in the selected
    valence spatial-MO basis.  ``element_mbs_projection`` has matching MO
    columns and scheme-ordered MBS rows.  The returned non-negative value is
    the unnormalized OCA channel intensity used to weight a spectral stick.
    """

    scheme = oca_scheme or _oca_scheme_for_element(core_element)
    if scheme.table_layout == "channel":
        if core_mbs_projection is None:
            raise ValueError(
                f"OCA contraction for scheme {scheme.name!r} requires core_mbs_projection"
            )
        return _compute_channel_layout_intensity(
            valence_transition_rdm=valence_transition_rdm,
            element_mbs_projection=element_mbs_projection,
            core_mbs_projection=core_mbs_projection,
            oca_table=oca_table,
            scheme=scheme,
        )
    if scheme.table_layout == "p_core":
        if core_mbs_projection is None:
            raise ValueError(
                f"OCA contraction for scheme {scheme.name!r} requires core_mbs_projection"
            )
        return _compute_p_core_layout_intensity(
            valence_transition_rdm=valence_transition_rdm,
            element_mbs_projection=element_mbs_projection,
            core_mbs_projection=core_mbs_projection,
            oca_table=oca_table,
            scheme=scheme,
            l_phi_max=l_phi_max,
        )
    if scheme.table_layout != "canonical":
        raise ValueError(f"unsupported OCA table layout {scheme.table_layout!r}")
    if valence_transition_rdm.ndim != 2:
        raise ValueError("valence_transition_rdm must be a rank-2 spatial tensor")
    if valence_transition_rdm.shape[0] != valence_transition_rdm.shape[1]:
        raise ValueError("valence_transition_rdm must be square in the valence spatial basis")
    transition_mbs = np.einsum(
        "nr,rs,ps->np",
        element_mbs_projection,
        valence_transition_rdm,
        element_mbs_projection,
        optimize=True,
    )
    if transition_mbs.shape[0] < len(scheme.target_orbitals):
        raise ValueError(
            f"element_mbs_projection must contain {len(scheme.target_orbitals)} ordered MBS rows"
        )

    row_lookup = {label: index for index, label in enumerate(scheme.target_orbitals)}

    angular_channel_amplitudes: dict[tuple[int, int], complex] = {}
    l_phi_limit = int(l_phi_max if l_phi_max is not None else scheme.max_l_phi)

    for left_label in scheme.valence_labels:
        row_index = row_lookup[left_label]
        for right_label in scheme.valence_labels:
            column_index = row_lookup[right_label]
            transition_amplitude = complex(transition_mbs[row_index, column_index])
            if abs(transition_amplitude) < 1.0e-14:
                continue
            for l_phi in range(l_phi_limit + 1):
                for m_phi in range(-l_phi, l_phi + 1):
                    oca_key = (left_label, right_label, l_phi, m_phi)
                    oca_value = float(oca_table.get(oca_key, 0.0))
                    if abs(oca_value) < 1.0e-14:
                        continue
                    angular_key = (l_phi, m_phi)
                    if angular_key not in angular_channel_amplitudes:
                        angular_channel_amplitudes[angular_key] = 0.0j
                    angular_channel_amplitudes[angular_key] += transition_amplitude * oca_value

    width = 2.0 * np.pi * sum(abs(value) ** 2 for value in angular_channel_amplitudes.values())
    return float(2.0 * width)


@cache
def _wigner_3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    if m1 + m2 + m3 != 0:
        return 0.0
    if any(abs(m) > j for m, j in ((m1, j1), (m2, j2), (m3, j3))):
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0

    tri = (
        factorial(j1 + j2 - j3)
        * factorial(j1 - j2 + j3)
        * factorial(-j1 + j2 + j3)
        / factorial(j1 + j2 + j3 + 1)
    )
    fac = (
        factorial(j1 + m1)
        * factorial(j1 - m1)
        * factorial(j2 + m2)
        * factorial(j2 - m2)
        * factorial(j3 + m3)
        * factorial(j3 - m3)
    )
    zmin = max(0, j2 - j3 - m1, j1 - j3 + m2)
    zmax = min(j1 + j2 - j3, j1 - m1, j2 + m2)

    series = 0.0
    for z in range(zmin, zmax + 1):
        denom = (
            factorial(z)
            * factorial(j1 + j2 - j3 - z)
            * factorial(j1 - m1 - z)
            * factorial(j2 + m2 - z)
            * factorial(j3 - j2 + m1 + z)
            * factorial(j3 - j1 - m2 + z)
        )
        series += ((-1) ** z) / denom

    return ((-1) ** (j1 - j2 - m3)) * sqrt(tri * fac) * series


@cache
def _c_k(l_alpha: int, m_alpha: int, l_beta: int, m_beta: int, k: int) -> float:
    return (
        ((-1) ** m_alpha)
        * sqrt((2 * l_alpha + 1) * (2 * l_beta + 1))
        * _wigner_3j(l_alpha, l_beta, k, 0, 0, 0)
        * _wigner_3j(l_alpha, l_beta, k, -m_alpha, m_beta, m_alpha - m_beta)
    )


@cache
def _label_l_and_m_real(label: str) -> tuple[int, int]:
    normalized = str(label).strip().lower()
    if normalized.endswith("s"):
        return (0, 0)
    if normalized.endswith("pz"):
        return (1, 0)
    if normalized.endswith("px"):
        return (1, 1)
    if normalized.endswith("py"):
        return (1, -1)
    if normalized.endswith("dz^2"):
        return (2, 0)
    if normalized.endswith("dxz"):
        return (2, 1)
    if normalized.endswith("dyz"):
        return (2, -1)
    if normalized.endswith("dx2-y2"):
        return (2, 2)
    if normalized.endswith("dxy"):
        return (2, -2)
    raise ValueError(f"unsupported real harmonic label {label!r} for channel-layout OCA")


@cache
def _shell_for_target_label(label: str) -> str:
    normalized = str(label).strip().lower()
    if normalized.endswith("s"):
        return normalized[:-1] + "s"
    if normalized.endswith(("px", "py", "pz")):
        return normalized[:-2] + "p"
    for suffix in ("dxy", "dyz", "dz^2", "dxz", "dx2-y2"):
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)] + "d"
    raise ValueError(f"unsupported target label {label!r} for shell grouping")


@cache
def _real_tesseral_transform(
    rank: int, m_real: int, tensor_layout: bool
) -> tuple[tuple[int, complex], ...]:
    if abs(m_real) > rank:
        return tuple()
    if m_real == 0:
        return ((0, 1.0 + 0.0j),)
    scale = 0.5 if tensor_layout else (1.0 / sqrt(2.0))
    order = abs(m_real)
    if m_real > 0:
        return (
            (-order, complex(scale)),
            (order, complex(((-1) ** order) * scale)),
        )
    return (
        (-order, complex(-1j * scale)),
        (order, complex(1j * scale)),
    )


@cache
def _channel_entry_coefficient(
    *,
    core_label: str,
    left_label: str,
    right_label: str,
    K: int,
    cont_l: int,
    m_phi: int,
) -> complex:
    l_core, m_core = _label_l_and_m_real(core_label)
    l_left, m_left = _label_l_and_m_real(left_label)
    l_right, m_right = _label_l_and_m_real(right_label)
    if l_core > K + l_left or l_core < abs(K - l_left):
        return 0.0j

    left_transform = _real_tesseral_transform(l_left, m_left, False)
    core_transform = _real_tesseral_transform(l_core, m_core, False)
    right_transform = _real_tesseral_transform(l_right, m_right, False)
    continuum_transform = _real_tesseral_transform(cont_l, m_phi, False)

    total = 0.0j
    for mu in range(-K, K + 1):
        tensor_transform = dict(_real_tesseral_transform(K, mu, True))
        left_coupling = 0.0j
        right_coupling = 0.0j

        for ma, ua in left_transform:
            for mc, uc in core_transform:
                q = ma - mc
                t_q = tensor_transform.get(q)
                if t_q is None:
                    continue
                left_coupling += ua * np.conj(uc) * np.conj(t_q) * _c_k(l_left, ma, l_core, mc, K)

        for md, ud in continuum_transform:
            for mb, ub in right_transform:
                q = md - mb
                t_q = tensor_transform.get(q)
                if t_q is None:
                    continue
                right_coupling += np.conj(ud) * ub * t_q * _c_k(cont_l, md, l_right, mb, K)

        total += left_coupling * right_coupling
    return total


def _compute_p_core_layout_intensity(
    *,
    valence_transition_rdm: np.ndarray,
    element_mbs_projection: np.ndarray,
    core_mbs_projection: np.ndarray,
    oca_table: dict,
    scheme: OcaShellScheme,
    l_phi_max: int | None = None,
) -> float:
    """Contract a transition RDM with an OCA table that resolves the core direction.

    The table is keyed by ``(core_label, left_label, right_label, l_phi, m_phi)``.
    ``core_mbs_projection`` is the MBS-basis expansion of the FCI core-hole spatial
    MO (a vector of length ``len(scheme.target_orbitals)``); rows corresponding to
    real-spherical core orbitals are picked up as weights, so an FCI run with a
    single 2p-direction core hole automatically selects the matching ``core_label``
    rows (and arbitrary linear combinations of 2p directions are handled too).
    """
    if valence_transition_rdm.ndim != 2:
        raise ValueError("valence_transition_rdm must be a rank-2 spatial tensor")
    if valence_transition_rdm.shape[0] != valence_transition_rdm.shape[1]:
        raise ValueError("valence_transition_rdm must be square in the valence spatial basis")
    transition_mbs = np.einsum(
        "nr,rs,ps->np",
        element_mbs_projection,
        valence_transition_rdm,
        element_mbs_projection,
        optimize=True,
    )
    target_count = len(scheme.target_orbitals)
    if transition_mbs.shape[0] < target_count:
        raise ValueError(f"element_mbs_projection must contain {target_count} ordered MBS rows")
    if core_mbs_projection.shape != (target_count,):
        raise ValueError(f"core_mbs_projection must have shape ({target_count},)")

    row_lookup = {label: index for index, label in enumerate(scheme.target_orbitals)}
    l_phi_limit = int(l_phi_max if l_phi_max is not None else scheme.max_l_phi)

    angular_channel_amplitudes: dict[tuple[int, int], complex] = {}
    for key, value in oca_table.items():
        if abs(value) < 1.0e-14:
            continue
        if len(key) != 5:
            raise ValueError(
                "p_core-layout OCA rows must be keyed by "
                "(core_label, left_label, right_label, l_phi, m_phi)"
            )
        core_label, left_label, right_label, l_phi, m_phi = key
        if int(l_phi) > l_phi_limit:
            continue
        if core_label not in row_lookup:
            continue
        core_weight = complex(core_mbs_projection[row_lookup[core_label]])
        if abs(core_weight) < 1.0e-14:
            continue
        if left_label not in row_lookup or right_label not in row_lookup:
            continue
        transition_amplitude = complex(
            transition_mbs[row_lookup[left_label], row_lookup[right_label]]
        )
        if abs(transition_amplitude) < 1.0e-14:
            continue
        angular_key = (int(l_phi), int(m_phi))
        angular_channel_amplitudes[angular_key] = angular_channel_amplitudes.get(
            angular_key, 0.0j
        ) + core_weight * transition_amplitude * float(value)

    width = 2.0 * np.pi * sum(abs(amp) ** 2 for amp in angular_channel_amplitudes.values())
    return float(2.0 * width)


def _compute_channel_layout_intensity(
    *,
    valence_transition_rdm: np.ndarray,
    element_mbs_projection: np.ndarray,
    core_mbs_projection: np.ndarray,
    oca_table: dict,
    scheme: OcaShellScheme,
) -> float:
    """Contract channel-layout radial coefficients with MBS transition amplitudes."""

    if valence_transition_rdm.ndim != 2:
        raise ValueError("valence_transition_rdm must be a rank-2 spatial tensor")
    if valence_transition_rdm.shape[0] != valence_transition_rdm.shape[1]:
        raise ValueError("valence_transition_rdm must be square in the valence spatial basis")
    transition_mbs = np.einsum(
        "nr,rs,ps->np",
        element_mbs_projection,
        valence_transition_rdm,
        element_mbs_projection,
        optimize=True,
    )
    if transition_mbs.shape[0] < len(scheme.target_orbitals):
        raise ValueError(
            f"element_mbs_projection must contain {len(scheme.target_orbitals)} ordered MBS rows"
        )
    if core_mbs_projection.shape != (len(scheme.target_orbitals),):
        raise ValueError(f"core_mbs_projection must have shape ({len(scheme.target_orbitals)},)")

    row_lookup = {label: index for index, label in enumerate(scheme.target_orbitals)}
    shell_members: dict[str, list[str]] = {}
    for label in scheme.target_orbitals:
        shell_members.setdefault(_shell_for_target_label(label), []).append(label)

    angular_channel_amplitudes: dict[tuple[int, int], complex] = {}
    for key, rk in oca_table.items():
        if len(key) != 5:
            raise ValueError(
                "channel-layout OCA rows must be keyed by "
                "(core_label, left_label, right_label, K, cont_l)"
            )
        core_shell, left_shell, right_shell, K, cont_l = key
        if abs(rk) < 1.0e-14:
            continue

        for core_label in shell_members.get(str(core_shell), [str(core_shell)]):
            core_weight = complex(core_mbs_projection[row_lookup[core_label]])
            if abs(core_weight) < 1.0e-14:
                continue
            for left_label in shell_members.get(str(left_shell), [str(left_shell)]):
                left_index = row_lookup[left_label]
                for right_label in shell_members.get(str(right_shell), [str(right_shell)]):
                    transition_amplitude = complex(
                        transition_mbs[left_index, row_lookup[right_label]]
                    )
                    if abs(transition_amplitude) < 1.0e-14:
                        continue
                    for m_phi in range(-int(cont_l), int(cont_l) + 1):
                        coefficient = _channel_entry_coefficient(
                            core_label=core_label,
                            left_label=left_label,
                            right_label=right_label,
                            K=int(K),
                            cont_l=int(cont_l),
                            m_phi=int(m_phi),
                        )
                        if abs(coefficient) < 1.0e-14:
                            continue
                        angular_key = (int(cont_l), int(m_phi))
                        if angular_key not in angular_channel_amplitudes:
                            angular_channel_amplitudes[angular_key] = 0.0j
                        angular_channel_amplitudes[angular_key] += (
                            core_weight * transition_amplitude * complex(rk) * coefficient
                        )

    width = 2.0 * np.pi * sum(abs(value) ** 2 for value in angular_channel_amplitudes.values())
    return float(2.0 * width)


__all__ = [
    "LoadedOcaTable",
    "OcaShellScheme",
    "build_element_mbs_projection",
    "compute_oca_intensity_from_spatial_transition_rdm",
    "load_bundled_oca_spec",
    "load_oca_spec_for_element",
]
