"""Shared YAML parsing helpers for canonical workflow configs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

Geometry = tuple[tuple[str, tuple[float, float, float]], ...]


def load_yaml_sections(config_path: str) -> dict[str, Any]:
    """Load a YAML document and require a mapping at its top level."""

    with Path(config_path).open("r") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"config must deserialize to a mapping, got {type(loaded)!r}")
    return loaded


def parse_geometry(geometry_raw: Any) -> Geometry:
    """Parse YAML geometry rows into immutable ``(element, xyz)`` records."""

    if not isinstance(geometry_raw, list):
        raise ValueError("molecule.geometry must be a list of [element, [x, y, z]] entries")
    geometry: list[tuple[str, tuple[float, float, float]]] = []
    for entry in geometry_raw:
        if not isinstance(entry, list) and not isinstance(entry, tuple):
            raise ValueError(f"invalid geometry entry {entry!r}")
        if len(entry) != 2:
            raise ValueError(f"geometry entry must have length 2, got {entry!r}")
        element = str(entry[0])
        coords_raw = entry[1]
        if not isinstance(coords_raw, list) and not isinstance(coords_raw, tuple):
            raise ValueError(f"geometry coordinates must be a list or tuple, got {coords_raw!r}")
        if len(coords_raw) != 3:
            raise ValueError(f"geometry coordinates must have length 3, got {coords_raw!r}")
        coords = (float(coords_raw[0]), float(coords_raw[1]), float(coords_raw[2]))
        if not all(math.isfinite(value) for value in coords):
            raise ValueError("molecule.geometry coordinates must be finite")
        geometry.append((element, coords))
    if not geometry:
        raise ValueError("molecule.geometry must not be empty")
    return tuple(geometry)


def require_mapping(root: dict[str, Any], key: str) -> dict[str, Any]:
    """Return a required mapping-valued section from a configuration mapping."""

    value = root.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"config section '{key}' must be a mapping")
    return value


def parse_int_list(raw: Any, *, section_key: str) -> tuple[int, ...]:
    """Parse a configuration list as an immutable tuple of integers."""

    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{section_key} must be a list of integers")
    return tuple(int(value) for value in raw)


def parse_bool(raw: Any, *, section_key: str) -> bool:
    """Require a YAML boolean instead of applying Python string truthiness."""

    if not isinstance(raw, bool):
        raise ValueError(f"{section_key} must be a boolean")
    return raw


def resolve_config_relative_path(config_path: str, raw_path: str) -> str:
    """Resolve a relative input path against the configuration-file directory."""

    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return str(path)
    base_directory = Path(config_path).expanduser().resolve().parent
    return str((base_directory / path).resolve())


__all__ = [
    "Geometry",
    "load_yaml_sections",
    "parse_geometry",
    "parse_bool",
    "parse_int_list",
    "require_mapping",
    "resolve_config_relative_path",
]
