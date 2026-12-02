"""Loader for the bundled legacy OCA table format."""

from __future__ import annotations

# AO label → integer ID (Molcas convention)
_AO2ID = {
    "2s": 1,
    "2pz": 2,
    "2px": 3,
    "2py": 4,
    "3s": 5,
    "3pz": 6,
    "3px": 7,
    "3py": 8,
}


def _id2ao(i: int) -> str:
    """Integer ID → AO label conversion."""
    return {v: k for k, v in _AO2ID.items()}[i]


def load_oca_table(path: str) -> dict[str, dict[tuple, float]]:
    """Load OCA (One-Center Approximation) table from file."""
    raw = []
    with open(path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                parts = line.split()
                left_id, right_id, angular_l, angular_m, integral = (
                    int(parts[0]),
                    int(parts[1]),
                    int(parts[2]),
                    int(parts[3]),
                    float(parts[4]),
                )
                raw.append((left_id, right_id, angular_l, angular_m, integral))

    nele = 84  # lines per element
    tables = {}
    elements = ["C", "O", "N", "F", "NE", "S", "CL", "MG", "P", "AR", "AL"]

    for e, chunk in zip(elements, (raw[i * nele : (i + 1) * nele] for i in range(len(elements)))):
        tbl = {}
        for left_id, right_id, angular_l, angular_m, integral in chunk:
            tbl[(_id2ao(left_id), _id2ao(right_id), angular_l, angular_m)] = integral
        tables[e] = tbl

    return tables


__all__ = ["load_oca_table"]
