"""Channel identities and summary layout; legacy five-channel order is preserved."""
from __future__ import annotations

CORE_CHANNELS = ["VO2", "VCO2", "VE", "HR"]
NINE_CHANNELS = CORE_CHANNELS + ["Bf", "VT", "PetCO2", "PetO2", "SpO2"]


def summary_slices(width: int) -> dict[str, slice]:
    # means[K], trends[K], load[2], phase[3], relations[3], static[4].
    if width < 20 or (width - 12) % 2:
        raise ValueError(f"Invalid CPET summary width: {width}")
    k = (width - 12) // 2
    return {
        "means": slice(0, k),
        "lag_response": slice(k, 2 * k),
        "load_history": slice(2 * k, 2 * k + 2),
        "phase_occupancy": slice(2 * k + 2, 2 * k + 5),
        "physiology_relations": slice(2 * k + 5, 2 * k + 8),
        "static_context": slice(2 * k + 8, 2 * k + 12),
    }


def physical_bounds(names: list[str]) -> tuple[list[float], list[float]]:
    # Retain existing bounds on core channels and SpO2. Extension channels
    # have only a nonnegative guard: no unvalidated clinical upper limit.
    bounds = {"VO2": (0., 7000.), "VCO2": (0., 7000.), "VE": (0., 350.),
              "HR": (20., 250.), "SpO2": (50., 100.),
              "Bf": (0., float("inf")), "VT": (0., float("inf")),
              "PetCO2": (0., float("inf")), "PetO2": (0., float("inf"))}
    if names[:4] != CORE_CHANNELS or len(set(names)) != len(names):
        raise ValueError("CPET channels must start with unique VO2/VCO2/VE/HR")
    unknown = set(names) - set(bounds)
    if unknown:
        raise ValueError(f"Unsupported channels: {sorted(unknown)}")
    return [bounds[n][0] for n in names], [bounds[n][1] for n in names]

