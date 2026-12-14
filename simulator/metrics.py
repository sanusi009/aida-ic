"""Measurement helpers for AC simulation output."""
from __future__ import annotations

import math
from pathlib import Path


def read_ac_data(path: Path) -> tuple[list[float], list[float]]:
    """Read frequency and magnitude-dB columns from ngspice ``wrdata`` output."""
    frequencies: list[float] = []
    magnitudes_db: list[float] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        columns = line.split()
        if len(columns) < 2:
            continue
        try:
            values = [float(column) for column in columns]
        except ValueError:
            continue
        if values[0] > 0 and math.isfinite(values[0]) and math.isfinite(values[-1]):
            frequencies.append(values[0])
            magnitudes_db.append(values[-1])

    if len(frequencies) < 2:
        raise ValueError(f"Expected at least two numeric AC samples in {path}")

    ordered = sorted(zip(frequencies, magnitudes_db))
    return [point[0] for point in ordered], [point[1] for point in ordered]


def interpolate_db(frequencies: list[float], magnitudes_db: list[float], target_hz: float) -> float:
    """Interpolate magnitude in dB on a logarithmic frequency axis."""
    if len(frequencies) != len(magnitudes_db) or len(frequencies) < 2:
        raise ValueError("Frequency and magnitude data must have equal lengths of at least two")
    if not math.isfinite(target_hz) or target_hz <= 0:
        raise ValueError("Target frequency must be finite and positive")
    if target_hz < frequencies[0] or target_hz > frequencies[-1]:
        raise ValueError("Target frequency is outside the simulated range")

    for index in range(1, len(frequencies)):
        lower_hz, upper_hz = frequencies[index - 1], frequencies[index]
        if lower_hz <= target_hz <= upper_hz:
            if target_hz == lower_hz:
                return magnitudes_db[index - 1]
            if target_hz == upper_hz:
                return magnitudes_db[index]
            fraction = (math.log10(target_hz) - math.log10(lower_hz)) / (
                math.log10(upper_hz) - math.log10(lower_hz)
            )
            return magnitudes_db[index - 1] + fraction * (
                magnitudes_db[index] - magnitudes_db[index - 1]
            )

    raise ValueError("Frequency samples are not strictly increasing")


def cutoff_frequency_hz(
    frequencies: list[float],
    magnitudes_db: list[float],
    drop_db: float = 3.01029995664,
) -> float:
    """Find the first -drop_db crossing relative to the low-frequency gain."""
    if len(frequencies) != len(magnitudes_db) or len(frequencies) < 2:
        raise ValueError("Frequency and magnitude data must have equal lengths of at least two")

    target_db = magnitudes_db[0] - drop_db
    for index in range(1, len(frequencies)):
        lower_db, upper_db = magnitudes_db[index - 1], magnitudes_db[index]
        if lower_db >= target_db >= upper_db:
            if upper_db == lower_db:
                return frequencies[index]
            fraction = (target_db - lower_db) / (upper_db - lower_db)
            return 10 ** (
                math.log10(frequencies[index - 1])
                + fraction * (math.log10(frequencies[index]) - math.log10(frequencies[index - 1]))
            )

    raise ValueError("AC response did not cross the requested cutoff level")


def cutoff_meets_spec(cutoff_hz: float, minimum_hz: float, maximum_hz: float) -> bool:
    """Check whether the measured cutoff is within the specified range."""
    values = (cutoff_hz, minimum_hz, maximum_hz)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Frequencies must be finite and positive")
    if minimum_hz > maximum_hz:
        raise ValueError("Minimum frequency cannot exceed maximum frequency")
    return minimum_hz <= cutoff_hz <= maximum_hz
