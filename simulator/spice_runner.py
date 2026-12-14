"""Run the trusted RC low-pass example with ngspice."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from string import Template
import argparse

from simulator.metrics import cutoff_frequency_hz, cutoff_meets_spec, interpolate_db, read_ac_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RC_TEMPLATE = PROJECT_ROOT / "circuits" / "templates" / "rc_lowpass.cir"


class SpiceExecutionError(RuntimeError):
    """Raised when ngspice cannot complete or produce usable simulation data."""


@dataclass(frozen=True)
class RcLowPassResult:
    resistance_ohms: float
    capacitance_f: float
    theoretical_cutoff_hz: float
    simulated_cutoff_hz: float
    gain_at_1khz_db: float
    netlist_path: Path
    data_path: Path
    log_path: Path


class SpiceRunner:
    def __init__(self, executable: str = "ngspice", timeout_s: float = 30.0):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.executable = executable
        self.timeout_s = timeout_s

    def run_rc_lowpass(
        self,
        resistance_ohms: float = 10_000.0,
        capacitance_f: float = 15.9e-9,
        output_dir: str | Path = "results/simulations/rc_lowpass",
    ) -> RcLowPassResult:
        resistance = self._positive_finite("resistance_ohms", resistance_ohms)
        capacitance = self._positive_finite("capacitance_f", capacitance_f)
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)

        netlist_path = output / "rc_lowpass.cir"
        data_path = output / "ac_response.dat"
        log_path = output / "simulation.log"
        netlist = Template(RC_TEMPLATE.read_text(encoding="utf-8")).substitute(
            resistance=f"{resistance:.12g}",
            capacitance=f"{capacitance:.12g}",
        )
        netlist_path.write_text(netlist, encoding="utf-8")

        try:
            process = subprocess.run(
                [self.executable, "-b", netlist_path.name],
                cwd=output,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except FileNotFoundError as error:
            raise SpiceExecutionError(
                f"ngspice executable '{self.executable}' was not found; install ngspice and ensure it is on PATH"
            ) from error
        except subprocess.TimeoutExpired as error:
            stdout = self._as_text(error.stdout)
            stderr = self._as_text(error.stderr)
            log_path.write_text(stdout + stderr, encoding="utf-8")
            raise SpiceExecutionError(
                f"ngspice exceeded the {self.timeout_s:g}-second timeout; see {log_path}"
            ) from error

        log_path.write_text(process.stdout + process.stderr, encoding="utf-8")
        if process.returncode != 0:
            raise SpiceExecutionError(
                f"ngspice exited with status {process.returncode}; see {log_path}"
            )
        if not data_path.is_file():
            raise SpiceExecutionError(
                f"ngspice completed without producing {data_path.name}; see {log_path}"
            )

        frequencies, magnitudes_db = read_ac_data(data_path)
        theoretical_cutoff = 1.0 / (2.0 * math.pi * resistance * capacitance)
        return RcLowPassResult(
            resistance_ohms=resistance,
            capacitance_f=capacitance,
            theoretical_cutoff_hz=theoretical_cutoff,
            simulated_cutoff_hz=cutoff_frequency_hz(frequencies, magnitudes_db),
            gain_at_1khz_db=interpolate_db(frequencies, magnitudes_db, 1_000.0),
            netlist_path=netlist_path,
            data_path=data_path,
            log_path=log_path,
        )

    @staticmethod
    def _positive_finite(name: str, value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be a finite positive number") from error
        if not math.isfinite(numeric_value) or numeric_value <= 0:
            raise ValueError(f"{name} must be a finite positive number")
        return numeric_value

    @staticmethod
    def _as_text(value: str | bytes | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value


def load_rc_spec(path: Path) -> tuple[float, float, float, float]:
    with path.open(encoding="utf-8") as spec_file:
        spec = json.load(spec_file)

    if not isinstance(spec, dict) or spec.get("circuit") != "rc_lowpass":
        raise ValueError("circuit must be 'rc_lowpass'")

    components = spec["components"]
    cutoff = spec["requirements"]["cutoff_frequency_hz"]

    return (
        float(components["resistance_ohms"]),
        float(components["capacitance_f"]),
        float(cutoff["minimum"]),
        float(cutoff["maximum"]),
    )


def run_rc_spec(
    spec_path: Path, output_dir: str | Path
) -> tuple[RcLowPassResult, bool]:
    resistance, capacitance, minimum, maximum = load_rc_spec(spec_path)

    cutoff_meets_spec(minimum, minimum, maximum)
    result = SpiceRunner().run_rc_lowpass(
        resistance_ohms=resistance,
        capacitance_f=capacitance,
        output_dir=output_dir,
    )
    passed = cutoff_meets_spec(result.simulated_cutoff_hz, minimum, maximum)
    write_rc_summary(result, minimum, maximum, passed)
    return result, passed


def write_rc_summary(
    result: RcLowPassResult,
    minimum: float | None,
    maximum: float | None,
    passed: bool | None,
) -> Path:
    summary = {
        "summary_version": 1,
        "circuit": "rc_lowpass",
        "resistance_ohms": result.resistance_ohms,
        "capacitance_f": result.capacitance_f,
        "theoretical_cutoff_hz": result.theoretical_cutoff_hz,
        "simulated_cutoff_hz": result.simulated_cutoff_hz,
        "gain_at_1khz_db": result.gain_at_1khz_db,
        "min_cutoff_hz": minimum,
        "max_cutoff_hz": maximum,
        "cutoff_passed": passed,
        "netlist_path": str(result.netlist_path),
        "data_path": str(result.data_path),
        "log_path": str(result.log_path),
    }
    summary_path = result.netlist_path.parent / "result.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate an RC low-pass filter.")
    parser.add_argument(
        "--resistance-ohms", type=float, default=10_000.0,
        help="Resistance in ohms (default: 10000)"
    )
    parser.add_argument(
        "--capacitance-f", type=float, default=15.9e-9,
        help="Capacitance in farads (default: 15.9e-9)"
    )
    parser.add_argument(
        "--output-dir",
        default="results/simulations/rc_lowpass",
        help="Directory for this run's netlist, data, and log",
    )
    parser.add_argument("--min-cutoff-hz", type=float)
    parser.add_argument("--max-cutoff-hz", type=float)
    parser.add_argument("--spec", type=Path, help="Path to a JSON circuit specification")
    args = parser.parse_args()

    resistance_ohms = args.resistance_ohms
    capacitance_f = args.capacitance_f
    minimum_cutoff_hz = args.min_cutoff_hz
    maximum_cutoff_hz = args.max_cutoff_hz

    if args.spec is not None:
        try:
            (
                resistance_ohms,
                capacitance_f,
                minimum_cutoff_hz,
                maximum_cutoff_hz,
            ) = load_rc_spec(args.spec)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Invalid spec file '{args.spec}': {error}")

    if (minimum_cutoff_hz is None) != (maximum_cutoff_hz is None):
        parser.error("Provide both --min-cutoff-hz and --max-cutoff-hz")

    if minimum_cutoff_hz is not None:
        try:
            cutoff_meets_spec(
                minimum_cutoff_hz, minimum_cutoff_hz, maximum_cutoff_hz
            )
        except ValueError as error:
            parser.error(str(error))

    try:
        result = SpiceRunner().run_rc_lowpass(
            resistance_ohms=resistance_ohms,
            capacitance_f=capacitance_f,
            output_dir=args.output_dir,
        )
    except ValueError as error:
        parser.error(str(error))
    print("Simulation: successful")
    print(f"Theoretical cutoff: {result.theoretical_cutoff_hz:.2f} Hz")
    print(f"Simulated cutoff:   {result.simulated_cutoff_hz:.2f} Hz")
    print(f"Gain at 1 kHz:      {result.gain_at_1khz_db:.2f} dB")
    print(f"Netlist: {result.netlist_path}")
    print(f"Log:     {result.log_path}")

    passed = None
    if minimum_cutoff_hz is not None:
        passed = cutoff_meets_spec(
            result.simulated_cutoff_hz,
            minimum_cutoff_hz,
            maximum_cutoff_hz,
        )
        print(f"Cutoff specification: {'PASS' if passed else 'FAIL'}")

    summary_path = write_rc_summary(
        result, minimum_cutoff_hz, maximum_cutoff_hz, passed
    )
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
