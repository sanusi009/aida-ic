# AIDA-IC

AIDA-IC is a prototype for AI-assisted analog circuit design. The current milestone is a deterministic RC low-pass simulation; AI-agent functionality is future work.

## Current prototype

- Generates an RC low-pass netlist from a template.
- Runs an AC simulation with ngspice.
- Reports theoretical and simulated cutoff frequencies and gain at 1 kHz.
- Checks the simulated cutoff against a JSON specification.
- Saves the netlist, simulation data, log, and `result.json`.

## Requirements

- Python 3
- ngspice

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python -m simulator.spice_runner --spec circuits/specs/rc_lowpass.json --output-dir results/rc_lowpass
```

## Test

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_simulator.py -q
```

The environment variable prevents unrelated auto-loaded ROS pytest plugins from interfering with this project’s tests.
