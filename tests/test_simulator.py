import json
import math
import shutil
import sys
import pytest

from simulator.metrics import cutoff_frequency_hz, cutoff_meets_spec, interpolate_db, read_ac_data
from simulator.spice_runner import SpiceRunner, load_rc_spec, main, run_rc_spec


def test_read_ac_data_skips_header_and_parses_ngspice_wrdata(tmp_path):
    output = tmp_path / "response.dat"
    output.write_text(
        "frequency vdb(out)\n"
        "1.000000e+02  -4.342945e-02\n"
        "1.000000e+03  -3.010300e+00\n"
        "1.000000e+04  -2.000000e+01\n",
        encoding="utf-8",
    )

    frequencies, magnitudes_db = read_ac_data(output)

    assert frequencies == [100.0, 1_000.0, 10_000.0]
    assert magnitudes_db[1] == pytest.approx(-3.0103)


def test_rc_cutoff_and_gain_are_measured_by_log_frequency_interpolation():
    cutoff = 1_000.0
    frequencies = [100.0, 500.0, 1_000.0, 2_000.0, 10_000.0]
    magnitudes_db = [
        20 * math.log10(1 / math.sqrt(1 + (frequency / cutoff) ** 2))
        for frequency in frequencies
    ]

    assert cutoff_frequency_hz(frequencies, magnitudes_db) == pytest.approx(cutoff, rel=0.01)
    assert interpolate_db(frequencies, magnitudes_db, 1_000.0) == pytest.approx(
        -3.0103, abs=0.001
    )


@pytest.mark.parametrize("resistance, capacitance", [(0, 1e-9), (-1, 1e-9), (1e4, math.inf)])
def test_rc_runner_rejects_non_positive_or_non_finite_values(resistance, capacitance, tmp_path):
    with pytest.raises(ValueError):
        SpiceRunner().run_rc_lowpass(resistance, capacitance, tmp_path)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_rc_lowpass_matches_theoretical_cutoff(tmp_path):
    result = SpiceRunner().run_rc_lowpass(output_dir=tmp_path)

    assert result.simulated_cutoff_hz == pytest.approx(result.theoretical_cutoff_hz, rel=0.02)
    assert result.gain_at_1khz_db == pytest.approx(-3.0103, abs=0.05)
    assert result.netlist_path.is_file()
    assert result.data_path.is_file()
    assert result.log_path.is_file()


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_cli_uses_component_values(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "run-20k"
    monkeypatch.setattr(
        sys, "argv",
        ["spice_runner", "--resistance-ohms", "20000",
         "--capacitance-f", "15.9e-9", "--output-dir", str(run_dir)],
    )

    main()

    output = capsys.readouterr().out
    assert "Theoretical cutoff: 500.49 Hz" in output

    netlist = run_dir / "rc_lowpass.cir"
    assert "R1 in out 20000" in netlist.read_text()


def test_cutoff_spec_accepts_and_rejects_measurements():
    assert cutoff_meets_spec(500.68, 490.0, 510.0)
    assert not cutoff_meets_spec(600.0, 490.0, 510.0)


def test_cutoff_spec_rejects_reversed_limits():
    with pytest.raises(ValueError):
        cutoff_meets_spec(500.0, 510.0, 490.0)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
@pytest.mark.parametrize(
    "minimum, maximum, expected",
    [(490, 510, "PASS"), (600, 700, "FAIL")],
)
def test_cli_checks_simulated_cutoff(tmp_path, monkeypatch, capsys, minimum, maximum, expected):
    monkeypatch.setattr(
        sys, "argv",
        [
            "spice_runner",
            "--resistance-ohms", "20000",
            "--min-cutoff-hz", str(minimum),
            "--max-cutoff-hz", str(maximum),
            "--output-dir", str(tmp_path),
        ],
    )

    main()

    assert f"Cutoff specification: {expected}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [
        ["--min-cutoff-hz", "490"],
        ["--min-cutoff-hz", "510", "--max-cutoff-hz", "490"],
    ],
)
def test_cli_rejects_invalid_cutoff_limits(tmp_path, monkeypatch, arguments):
    run_dir = tmp_path / "run"
    monkeypatch.setattr(
        sys, "argv",
        ["spice_runner", *arguments, "--output-dir", str(run_dir)],
    )

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert not run_dir.exists()


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_cli_writes_json_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        [
            "spice_runner",
            "--resistance-ohms", "20000",
            "--min-cutoff-hz", "490",
            "--max-cutoff-hz", "510",
            "--output-dir", str(tmp_path),
        ],
    )

    main()

    summary = json.loads(
        (tmp_path / "result.json").read_text(encoding="utf-8")
    )
    assert summary["resistance_ohms"] == 20000
    assert summary["cutoff_passed"] is True
    assert summary["simulated_cutoff_hz"] == pytest.approx(500.68, abs=0.1)
    assert (tmp_path / "rc_lowpass.cir").is_file()
    assert (tmp_path / "ac_response.dat").is_file()
    assert (tmp_path / "simulation.log").is_file()


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_cli_loads_json_spec(tmp_path, monkeypatch, capsys):
    spec_path = tmp_path / "rc_lowpass.json"
    spec_path.write_text(
        json.dumps({
            "circuit": "rc_lowpass",
            "components": {
                "resistance_ohms": 20000,
                "capacitance_f": 1.59e-8,
            },
            "requirements": {
                "cutoff_frequency_hz": {
                    "minimum": 490,
                    "maximum": 510,
                },
            },
        }),
        encoding="utf-8",
    )
    output_dir = tmp_path / "spec-run"
    monkeypatch.setattr(
        sys, "argv",
        ["spice_runner", "--spec", str(spec_path), "--output-dir", str(output_dir)],
    )

    main()

    assert "Cutoff specification: PASS" in capsys.readouterr().out
    summary = json.loads(
        (output_dir / "result.json").read_text(encoding="utf-8")
    )
    assert summary["resistance_ohms"] == 20000
    assert summary["cutoff_passed"] is True


@pytest.mark.parametrize(
    "contents",
    [
        '{"components":',
        json.dumps({"components": {}, "requirements": {}}),
    ],
)
def test_cli_rejects_invalid_spec(tmp_path, monkeypatch, contents):
    spec_path = tmp_path / "invalid.json"
    spec_path.write_text(contents, encoding="utf-8")
    output_dir = tmp_path / "should-not-exist"

    monkeypatch.setattr(
        sys, "argv",
        ["spice_runner", "--spec", str(spec_path), "--output-dir", str(output_dir)],
    )

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "component, value",
    [("resistance_ohms", 0), ("capacitance_f", -1)],
)
def test_cli_rejects_nonpositive_spec_components(
    tmp_path, monkeypatch, component, value
):
    spec = {
        "circuit": "rc_lowpass",
        "components": {
            "resistance_ohms": 20000,
            "capacitance_f": 1.59e-8,
        },
        "requirements": {
            "cutoff_frequency_hz": {"minimum": 490, "maximum": 510}
        },
    }
    spec["components"][component] = value

    spec_path = tmp_path / "invalid-components.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    output_dir = tmp_path / "should-not-exist"
    monkeypatch.setattr(
        sys, "argv",
        ["spice_runner", "--spec", str(spec_path), "--output-dir", str(output_dir)],
    )

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert not output_dir.exists()


@pytest.mark.parametrize("circuit", ["unsupported", None])
def test_cli_rejects_wrong_or_missing_circuit(tmp_path, monkeypatch, capsys, circuit):
    spec = {
        "components": {
            "resistance_ohms": 20000,
            "capacitance_f": 1.59e-8,
        },
        "requirements": {
            "cutoff_frequency_hz": {"minimum": 490, "maximum": 510}
        },
    }
    if circuit is not None:
        spec["circuit"] = circuit

    spec_path = tmp_path / "invalid-circuit.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    output_dir = tmp_path / "run"

    monkeypatch.setattr(
        sys, "argv",
        ["spice_runner", "--spec", str(spec_path), "--output-dir", str(output_dir)],
    )

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert "circuit must be 'rc_lowpass'" in capsys.readouterr().err
    assert not output_dir.exists()


def test_load_rc_spec_returns_component_values_and_limits(tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "circuit": "rc_lowpass",
        "components": {"resistance_ohms": 20000, "capacitance_f": 1.59e-8},
        "requirements": {
            "cutoff_frequency_hz": {"minimum": 490, "maximum": 510}
        },
    }), encoding="utf-8")

    assert load_rc_spec(spec_path) == (20000.0, 1.59e-8, 490.0, 510.0)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
@pytest.mark.parametrize(
    "minimum, maximum, expected",
    [(490, 510, True), (600, 700, False)],
)
def test_run_rc_spec_returns_simulation_and_verdict(
    tmp_path, minimum, maximum, expected
):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "circuit": "rc_lowpass",
        "components": {
            "resistance_ohms": 20000,
            "capacitance_f": 1.59e-8,
        },
        "requirements": {
            "cutoff_frequency_hz": {"minimum": minimum, "maximum": maximum}
        },
    }), encoding="utf-8")

    result, passed = run_rc_spec(spec_path, tmp_path / "run")

    assert result.simulated_cutoff_hz == pytest.approx(500.68, abs=0.1)
    assert passed is expected
    assert result.netlist_path.is_file()
    summary = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    assert summary["summary_version"] == 1
    assert summary["circuit"] == "rc_lowpass"
    assert summary["cutoff_passed"] is expected
    assert summary["min_cutoff_hz"] == minimum
    assert summary["max_cutoff_hz"] == maximum
