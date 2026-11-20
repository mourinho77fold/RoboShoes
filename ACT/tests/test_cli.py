import json
import os
import pty
from pathlib import Path
from types import SimpleNamespace

import pytest

from nexarm_act import cli
from nexarm_act.terminal import TerminalKeys


@pytest.mark.parametrize("mode,backend", [("servo_counts", "serial"), ("servo_counts", "remote"),
                                            ("cartesian_pose", "espnow_serial")])
def test_units_cannot_cross_hardware_backends(mode, backend):
    with pytest.raises(ValueError, match="cannot use"):
        cli._arm({"control_mode": mode, "robot": {"backend": backend}})


def test_native_lease_must_fit_control_period():
    config = {"fps": 1, "robot": {"backend": "espnow_serial", "lease_ms": 600}}
    with pytest.raises(ValueError, match="lease is too short"):
        cli._fps(config)
    config["robot"]["lease_ms"] = 1500
    assert cli._fps(config) == 1


def test_record_defaults_to_actual_wireless_leader():
    args = cli.build_parser().parse_args(["record", "--config", "x", "--root", "y", "--repo-id", "local/test"])
    assert args.source == "espnow"


def test_count_deployment_speed_matches_training_contract():
    config = {"control_mode": "servo_counts", "robot": {"speed_counts_per_s": 101}}
    metadata = {"provenance": {"control": {"fixed_speed_field": 100}}}
    with pytest.raises(ValueError, match="fixed speed"):
        cli._check_runtime_contract(metadata, config)
    config["robot"]["speed_counts_per_s"] = 100
    cli._check_runtime_contract(metadata, config)


def test_terminal_drains_batched_key_events():
    master, slave = pty.openpty()
    try:
        with os.fdopen(os.dup(slave), "r") as stream, TerminalKeys(stream) as keys:
            os.write(master, b" \nV")
            import select
            assert select.select([slave], [], [], 1)[0]
            assert keys.poll() == [" ", "\n", "V"]
            assert keys.poll() == []
    finally:
        os.close(master)
        os.close(slave)


def test_synthetic_checkpoint_rejected_before_hardware_open(monkeypatch, tmp_path):
    from nexarm_act import policy
    config = json.loads((Path(__file__).parents[1] / "configs/espnow.example.json").read_text())
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(cli, "_check_real", lambda *a, **k: None)
    monkeypatch.setattr(policy, "ACTInference", lambda *a, **k: SimpleNamespace(metadata={"provenance": {"simulation_only": True}}))
    monkeypatch.setattr(cli, "_devices", lambda *a, **k: pytest.fail("must not open hardware"))
    args = SimpleNamespace(config=path, execute=True, enable_motion=True, checkpoint="unused", device="cpu")
    with pytest.raises(ValueError, match="synthetic smoke-test"):
        cli.run_policy(args)
