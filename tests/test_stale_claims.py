"""Holder details on claims, ``stale`` and ``release-stale``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from coordledger import (
    LedgerOperationError,
    announce_operation,
    check_gate,
    find_pending,
    find_stale,
    init_ledger,
    load_json,
    load_schema,
    release_stale,
    set_operation_status,
    start_operation,
    validate_ledger,
    validate_operation,
    write_ack,
    write_heartbeat,
)
from coordledger import holder as holder_mod
from coordledger.cli import main

OP = "agent-a-20261013-deploy"
HOST = "box-1"
NOW = datetime.now(UTC).timestamp()


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def claimed(root: Path, *, pid: int | None = None, shared: bool = False) -> dict[str, Any]:
    """Init a ledger, announce a ready operation in an open window, and start it as agent-a."""
    init_ledger(root, ["agent-a", "agent-b"])
    announce_operation(
        root, "agent-a", op_id=OP, kind="deploy", title="Example deployment",
        impact_scope="shared" if shared else "own_project", utc=_iso(NOW - 60), window_s=3600,
        rollback="Restore previous revision", backup_ready=True, status="ready",
    )
    if shared:
        write_ack(root, "agent-b", OP)
    write_heartbeat(root, "agent-a")
    result = start_operation(root, OP, participant="agent-a", holder_pid=pid)
    assert result["ok"], result["reasons"]
    return load_json(root / "ops" / "agent-a" / f"{OP}.json")


def dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


# ---- what start records -------------------------------------------------------------------------


def test_start_records_holder_details(tmp_path: Path) -> None:
    op = claimed(tmp_path, pid=os.getpid())
    held = op["holder"]
    assert set(held) == {"participant", "host", "pid", "process_start", "claim_id"}
    assert held["participant"] == "agent-a" and held["pid"] == os.getpid()
    assert held["host"] == holder_mod.socket.gethostname()
    assert len(held["claim_id"]) == 32
    if sys.platform.startswith("linux"):
        assert held["process_start"] == holder_mod.process_start_time(os.getpid())
    assert all(not errs for _, errs in validate_ledger(tmp_path))


def test_holder_pid_defaults_to_parent_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(holder_mod.ENV_HOLDER_PID, raising=False)
    assert holder_mod.holder_pid() == os.getppid()
    monkeypatch.setenv(holder_mod.ENV_HOLDER_PID, "4242")
    assert holder_mod.holder_pid() == 4242
    assert holder_mod.holder_pid(7) == 7
    monkeypatch.setenv(holder_mod.ENV_HOLDER_PID, "-1")
    with pytest.raises(ValueError):
        holder_mod.holder_pid()


def test_bad_holder_env_refuses_the_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holder_mod.ENV_HOLDER_PID, "abc")
    with pytest.raises(LedgerOperationError):
        claimed(tmp_path)
    assert load_json(tmp_path / "ops" / "agent-a" / f"{OP}.json")["status"] == "ready"


def test_holder_is_validated_and_matches_the_schema(tmp_path: Path) -> None:
    op = claimed(tmp_path, pid=os.getpid())
    validator = Draft202012Validator(load_schema("operation"))
    assert validate_operation(op) == [] and validator.is_valid(op)
    bad_values = {
        "claim_id": "XYZ",
        "participant": "agent-b",
        "pid": 0,
        "process_start": -5,
        "host": "",
        "extra": 1,
    }
    for key, value in bad_values.items():
        broken = json.loads(json.dumps(op))
        broken["holder"][key] = value
        assert validate_operation(broken), key
        if key != "participant":  # the owner match is a runtime check beyond the schema
            assert not validator.is_valid(broken), key
    missing = json.loads(json.dumps(op))
    del missing["holder"]["claim_id"]
    assert validate_operation(missing) and not validator.is_valid(missing)


def test_holder_is_not_part_of_the_reviewed_plan_and_gate_is_unchanged(tmp_path: Path) -> None:
    op = claimed(tmp_path, pid=os.getpid(), shared=True)
    with_holder = check_gate(tmp_path, OP, participant="agent-a")
    path = tmp_path / "ops" / "agent-a" / f"{OP}.json"
    without = dict(op)
    del without["holder"]
    path.write_text(json.dumps(without))
    assert check_gate(tmp_path, OP, participant="agent-a") == with_holder


def test_pending_and_review_show_the_holder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    op = claimed(tmp_path, pid=os.getpid(), shared=True)
    [item] = find_pending(tmp_path, "agent-b")
    assert item["holder"] == op["holder"]
    claim = op["holder"]["claim_id"]
    assert main(["--ledger", str(tmp_path), "pending", "agent-b"]) == 0
    assert f"holder={op['holder']['host']}:{os.getpid()} claim={claim}" in capsys.readouterr().out
    assert main(["--ledger", str(tmp_path), "--as", "agent-b", "review"]) == 0
    assert f"claim={claim}" in capsys.readouterr().out
    assert main(["--ledger", str(tmp_path), "pending", "agent-b", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["pending"][0]["holder"]["claim_id"] == claim


# ---- assess ---------------------------------------------------------------------------------------


def op_with(holder: dict[str, Any] | None, updated: float = NOW) -> dict[str, Any]:
    op: dict[str, Any] = {"id": OP, "owner": "agent-a", "status": "started", "updated_at": _iso(updated)}
    if holder is not None:
        op["holder"] = holder
    return op


HELD = {"participant": "agent-a", "host": HOST, "pid": 4242, "process_start": 1000, "claim_id": "a" * 32}


def judge(op: dict[str, Any], *, state: str = "exists", started: int | None = 1000, **kw: Any) -> dict:
    return holder_mod.assess(
        op, now=NOW, host=HOST, probe=lambda pid: state, start_time=lambda pid: started, **kw
    )


def test_live_holder_is_never_stale_even_when_old() -> None:
    assert judge(op_with(HELD, updated=NOW - 10**6))["verdict"] == "live"


def test_dead_process_is_stale() -> None:
    result = judge(op_with(HELD), state="gone")
    assert result["verdict"] == "stale" and "4242" in result["reason"]


def test_reused_pid_is_stale() -> None:
    assert judge(op_with(HELD), started=5000)["verdict"] == "stale"
    assert judge(op_with(HELD), started=1001)["verdict"] == "live"  # clock-tick rounding


@pytest.mark.parametrize(
    "kwargs",
    [
        {"state": "unknown"},
        {"started": None},
        {"held": {**HELD, "process_start": None}},
    ],
)
def test_undecidable_same_host_is_unknown(kwargs: dict[str, Any]) -> None:
    held = kwargs.pop("held", HELD)
    assert judge(op_with(held), **kwargs)["verdict"] == "unknown"


def test_other_host_uses_the_age_limit() -> None:
    other = {**HELD, "host": "box-2"}
    assert judge(op_with(other, updated=NOW - 100), max_age_s=3600)["verdict"] == "recent"
    old = judge(op_with(other, updated=NOW - 7200), max_age_s=3600)
    assert old["verdict"] == "stale" and "box-2" in old["reason"]
    # A recent heartbeat keeps a claim with an old status change alive.
    fresh = judge(op_with(other, updated=NOW - 7200), max_age_s=3600, heartbeat_at=_iso(NOW - 60))
    assert fresh["verdict"] == "recent"


def test_old_records_without_holder_use_the_age_limit() -> None:
    assert judge(op_with(None, updated=NOW - 100), max_age_s=3600)["verdict"] == "recent"
    assert judge(op_with(None, updated=NOW - 7200), max_age_s=3600)["verdict"] == "stale"
    no_pid = judge(op_with({**HELD, "pid": None}, updated=NOW - 7200), max_age_s=3600)
    assert no_pid["verdict"] == "stale"
    no_time = op_with(None)
    no_time["updated_at"] = "garbage"
    assert judge(no_time)["verdict"] == "unknown"


def test_unreadable_heartbeat_is_unknown_not_stale() -> None:
    result = judge(op_with(None, updated=NOW - 10**6), heartbeat_problem="not valid JSON")
    assert result["verdict"] == "unknown"


def test_probe_and_start_time_on_this_host() -> None:
    assert holder_mod.probe_process(os.getpid()) == "exists"
    assert holder_mod.probe_process(dead_pid()) == "gone"
    if sys.platform.startswith("linux"):
        first = holder_mod.process_start_time(os.getpid())
        assert first is not None and abs(first - holder_mod.process_start_time(os.getpid())) <= 1


# ---- stale and release-stale on a ledger -----------------------------------------------------------


def test_stale_lists_only_provably_gone_claims(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    claimed(tmp_path, pid=os.getpid())
    [entry] = find_stale(tmp_path)
    assert entry["verdict"] == "live"
    assert main(["--ledger", str(tmp_path), "stale"]) == 0
    assert "no stale or undecided claims" in capsys.readouterr().out

    path = tmp_path / "ops" / "agent-a" / f"{OP}.json"
    op = load_json(path)
    op["holder"]["pid"] = dead_pid()
    path.write_text(json.dumps(op))
    [entry] = find_stale(tmp_path)
    assert entry["verdict"] == "stale"
    assert main(["--ledger", str(tmp_path), "stale"]) == 0
    assert capsys.readouterr().out.startswith(f"STALE {OP} owner=agent-a")
    assert main(["--ledger", str(tmp_path), "stale", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["claims"][0]["verdict"] == "stale"


def test_release_refuses_a_live_holder(tmp_path: Path) -> None:
    claimed(tmp_path, pid=os.getpid())
    with pytest.raises(LedgerOperationError, match="holder is live"):
        release_stale(tmp_path, OP, by="ops-lead", participant="agent-a")
    assert load_json(tmp_path / "ops" / "agent-a" / f"{OP}.json")["status"] == "started"
    assert not (tmp_path / "evidence" / f"{OP}.json").exists()


def make_stale(root: Path) -> dict[str, Any]:
    op = claimed(root, pid=os.getpid())
    path = root / "ops" / "agent-a" / f"{OP}.json"
    op["holder"]["pid"] = dead_pid()
    path.write_text(json.dumps(op))
    return op


def test_release_refuses_when_the_state_changed(tmp_path: Path) -> None:
    op = make_stale(tmp_path)
    with pytest.raises(LedgerOperationError, match="another claim"):
        release_stale(tmp_path, OP, by="ops-lead", participant="agent-a", claim_id="b" * 32)
    with pytest.raises(LedgerOperationError, match="does not own"):
        release_stale(tmp_path, OP, by="ops-lead", participant="agent-b")
    (tmp_path / "evidence").mkdir(exist_ok=True)
    (tmp_path / "evidence" / f"{OP}.json").write_text("{}")
    with pytest.raises(LedgerOperationError, match="already exists"):
        release_stale(tmp_path, OP, by="ops-lead", participant="agent-a")
    (tmp_path / "evidence" / f"{OP}.json").unlink()
    set_operation_status(tmp_path, "agent-a", OP, "done")
    with pytest.raises(LedgerOperationError, match="not an active claim"):
        release_stale(tmp_path, OP, by="ops-lead", participant="agent-a", claim_id=op["holder"]["claim_id"])


def test_release_cancels_and_records_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    op = make_stale(tmp_path)
    code = main([
        "--ledger", str(tmp_path), "--as", "agent-a", "release-stale", OP, "--by", "ops-lead",
        "--claim-id", op["holder"]["claim_id"], "--note", "agent crashed overnight",
    ])
    assert code == 0, capsys.readouterr().err
    assert f"released {OP}" in capsys.readouterr().out
    after = load_json(tmp_path / "ops" / "agent-a" / f"{OP}.json")
    assert after["status"] == "cancelled" and after["holder"] == op["holder"]
    evidence = load_json(tmp_path / "evidence" / f"{OP}.json")
    assert evidence["result"] == "failed" and evidence["recovery_verified"] is False
    assert "released by ops-lead as agent-a" in evidence["notes"]
    assert op["holder"]["claim_id"] in evidence["notes"] and "agent crashed overnight" in evidence["notes"]
    assert all(not errs for _, errs in validate_ledger(tmp_path))
    assert find_stale(tmp_path) == []
    # A second release finds nothing to do.
    assert main(["--ledger", str(tmp_path), "--as", "agent-a", "release-stale", OP, "--by", "x"]) == 1


def test_release_needs_by_and_a_valid_age(tmp_path: Path) -> None:
    make_stale(tmp_path)
    with pytest.raises(LedgerOperationError):
        release_stale(tmp_path, OP, by=" ", participant="agent-a")
    with pytest.raises(LedgerOperationError):
        release_stale(tmp_path, OP, by="ops-lead", participant="agent-a", max_age_s=-1)
    with pytest.raises(LedgerOperationError):
        find_stale(tmp_path, max_age_s=-1)
