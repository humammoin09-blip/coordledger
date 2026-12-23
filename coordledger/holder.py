"""Who holds a started operation, and whether that holder is provably gone.

``coordledger start`` records a ``holder`` object in the operation: the participant, the host name,
the process that holds the claim and that process's start time, and a random claim id. A claim whose
holder crashed stays ``started`` until somebody cancels it. :func:`assess` says whether a holder is
still there, so ``coordledger stale`` can list abandoned claims and ``release-stale`` can cancel one.

The answer fails closed. A claim counts as stale only when it is provable: on the same host the
process is gone, or a process with that id started at another time (the id was reused); on any other
host, or for an older record without holder details, neither a heartbeat nor a status change came for
longer than the age limit. When the evidence is missing or unclear the verdict is ``unknown``, and
nothing may be released.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import socket
import subprocess
import uuid
from collections.abc import Callable
from typing import Any

from coordledger.check import is_strict_int, parse_timestamp

ENV_HOLDER_PID = "COORDLEDGER_HOLDER_PID"
DEFAULT_MAX_AGE_S = 21600
#: Seconds two readings of one process's start time may differ by (rounding of clock ticks).
START_TOLERANCE_S = 1
HOLDER_FIELDS = frozenset({"participant", "host", "pid", "process_start", "claim_id"})
CLAIM_ID_RE = re.compile(r"\A[0-9a-f]{32}\Z")
MAX_HOST_CHARS = 255

LIVE = "live"
RECENT = "recent"
STALE = "stale"
UNKNOWN = "unknown"

#: ``"gone"``, ``"exists"`` or ``"unknown"`` for a process id.
Probe = Callable[[int], str]
#: Start time of a process in whole epoch seconds, or ``None`` when it cannot be read.
StartTime = Callable[[int], int | None]


def probe_process(pid: int) -> str:
    """Say whether a process id exists on this host, without sending it a signal."""
    if pid <= 0:
        return "unknown"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "gone"
    except PermissionError:
        return "exists"  # it exists, but belongs to another user
    except OSError:
        return "unknown"
    return "exists"


def _linux_start_time(pid: int) -> int | None:
    stat_path = os.path.join("/proc", str(int(pid)), "stat")  # an integer only, never a path from a record
    try:
        with open(stat_path, encoding="ascii", errors="replace") as handle:
            stat = handle.read()
        with open("/proc/stat", encoding="ascii", errors="replace") as handle:
            boot = next(int(line.split()[1]) for line in handle if line.startswith("btime "))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    # The command name in parentheses can hold spaces; the fields after it are fixed.
    fields = stat.rsplit(")", 1)[-1].split()
    try:
        ticks = int(fields[19])
        hertz = os.sysconf("SC_CLK_TCK")
    except (IndexError, ValueError, OSError):
        return None
    return int(boot + ticks / hertz)


def _ps_start_time(pid: int) -> int | None:
    try:
        out = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(int(pid))],
            capture_output=True, text=True, timeout=5, check=False,
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = " ".join(out.stdout.split())
    if out.returncode != 0 or not text:
        return None
    try:
        started = dt.datetime.strptime(text, "%a %b %d %H:%M:%S %Y").replace(tzinfo=dt.UTC)
    except ValueError:
        return None
    return int(started.timestamp())


def process_start_time(pid: int) -> int | None:
    """Return when process ``pid`` started, in epoch seconds, or ``None`` if it cannot be read."""
    if pid <= 0:
        return None
    if os.path.isdir("/proc/self"):
        return _linux_start_time(pid)
    return _ps_start_time(pid)


def holder_pid(explicit: int | None = None) -> int:
    """Pick the process that holds a claim: ``explicit``, ``COORDLEDGER_HOLDER_PID``, else the parent.

    ``coordledger start`` exits right after the claim, so its own process id says nothing. By default
    the holder is the process that ran it, such as the agent's shell or script.
    """
    if explicit is not None:
        return explicit
    raw = os.environ.get(ENV_HOLDER_PID, "").strip()
    if raw:
        if not raw.isdigit() or int(raw) < 1:
            raise ValueError(f"{ENV_HOLDER_PID} must be a positive process id, got {raw!r}")
        return int(raw)
    return os.getppid()


def make_holder(
    participant: str, pid: int, *, host: str | None = None, start_time: StartTime = process_start_time,
) -> dict[str, Any]:
    """Return the ``holder`` object that ``start`` writes into a claimed operation."""
    return {
        "participant": participant,
        "host": host if host is not None else socket.gethostname(),
        "pid": pid,
        "process_start": start_time(pid),
        "claim_id": uuid.uuid4().hex,
    }


def validate_holder(holder: Any, owner: Any, errs: list[str]) -> None:
    """Append problems with an operation's ``holder`` object to ``errs``."""
    if not isinstance(holder, dict):
        errs.append("holder must be an object")
        return
    unknown = sorted(str(k) for k in holder if k not in HOLDER_FIELDS)
    if unknown:
        errs.append(f"holder has unknown key(s): {', '.join(unknown)}")
    for key in HOLDER_FIELDS:
        if key not in holder:
            errs.append(f"holder.{key} missing")
    if "participant" in holder and holder["participant"] != owner:
        errs.append("holder.participant must be the operation owner")
    host = holder.get("host")
    if "host" in holder and (
        not isinstance(host, str) or not host.strip() or len(host) > MAX_HOST_CHARS or host != host.strip()
    ):
        errs.append(f"holder.host must be a non-empty host name of at most {MAX_HOST_CHARS} characters")
    pid = holder.get("pid")
    if "pid" in holder and pid is not None and not (is_strict_int(pid) and pid >= 1):
        errs.append("holder.pid must be a positive integer or null")
    started = holder.get("process_start")
    if "process_start" in holder and started is not None and not (is_strict_int(started) and started >= 0):
        errs.append("holder.process_start must be a non-negative integer (epoch seconds) or null")
    claim = holder.get("claim_id")
    if "claim_id" in holder and not (isinstance(claim, str) and CLAIM_ID_RE.fullmatch(claim)):
        errs.append("holder.claim_id must be 32 lowercase hex characters")


def _age_verdict(
    op: dict[str, Any], heartbeat_at: Any, now: float, max_age_s: int, why: str,
    heartbeat_problem: str | None = None,
) -> dict[str, Any]:
    if heartbeat_problem is not None:
        return {"verdict": UNKNOWN, "reason": f"{why}, and the heartbeat cannot be read: {heartbeat_problem}"}
    readings = (parse_timestamp(op.get("updated_at")), parse_timestamp(heartbeat_at))
    times = [t for t in readings if t is not None]
    if not times:
        return {"verdict": UNKNOWN, "reason": f"{why}, and no status change or heartbeat time can be read"}
    last = max(times)
    age = int(now - last)
    result = {"last_activity_s": age}
    if age > max_age_s:
        return {
            **result, "verdict": STALE,
            "reason": f"{why}; no heartbeat or status change for {age} s (limit {max_age_s} s)",
        }
    return {**result, "verdict": RECENT, "reason": f"{why}; last heartbeat or status change {age} s ago"}


def assess(
    op: dict[str, Any],
    *,
    heartbeat_at: Any = None,
    heartbeat_problem: str | None = None,
    now: float,
    max_age_s: int = DEFAULT_MAX_AGE_S,
    host: str | None = None,
    probe: Probe = probe_process,
    start_time: StartTime = process_start_time,
) -> dict[str, Any]:
    """Judge an active operation's holder: ``live``, ``recent``, ``stale`` or ``unknown``.

    Only ``stale`` may be released. ``live`` means the holding process runs on this host; ``recent``
    means another host (or an older record) showed activity within ``max_age_s``.
    """
    local = host if host is not None else socket.gethostname()
    holder = op.get("holder")
    if not isinstance(holder, dict):
        return _age_verdict(
            op, heartbeat_at, now, max_age_s, "no holder details (older record)", heartbeat_problem
        )
    pid, rec_host = holder.get("pid"), holder.get("host")
    if not isinstance(rec_host, str) or rec_host != local:
        where = f"held on {rec_host}" if isinstance(rec_host, str) else "no holder host"
        return _age_verdict(op, heartbeat_at, now, max_age_s, f"{where}, not this host", heartbeat_problem)
    if not (is_strict_int(pid) and pid >= 1):
        return _age_verdict(op, heartbeat_at, now, max_age_s, "no holder process id", heartbeat_problem)
    state = probe(pid)
    if state == "gone":
        return {"verdict": STALE, "reason": f"process {pid} on {local} is gone"}
    if state != "exists":
        return {"verdict": UNKNOWN, "reason": f"cannot tell whether process {pid} on {local} runs"}
    recorded, current = holder.get("process_start"), start_time(pid)
    if not is_strict_int(recorded) or current is None:
        return {
            "verdict": UNKNOWN,
            "reason": f"a process {pid} runs on {local}, but its start time cannot be compared",
        }
    if abs(current - recorded) <= START_TOLERANCE_S:
        return {"verdict": LIVE, "reason": f"process {pid} on {local} still runs"}
    return {
        "verdict": STALE,
        "reason": f"process id {pid} on {local} now belongs to a process started at another time",
    }
