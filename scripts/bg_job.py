#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class JobMeta:
    job_id: str
    name: str
    created_at: str
    cwd: str
    command: str
    pid: int
    stdout_log: str
    stderr_log: str
    status: str


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_meta(job_dir: Path) -> dict:
    meta_path = job_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def cmd_start(args: argparse.Namespace) -> None:
    jobs_dir = Path(args.jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    safe_name = args.name.replace(" ", "_")
    job_id = f"{ts}_{safe_name}"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=False)

    stdout_log = job_dir / "stdout.log"
    stderr_log = job_dir / "stderr.log"
    command_sh = job_dir / "command.sh"

    command = args.cmd.strip()
    command_sh.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\n{command}\n", encoding="utf-8")
    command_sh.chmod(0o755)

    cwd = Path(args.workdir).resolve() if args.workdir else Path.cwd().resolve()
    env = os.environ.copy()
    for e in args.env:
        k, _, v = e.partition("=")
        if not k:
            raise ValueError(f"Invalid --env: {e}")
        env[k] = v

    with stdout_log.open("a", encoding="utf-8") as out_f, stderr_log.open(
        "a", encoding="utf-8"
    ) as err_f:
        proc = subprocess.Popen(
            ["/bin/bash", "-lc", command],
            cwd=str(cwd),
            stdout=out_f,
            stderr=err_f,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )

    meta = JobMeta(
        job_id=job_id,
        name=args.name,
        created_at=_utc_now(),
        cwd=str(cwd),
        command=command,
        pid=int(proc.pid),
        stdout_log=str(stdout_log),
        stderr_log=str(stderr_log),
        status="running",
    )
    _write_json(job_dir / "meta.json", asdict(meta))
    (job_dir / "pid").write_text(str(proc.pid), encoding="utf-8")

    latest = jobs_dir / "latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(job_dir.name)

    print(f"JOB_ID={job_id}")
    print(f"PID={proc.pid}")
    print(f"META={job_dir / 'meta.json'}")
    print(f"STDOUT={stdout_log}")
    print(f"STDERR={stderr_log}")


def cmd_status(args: argparse.Namespace) -> None:
    jobs_dir = Path(args.jobs_dir)
    if not jobs_dir.exists():
        print(f"jobs dir not found: {jobs_dir}")
        return

    if args.job_id:
        candidates = [jobs_dir / args.job_id]
    else:
        candidates = sorted([p for p in jobs_dir.iterdir() if p.is_dir() and p.name != "latest"])

    for job_dir in candidates:
        try:
            meta = _read_meta(job_dir)
        except FileNotFoundError:
            continue
        pid = int(meta["pid"])
        alive = _is_pid_alive(pid)
        status = "running" if alive else "exited"
        meta["status"] = status
        _write_json(job_dir / "meta.json", meta)
        print(
            f"{meta['job_id']} | {status:<7} | pid={pid:<8} | name={meta['name']} | "
            f"log={job_dir / 'stdout.log'}"
        )


def cmd_stop(args: argparse.Namespace) -> None:
    job_dir = Path(args.jobs_dir) / args.job_id
    meta = _read_meta(job_dir)
    pid = int(meta["pid"])
    if not _is_pid_alive(pid):
        meta["status"] = "exited"
        _write_json(job_dir / "meta.json", meta)
        print(f"{args.job_id}: already exited")
        return

    os.kill(pid, signal.SIGTERM)
    print(f"{args.job_id}: SIGTERM sent to pid={pid}")
    if args.force:
        os.kill(pid, signal.SIGKILL)
        print(f"{args.job_id}: SIGKILL sent to pid={pid}")


def cmd_show(args: argparse.Namespace) -> None:
    job_dir = Path(args.jobs_dir) / args.job_id
    meta = _read_meta(job_dir)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Background job manager for long training runs.")
    sub = p.add_subparsers(dest="subcmd", required=True)

    s = sub.add_parser("start", help="Start a detached background job")
    s.add_argument("--name", required=True, help="Human-readable job name")
    s.add_argument("--cmd", required=True, help="Shell command to execute")
    s.add_argument("--jobs-dir", default="runs/jobs", help="Job metadata directory")
    s.add_argument("--workdir", default="", help="Working directory")
    s.add_argument(
        "--env",
        action="append",
        default=[],
        help="Extra env var, e.g. --env CUDA_VISIBLE_DEVICES=0",
    )
    s.set_defaults(func=cmd_start)

    s = sub.add_parser("status", help="Check job status")
    s.add_argument("--job-id", default="", help="Specific job id (empty = all)")
    s.add_argument("--jobs-dir", default="runs/jobs", help="Job metadata directory")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("stop", help="Stop a running job")
    s.add_argument("--job-id", required=True, help="Job id")
    s.add_argument("--jobs-dir", default="runs/jobs", help="Job metadata directory")
    s.add_argument("--force", action="store_true", help="Also send SIGKILL")
    s.set_defaults(func=cmd_stop)

    s = sub.add_parser("show", help="Show full job metadata JSON")
    s.add_argument("--job-id", required=True, help="Job id")
    s.add_argument("--jobs-dir", default="runs/jobs", help="Job metadata directory")
    s.set_defaults(func=cmd_show)

    return p


def main() -> None:
    args = _parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
