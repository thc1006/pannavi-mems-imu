#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from rich.console import Console

from mems_ai_calibration.matrix_reporting import (
    aggregate_matrix_report,
    write_matrix_report_artifacts,
)
from mems_ai_calibration.research_matrix import (
    MatrixOptions,
    ResearchMatrixLogger,
    build_research_matrix,
    materialize_matrix_configs,
    schedule_experiments,
)
from mems_ai_calibration.statistics import model_comparison_report

console = Console()


def _utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")


def _parse_csv_str(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _parse_csv_int(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _detect_hardware_profile() -> dict:
    cpu_count = int(os.cpu_count() or 8)
    gpu_name = "cpu"
    gpu_mem_gb = 0.0
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_mem_gb = float(props.total_memory) / float(1024**3)

    if gpu_mem_gb >= 23.0:
        per_model = {
            "mlp": {"batch_size": 16384, "min_batch_size": 1024, "compile_model": False},
            "lstm": {"batch_size": 3072, "min_batch_size": 256, "compile_model": True},
            # TCN+torch.compile has shown intermittent cudagraph instability on RTX3090.
            "tcn": {"batch_size": 2048, "min_batch_size": 128, "compile_model": False},
        }
    elif gpu_mem_gb >= 16:
        per_model = {
            "mlp": {"batch_size": 8192, "min_batch_size": 512, "compile_model": False},
            "lstm": {"batch_size": 2048, "min_batch_size": 192, "compile_model": True},
            "tcn": {"batch_size": 1024, "min_batch_size": 96, "compile_model": False},
        }
    else:
        per_model = {
            "mlp": {"batch_size": 4096, "min_batch_size": 256, "compile_model": False},
            "lstm": {"batch_size": 1024, "min_batch_size": 128, "compile_model": True},
            "tcn": {"batch_size": 512, "min_batch_size": 64, "compile_model": False},
        }
    workers = min(24, max(8, (cpu_count * 3) // 4))
    return {
        "cpu_count": cpu_count,
        "gpu_name": gpu_name,
        "gpu_mem_gb": round(gpu_mem_gb, 2),
        "num_workers": workers,
        "prefetch_factor": 12 if workers >= 16 else 8,
        "pin_memory": bool(torch.cuda.is_available()),
        "persistent_workers": True,
        "per_model": per_model,
    }


def _default_config_map() -> dict[tuple[str, str], Path]:
    return {
        ("euroc", "mlp"): Path("configs/euroc_mlp.yaml"),
        ("euroc", "lstm"): Path("configs/euroc_lstm_rtx3090_maxperf.yaml"),
        ("euroc", "tcn"): Path("configs/euroc_tcn.yaml"),
        ("tumvi", "mlp"): Path("configs/tumvi_mlp_gtsam.yaml"),
        ("tumvi", "lstm"): Path("configs/tumvi_lstm_gtsam_huber.yaml"),
        ("tumvi", "tcn"): Path("configs/tumvi_tcn_gtsam.yaml"),
    }


def _collect_metric_by_variant(manifest: dict, matrix_dir: Path) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = {}
    for exp in manifest.get("experiments", []):
        run_outdir = Path(exp["run_outdir"])
        report = run_outdir / "cv_report.json"
        if not report.exists():
            continue
        payload = json.loads(report.read_text(encoding="utf-8"))
        metric = float(payload["mean_final_error_deg"])
        variant = (
            f"{exp['dataset']}_{exp['model_type']}_{exp['loss_fn']}_"
            f"{exp['physics_mode']}_{'ood1' if exp['ood_enabled'] else 'ood0'}"
        )
        groups.setdefault(variant, []).append(metric)
    return groups


def _extract_error_snippet(stderr_text: str) -> str:
    lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Prefer traceback tail for actionable root cause.
    for ln in reversed(lines):
        if "error" in ln.lower() or "exception" in ln.lower():
            return ln[:500]
    return lines[-1][:500]


def _stability_downgrade_config(config_path: Path, stderr_text: str) -> bool:
    """Apply conservative runtime downgrades for retry on known unstable failures."""
    if not config_path.exists():
        return False
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return False
    train = raw.get("train", {})
    if not isinstance(train, dict):
        return False

    msg = (stderr_text or "").lower()
    changed = False

    # Known compile/cudagraph instability: force eager mode.
    if (
        "offset increment outside graph capture" in msg
        or "graph capture" in msg
        or "cudagraph" in msg
    ):
        if bool(train.get("compile_model", False)):
            train["compile_model"] = False
            changed = True
        if str(train.get("compile_mode", "")).strip():
            train["compile_mode"] = ""
            changed = True

    # OOM fallback: reduce pressure and data-loader aggressiveness.
    if "out of memory" in msg:
        bs = int(train.get("batch_size", 512))
        min_bs = max(1, int(train.get("min_batch_size", 64)))
        new_bs = max(min_bs, bs // 2)
        if new_bs < bs:
            train["batch_size"] = new_bs
            changed = True
        nw = int(train.get("num_workers", 0))
        if nw > 8:
            train["num_workers"] = max(8, nw // 2)
            changed = True
        pf = int(train.get("prefetch_factor", 2))
        if pf > 8:
            train["prefetch_factor"] = 8
            changed = True

    if not changed:
        return False

    raw["train"] = train
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Run rigorous multi-dataset research matrix.")
    ap.add_argument("--matrix-id", default="", help="Custom matrix id (default: UTC timestamp)")
    ap.add_argument("--datasets", default="euroc,tumvi", help="Comma-separated datasets")
    ap.add_argument("--models", default="mlp,lstm,tcn", help="Comma-separated model types")
    ap.add_argument("--loss-fns", default="mse,huber", help="Comma-separated loss functions")
    ap.add_argument(
        "--physics-modes",
        default="none,pinn",
        help="Comma-separated physics modes (none,pinn)",
    )
    ap.add_argument(
        "--schedule-mode",
        default="pinn_first",
        choices=["pinn_first", "as_is"],
        help="Experiment scheduling policy",
    )
    ap.add_argument("--seeds", default="42,123,3407", help="Comma-separated seeds")
    ap.add_argument(
        "--euroc-sequence-sets",
        default="V1_02|V1_03|V2_01|V2_02|V2_03",
        help="Semicolon-separated sequence groups; items split by |",
    )
    ap.add_argument(
        "--tumvi-room-sets",
        default="room1|room2|room3|room4|room5|room6",
        help="Semicolon-separated room groups; items split by |",
    )
    ap.add_argument("--runs-root", default="runs/research_matrix", help="Matrix output root")
    ap.add_argument(
        "--resume-skip-complete",
        action="store_true",
        help="Skip experiments that already have run_outdir/cv_report.json",
    )
    ap.add_argument(
        "--parallel-jobs",
        type=int,
        default=1,
        help="Max concurrent experiments (safe use: only for lightweight models).",
    )
    ap.add_argument(
        "--parallel-models",
        default="mlp",
        help="Comma-separated model types allowed to run in parallel.",
    )
    ap.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Automatic retries per experiment on known unstable/runtime failures.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Only generate matrix/configs; do not run",
    )
    args = ap.parse_args()

    matrix_id = args.matrix_id.strip() or f"mx_{_utc_stamp()}"
    datasets = _parse_csv_str(args.datasets)
    models = _parse_csv_str(args.models)
    loss_fns = _parse_csv_str(args.loss_fns)
    physics_modes = _parse_csv_str(args.physics_modes)
    seeds = _parse_csv_int(args.seeds)
    euroc_sequence_sets = [
        [item.strip() for item in block.split("|") if item.strip()]
        for block in args.euroc_sequence_sets.split(";")
        if block.strip()
    ]
    tumvi_room_sets = [
        [item.strip() for item in block.split("|") if item.strip()]
        for block in args.tumvi_room_sets.split(";")
        if block.strip()
    ]
    runs_root = Path(args.runs_root)
    matrix_dir = runs_root / matrix_id
    logs_dir = matrix_dir / "logs"
    hw = _detect_hardware_profile()

    opts = MatrixOptions(
        matrix_id=matrix_id,
        datasets=datasets,
        seeds=seeds,
        model_types=models,
        loss_fns=loss_fns,
        physics_modes=physics_modes,
        room_sets={"tumvi": tumvi_room_sets},
        sequence_sets={"euroc": euroc_sequence_sets},
        config_map=_default_config_map(),
        outdir=runs_root,
    )
    experiments = build_research_matrix(opts)
    experiments = schedule_experiments(experiments, mode=args.schedule_mode)
    parallel_jobs = max(1, int(args.parallel_jobs))
    parallel_models = set(_parse_csv_str(args.parallel_models))
    max_retries = max(0, int(args.max_retries))

    global_overrides = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "num_workers": int(hw["num_workers"]),
        "pin_memory": bool(hw["pin_memory"]),
        "prefetch_factor": int(hw["prefetch_factor"]),
        "persistent_workers": bool(hw["persistent_workers"]),
    }
    per_model_overrides = dict(hw["per_model"])
    materialize_matrix_configs(
        experiments,
        global_train_overrides=global_overrides,
        per_model_train_overrides=per_model_overrides,
    )

    logger = ResearchMatrixLogger(logs_dir, matrix_id=matrix_id)
    n_lstm_pinn = sum(1 for e in experiments if e.model_type == "lstm" and e.physics_mode == "pinn")
    logger.log_matrix_start(
        total_experiments=len(experiments),
        metadata={
            "schedule_mode": args.schedule_mode,
            "lstm_pinn_priority_count": n_lstm_pinn,
            "hardware_profile": hw,
        },
    )

    manifest = {
        "matrix_id": matrix_id,
        "datasets": datasets,
        "models": models,
        "loss_fns": loss_fns,
        "physics_modes": physics_modes,
        "seeds": seeds,
        "euroc_sequence_sets": euroc_sequence_sets,
        "tumvi_room_sets": tumvi_room_sets,
        "n_experiments": len(experiments),
        "schedule_mode": args.schedule_mode,
        "lstm_pinn_priority_count": n_lstm_pinn,
        "hardware_profile": hw,
        "experiments": [
            {
                "exp_id": e.exp_id,
                "dataset": e.dataset,
                "model_type": e.model_type,
                "loss_fn": e.loss_fn,
                "seed": e.seed,
                "physics_mode": e.physics_mode,
                "ood_enabled": e.ood_enabled,
                "room_subset": e.room_subset,
                "sequence_subset": e.sequence_subset,
                "config_path": str(e.config_path),
                "run_outdir": str(e.run_outdir),
                "command": e.command,
            }
            for e in experiments
        ],
    }
    (matrix_dir / "matrix_manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (matrix_dir / "matrix_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.dry_run:
        console.print(f"[yellow]Dry run complete[/yellow]: {len(experiments)} experiments")
        logger.log_matrix_end()
        return

    def _run_experiment(exp):
        exp.run_outdir.mkdir(parents=True, exist_ok=True)
        report_path = exp.run_outdir / "cv_report.json"
        stdout_path = exp.run_outdir / "stdout.log"
        stderr_path = exp.run_outdir / "stderr.log"
        result = None
        attempts = 0
        # Hard guard: TCN compile path is unstable in this workstation profile.
        if exp.model_type == "tcn":
            _stability_downgrade_config(exp.config_path, "force disable cudagraph for tcn")
        try:
            for attempt in range(max_retries + 1):
                attempts = attempt + 1
                exp_env = os.environ.copy()
                # Force-disable cudagraph capture to avoid known unstable compile paths.
                exp_env["TORCHINDUCTOR_CUDAGRAPHS"] = "0"
                # Stream output to files directly so logs survive crashes.
                with open(stdout_path, "w", encoding="utf-8") as fout, \
                     open(stderr_path, "w", encoding="utf-8") as ferr:
                    result = subprocess.run(
                        exp.command,
                        stdout=fout,
                        stderr=ferr,
                        text=True,
                        env=exp_env,
                    )
                status = "success" if (result.returncode == 0 and report_path.exists()) else "failed"
                if status == "success":
                    break
                if attempt >= max_retries:
                    break
                stderr_text = stderr_path.read_text(encoding="utf-8") if stderr_path.exists() else ""
                if not _stability_downgrade_config(exp.config_path, stderr_text):
                    break

            assert result is not None
            stderr_text = stderr_path.read_text(encoding="utf-8") if stderr_path.exists() else ""
            status = "success" if (result.returncode == 0 and report_path.exists()) else "failed"
            return {
                "exp_id": exp.exp_id,
                "status": status,
                "returncode": int(result.returncode),
                "report_path": str(report_path) if report_path.exists() else "",
                "stderr": stderr_text,
                "attempts": attempts,
            }
        except Exception as exc:
            stderr_text = stderr_path.read_text(encoding="utf-8") if stderr_path.exists() else ""
            return {
                "exp_id": exp.exp_id,
                "status": "failed",
                "returncode": -1,
                "report_path": "",
                "stderr": f"_run_experiment exception: {exc}\n{stderr_text}",
                "attempts": attempts,
            }

    def _log_start(exp, idx):
        meta = {
            "index": idx,
            "dataset": exp.dataset,
            "model_type": exp.model_type,
            "loss_fn": exp.loss_fn,
            "seed": exp.seed,
            "physics_mode": exp.physics_mode,
            "ood_enabled": exp.ood_enabled,
            "room_subset": exp.room_subset,
            "sequence_subset": exp.sequence_subset,
            "config_path": str(exp.config_path),
            "run_outdir": str(exp.run_outdir),
            "parallel_jobs": parallel_jobs,
            "max_retries": max_retries,
        }
        logger.log_experiment_start(exp.exp_id, meta)
        console.print(
            f"[cyan][{idx}/{len(experiments)}][/cyan] {exp.exp_id} "
            f"(dataset={exp.dataset}, model={exp.model_type}, loss={exp.loss_fn}, "
            f"seed={exp.seed}, physics={exp.physics_mode}, ood={exp.ood_enabled})"
        )

    def _log_skip(exp, idx):
        report_path = exp.run_outdir / "cv_report.json"
        meta = {
            "index": idx,
            "dataset": exp.dataset,
            "model_type": exp.model_type,
            "loss_fn": exp.loss_fn,
            "seed": exp.seed,
            "physics_mode": exp.physics_mode,
            "ood_enabled": exp.ood_enabled,
            "room_subset": exp.room_subset,
            "sequence_subset": exp.sequence_subset,
            "config_path": str(exp.config_path),
            "run_outdir": str(exp.run_outdir),
            "resume_skip_complete": True,
        }
        logger.log_experiment_start(exp.exp_id, meta)
        logger.log_experiment_end(
            exp.exp_id,
            status="success",
            returncode=0,
            report_path=str(report_path),
            error_message="",
        )
        console.print(f"[green]SKIP[/green] {exp.exp_id} (existing report)")

    def _finish_future(fut: Future):
        try:
            payload = fut.result()
        except Exception as exc:
            # Worker thread raised an unhandled exception — log as crash.
            console.print(f"[red]CRASH[/red] future raised: {exc}")
            logger.log_experiment_end(
                exp_id="unknown",
                status="failed",
                returncode=-1,
                report_path="",
                error_message=f"future.result() exception: {exc}",
            )
            return
        status = payload["status"]
        logger.log_experiment_end(
            payload["exp_id"],
            status=status,
            returncode=payload["returncode"],
            report_path=payload["report_path"],
            error_message=_extract_error_snippet(payload["stderr"]) if status == "failed" else "",
        )
        if status == "failed":
            console.print(f"[red]FAILED[/red] {payload['exp_id']} (rc={payload['returncode']})")
        else:
            console.print(f"[green]OK[/green] {payload['exp_id']}")

    try:
        running: dict[Future, str] = {}
        with ThreadPoolExecutor(max_workers=parallel_jobs) as pool:
            for idx, exp in enumerate(experiments, start=1):
                report_path = exp.run_outdir / "cv_report.json"
                if args.resume_skip_complete and report_path.exists():
                    _log_skip(exp, idx)
                    continue

                can_parallel = parallel_jobs > 1 and exp.model_type in parallel_models
                if not can_parallel:
                    while running:
                        done, _ = wait(set(running.keys()), return_when=FIRST_COMPLETED)
                        for fut in done:
                            running.pop(fut, None)
                            _finish_future(fut)
                    _log_start(exp, idx)
                    fut = pool.submit(_run_experiment, exp)
                    _finish_future(fut)
                    continue

                while len(running) >= parallel_jobs:
                    done, _ = wait(set(running.keys()), return_when=FIRST_COMPLETED)
                    for fut in done:
                        running.pop(fut, None)
                        _finish_future(fut)

                _log_start(exp, idx)
                fut = pool.submit(_run_experiment, exp)
                running[fut] = exp.exp_id

            while running:
                done, _ = wait(set(running.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    running.pop(fut, None)
                    _finish_future(fut)

        grouped = _collect_metric_by_variant(manifest, matrix_dir)
        if len(grouped) >= 2:
            try:
                stats = model_comparison_report(grouped, metric_name="mean_final_error_deg")
                (matrix_dir / "matrix_stats.json").write_text(
                    json.dumps(stats, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception as exc:  # pragma: no cover - defensive reporting guard
                console.print(f"[yellow]WARN[/yellow] matrix_stats generation skipped: {exc}")

        try:
            full_report = aggregate_matrix_report(manifest, matrix_dir)
            write_matrix_report_artifacts(full_report, matrix_dir)
        except Exception as exc:  # pragma: no cover - defensive reporting guard
            console.print(f"[yellow]WARN[/yellow] matrix report generation skipped: {exc}")

        console.print(f"[bold green]Matrix complete[/bold green]: {matrix_dir}")
    finally:
        logger.log_matrix_end()


if __name__ == "__main__":
    main()
