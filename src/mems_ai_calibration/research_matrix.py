from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


@dataclass
class MatrixOptions:
    matrix_id: str
    datasets: list[str]
    seeds: list[int]
    model_types: list[str]
    loss_fns: list[str]
    config_map: dict[tuple[str, str], Path]
    outdir: Path
    physics_modes: list[str] | None = None
    room_sets: dict[str, list[list[str]]] | None = None
    sequence_sets: dict[str, list[list[str]]] | None = None


@dataclass
class MatrixExperiment:
    exp_id: str
    matrix_id: str
    dataset: str
    model_type: str
    loss_fn: str
    seed: int
    physics_mode: str  # "none" | "pinn"
    ood_enabled: bool
    room_subset: list[str] | None
    sequence_subset: list[str] | None
    base_config_path: Path
    config_path: Path
    run_outdir: Path
    script_path: Path

    @property
    def command(self) -> list[str]:
        cmd = [
            sys.executable,
            str(self.script_path),
            "--config",
            str(self.config_path),
            "--data-dir",
            "data",
            "--outdir",
            str(self.run_outdir),
        ]
        if self.dataset == "euroc" and self.sequence_subset:
            cmd.extend(["--sequences", *self.sequence_subset])
        if self.dataset == "tumvi" and self.room_subset:
            cmd.extend(["--rooms", *self.room_subset])
        return cmd


def schedule_experiments(
    experiments: list[MatrixExperiment],
    *,
    mode: str = "pinn_first",
) -> list[MatrixExperiment]:
    """Schedule matrix experiments with research-priority ordering."""
    if mode == "as_is":
        return list(experiments)
    if mode != "pinn_first":
        raise ValueError(f"Unsupported schedule mode: {mode}")

    # Priority block: LSTM+PINN first (all seeds/loss/ood/subsets),
    # then remaining experiments in deterministic order.
    def _key(e: MatrixExperiment) -> tuple[int, int, str, str, int, str]:
        top_priority = 0 if (e.model_type == "lstm" and e.physics_mode == "pinn") else 1
        model_rank = {"lstm": 0, "tcn": 1, "mlp": 2}.get(e.model_type, 9)
        return (
            top_priority,
            model_rank,
            e.dataset,
            e.loss_fn,
            int(e.seed),
            e.exp_id,
        )

    return sorted(experiments, key=_key)


def _dataset_script(dataset: str) -> Path:
    if dataset == "euroc":
        return Path("scripts/cross_validate_euroc.py")
    if dataset == "tumvi":
        return Path("scripts/cross_validate_tumvi.py")
    raise ValueError(f"Unsupported dataset: {dataset}")


def _subset_tag(items: list[str] | None, default: str) -> str:
    if not items:
        return default
    return "-".join(items)


def build_research_matrix(opts: MatrixOptions) -> list[MatrixExperiment]:
    exps: list[MatrixExperiment] = []
    room_sets = opts.room_sets or {}
    sequence_sets = opts.sequence_sets or {}
    physics_modes = opts.physics_modes or ["none", "pinn"]
    for pm in physics_modes:
        if pm not in {"none", "pinn"}:
            raise ValueError(f"Unsupported physics mode: {pm}")
    for dataset in opts.datasets:
        script = _dataset_script(dataset)
        if dataset == "euroc":
            subsets = sequence_sets.get(dataset, [None])
        elif dataset == "tumvi":
            subsets = room_sets.get(dataset, [None])
        else:
            subsets = [None]

        for model_type in opts.model_types:
            cfg_key = (dataset, model_type)
            if cfg_key not in opts.config_map:
                raise ValueError(f"Missing config map for dataset/model: {cfg_key}")
            base_cfg = Path(opts.config_map[cfg_key])
            if not base_cfg.exists():
                raise FileNotFoundError(f"Base config does not exist: {base_cfg}")

            for seed in opts.seeds:
                for loss_fn in opts.loss_fns:
                    for physics_mode in physics_modes:
                        # PINN currently targets sequential backbones only.
                        if model_type == "mlp" and physics_mode == "pinn":
                            continue
                        for ood_enabled in (False, True):
                            for subset in subsets:
                                if dataset == "euroc":
                                    sequence_subset = subset
                                    room_subset = None
                                    subset_key = _subset_tag(sequence_subset, "allseq")
                                elif dataset == "tumvi":
                                    room_subset = subset
                                    sequence_subset = None
                                    subset_key = _subset_tag(room_subset, "allrooms")
                                else:
                                    room_subset = None
                                    sequence_subset = None
                                    subset_key = "all"

                                exp_id = (
                                    f"{opts.matrix_id}_{dataset}_{model_type}_{loss_fn}_seed{seed}_"
                                    f"{'pinn' if physics_mode == 'pinn' else 'base'}_"
                                    f"{'ood1' if ood_enabled else 'ood0'}_"
                                    f"{subset_key}"
                                )
                                config_path = (
                                    opts.outdir
                                    / "matrix_configs"
                                    / opts.matrix_id
                                    / f"{exp_id}.yaml"
                                )
                                run_outdir = opts.outdir / opts.matrix_id / exp_id
                                exps.append(
                                    MatrixExperiment(
                                        exp_id=exp_id,
                                        matrix_id=opts.matrix_id,
                                        dataset=dataset,
                                        model_type=model_type,
                                        loss_fn=loss_fn,
                                        seed=seed,
                                        physics_mode=physics_mode,
                                        ood_enabled=ood_enabled,
                                        room_subset=room_subset,
                                        sequence_subset=sequence_subset,
                                        base_config_path=base_cfg,
                                        config_path=config_path,
                                        run_outdir=run_outdir,
                                        script_path=script,
                                    )
                                )
    return exps


def _deep_update(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def materialize_matrix_configs(
    experiments: list[MatrixExperiment],
    *,
    global_train_overrides: dict[str, Any] | None = None,
    per_model_train_overrides: dict[str, dict[str, Any]] | None = None,
) -> None:
    for exp in experiments:
        raw = yaml.safe_load(exp.base_config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Config must be a dict: {exp.base_config_path}")

        train = raw.get("train", {})
        if not isinstance(train, dict):
            train = {}

        physics_weight = float(train.get("physics_loss_weight", 0.1))
        pinn_smooth_weight = float(train.get("pinn_smooth_weight", 0.01))
        if exp.physics_mode == "none":
            physics_weight = 0.0
            pinn_smooth_weight = 0.0

        perf_patch: dict[str, Any] = {
            "device": "cuda",
            "num_workers": -1,
            "pin_memory": True,
            "prefetch_factor": 8,
            "persistent_workers": True,
            "use_tf32": True,
            "matmul_precision": "high",
            "cudnn_benchmark": True,
            "use_amp": True,
            "oom_retry": True,
            "compile_mode": "reduce-overhead",
            "log_every_n_batches": 20,
            "enable_tensorboard": True,
            # Keep OOD MC-dropout stages on a stable batch regime.
            "ood_calibration_batch_size": 512,
            "ood_inference_batch_size": 512,
        }
        if exp.model_type == "mlp":
            target_bs = 8192
            batch_size = max(int(train.get("batch_size", target_bs)), target_bs)
            min_bs = min(int(train.get("min_batch_size", 256)), batch_size)
            perf_patch.update(
                {
                    "batch_size": batch_size,
                    "min_batch_size": min_bs,
                    "compile_model": False,
                }
            )
        elif exp.model_type == "lstm":
            target_bs = 2048
            batch_size = max(int(train.get("batch_size", target_bs)), target_bs)
            min_bs = min(int(train.get("min_batch_size", 128)), batch_size)
            perf_patch.update(
                {
                    "batch_size": batch_size,
                    "min_batch_size": min_bs,
                    "compile_model": True,
                }
            )
        else:
            target_bs = 1024
            batch_size = max(int(train.get("batch_size", target_bs)), target_bs)
            min_bs = min(int(train.get("min_batch_size", 64)), batch_size)
            perf_patch.update(
                {
                    "batch_size": batch_size,
                    "min_batch_size": min_bs,
                    "compile_model": True,
                }
            )

        patch = {
            "seed": int(exp.seed),
            "model_type": exp.model_type,
            "train": {
                "loss_fn": exp.loss_fn,
                "physics_loss": exp.physics_mode,
                "physics_loss_weight": physics_weight,
                "pinn_smooth_weight": pinn_smooth_weight,
                "enable_ood_gate": bool(exp.ood_enabled),
                "enable_low_drift_fallback": bool(exp.ood_enabled),
                "temporal_split": True,
                **perf_patch,
            },
        }
        if global_train_overrides:
            patch["train"] = _deep_update(patch["train"], global_train_overrides)
        if per_model_train_overrides:
            model_patch = per_model_train_overrides.get(exp.model_type)
            if model_patch:
                patch["train"] = _deep_update(patch["train"], model_patch)
        merged = _deep_update(raw, patch)
        exp.config_path.parent.mkdir(parents=True, exist_ok=True)
        exp.config_path.write_text(
            yaml.safe_dump(merged, sort_keys=False),
            encoding="utf-8",
        )


class ResearchMatrixLogger:
    def __init__(self, log_dir: Path, matrix_id: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.matrix_id = matrix_id
        self.events_path = self.log_dir / "events.jsonl"
        self.summary_path = self.log_dir / "summary.json"
        self._summary: dict[str, Any] = {
            "matrix_id": matrix_id,
            "started_at": _utc_now(),
            "ended_at": "",
            "counts": {"success": 0, "failed": 0},
            "durations_sec": {"mean": 0.0, "max": 0.0, "sum": 0.0},
            "experiments": {},
        }
        self._started_epoch: dict[str, float] = {}

    def _log_event(self, event: str, payload: dict[str, Any]) -> None:
        record = {"ts": _utc_now(), "event": event, **payload}
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _save_summary(self) -> None:
        self.summary_path.write_text(
            json.dumps(self._summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def log_matrix_start(
        self,
        total_experiments: int,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._summary["total_experiments"] = int(total_experiments)
        if metadata:
            self._summary["metadata"] = metadata
        payload = {"matrix_id": self.matrix_id, "total_experiments": total_experiments}
        if metadata:
            payload["metadata"] = metadata
        self._log_event(
            "matrix_start",
            payload,
        )
        self._save_summary()

    def log_experiment_start(self, exp_id: str, meta: dict[str, Any]) -> None:
        started = datetime.now(UTC).timestamp()
        self._started_epoch[exp_id] = started
        self._summary["experiments"][exp_id] = {"status": "running", **meta}
        self._log_event("experiment_start", {"exp_id": exp_id, **meta})
        self._save_summary()

    def log_experiment_end(
        self,
        exp_id: str,
        *,
        status: str,
        returncode: int,
        report_path: str,
        error_message: str = "",
    ) -> None:
        if status not in {"success", "failed"}:
            raise ValueError(f"Unsupported status: {status}")
        self._summary["counts"][status] += 1
        ended = datetime.now(UTC).timestamp()
        started = self._started_epoch.pop(exp_id, ended)
        duration_sec = max(0.0, ended - started)
        cur = self._summary["experiments"].get(exp_id, {})
        cur.update(
            {
                "status": status,
                "returncode": int(returncode),
                "report_path": report_path,
                "duration_sec": duration_sec,
                "error_message": error_message,
                "ended_at": _utc_now(),
            }
        )
        self._summary["experiments"][exp_id] = cur
        self._log_event(
            "experiment_end",
            {
                "exp_id": exp_id,
                "status": status,
                "returncode": int(returncode),
                "report_path": report_path,
                "duration_sec": duration_sec,
                "error_message": error_message,
            },
        )
        durations = [
            float(v.get("duration_sec", 0.0))
            for v in self._summary["experiments"].values()
            if v.get("status") in {"success", "failed"}
        ]
        if durations:
            self._summary["durations_sec"] = {
                "mean": float(sum(durations) / len(durations)),
                "max": float(max(durations)),
                "sum": float(sum(durations)),
            }
        self._save_summary()

    def log_matrix_end(self) -> None:
        self._summary["ended_at"] = _utc_now()
        self._log_event("matrix_end", {"matrix_id": self.matrix_id})
        self._save_summary()
