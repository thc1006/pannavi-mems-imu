from __future__ import annotations

import json
from pathlib import Path

import yaml

from mems_ai_calibration.research_matrix import (
    MatrixOptions,
    ResearchMatrixLogger,
    build_research_matrix,
    materialize_matrix_configs,
    schedule_experiments,
)


def _base_cfg(path: Path) -> None:
    payload = {
        "seed": 0,
        "model_type": "lstm",
        "train": {
            "batch_size": 128,
            "epochs": 2,
            "physics_loss": "none",
            "physics_loss_weight": 0.0,
            "enable_ood_gate": False,
        },
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


def test_build_research_matrix_count_and_ids(tmp_path: Path) -> None:
    euroc_cfg = tmp_path / "euroc.yaml"
    tumvi_cfg = tmp_path / "tumvi.yaml"
    _base_cfg(euroc_cfg)
    _base_cfg(tumvi_cfg)

    opts = MatrixOptions(
        matrix_id="m1",
        datasets=["euroc", "tumvi"],
        seeds=[42, 123],
        model_types=["mlp", "lstm"],
        loss_fns=["mse", "huber"],
        room_sets={"tumvi": [["room1", "room2"], ["room3", "room4"]]},
        sequence_sets={"euroc": [["V1_02", "V1_03"], ["V2_01", "V2_02"]]},
        config_map={
            ("euroc", "mlp"): euroc_cfg,
            ("euroc", "lstm"): euroc_cfg,
            ("tumvi", "mlp"): tumvi_cfg,
            ("tumvi", "lstm"): tumvi_cfg,
        },
        outdir=tmp_path / "runs",
    )
    exps = build_research_matrix(opts)

    # PINN is only enabled for sequential backbones (lstm/tcn), not mlp.
    # euroc: 2 seeds * [(mlp: 2 losses * 1 physics * 2 ood * 2 seq_sets)=16
    #                   + (lstm: 2 losses * 2 physics * 2 ood * 2 seq_sets)=32] = 48
    # tumvi: same as euroc = 48
    assert len(exps) == 96
    assert len({e.exp_id for e in exps}) == 96
    assert all(e.dataset in {"euroc", "tumvi"} for e in exps)
    assert all(e.model_type in {"mlp", "lstm"} for e in exps)
    assert all(e.loss_fn in {"mse", "huber"} for e in exps)


def test_materialize_matrix_configs_overrides(tmp_path: Path) -> None:
    euroc_cfg = tmp_path / "euroc.yaml"
    tumvi_cfg = tmp_path / "tumvi.yaml"
    _base_cfg(euroc_cfg)
    _base_cfg(tumvi_cfg)

    opts = MatrixOptions(
        matrix_id="m2",
        datasets=["euroc"],
        seeds=[42],
        model_types=["lstm"],
        loss_fns=["huber"],
        sequence_sets={"euroc": [["V1_02", "V1_03"]]},
        config_map={
            ("euroc", "lstm"): euroc_cfg,
            ("tumvi", "lstm"): tumvi_cfg,
        },
        outdir=tmp_path / "runs",
    )
    exps = build_research_matrix(opts)
    materialize_matrix_configs(exps)

    pinn_ood = next(e for e in exps if e.physics_mode == "pinn" and e.ood_enabled)
    base_no_ood = next(e for e in exps if e.physics_mode == "none" and not e.ood_enabled)

    pinn_cfg = yaml.safe_load(Path(pinn_ood.config_path).read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load(Path(base_no_ood.config_path).read_text(encoding="utf-8"))

    assert pinn_cfg["seed"] == 42
    assert pinn_cfg["model_type"] == "lstm"
    assert pinn_cfg["train"]["loss_fn"] == "huber"
    assert pinn_cfg["train"]["physics_loss"] == "pinn"
    assert pinn_cfg["train"]["enable_ood_gate"] is True
    assert pinn_cfg["train"]["device"] == "cuda"
    assert pinn_cfg["train"]["num_workers"] == -1
    assert base_cfg["train"]["physics_loss"] == "none"
    assert base_cfg["train"]["enable_ood_gate"] is False


def test_command_includes_dataset_subset_flags(tmp_path: Path) -> None:
    euroc_cfg = tmp_path / "euroc.yaml"
    tumvi_cfg = tmp_path / "tumvi.yaml"
    _base_cfg(euroc_cfg)
    _base_cfg(tumvi_cfg)

    opts = MatrixOptions(
        matrix_id="m3",
        datasets=["euroc", "tumvi"],
        seeds=[7],
        model_types=["lstm"],
        loss_fns=["mse"],
        sequence_sets={"euroc": [["V1_02", "V1_03"]]},
        room_sets={"tumvi": [["room1", "room2"]]},
        config_map={
            ("euroc", "lstm"): euroc_cfg,
            ("tumvi", "lstm"): tumvi_cfg,
        },
        outdir=tmp_path / "runs",
    )
    exps = build_research_matrix(opts)
    e_euroc = next(e for e in exps if e.dataset == "euroc")
    e_tumvi = next(e for e in exps if e.dataset == "tumvi")

    assert "--sequences" in e_euroc.command
    assert "V1_02" in e_euroc.command
    assert "--rooms" in e_tumvi.command
    assert "room1" in e_tumvi.command


def test_research_matrix_logger_tracks_summary(tmp_path: Path) -> None:
    logger = ResearchMatrixLogger(tmp_path / "logs", matrix_id="mx")
    logger.log_matrix_start(total_experiments=3)
    logger.log_experiment_start("e1", {"dataset": "euroc"})
    logger.log_experiment_end("e1", status="success", returncode=0, report_path="a.json")
    logger.log_experiment_end(
        "e2",
        status="failed",
        returncode=1,
        report_path="",
        error_message="CUDA out of memory",
    )
    logger.log_matrix_end()

    events = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(events) >= 4
    parsed = [json.loads(line) for line in events]
    assert parsed[0]["event"] == "matrix_start"

    summary = json.loads((tmp_path / "logs" / "summary.json").read_text(encoding="utf-8"))
    assert summary["matrix_id"] == "mx"
    assert summary["counts"]["success"] == 1
    assert summary["counts"]["failed"] == 1
    assert "durations_sec" in summary
    assert summary["experiments"]["e2"]["error_message"] == "CUDA out of memory"


def test_schedule_experiments_pinn_first_priority(tmp_path: Path) -> None:
    euroc_cfg = tmp_path / "euroc.yaml"
    tumvi_cfg = tmp_path / "tumvi.yaml"
    _base_cfg(euroc_cfg)
    _base_cfg(tumvi_cfg)
    opts = MatrixOptions(
        matrix_id="m4",
        datasets=["euroc", "tumvi"],
        seeds=[42, 123, 3407],
        model_types=["lstm", "tcn", "mlp"],
        loss_fns=["mse", "huber"],
        sequence_sets={"euroc": [["V1_02", "V1_03", "V2_01", "V2_02", "V2_03"]]},
        room_sets={"tumvi": [["room1", "room2", "room3", "room4", "room5", "room6"]]},
        config_map={
            ("euroc", "mlp"): euroc_cfg,
            ("euroc", "lstm"): euroc_cfg,
            ("euroc", "tcn"): euroc_cfg,
            ("tumvi", "mlp"): tumvi_cfg,
            ("tumvi", "lstm"): tumvi_cfg,
            ("tumvi", "tcn"): tumvi_cfg,
        },
        outdir=tmp_path / "runs",
    )
    exps = build_research_matrix(opts)
    scheduled = schedule_experiments(exps, mode="pinn_first")

    first_24 = scheduled[:24]
    assert all(e.model_type == "lstm" and e.physics_mode == "pinn" for e in first_24)
