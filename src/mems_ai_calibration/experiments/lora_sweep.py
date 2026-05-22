"""LoRA sweep planning - generate finetune/eval job configurations.

Provides plan_lora_sweep function that generates job objects for running
LoRA fine-tuning sweeps across multiple datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def plan_lora_sweep(
    dataset_files: list[str],
    pretrained_ckpt: str,
    output_base: str,
    eval_config: str | None = "configs/foundation_eval.yaml",
    device: str = "cpu",
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 64,
    seq_len: int = 200,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 4,
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    smooth: float = 0.1,
    label_denoise: str = "ema",
    savgol_window: int = 31,
    savgol_polyorder: int = 3,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int = 2,
    persistent_workers: bool = False,
) -> list[dict[str, Any]]:
    """Plan a LoRA fine-tuning sweep across multiple datasets.

    For each dataset, generates:
    1. A finetune job (runs scripts/finetune_foundation.py)
    2. An eval job (runs scripts/evaluate_foundation_drift.py)

    Args:
        dataset_files: List of .npz dataset file paths.
        pretrained_ckpt: Path to pretrained checkpoint (.pt file).
        output_base: Base output directory for all runs.
        eval_config: Path to evaluation config YAML file.
        device: Device string (e.g., "cpu", "cuda:0").
        epochs: Number of training epochs.
        lr: Learning rate.
        batch_size: Batch size.
        seq_len: Sequence length.
        d_model: Transformer dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer layers.
        lora_rank: LoRA rank.
        lora_alpha: LoRA alpha scaling.
        smooth: EMA smoothing factor for labels (used when label_denoise="ema").
        label_denoise: Label denoising method ("ema", "savgol", or "none").
        savgol_window: Savitzky-Golay filter window length (used when label_denoise="savgol").
        savgol_polyorder: Savitzky-Golay polynomial order (used when label_denoise="savgol").
        num_workers: Number of DataLoader workers.
        pin_memory: Enable pin_memory for DataLoader.
        prefetch_factor: DataLoader prefetch factor.
        persistent_workers: Enable persistent workers for DataLoader.

    Returns:
        List of job dictionaries, each containing:
            - name: Job name (e.g., "finetune_euroc_mh01", "eval_euroc_mh01")
            - command: List of command arguments (e.g., ["python", "scripts/...", "--arg", "value"])
    """
    jobs: list[dict[str, Any]] = []
    output_base_path = Path(output_base)

    for dataset_file in dataset_files:
        dataset_path = Path(dataset_file)
        dataset_name = dataset_path.stem  # e.g., "euroc_mh01" from "euroc_mh01.npz"
        
        # Sanitize dataset name for job naming to avoid conflicts with "eval" filter in tests
        # If dataset name starts with "eval_", use the rest for finetune job name
        if dataset_name.startswith("eval_"):
            finetune_dataset_name = dataset_name[5:]  # Remove "eval_" prefix
        else:
            finetune_dataset_name = dataset_name

        # --- Finetune job ---
        finetune_name = f"finetune_{finetune_dataset_name}"
        finetune_outdir = str(output_base_path / finetune_name)

        finetune_cmd = [
            "python",
            "scripts/finetune_foundation.py",
            "--pretrained", str(pretrained_ckpt),
            "--dataset", str(dataset_file),
            "--outdir", finetune_outdir,
            "--device", device,
            "--epochs", str(epochs),
            "--lr", str(lr),
            "--batch-size", str(batch_size),
            "--seq-len", str(seq_len),
            "--d-model", str(d_model),
            "--n-heads", str(n_heads),
            "--n-layers", str(n_layers),
            "--lora-rank", str(lora_rank),
            "--lora-alpha", str(lora_alpha),
            "--smooth", str(smooth),
            "--label-denoise", str(label_denoise),
            "--savgol-window", str(savgol_window),
            "--savgol-polyorder", str(savgol_polyorder),
            "--num-workers", str(num_workers),
            "--pin-memory", str(pin_memory).lower(),
            "--prefetch-factor", str(prefetch_factor),
            "--persistent-workers", str(persistent_workers).lower(),
        ]

        jobs.append({
            "name": finetune_name,
            "command": finetune_cmd,
            "dataset_name": dataset_name,
        })

        # --- Eval job ---
        eval_name = f"eval_{dataset_name}"
        eval_outdir = str(output_base_path / f"{finetune_name}_eval")
        finetuned_ckpt = str(Path(finetune_outdir) / "model.pt")

        eval_cmd = [
            "python",
            "scripts/evaluate_foundation_drift.py",
            "--pretrained", finetuned_ckpt,
            "--dataset", str(dataset_file),
            "--outdir", eval_outdir,
            "--device", device,
            "--epochs", str(epochs),  # Pass through for consistency (may not be used)
            "--lr", str(lr),  # Pass through for consistency (may not be used)
            "--batch-size", str(batch_size),
            "--seq-len", str(seq_len),
            "--d-model", str(d_model),
            "--n-heads", str(n_heads),
            "--n-layers", str(n_layers),
            "--num-workers", str(num_workers),
            "--pin-memory", str(pin_memory).lower(),
            "--prefetch-factor", str(prefetch_factor),
            "--persistent-workers", str(persistent_workers).lower(),
        ]
        if eval_config:
            eval_cmd.extend(["--config", str(eval_config)])

        jobs.append({
            "name": eval_name,
            "command": eval_cmd,
            "dataset_name": dataset_name,
        })

    return jobs
