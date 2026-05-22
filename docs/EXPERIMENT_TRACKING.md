# Lightweight Experiment Tracking System

> **Design Date**: 2026-02-08
> **Status**: Design Phase (not yet implemented)
> **Target Release**: Phase 3 (Foundation Model) evaluation pipeline

---

## Overview

This document specifies a **zero-dependency** experiment tracking system designed for the MEMS AI calibration project. The system:

- **Leverages existing `manifest.json`** structure (already present in every run directory)
- **Uses only stdlib + existing project dependencies** (no MLflow, Weights & Biases, or external databases)
- **Stores data in Git-friendly JSON** for version control and reproducibility
- **Provides query/analysis capabilities** for model comparison and hyperparameter ablation
- **Integrates with existing `make` workflow** without disruption

---

## Recent Findings (2026-02-12)

### Pretrain vs Random (4 datasets, 4 strategies)
- EuRoC datasets show clear pretrained advantage (higher improvement, lower val MSE).
- TUM-VI room2 shows an inversion: random_full > pretrained_full, indicating instability under noisy labels.
- Cross-dataset variability remains high on TUM-VI, so defaults should be gated on room1 vs room2-6 stability checks.

### Interpretation
- Pattern consistent with negative transfer when source/target domains mismatch or label noise dominates.
- LoRA can match full fine-tuning but depends on domain similarity and noise level.

### Sources (for tracking)
- Negative transfer survey: https://arxiv.org/abs/2009.00909
- Noisy-label robustness (bootstrapping/mixup): https://arxiv.org/abs/1904.11238
- LoRA: https://arxiv.org/abs/2106.09685

---

## Motivation

### Current State (as of 2026-02-08)

The project has 29 experiment directories with diverse structures:
```
runs/
  demo/                           # Single canonical run
  20260206_1501_mlp_synthetic/    # Timestamped experiments
  euroc_V2_01_lstm/               # Dataset-specific runs
  lstm_v2_euroc_V1_02/            # Model-variant runs
  exp_huber_tumvi/                # Ablation suites
    mlp_mse/
    mlp_huber00010/
    ...
  robustness_sweep/               # Parameter sweeps
    noise0.0100_drift0.00010_temp10.0to50.0/
    ...
```

Each directory contains `manifest.json` with identical schema:
```json
{
  "run_id": "...",
  "created_at": "ISO8601",
  "git_sha": "...",
  "seed": 42,
  "config": {...},
  "results": {...}
}
```

### Problems Solved by This Design

1. **No single source of truth**: Hard to find "best MLP on EuRoC" or "all LSTM v2 runs"
2. **Manual filtering**: Users `ls | grep` and read JSON files individually
3. **No statistical comparison**: Can't easily run paired t-tests across models
4. **Obsolete experiments not flagged**: `runs/demo_lstm/` is stale but not marked
5. **No query CLI**: No `--best-improvement` or `--compare-architectures` commands

### Why Not External Tools?

- **MLflow**: Requires server, opinionated directory structure, not Git-friendly
- **W&B**: Cloud-dependent, breaks offline workflows, external account needed
- **Kubeflow/Sacred**: Overkill for single-machine research
- **Custom Python tools without JSON**: Binary pickle files, harder to version control

---

## Architecture

### 1. Directory Structure

```
runs/
├── .registry/                        # NEW: Central tracking directory (GitIgnored)
│   ├── experiments.json              # Central registry (JSON, Git-tracked)
│   ├── indices.json                  # Cached indices for fast queries
│   ├── migration.log                 # Audit log of registry rebuilds
│   └── config.json                   # Schema version + settings
│
├── demo/                             # Canonical MVP run (existing)
│   └── manifest.json                 # Existing format (no changes)
│
├── 20260206_1501_mlp_synthetic/     # Timestamped experiments (existing)
│   └── manifest.json
│
├── euroc_V2_01_lstm/                # Dataset-specific runs (existing)
│   └── manifest.json
│
└── exp_huber_tumvi/                 # Ablation experiments (existing)
    ├── mlp_mse/
    │   └── manifest.json
    ├── mlp_huber00010/
    │   └── manifest.json
    └── mlp_huber00050/
        └── manifest.json
```

**Rationale**:
- `runs/.registry/` hidden from Git (if needed); experiment dirs remain version-controlled
- No changes to existing `manifest.json` or directory layout
- Backward compatible: old experiments auto-discovered via directory scan
- Alternative: store `runs/experiments.json` at root level (simpler, Git-tracked)

### 2. Core Schema: experiments.json

**Location**: `runs/.registry/experiments.json` (or `runs/experiments.json`)

```json
{
  "schema_version": "1.0",
  "last_updated": "2026-02-08T12:34:56Z",
  "scan_count": 47,
  "total_experiments": 29,
  "experiments": [
    {
      "id": "demo",
      "run_dir": "runs/demo",
      "timestamp": "2026-02-08T07:59:25.771315+00:00",
      "git_sha": "b19feb9",
      "git_dirty": true,

      "metadata": {
        "model": "mlp",
        "dataset": "synthetic",
        "seed": 123,
        "hardware": "NVIDIA GB10"
      },

      "config_snapshot": {
        "mlp_hidden": [64, 64],
        "train_epochs": 8,
        "train_optimizer": "adam",
        "train_lr": 0.001,
        "loss_fn": "mse",
        "temporal_split": false
      },

      "results": {
        "improvement_pct": 84.43460744102458,
        "corrected_final_deg": 2.6832693525624363,
        "baseline_final_deg": 17.23868731479691,
        "best_val_mse": 0.0002742633747402579,
        "train_size": 9582.0,
        "val_size": 2395.0
      },

      "tags": ["baseline", "mvp", "canonical"],
      "notes": "Synthetic data validation run",
      "status": "active"
    },

    {
      "id": "lstm_v2_tumvi_room1_gtsam",
      "run_dir": "runs/lstm_v2_tumvi_room1_gtsam",
      "timestamp": "2026-02-07T00:37:15.066981+00:00",
      "git_sha": "d432149",
      "git_dirty": false,

      "metadata": {
        "model": "lstm",
        "variant": "v2",
        "dataset": "tumvi_room1",
        "eval_method": "gtsam",
        "seed": 42,
        "hardware": "NVIDIA GB10"
      },

      "config_snapshot": {
        "model_type": "lstm",
        "seq_len": 200,
        "lstm_hidden": 64,
        "lstm_layers": 2,
        "lstm_use_layer_norm": true,
        "lstm_use_residual": true,
        "lstm_pooling": "attention",
        "train_epochs": 200,
        "train_optimizer": "adamw",
        "train_weight_decay": 0.0001,
        "train_gradient_clip": 1.0,
        "train_use_scheduler": true,
        "early_stopping_patience": 15,
        "loss_fn": "mse",
        "temporal_split": true
      },

      "results": {
        "improvement_pct": -17.258771089125226,
        "corrected_final_deg": 4.8574850687458,
        "baseline_final_deg": 4.142534518849559,
        "best_val_mse": 1.4861100685886248e-05,
        "train_size": 22295.0,
        "val_size": 5573.0
      },

      "tags": ["lstm-v2", "overfit", "noisy-labels"],
      "notes": "LSTM v2 overfits on TUM-VI noisy labels; use Huber loss instead",
      "status": "active"
    },

    {
      "id": "exp_huber_tumvi:mlp_huber00010",
      "run_dir": "runs/exp_huber_tumvi/mlp_huber00010",
      "timestamp": "2026-02-08T10:15:00Z",
      "git_sha": "abc1234",
      "git_dirty": false,

      "metadata": {
        "model": "mlp",
        "dataset": "tumvi_room1",
        "eval_method": "gtsam",
        "experiment_group": "huber_ablation",
        "experiment_variant": "delta_0.001",
        "seed": 42,
        "hardware": "NVIDIA GB10"
      },

      "config_snapshot": {
        "mlp_hidden": [64, 64],
        "train_epochs": 150,
        "train_optimizer": "adamw",
        "train_lr": 0.001,
        "loss_fn": "huber",
        "huber_delta": 0.001,
        "temporal_split": true
      },

      "results": {
        "improvement_pct": 21.5,
        "corrected_final_deg": 3.25,
        "baseline_final_deg": 4.14,
        "best_val_mse": 0.00015,
        "train_size": 22295.0,
        "val_size": 5573.0
      },

      "tags": ["huber", "ablation", "delta_0.001"],
      "notes": "Huber loss with delta=0.001; marginal improvement over MSE",
      "status": "active"
    }
  ]
}
```

### 3. Index Schema: indices.json

**Location**: `runs/.registry/indices.json`

Cached lookups for fast queries (regenerated on `scan`):

```json
{
  "by_model": {
    "mlp": ["demo", "euroc_V2_01_mlp", "euroc_V2_02_mlp", ...],
    "lstm": ["lstm_v2_euroc_V1_02", "lstm_v2_euroc_V2_01", ...],
    "tcn": ["tcn_euroc_V1_02", "tcn_euroc_V2_01", ...],
    "hybrid": [...]
  },

  "by_dataset": {
    "synthetic": ["demo", "20260206_1501_mlp_synthetic", ...],
    "euroc": ["euroc_V2_01_mlp", "lstm_v2_euroc_V1_02", ...],
    "tumvi_room1": ["lstm_v2_tumvi_room1_gtsam", "tcn_tumvi_room1_gtsam", ...],
    "tumvi_room2": [...]
  },

  "by_tag": {
    "baseline": ["demo", "euroc_V2_01_mlp"],
    "huber": ["exp_huber_tumvi:mlp_huber00010", ...],
    "lstm-v2": ["lstm_v2_euroc_V1_02", "lstm_v2_tumvi_room1_gtsam"],
    "overfit": ["lstm_v2_tumvi_room1_gtsam"],
    "ablation": ["exp_huber_tumvi:mlp_huber00010", ...]
  },

  "by_git_sha": {
    "b19feb9": ["demo"],
    "d432149": ["lstm_v2_tumvi_room1_gtsam", ...],
    "abc1234": ["exp_huber_tumvi:mlp_huber00010", ...]
  },

  "by_date": {
    "2026-02-08": ["exp_huber_tumvi:mlp_huber00010", ...],
    "2026-02-07": ["lstm_v2_tumvi_room1_gtsam"],
    "2026-02-06": ["euroc_V2_01_lstm", ...]
  }
}
```

### 4. Config Schema: config.json

**Location**: `runs/.registry/config.json`

```json
{
  "schema_version": "1.0",
  "created_at": "2026-02-08T00:00:00Z",
  "settings": {
    "auto_scan_on_import": true,
    "max_display_length": 10,
    "sort_by_default": "improvement_pct",
    "sort_order": "descending"
  },
  "columns": {
    "improvement_pct": {
      "label": "Improvement %",
      "type": "float",
      "format": ".2f",
      "higher_is_better": true
    },
    "corrected_final_deg": {
      "label": "Final Error (deg)",
      "type": "float",
      "format": ".3f",
      "higher_is_better": false
    },
    "best_val_mse": {
      "label": "Val MSE",
      "type": "float",
      "format": ".2e",
      "higher_is_better": false
    }
  }
}
```

---

## API Design (Python)

All functions in module: `src/mems_ai_calibration/experiment_tracking.py`

### 1. Registry Class

```python
class ExperimentRegistry:
    """
    Central registry for all experiments.

    Usage:
        registry = ExperimentRegistry(runs_dir="runs")
        registry.scan()  # Load all manifests
        registry.save()  # Write experiments.json, indices.json
    """

    def __init__(self, runs_dir: str = "runs", registry_dir: str = ".registry"):
        """Initialize registry. Does not load on init."""
        self.runs_dir = Path(runs_dir)
        self.registry_dir = self.runs_dir / registry_dir
        self.experiments: dict[str, dict] = {}
        self.indices = {}

    def scan(self, auto_tag: bool = True) -> int:
        """
        Scan all run_dir subdirectories for manifest.json files.

        Returns:
            Number of experiments loaded.

        Algorithm:
            1. Walk runs_dir for all manifest.json
            2. For each manifest:
               - Load JSON
               - Extract model/dataset from run_dir name (if not in config)
               - Build experiment entry with auto_tag logic
               - Store in self.experiments[id]
            3. Build self.indices

        Auto-tagging logic (if auto_tag=True):
            - If "lstm" in run_id or config.model_type == "lstm": tag="lstm"
            - If improvement_pct < 0: tag="overfit"
            - If "ablation" in run_dir: tag="ablation"
            - If run_id == "demo": tag="canonical"
        """
        ...

    def save(self, validate: bool = True) -> None:
        """
        Write experiments.json and indices.json to registry_dir.

        Creates registry_dir if needed.

        Raises:
            ValueError: if validate=True and schema violations found.
        """
        ...

    def load(self) -> None:
        """Load experiments.json from disk (opposite of scan)."""
        ...

    def reload(self) -> None:
        """Scan and save in one call."""
        ...
```

### 2. Query Functions

```python
def query_experiments(
    filter_dict: dict[str, Any],
    registry: ExperimentRegistry,
    sort_by: str = "improvement_pct",
    sort_order: str = "descending"
) -> list[dict]:
    """
    Query experiments by filters.

    Args:
        filter_dict: {
            "model": "mlp",           # Exact match
            "dataset": "euroc",       # Substring match
            "tags": ["huber"],        # All tags must be present
            "git_sha": "abc1234",     # Commit hash
            "date_from": "2026-02-01",  # ISO date
            "date_to": "2026-02-08",
            "improvement_min": 50.0,  # >= 50%
            "status": "active"        # active | stale | invalid
        }

    Returns:
        List of matching experiments, sorted.

    Examples:
        # Best LSTM on EuRoC
        query_experiments({"model": "lstm", "dataset": "euroc"})

        # All Huber ablations
        query_experiments({"tags": ["huber", "ablation"]})

        # Recent high-improvement runs
        query_experiments({
            "improvement_min": 85.0,
            "date_from": "2026-02-01"
        })
    """
    ...

def get_best_experiment(
    metric: str = "improvement_pct",
    filter_dict: dict[str, Any] | None = None,
    registry: ExperimentRegistry | None = None
) -> dict:
    """
    Get single best experiment by metric.

    Args:
        metric: "improvement_pct" | "corrected_final_deg" | "best_val_mse"
        filter_dict: Optional filters to narrow scope
        registry: Pass registry if already loaded; else auto-load

    Returns:
        Single experiment dict (highest improvement_pct or lowest error).

    Raises:
        ValueError: if no matches or metric not found.

    Examples:
        # Best MLP on synthetic
        get_best_experiment(
            filter_dict={"model": "mlp", "dataset": "synthetic"}
        )

        # Best overall on EuRoC
        get_best_experiment(
            metric="improvement_pct",
            filter_dict={"dataset": "euroc"}
        )
    """
    ...

def compare_experiments(
    ids: list[str],
    columns: list[str] | None = None,
    registry: ExperimentRegistry | None = None
) -> dict:
    """
    Side-by-side comparison of multiple experiments.

    Args:
        ids: List of experiment IDs to compare
        columns: Subset of result keys to display
        registry: Optional registry (auto-loaded if None)

    Returns:
        Dict with keys:
        {
            "table": list[dict],  # One dict per exp with selected columns
            "summary": {
                "winner_by_metric": {
                    "improvement_pct": {"id": "...", "value": 99.2},
                    "corrected_final_deg": {"id": "...", "value": 0.5},
                    ...
                }
            },
            "metadata": {
                "count": 3,
                "date_range": "2026-02-06 to 2026-02-08"
            }
        }

    Examples:
        compare_experiments([
            "lstm_v2_tumvi_room1_gtsam",
            "exp_huber_tumvi:mlp_huber00010",
            "tcn_tumvi_room1_gtsam"
        ])
    """
    ...

def get_leaderboard(
    metric: str = "improvement_pct",
    top_k: int = 10,
    filter_dict: dict[str, Any] | None = None,
    registry: ExperimentRegistry | None = None
) -> list[dict]:
    """
    Get top-K experiments ranked by metric.

    Args:
        metric: Ranking metric ("improvement_pct" | "corrected_final_deg" | ...)
        top_k: Number of experiments to return
        filter_dict: Optional filters
        registry: Optional registry

    Returns:
        List of dicts sorted by metric (best first).

    Examples:
        # Top 5 EuRoC experiments
        get_leaderboard(
            metric="improvement_pct",
            top_k=5,
            filter_dict={"dataset": "euroc"}
        )

        # Top 10 least-error runs (all datasets)
        get_leaderboard(
            metric="corrected_final_deg",
            top_k=10
        )
    """
    ...

def find_by_tag(
    tag: str,
    registry: ExperimentRegistry | None = None
) -> list[dict]:
    """
    Get all experiments with a specific tag.

    Args:
        tag: Tag name (e.g., "huber", "lstm-v2", "ablation")
        registry: Optional registry

    Returns:
        List of matching experiments.

    Examples:
        find_by_tag("ablation")
        find_by_tag("overfit")
    """
    ...

def find_by_date(
    date_from: str,
    date_to: str | None = None,
    registry: ExperimentRegistry | None = None
) -> list[dict]:
    """
    Get experiments in date range.

    Args:
        date_from: ISO date "2026-02-01"
        date_to: ISO date (if None, use today)
        registry: Optional registry

    Returns:
        List of experiments in range, sorted by timestamp.
    """
    ...

def find_by_git_sha(
    sha: str,
    registry: ExperimentRegistry | None = None
) -> list[dict]:
    """
    Get all experiments from a specific Git commit.

    Useful for reproducibility: "What did we run with commit abc1234?"
    """
    ...

def find_duplicates(
    registry: ExperimentRegistry | None = None
) -> dict[str, list[str]]:
    """
    Find likely duplicate experiments (same config, different runs).

    Returns:
        Dict keyed by config hash; values are lists of experiment IDs.

    Purpose:
        Identify redundant runs for cleanup or ensemble.
    """
    ...

def export_to_csv(
    output_path: str,
    experiments: list[dict] | None = None,
    registry: ExperimentRegistry | None = None
) -> None:
    """
    Export experiments to CSV for external analysis (Excel, Pandas).

    Args:
        output_path: Path to write CSV
        experiments: List of exp dicts (if None, export all)
        registry: Optional registry
    """
    ...
```

### 3. Statistics Functions

```python
def compare_models_statistical(
    model_a_ids: list[str],
    model_b_ids: list[str],
    metric: str = "improvement_pct",
    registry: ExperimentRegistry | None = None
) -> dict:
    """
    Paired t-test or Mann-Whitney U test between two model classes.

    Args:
        model_a_ids: Experiment IDs for model A (e.g., all MLP)
        model_b_ids: Experiment IDs for model B (e.g., all LSTM v2)
        metric: Which result metric to test
        registry: Optional registry

    Returns:
        {
            "test_name": "paired_ttest",
            "model_a": {
                "count": 5,
                "mean": 85.3,
                "std": 8.2,
                "min": 75.1,
                "max": 98.6
            },
            "model_b": {
                "count": 5,
                "mean": 78.2,
                "std": 12.1,
                "min": 62.3,
                "max": 94.2
            },
            "statistic": -1.234,
            "p_value": 0.267,
            "significant_at_0.05": false,
            "conclusion": "No significant difference at alpha=0.05"
        }

    Rationale:
        Uses bootstrap CI from Phase 2.5 (existing statistics.py).
    """
    ...

def ablation_summary(
    experiment_group: str,
    registry: ExperimentRegistry | None = None
) -> dict:
    """
    Summarize ablation experiment results (e.g., all Huber deltas).

    Args:
        experiment_group: Group name (e.g., "huber_ablation")
        registry: Optional registry

    Returns:
        {
            "group": "huber_ablation",
            "experiments": [
                {
                    "variant": "delta_0.001",
                    "improvement_pct": 21.5,
                    "corrected_final_deg": 3.25
                },
                {
                    "variant": "delta_0.005",
                    "improvement_pct": 24.2,
                    "corrected_final_deg": 3.12
                },
                ...
            ],
            "best_variant": "delta_0.010",
            "best_improvement_pct": 25.8
        }

    Purpose:
        Visualize hyperparameter trade-offs.
    """
    ...
```

---

## CLI Interface

### Command: `query_experiments.py`

**Location**: `scripts/query_experiments.py`

```bash
# Scan and rebuild registry
uv run python scripts/query_experiments.py scan

# Best improvement (default sort)
uv run python scripts/query_experiments.py leaderboard --top-k 10

# Best on specific dataset
uv run python scripts/query_experiments.py leaderboard \
  --dataset euroc \
  --metric improvement_pct \
  --top-k 5

# Find all Huber ablations
uv run python scripts/query_experiments.py query \
  --tag huber \
  --tag ablation

# Compare two experiments
uv run python scripts/query_experiments.py compare \
  lstm_v2_tumvi_room1_gtsam \
  tcn_tumvi_room1_gtsam

# Export to CSV
uv run python scripts/query_experiments.py export \
  --filter-model mlp \
  --filter-dataset euroc \
  --output /tmp/mlp_euroc.csv

# Statistical test
uv run python scripts/query_experiments.py stats-compare \
  --model-a-tag lstm-v2 \
  --model-b-tag tcn \
  --metric improvement_pct

# Show experiment details
uv run python scripts/query_experiments.py show \
  demo

# List all tags
uv run python scripts/query_experiments.py tags

# Find duplicates
uv run python scripts/query_experiments.py duplicates
```

### Output Examples

#### `leaderboard`
```
Top 10 Experiments (sorted by improvement_pct)

Rank  Exp ID                          Model   Dataset    Improvement  Error(°)  Date
────  ──────────────────────────────  ──────  ─────────  ────────────  ────────  ──────────
1.    euroc_V2_01_lstm               lstm    euroc      99.29%        1.09°     2026-02-06
2.    lstm_v2_euroc_V2_01            lstm-v2 euroc      98.93%        0.83°     2026-02-07
3.    euroc_V2_02_lstm               lstm    euroc      99.10%        1.23°     2026-02-06
...
```

#### `compare`
```
Comparison: lstm_v2_tumvi_room1_gtsam vs tcn_tumvi_room1_gtsam

Metric                 LSTM v2                TCN
──────────────────────  ─────────────────────  ──────────────────
Improvement %          -17.26% (overfit)      +1.40%
Corrected Error (°)    4.86°                  4.08°
Best Val MSE           1.49e-05               (not available)
Train Size             22,295                 22,295
Config: optimizer      adamw                  adamw
Config: loss_fn        mse                    mse

Winner (by metric):
  - improvement_pct: TCN (+1.40%)
  - corrected_final_deg: TCN (4.08°)

⚠️  LSTM v2 shows signs of overfitting on noisy TUM-VI labels.
    Try: loss_fn=huber, huber_delta=0.01
```

#### `query --tag huber`
```
Found 4 experiments tagged 'huber':

1. exp_huber_tumvi:mlp_mse              (created 2026-02-08 10:10:00)
2. exp_huber_tumvi:mlp_huber00010       (created 2026-02-08 10:15:00)
3. exp_huber_tumvi:mlp_huber00050       (created 2026-02-08 10:20:00)
4. exp_huber_tumvi:mlp_huber00100       (created 2026-02-08 10:25:00)

Filter by: --dataset | --model | --git-sha | --date-from
```

---

## Migration Path: Importing Existing Runs

### Step 1: Initialize Registry

```bash
cd /path/to/mems_ai_calibration_pytorch
uv run python scripts/query_experiments.py scan
```

**What happens**:
1. Create `runs/.registry/` if needed
2. Walk all `runs/*/manifest.json` files (recursively)
3. For each manifest.json:
   - Load JSON
   - Extract experiment ID from directory name
   - Auto-detect model/dataset from config or dir name
   - Auto-tag based on heuristics
   - Write to `experiments.json`
4. Build `indices.json` (by_model, by_dataset, by_tag, by_date, by_git_sha)
5. Write `config.json` with schema version
6. Print summary: "Imported 29 experiments"

### Step 2: Verify Migration

```bash
uv run python scripts/query_experiments.py leaderboard --top-k 10
```

Expected output: Lists top 10 existing runs.

### Step 3: Manual Tag Adjustments (Optional)

Edit `runs/.registry/experiments.json` to add custom tags or notes:

```json
{
  "id": "demo",
  "tags": ["baseline", "canonical", "mvp"],
  "notes": "Reference MVP; 84.4% improvement on synthetic data",
  "status": "active"
}
```

### Step 4: Version Control

```bash
git add runs/.registry/experiments.json runs/.registry/indices.json
git commit -m "Add experiment registry (29 existing runs imported)"
```

---

## Integration with Existing Workflow

### Makefile Integration

Add to `Makefile`:

```makefile
.PHONY: registry-scan registry-leaderboard

registry-scan:
	uv run python scripts/query_experiments.py scan
	@echo "Registry updated. Run 'make registry-leaderboard' to view results."

registry-leaderboard:
	uv run python scripts/query_experiments.py leaderboard --top-k 20

registry-export:
	uv run python scripts/query_experiments.py export \
	  --output results_$(shell date +%Y%m%d_%H%M%S).csv
```

Usage:
```bash
make experiment  # Run training
make registry-scan  # Index new experiment
make registry-leaderboard  # View results
```

### CI Pipeline Integration

In GitHub Actions / GitLab CI (after training completes):

```yaml
- name: Update experiment registry
  run: |
    uv run python scripts/query_experiments.py scan
    # Optionally: fail if improvement < threshold
    uv run python scripts/query_experiments.py check \
      --min-improvement 50.0 \
      --on-failure warn
```

### manifest.json Auto-Update (Optional)

After training, automatically update manifest.json with tags:

```python
# In training.py:
manifest = load_manifest(run_dir)
manifest["tags"] = infer_tags(manifest, run_dir)
manifest["status"] = "active"
save_manifest(run_dir, manifest)
```

---

## Query Examples

### 1. Find Best MLP on EuRoC

```python
from mems_ai_calibration.experiment_tracking import query_experiments, get_best_experiment

best = get_best_experiment(
    filter_dict={"model": "mlp", "dataset": "euroc"}
)
print(f"Best: {best['id']}, Improvement: {best['results']['improvement_pct']:.2f}%")
```

### 2. Compare Model Architectures

```python
from mems_ai_calibration.experiment_tracking import compare_experiments

comparison = compare_experiments([
    "lstm_v2_euroc_V2_01",
    "tcn_euroc_V2_01",
    "euroc_V2_01_mlp"
])

# Print table
for row in comparison["table"]:
    print(f"{row['id']:30s}  {row['improvement_pct']:6.2f}%  {row['corrected_final_deg']:6.3f}°")
```

### 3. Ablation Study Summary

```python
from mems_ai_calibration.experiment_tracking import ablation_summary

summary = ablation_summary("huber_ablation")

for exp in summary["experiments"]:
    print(f"Delta {exp['variant']:6s}: {exp['improvement_pct']:6.2f}%")

print(f"\nBest variant: {summary['best_variant']}")
```

### 4. Statistical Hypothesis Test

```python
from mems_ai_calibration.experiment_tracking import compare_models_statistical

result = compare_models_statistical(
    model_a_ids=["euroc_V2_01_mlp", "euroc_V2_02_mlp", "euroc_V1_02_mlp"],
    model_b_ids=["lstm_v2_euroc_V2_01", "lstm_v2_euroc_V2_02", "lstm_v2_euroc_V1_02"],
    metric="improvement_pct"
)

print(f"MLP: mean={result['model_a']['mean']:.2f}%, std={result['model_a']['std']:.2f}%")
print(f"LSTM v2: mean={result['model_b']['mean']:.2f}%, std={result['model_b']['std']:.2f}%")
print(f"p-value: {result['p_value']:.4f} (significant: {result['significant_at_0.05']})")
```

### 5. All Experiments in Date Range

```python
from mems_ai_calibration.experiment_tracking import find_by_date

recent = find_by_date(
    date_from="2026-02-01",
    date_to="2026-02-08"
)

print(f"Found {len(recent)} experiments in Feb 2026")
for exp in recent:
    print(f"  {exp['id']:40s} {exp['results']['improvement_pct']:6.2f}%")
```

---

## Design Rationale

### Why JSON Instead of Database?

| Aspect | JSON | SQLite | PostgreSQL |
|--------|------|--------|------------|
| Git-friendly | ✓ (diff-able) | ✗ (binary) | ✗ (requires server) |
| Offline | ✓ | ✓ | ✗ |
| Setup required | None | Minimal | Full stack |
| External deps | None | stdlib | external |
| Team collaboration | ✓ (version control) | ? (locking) | ✗ |
| Query performance | Good (in-memory) | Excellent | Excellent |
| Scaling to 10k exps | Adequate (~5MB) | Great | Great |

**Chosen approach**: JSON with in-memory index (fast enough for ~100 experiments).

### Why Not SQLAlchemy / Pydantic?

- **Pydantic v2 adds 3+ external deps** (we use stdlib+rich+pyyaml only)
- **SQLAlchemy adds 5+ external deps** (database drivers, etc.)
- **Pure JSON + stdlib dict** is lightweight and auditable

### Why Hierarchical IDs Like `exp_huber_tumvi:mlp_huber00010`?

- Preserves existing directory structure (`exp_huber_tumvi/mlp_huber00010/manifest.json`)
- Avoids ID collisions when importing existing runs
- Colon `:` is not used in dir names, makes parsing unambiguous

### Why No Central Manifest Updates?

- Keeps historical records immutable (append-only logs)
- Allows experiments to be archived/deleted without affecting registry
- Registry is derived view, not source of truth

---

## Future Extensions (Post-Phase 3)

### 1. Web Dashboard (Bonus)

```python
# scripts/dashboard.py
from flask import Flask, jsonify, request

app = Flask(__name__)
registry = ExperimentRegistry()
registry.load()

@app.route("/api/experiments", methods=["GET"])
def list_experiments():
    filters = request.args.to_dict()
    return jsonify(query_experiments(filters, registry))

@app.route("/api/leaderboard/<metric>", methods=["GET"])
def leaderboard(metric):
    top_k = int(request.args.get("top_k", 10))
    return jsonify(get_leaderboard(metric, top_k, registry=registry))

if __name__ == "__main__":
    app.run(debug=True, port=5000)
```

Visit: `http://localhost:5000` for interactive exploration.

### 2. Automated Report Generation

```bash
uv run python scripts/generate_experiment_report.py \
  --output report.html \
  --template bootstrap \
  --include-plots
```

Generates:
- Leaderboard table with sortable columns
- Performance plots (improvement % vs dataset)
- Ablation curves (hyperparameter sweeps)
- Statistical test results
- Git commit annotations

### 3. Slack / Email Notifications

```python
# Notify when new best result found
registry.load()
best_this_week = get_leaderboard(
    "improvement_pct",
    top_k=1,
    filter_dict={"date_from": "2026-02-01"}
)
if best_this_week[0]["improvement_pct"] > historical_best:
    send_slack_message(f"🎉 New best: {best_this_week[0]['id']}")
```

### 4. MLflow Bridge (Optional)

If teams later adopt MLflow, bridge layer:

```python
def export_to_mlflow(experiment_id: str, mlflow_exp_name: str):
    """Convert experiments.json entry to MLflow run."""
    ...
```

---

## Testing Strategy

### Unit Tests (`tests/test_experiment_tracking.py`)

```python
# 1. Registry scanning
def test_scan_loads_all_manifests(): ...
def test_scan_auto_tags_lstm(): ...
def test_scan_detects_overfit(): ...

# 2. Queries
def test_query_experiments_by_model(): ...
def test_query_experiments_with_multiple_filters(): ...
def test_query_experiments_empty_result(): ...

# 3. Statistics
def test_compare_models_statistical(): ...
def test_ablation_summary(): ...

# 4. Export
def test_export_to_csv(): ...

# 5. Migration
def test_import_29_existing_runs(): ...
def test_reindex_on_reload(): ...
```

### Integration Tests

```bash
# Full end-to-end
make experiment  # Creates new run
make registry-scan  # Indexes it
uv run pytest tests/test_experiment_tracking.py  # Verify it appears in leaderboard
```

---

## Dependencies

### Stdlib Only (Core)
- `json` - load/save experiments.json
- `pathlib` - directory traversal
- `datetime` - timestamps
- `statistics` - mean, stdev for ablation summaries

### Existing Project Dependencies (Optional)
- `rich` - pretty CLI output (already in project)
- `pyyaml` - config loading (already in project)

### NOT Required
- ✗ MLflow
- ✗ W&B
- ✗ SQLAlchemy
- ✗ Pydantic
- ✗ pandas (for CSV export, can use stdlib csv instead)

---

## File Changes Summary

### New Files

1. **`src/mems_ai_calibration/experiment_tracking.py`** (~600 lines)
   - `ExperimentRegistry` class
   - `query_experiments()`, `get_best_experiment()`, `compare_experiments()` functions
   - `find_by_*()` helpers
   - Statistics functions

2. **`scripts/query_experiments.py`** (~200 lines)
   - CLI entry point
   - `scan`, `leaderboard`, `query`, `compare`, `export`, `stats-compare` subcommands
   - Rich table formatting

3. **`tests/test_experiment_tracking.py`** (~300 lines)
   - Unit tests for registry, queries, statistics, migration

4. **`docs/EXPERIMENT_TRACKING.md`** (this file, ~700 lines)
   - Design, API, CLI reference, examples

### Modified Files

1. **`Makefile`**
   - Add `registry-scan`, `registry-leaderboard`, `registry-export` targets

2. **`src/mems_ai_calibration/manifest.py`** (minor)
   - Add optional `auto_tag()` function if used in training pipeline

3. **`.gitignore`**
   - Add `runs/.registry/` (or keep experiments.json if Git-tracked)

---

## Summary

This design provides a **minimal, Git-friendly experiment tracking system** that:

✓ Requires **zero external dependencies**
✓ Leverages existing `manifest.json` structure
✓ Enables **rich query and comparison** workflows
✓ Supports **statistical analysis** of model performance
✓ Provides **CLI and Python API** for ease of use
✓ Scales to ~100 experiments efficiently
✓ Integrates seamlessly with existing `make` workflow
✓ Preserves all historical data for reproducibility

**Ready for implementation** as part of Phase 3 (Foundation Model) infrastructure.


---

## Phase 3 LoRA Results (2026-02-08)

**EuRoC (LoRA fine-tune per sequence, 20 epochs, rank=4)**
- V1_02: 98.52% (178.82° → 2.65°), RMS 109.60° → 1.80°
- V1_03: 95.60% (167.04° → 7.35°), RMS 120.12° → 5.14°
- V2_01: 94.24% (154.44° → 8.90°), RMS 110.61° → 4.35°
- V2_02: 95.46% (121.23° → 5.51°), RMS 116.92° → 3.19°
- V2_03: 96.34% (126.28° → 4.62°), RMS 100.88° → 2.69°

**TUM-VI GTSAM (LoRA fine-tune per room, 20 epochs, rank=4)**
- room1: -81.63% (4.14° → 7.52°), RMS 2.56° → 8.64°
- room2: 38.02% (177.59° → 110.08°), RMS 120.65° → 105.72°
- room3: 45.49% (179.71° → 97.96°), RMS 122.91° → 151.65°
- room4: 14.28% (178.02° → 152.60°), RMS 124.32° → 126.77°
- room5: 5.64% (177.56° → 167.55°), RMS 121.82° → 135.28°
- room6: 21.42% (176.74° → 138.88°), RMS 125.87° → 84.18°

**TUM-VI (LoRA sweep, smooth=0.05, 15 epochs, lr=5e-4, batch=128, workers=20)**
- room1: -3848.57% (4.14° → 163.56°)
- room2: 19.60% (177.59° → 142.79°)
- room3: 66.49% (179.71° → 60.23°)
- room4: 69.48% (178.02° → 54.33°)
- room5: 4.91% (177.56° → 168.85°)
- room6: 37.03% (176.74° → 111.29°)

**TUM-VI (LoRA sweep, rooms2-6, smooth=0.02, 10 epochs, lr=1e-4, batch=128, workers=20)**
- room2: 22.81% (177.59° → 137.08°)
- room3: 17.96% (179.71° → 147.44°)
- room4: 21.86% (178.02° → 139.11°)
- room5: 20.44% (177.56° → 141.26°)
- room6: 77.11% (176.74° → 40.46°)

**TUM-VI GTSAM (LoRA sweep, rooms2-6, smooth=0.02, 10 epochs, lr=1e-4, batch=128, workers=20)**
- room2_gtsam: 10.61% (177.59° → 158.75°)
- room3_gtsam: 0.61% (179.71° → 178.61°)
- room4_gtsam: 6.36% (178.02° → 166.70°)
- room5_gtsam: 41.02% (177.56° → 104.72°)
- room6_gtsam: 21.25% (176.74° → 139.18°)

**TUM-VI best-practice sweeps (rooms2-6 + gtsam, max-parallel=6)**
- r4/a8, lr=1e-4, e10, s0.02: non-gtsam mean 30.95% (std 25.67%), gtsam mean 35.73% (std 33.54%)
- r4/a8, lr=5e-5, e20, s0.05: non-gtsam mean 26.21% (std 19.78%), gtsam mean 26.54% (std 16.77%)
- r8/a16, lr=1e-4, e10, s0.02: non-gtsam mean 21.32% (std 15.41%), gtsam mean 43.41% (std 18.95%)
- r8/a16, lr=5e-5, e20, s0.05: non-gtsam mean 27.93% (std 21.11%), gtsam mean 50.72% (std 22.88%)
- r16/a32, lr=1e-4, e20, s0.02: non-gtsam mean 35.12% (std 21.62%), gtsam mean 27.23% (std 6.43%)

**TUM-VI label-denoise sweeps (savgol)**
- r16/a32, lr=1e-4, e20, s0.02, savgol (rooms2-6 + gtsam): non-gtsam mean 22.24% (std 16.82%), gtsam mean 19.98% (std 13.06%)
- r8/a16, lr=5e-5, e20, s0.05, savgol (rooms2-6 + gtsam): non-gtsam mean 33.48% (std 18.33%), gtsam mean 25.31% (std 14.01%)

**Summary stats**
- EuRoC improvement mean 96.03% (std 1.41%)
- TUM-VI improvement mean 7.20% (std 41.95%)
- TUM-VI sweep mean -608.51% (std 1449.18%, room1 dominated)
- TUM-VI sweep (rooms2-6, lr=1e-4) mean 32.04% (std 22.59%)
- TUM-VI GTSAM sweep (rooms2-6, lr=1e-4) mean 15.97% (std 14.23%)
- Best-practice sweep: non-gtsam best mean 35.12% (r16/a32, lr=1e-4, e20, s0.02)
- Best-practice sweep: gtsam best mean 50.72% (r8/a16, lr=5e-5, e20, s0.05)
- Phase 3 default (TUM-VI sweep): gtsam r8/a16, lr=5e-5, e20, s0.05 (mean 50.72%, non-savgol/EMA labels)

Artifacts: runs/finetune_*_eval/metrics.json and attitude_error.png
Artifacts (sweep): runs/lora_sweep_tumvi_smooth/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_tumvi_lr1e4/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_tumvi_gtsam_lr1e4/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_r4_a8_lr1e4_e10_s002/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_r4_a8_lr5e5_e20_s005/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_r8_a16_lr1e4_e10_s002/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_r8_a16_lr5e5_e20_s005/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_r16_a32_lr1e4_e20_s002/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_r16a32_lr1e4_e20_s002_savgol/finetune_*_eval/metrics.json
Artifacts (sweep): runs/lora_sweep_r8a16_lr5e5_e20_s005_savgol/finetune_*_eval/metrics.json

---

## Next Steps (2026-02-10)

### Completed
- Foundation pretraining: `runs/pretrain_foundation_euroc_tumvi_100ep/` (best_loss 0.2302, final_loss 0.2384)
- LoRA fine-tune (foundation): `runs/lora_finetune_foundation/` (best_val_mse 2.32e-07)
- MLP LR diagnostic (lr=0.01): `runs/mlp_debug_lr001/` (best_val_mse 2.66e-08)
- TUM-VI Huber retest:
  - LSTM: `runs/cv_tumvi_lstm_huber_retest/cv_report.json` (mean_final_error_deg 142.84)
  - TCN: `runs/cv_tumvi_tcn_huber_retest/cv_report.json` (mean_final_error_deg 120.91)

### Next Actions
- Compare Huber retest vs non-Huber baselines; decide if Huber should be default for TUM-VI configs.
- Decide whether to update MLP LR in configs based on lr=0.01 diagnostic.
- Evaluate pretrained foundation checkpoint vs random init (LoRA vs full fine-tune), then export as needed.
- Evaluate TartanIMU pretrained weights vs local pretrain.

### Pretrain vs Random Protocol
1. 固定相同資料集與切分（同一 fold/seed）。
2. 跑兩條線：
   - Pretrained + LoRA
   - Random init + LoRA
3. 報告 `finetune_report.json` 的 best_val_mse 差異與相對改善率。
4. 若有 full fine-tune，同樣輸出對照報告。

### Export Checklist
- `model.pt` 已 merge LoRA 權重
- `finetune_report.json` 完整
- `normalizer.npz`（如有）
- 匯出 ONNX/TensorRT 後可載入與推論（若環境支援）
