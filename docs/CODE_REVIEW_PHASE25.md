# Code Review: Experiment Orchestrator Scripts (Phase 2.5)

**Date**: 2026-02-08
**Reviewers**: Claude Code
**Scripts Reviewed**:
1. `scripts/experiment_huber_tumvi.py` (~345 LOC)
2. `scripts/experiment_multi_euroc.py` (~273 LOC)
3. `scripts/compare_models_statistical.py` (~123 LOC)

**Summary**: Three well-structured experiment orchestrators with solid foundations. All scripts handle basic error paths and produce reproducible outputs. However, several edge cases, robustness improvements, and security considerations need attention for production-grade orchestration.

---

## Executive Summary

### Strengths
- **Clear structure**: Dataclass-driven config, logical separation of concerns
- **CLI integration**: Proper argument parsing, help text, Rich output formatting
- **Error reporting**: Subprocess errors captured and displayed with STDOUT/STDERR
- **JSON serialization**: Summary reports saved for post-processing and CI/CD integration
- **Exit codes**: Scripts return proper codes (0 = success, 1 = failure) for CI pipelines
- **Reproducibility**: Timestamps, git context (manifest.json in downstream scripts), seed management
- **Type hints**: Python 3.11+ annotations present in most places

### Critical Issues (Must Fix)
1. **No input validation** on config files — YAML parse errors crash ungracefully
2. **Missing timeout handling** on subprocess calls — hung child processes block orchestrator
3. **No metrics validation** — corrupted metrics.json silently returns None without context
4. **Race condition** in multi-model experiments — shared output dirs could conflict on parallel runs
5. **No cleanup on failure** — orphaned checkpoints and partial results accumulate

### Major Issues (Should Fix)
1. **Unsafe JSON key access** — KeyError crashes when metrics structure changes
2. **Config file lookup inconsistency** — fallback logic in multi_euroc is fragile
3. **No logging integration** — stderr mixed with rich output makes debugging hard
4. **Empty results handling** — graceful returns but no retry/diagnostic hints
5. **Missing Python version check** — relies on 3.11+ f-string features

### Minor Issues (Nice to Have)
1. **Hardcoded script paths** — "uv run python" could fail silently if uv not in PATH
2. **No metrics aggregation** — per-model statistics use manual list comprehension (could use numpy)
3. **Limited docstring depth** — functions lack parameter validation docs
4. **No timestamp precision** — datetime.now() precision depends on system clock

---

## Script-by-Script Analysis

### 1. `experiment_huber_tumvi.py`

#### Strengths
- **Clean matrix definition**: EXPERIMENTS list is readable and easy to extend
- **Property-based formatting**: `tag` and `display_name` ensure consistency
- **Per-model statistics**: Groups results by model and computes averages (lines 308-328)
- **Comprehensive summary table**: Rich table with all key metrics visible at once
- **JSON archiving**: Full summary + failed tags tracked for post-analysis

#### Critical Issues

**Issue 1.1: No YAML validation before training**
```python
# Lines 109-129: run_training()
# Problem: If config_path is invalid or YAML has syntax error, training fails with opaque error
cmd = ["uv", "run", "python", "scripts/train_mlp_bias_predictor.py", "--config", config.config_path, ...]
subprocess.run(cmd, check=True, capture_output=True, text=True)
# If config is invalid: subprocess returns non-zero, but error message is lost in stderr
```

**Recommendation**: Add pre-flight validation:
```python
def validate_config_file(config_path: str) -> bool:
    """Pre-flight check that config file exists and is valid YAML."""
    path = Path(config_path)
    if not path.exists():
        console.print(f"[red]ERROR: Config not found: {config_path}[/red]")
        return False
    try:
        yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        console.print(f"[red]ERROR: Invalid YAML in {config_path}: {e}[/red]")
        return False
    return True

# In main(), before loop:
for config in EXPERIMENTS:
    if not validate_config_file(config.config_path):
        console.print(f"[yellow]Skipping {config.tag}[/yellow]")
        failed.append(config.tag)
        continue
```

**Issue 1.2: No subprocess timeout**
```python
# Lines 123, 159: subprocess.run() with no timeout
# Problem: If training hangs (e.g., GPU driver issue, infinite loop), orchestrator hangs forever
subprocess.run(cmd, check=True, capture_output=True, text=True)
```

**Recommendation**: Add timeout (use `timeout=3600` for 1 hour max per experiment):
```python
try:
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=3600)
except subprocess.TimeoutExpired as e:
    console.print(f"[red]TIMEOUT: Training exceeded 3600s for {config.tag}[/red]")
    return False
```

**Issue 1.3: Unsafe metrics extraction (KeyError)**
```python
# Lines 214-221: extract_metrics result assumed to have all required keys
result = {
    "model": config.model,
    "baseline_final_deg": metrics.get("baseline_final_deg"),  # Safe .get()
    "improvement_pct": metrics.get("improvement_pct"),         # But metrics could be empty dict!
}
# If metrics.json is malformed (e.g. truncated during write), these are None
# Then line 223-227 try to format None with :.2f → TypeError
```

**Recommendation**: Validate metrics structure:
```python
def validate_metrics(metrics: dict[str, Any]) -> bool:
    """Check that metrics has required keys."""
    required = {"baseline_final_deg", "corrected_final_deg", "improvement_pct"}
    missing = required - set(metrics.keys())
    if missing:
        console.print(f"[red]ERROR: metrics missing keys {missing}[/red]")
        return False
    return True

# In extract_metrics():
if not validate_metrics(metrics):
    return None
```

**Issue 1.4: Race condition in BASE_OUTDIR**
```python
# Lines 100, 107: BASE_OUTDIR = Path("runs/exp_huber_tumvi")
# If two processes run simultaneously (e.g., parallel CI jobs), both write to same dir
# Results: conflicting model.pt, metrics.json overwrite, corrupted summary.json
```

**Recommendation**: Use timestamp in output directory:
```python
import uuid
BASE_OUTDIR = Path("runs") / f"exp_huber_tumvi_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
```

**Issue 1.5: Metrics display may crash on None values**
```python
# Lines 223-227: format None as :.2f
if result:
    console.print(f"[green]✓ Baseline: {result['baseline_final_deg']:.2f}°[/green]")
# If metrics validation passes but return None, TypeError here
```

**Recommendation**: Ensure extract_metrics validates before returning (addressed in Issue 1.3).

#### Major Issues

**Issue 1.6: Config file path is hardcoded**
```python
# Lines 58-95: ExperimentConfig references configs/tumvi_mlp_gtsam.yaml, etc.
# Problem: If config file is renamed/deleted, all 12 experiments fail at training step
# Discovery happens late (after 1-2 hours of training earlier configs)
```

**Recommendation**: Validate all config paths in main() before first experiment:
```python
def validate_experiment_configs(experiments: list[ExperimentConfig]) -> bool:
    """Pre-flight check all config files exist."""
    missing = [e for e in experiments if not Path(e.config_path).exists()]
    if missing:
        for e in missing:
            console.print(f"[red]Missing config: {e.config_path}[/red]")
        return False
    return True

# In main():
if not validate_experiment_configs(EXPERIMENTS):
    return 1
```

**Issue 1.7: Per-model statistics use manual arithmetic**
```python
# Lines 314-315: Manual list comprehension and manual division
improvements = [r["improvement_pct"] for r in model_results]
avg_improvement = sum(improvements) / len(improvements)
# Problem: std_improvement not computed; no confidence intervals
```

**Recommendation**: Use numpy for consistency with statistics module:
```python
import numpy as np

improvements = np.array([r["improvement_pct"] for r in model_results])
avg_improvement = float(improvements.mean())
std_improvement = float(improvements.std(ddof=1))  # Sample std
console.print(f"  Mean Improvement: {avg_improvement:.1f}% ± {std_improvement:.1f}%")
```

**Issue 1.8: Failed tag list grows without context**
```python
# Lines 331-337: Print failed tags but no error details
for tag in failed:
    console.print(f"  {tag}")
# User has no idea why it failed without scrolling back 100 lines
```

**Recommendation**: Save failure diagnostics to summary.json:
```python
summary = {
    ...,
    "failed_tags": failed,
    "failure_details": {},  # Add this
}
# When append to failed, also save error:
failed_details = {config.tag: error_message}
summary["failure_details"].update(failed_details)
```

#### Minor Issues

**Issue 1.9: Hardcoded uv invocation**
```python
# Lines 110, 144: cmd = ["uv", "run", "python", ...]
# If uv is not in PATH, subprocess fails silently with "No such file or directory"
```

**Recommendation**: Check for uv availability:
```python
def check_uv_available() -> bool:
    """Verify 'uv' is in PATH."""
    try:
        subprocess.run(["uv", "--version"], capture_output=True, check=True, timeout=5)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

# In main():
if not check_uv_available():
    console.print("[red]ERROR: 'uv' not found in PATH[/red]")
    return 1
```

**Issue 1.10: No docstring on main function**
```python
# Line 232: def main(): — no description of return code semantics
```

**Recommendation**: Add docstring:
```python
def main() -> int:
    """Orchestrate 12 Huber loss experiments (3 architectures × 4 loss configs).

    Returns:
        0 if all experiments succeed, 1 if any fail.
    """
```

**Issue 1.11: DateTime precision**
```python
# Line 294: datetime.now().isoformat() — includes microseconds, okay but could be shorter
```

**Recommendation**: Truncate to seconds for cleaner JSON:
```python
"timestamp": datetime.now().isoformat(timespec="seconds"),
```

---

### 2. `experiment_multi_euroc.py`

#### Strengths
- **Modular helper functions**: `_run_cmd()` centralizes subprocess logic (lines 57-64)
- **Per-sequence evaluation**: Evaluates trained model on all 5 EuRoC sequences individually
- **Statistics aggregation**: Computes mean, std, min, max per model (lines 227-250)
- **Fallback config lookup**: Attempts multiple config file paths (lines 121-127)
- **Proper exit code**: Returns 1 if no results, 0 if successful

#### Critical Issues

**Issue 2.1: Config file discovery is fragile**
```python
# Lines 121-127: Multiple fallback attempts with no clear priority
config_path = Path("configs") / f"multi_{model.lower()}_mlp.yaml"  # Typo? Always _mlp
if not config_path.exists():
    config_path = Path("configs") / f"multi_euroc_{model}.yaml"     # Fallback
if not config_path.exists():
    console.print(f"[red]ERROR: Config not found for {model}[/red]")
    return None

# Problem 1: First line assumes "_mlp" suffix but should use model name
# Problem 2: If config_path is wrong, error occurs deep in eval, wasting hours of training
# Problem 3: No clear which fallback was used, hard to debug
```

**Recommendation**: Explicit config mapping with validation:
```python
CONFIG_MAP = {
    "mlp": "configs/multi_euroc_mlp.yaml",
    "lstm": "configs/multi_euroc_lstm.yaml",
    "tcn": "configs/multi_euroc_tcn.yaml",
}

def get_eval_config(model: str) -> Path | None:
    """Get evaluation config for model, with pre-validation."""
    if model not in CONFIG_MAP:
        return None
    path = Path(CONFIG_MAP[model])
    if not path.exists():
        console.print(f"[red]ERROR: {path} not found[/red]")
        return None
    return path

# In evaluate_sequence():
config_path = get_eval_config(model)
if config_path is None:
    return None
```

**Issue 2.2: _run_cmd() loses error context**
```python
# Lines 57-64: Suppresses output and only prints error code
def _run_cmd(cmd: list[str], desc: str) -> bool:
    try:
        subprocess.run(cmd, check=True, capture_output=False)  # capture_output=False!
        return True
    except subprocess.CalledProcessError as e:
        console.print(f"[red]ERROR ({desc}): {e}[/red]")  # No stdout/stderr captured
        return False

# Problem: capture_output=False means training STDOUT goes to terminal, not captured
# But if CalledProcessError occurs, no way to see what went wrong (stderr is missing)
```

**Recommendation**: Capture output, print on error:
```python
def _run_cmd(cmd: list[str], desc: str, timeout: int = 3600) -> bool:
    """Run a command and report success/failure with full diagnostics."""
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        return True
    except subprocess.TimeoutExpired:
        console.print(f"[red]TIMEOUT ({desc}): exceeded {timeout}s[/red]")
        return False
    except subprocess.CalledProcessError as e:
        console.print(f"[red]ERROR ({desc})[/red]")
        if e.stdout:
            console.print(f"[yellow]STDOUT:\n{e.stdout[:500]}[/yellow]")  # Truncate if huge
        if e.stderr:
            console.print(f"[yellow]STDERR:\n{e.stderr[:500]}[/yellow]")
        return False
```

**Issue 2.3: JSON parsing lacks error context**
```python
# Lines 163-165: Generic exception handler
except (json.JSONDecodeError, KeyError) as e:
    console.print(f"[red]ERROR parsing metrics: {e}[/red]")
    return None

# Problem: Doesn't show which key is missing or what JSON looks like
# User can't easily fix malformed metrics.json
```

**Recommendation**: More informative error:
```python
except json.JSONDecodeError as e:
    console.print(f"[red]ERROR: Invalid JSON in {metrics_path}[/red]")
    console.print(f"[red]  Line {e.lineno}, Col {e.colno}: {e.msg}[/red]")
    return None
except KeyError as e:
    console.print(f"[red]ERROR: Missing key {e} in {metrics_path}[/red]")
    # Optionally dump keys present for debugging
    try:
        data = json.loads(metrics_path.read_text())
        console.print(f"[yellow]  Keys present: {list(data.keys())}[/yellow]")
    except:
        pass
    return None
```

**Issue 2.4: No input validation on EUROC_SEQS**
```python
# Lines 46-52: Hardcoded sequence names, no check data files exist
EUROC_SEQS = ["euroc_V1_02", "euroc_V1_03", "euroc_V2_01", "euroc_V2_02", "euroc_V2_03"]

# In evaluate_sequence():
data_path = Path("data") / f"{seq_name}.npz"
if not data_path.exists():
    console.print(f"[yellow]WARNING: {data_path} not found, skipping[/yellow]")
    return None

# Problem: If ALL sequences are missing, silently returns empty results
# and main() returns success (line 268) despite doing nothing
```

**Recommendation**: Pre-flight check:
```python
def validate_data_files(seqs: list[str]) -> list[str]:
    """Filter to sequences with data files, warn on missing."""
    valid = []
    for seq in seqs:
        path = Path("data") / f"{seq}.npz"
        if path.exists():
            valid.append(seq)
        else:
            console.print(f"[yellow]WARNING: {path} not found[/yellow]")
    return valid

# In main():
available_seqs = validate_data_files(EUROC_SEQS)
if not available_seqs:
    console.print("[red]ERROR: No EuRoC data files found. Run conversion first.[/red]")
    return 1
# Then use available_seqs in loop
```

**Issue 2.5: Std calculation uses population formula (ddof=0)**
```python
# Lines 231-239: Manual std calculation
std_improvement = (
    (
        sum((r["improvement_pct"] - mean_improvement) ** 2 for r in seq_results)
        / len(seq_results)  # Divides by N (population), not N-1 (sample)
    )
    ** 0.5
)

# Problem: With 5 sequences, sample std (ddof=1) is more appropriate
# Biased estimator can skew confidence intervals
```

**Recommendation**: Use numpy:
```python
import numpy as np

improvements = np.array([r["improvement_pct"] for r in seq_results])
std_improvement = float(np.std(improvements, ddof=1))
```

**Issue 2.6: No timeout on subprocess calls**
```python
# Lines 60, 145: _run_cmd calls have no timeout parameter
subprocess.run(cmd, check=True, capture_output=False)
```

**Recommendation**: Add timeout to _run_cmd() as shown in Issue 2.2.

#### Major Issues

**Issue 2.7: print_results() assumes all models have data**
```python
# Lines 174-201: Iterates over ["mlp", "lstm", "tcn"] but some may be missing
for model in ["mlp", "lstm", "tcn"]:
    if model not in all_results:
        continue  # Safe, but silent skip
    data = all_results[model]
    # ... print table

# If only "mlp" succeeded, output shows only MLP table
# User doesn't know LSTM/TCN failed or were skipped
```

**Recommendation**: Explicitly report missing models:
```python
console.print(f"\n[bold]=" * 80)
for model in ["mlp", "lstm", "tcn"]:
    if model not in all_results:
        console.print(f"[yellow]⚠ {model.upper()} — no results[/yellow]")
        continue
    ...
```

**Issue 2.8: Empty results still write summary.json**
```python
# Lines 263-268: Checks all_results but summary written regardless
if not all_results:
    console.print("[red]No results generated[/red]")
    return 1
# But if we reach return 1, summary_path was already written (line 259)
```

**Recommendation**: Defer summary write:
```python
if not all_results:
    console.print("[red]No results generated[/red]")
    return 1

# Save summary only if results exist
summary_path = BASE_OUTDIR / "summary.json"
summary_data = {"models": all_results, "experiment": "multi_euroc"}
summary_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
console.print(f"\n[green]✓ Summary saved: {summary_path}[/green]")
```

#### Minor Issues

**Issue 2.9: No help text for command-line usage**
```python
# Lines 2-23: Docstring shows usage but no --help message
# User running script with --help gets argparse defaults, no context
```

**Recommendation**: Add argparse description:
```python
# (No argparse in this script, but would help if added for config overrides)
```

**Issue 2.10: Hardcoded EuRoC sequences**
```python
# Lines 46-52: List is hardcoded, not configurable
# To add new sequence, must edit script
```

**Recommendation**: Load from config or environment:
```python
EUROC_SEQS = os.environ.get("EUROC_SEQS", "euroc_V1_02,euroc_V1_03,...").split(",")
```

---

### 3. `compare_models_statistical.py`

#### Strengths
- **Proper argparse**: Required flags, defaults, help text
- **Flexible model naming**: Allows custom names via --names, falls back to JSON
- **Statistical rigor**: Uses bootstrap CI and permutation tests from statistics module
- **Rich table output**: Readable pairwise comparison matrix
- **Encoding explicit**: `encoding="utf-8"` specified consistently
- **Proper exit semantics**: Returns None (implicitly 0) on success, but no explicit return code

#### Critical Issues

**Issue 3.1: No exit code returned**
```python
# Line 122: if __name__ == "__main__": main()
# Problem: main() returns None, not int
# Script always exits with code 0 even on failures (lines 50, 74)

def main() -> None:  # Should be -> int
    ...
    if args.names and len(args.names) != len(args.reports):
        console.print("[red]ERROR: --names must have same length as --reports[/red]")
        return  # Implicitly None, exit code 0 — WRONG!
    ...
    if len(results) < 2:
        console.print("[red]ERROR: Need at least 2 models to compare[/red]")
        return  # Again, exit code 0

if __name__ == "__main__":
    main()  # No sys.exit(), so always 0
```

**Recommendation**: Return proper exit codes:
```python
def main() -> int:
    """Load reports, compute statistics, save comparison.

    Returns:
        0 if successful, 1 if errors.
    """
    ...
    if args.names and len(args.names) != len(args.reports):
        console.print("[red]ERROR: --names must have same length as --reports[/red]")
        return 1  # Non-zero exit
    ...
    return 0  # Success

if __name__ == "__main__":
    sys.exit(main())
```

**Issue 3.2: No validation that report files are readable**
```python
# Lines 62: Tries to read JSON without checking file first
report = json.loads(path.read_text(encoding="utf-8"))

# Problem: If path.read_text() fails (permission error, encoding issue),
# exception is not caught; script crashes
```

**Recommendation**: Add error handling:
```python
try:
    text = path.read_text(encoding="utf-8")
except (FileNotFoundError, PermissionError, UnicodeDecodeError) as e:
    console.print(f"[red]ERROR: Cannot read {path}: {e}[/red]")
    continue
except Exception as e:
    console.print(f"[red]ERROR: Unexpected error reading {path}: {e}[/red]")
    continue
```

**Issue 3.3: JSON structure validation missing**
```python
# Lines 62, 68: Assumes report has "folds" and "model_type" keys
report = json.loads(path.read_text(encoding="utf-8"))
...
metric_key = args.metric
errors = [f[metric_key] for f in report["folds"]]

# Problem 1: If report.folds is missing, KeyError crashes
# Problem 2: If any fold f is missing metric_key, crashes without context
# Problem 3: No validation that errors are numeric
```

**Recommendation**: Validate structure:
```python
def load_report(path: Path, metric_key: str) -> list[float] | None:
    """Load and validate report JSON."""
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as e:
        console.print(f"[red]ERROR reading {path}: {e}[/red]")
        return None

    try:
        report = json.loads(text)
    except json.JSONDecodeError as e:
        console.print(f"[red]ERROR parsing JSON in {path}: {e}[/red]")
        return None

    # Validate structure
    if "folds" not in report:
        console.print(f"[red]ERROR: {path} missing 'folds' key[/red]")
        return None

    # Extract and validate metric values
    errors = []
    for i, fold in enumerate(report["folds"]):
        if metric_key not in fold:
            console.print(f"[red]ERROR: Fold {i} in {path} missing '{metric_key}'[/red]")
            return None
        try:
            errors.append(float(fold[metric_key]))
        except (ValueError, TypeError) as e:
            console.print(f"[red]ERROR: Fold {i} metric not numeric: {e}[/red]")
            return None

    return errors

# In main():
errors = load_report(path, metric_key)
if errors is None:
    continue
results[model_name] = errors
```

**Issue 3.4: --names and --reports length mismatch checked late**
```python
# Lines 48-50: Check happens after argument parsing but before file load
if args.names and len(args.names) != len(args.reports):
    console.print("[red]ERROR: --names must have same length as --reports[/red]")
    return  # Doesn't show --names and --reports lengths for debugging
```

**Recommendation**: More helpful error message:
```python
if args.names and len(args.names) != len(args.reports):
    console.print(
        f"[red]ERROR: --names ({len(args.names)}) must match --reports ({len(args.reports)})[/red]"
    )
    return 1
```

**Issue 3.5: model_comparison_report() may fail silently**
```python
# Line 77: Call to external function with no error handling
comparison = model_comparison_report(results)

# Problem: If model_comparison_report() raises, no try/except
# If it returns malformed dict, no validation
```

**Recommendation**: Add try/except:
```python
try:
    comparison = model_comparison_report(results)
except Exception as e:
    console.print(f"[red]ERROR in statistical comparison: {e}[/red]")
    return 1

# Validate output structure
if not comparison or "per_model" not in comparison:
    console.print("[red]ERROR: Statistical comparison returned invalid format[/red]")
    return 1
```

**Issue 3.6: No validation of comparison output before table rendering**
```python
# Lines 87-112: Assumes comparison has specific structure
for name, stats in comparison["per_model"].items():
    table.add_row(
        name,
        f"{stats['mean']:.2f}",  # Will crash if 'mean' is None or non-numeric
        ...
    )
```

**Recommendation**: Validate stats dict:
```python
for name, stats in comparison["per_model"].items():
    required_keys = {"mean", "std", "ci_95_lower", "ci_95_upper", "n_folds"}
    if not all(k in stats for k in required_keys):
        console.print(f"[red]ERROR: stats for {name} missing required keys[/red]")
        return 1

    try:
        table.add_row(
            name,
            f"{float(stats['mean']):.2f}",
            f"{float(stats['std']):.2f}",
            f"[{float(stats['ci_95_lower']):.2f}, {float(stats['ci_95_upper']):.2f}]",
            str(stats["n_folds"]),
        )
    except (ValueError, TypeError) as e:
        console.print(f"[red]ERROR formatting stats for {name}: {e}[/red]")
        return 1
```

#### Major Issues

**Issue 3.7: Loaded results have no source tracking**
```python
# Lines 56-70: Loads multiple reports but doesn't track which file each model came from
results: dict[str, list[float]] = {}
for i, path_str in enumerate(args.reports):
    ...
    results[model_name] = errors
    console.print(f"Loaded {model_name}: {len(errors)} folds from {path}")

# Problem: If user specifies wrong --reports order or --names don't match folds,
# no way to trace back which report produced which model's results in final output
```

**Recommendation**: Track provenance:
```python
results: dict[str, dict[str, Any]] = {}  # {model_name: {errors: [...], source: path, ...}}
for i, path_str in enumerate(args.reports):
    ...
    results[model_name] = {
        "errors": errors,
        "source_path": str(path),
        "n_folds": len(errors),
    }

# When outputting, print source:
console.print(f"\n[dim]Report source: {results[model_name]['source_path']}[/dim]")
```

**Issue 3.8: Pairwise test output order depends on dict iteration**
```python
# Lines 105-112: Iterates over comparison["pairwise_tests"] which is a list
for pw in comparison["pairwise_tests"]:
    ...

# Problem: List order depends on how model_comparison_report() generates pairs
# If run twice, order might differ (not deterministic in Python <3.7)
# Results seem to shift in tables, confusing users
```

**Recommendation**: Sort pairwise tests for determinism:
```python
pairwise = sorted(
    comparison["pairwise_tests"],
    key=lambda x: (x["model_a"], x["model_b"])
)
for pw in pairwise:
    ...
```

#### Minor Issues

**Issue 3.9: No verbosity control for logging**
```python
# Lines 70, 95, 113: Always prints all output
# For large reports (many models, many folds), output is verbose
# No --quiet or --verbose flags
```

**Recommendation**: Add optional verbosity:
```python
parser.add_argument(
    "-v", "--verbose", action="store_true",
    help="Print per-fold diagnostics"
)
# Then conditionally print details
if args.verbose:
    console.print(f"  Per-fold errors: {errors}")
```

**Issue 3.10: No default for outdir in argument parser**
```python
# Line 45: --outdir is required=True
parser.add_argument("--outdir", required=True, help="Output directory")

# Problem: Forces user to always specify, clutters command line
```

**Recommendation**: Add sensible default:
```python
parser.add_argument(
    "--outdir",
    default="runs/statistical_comparison",
    help="Output directory (default: runs/statistical_comparison)"
)
```

---

## Cross-Cutting Issues (All Scripts)

### Subprocess Management

**Pattern**: All scripts invoke `subprocess.run()` without:
1. **Timeout**: Can hang indefinitely
2. **Resource limits**: Can consume all memory
3. **Signal handling**: SIGTERM/SIGINT not properly propagated

**Recommendation**: Create shared utility module:
```python
# src/mems_ai_calibration/orchestration.py
def run_subprocess(
    cmd: list[str],
    desc: str,
    timeout: int = 3600,
    capture_output: bool = True,
) -> tuple[bool, str, str]:
    """Run subprocess with timeout, signal handling, error logging.

    Args:
        cmd: Command list
        desc: Description for error messages
        timeout: Max seconds (default 1 hour)
        capture_output: Whether to capture stdout/stderr

    Returns:
        (success: bool, stdout: str, stderr: str)
    """
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=capture_output,
            text=True,
            timeout=timeout,
        )
        return (True, result.stdout, result.stderr)
    except subprocess.TimeoutExpired:
        console.print(f"[red]TIMEOUT ({desc}): exceeded {timeout}s[/red]")
        return (False, "", f"Timeout after {timeout}s")
    except subprocess.CalledProcessError as e:
        return (False, e.stdout or "", e.stderr or "")
    except FileNotFoundError as e:
        return (False, "", f"Command not found: {cmd[0]}")
    except Exception as e:
        return (False, "", str(e))
```

Then use consistently across all scripts:
```python
from mems_ai_calibration.orchestration import run_subprocess

success, stdout, stderr = run_subprocess(cmd, "training", timeout=3600)
if not success:
    if stderr:
        console.print(f"[red]{stderr[:500]}[/red]")  # Truncate if huge
    return False
```

### Configuration Validation

**Pattern**: All scripts load YAML config but don't validate it before use.

**Recommendation**: Create shared validator:
```python
# src/mems_ai_calibration/validation.py
def validate_training_config(cfg: dict) -> list[str]:
    """Validate training config structure. Returns list of errors."""
    errors = []
    if "train" not in cfg:
        errors.append("Missing 'train' section")
    if "mlp" not in cfg and cfg.get("model_type") == "mlp":
        errors.append("Missing 'mlp' section for MLP model")
    # ... more checks
    return errors

# Usage:
cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
errors = validate_training_config(cfg)
if errors:
    for err in errors:
        console.print(f"[red]{err}[/red]")
    return False
```

### Error Context and Diagnostics

**Pattern**: When subprocesses fail, only generic error code shown, logs lost.

**Recommendation**: Implement structured logging:
```python
# Use logging module, not just Rich console
import logging

logger = logging.getLogger(__name__)
handler = logging.FileHandler("orchestration.log")
handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(handler)

# Capture full context
logger.error(f"Training failed for {config.tag}", extra={
    "returncode": e.returncode,
    "stdout": e.stdout[:1000],
    "stderr": e.stderr[:1000],
    "config": str(config),
})
```

### Input Validation

**Pattern**: All scripts assume CLI arguments are valid (correct types, ranges, etc.)

**Recommendation**: Use pydantic for validation:
```python
from pydantic import BaseModel, Field, field_validator

class CompareArgs(BaseModel):
    reports: list[Path] = Field(..., description="Paths to CV report JSON files")
    names: list[str] | None = None
    metric: str = Field(default="corrected_final_deg")
    outdir: Path = Field(default=Path("runs/statistical_comparison"))

    @field_validator("reports")
    @classmethod
    def validate_reports(cls, v):
        for path in v:
            if not path.exists():
                raise ValueError(f"Report not found: {path}")
        return v

    @field_validator("names")
    @classmethod
    def validate_names(cls, v, info):
        if v and len(v) != len(info.data.get("reports", [])):
            raise ValueError("--names must match --reports count")
        return v
```

---

## Security Considerations

### 1. Command Injection (Low Risk)

**Status**: Low risk in current code because:
- All command arguments are hardcoded or from config/argparse
- No string interpolation in shell commands

**Mitigation** (already in place):
- Use list-form `subprocess.run([...])` not shell=True
- Never pass untrusted user input to subprocess

**Still verify**: When adding config-driven commands, always use list form:
```python
# Bad (never do this):
subprocess.run(f"python {script} --data {data_path}", shell=True)

# Good:
subprocess.run(["python", script, "--data", data_path])
```

### 2. File System Traversal (Low Risk)

**Status**: Low risk because:
- All file paths derive from hardcoded config or --outdir flag
- No Path("..") or similar traversal

**Potential issue**: `--outdir` flag in compare_models_statistical.py:
```python
outdir = Path(args.outdir)  # User can specify arbitrary path
outdir.mkdir(parents=True, exist_ok=True)  # Creates dir
```

**Mitigation**:
```python
# Restrict outdir to runs/ subdirectory
outdir = Path(args.outdir).resolve()
runs_dir = Path("runs").resolve()
if not str(outdir).startswith(str(runs_dir)):
    console.print(f"[red]ERROR: outdir must be under runs/[/red]")
    return 1
```

### 3. Denial of Service via Large Files (Medium Risk)

**Status**: Medium risk because:
- Scripts read JSON metrics files without size check
- If metrics.json is multi-GB, load into memory in one go

**Mitigation**:
```python
MAX_JSON_SIZE = 100_000  # 100 KB limit for metrics
if metrics_file.stat().st_size > MAX_JSON_SIZE:
    console.print(f"[red]ERROR: metrics.json too large[/red]")
    return None
```

### 4. Resource Exhaustion (Medium Risk)

**Status**: Medium risk because:
- No limit on number of concurrent subprocesses
- All 12 experiments in experiment_huber_tumvi.py run serially (safe)
- But if parallelized, could overwhelm system

**Mitigation**: If parallelizing, use ProcessPoolExecutor with max_workers limit:
```python
from concurrent.futures import ProcessPoolExecutor, as_completed

with ProcessPoolExecutor(max_workers=2) as executor:
    futures = {executor.submit(run_experiment, config): config for config in EXPERIMENTS}
    for future in as_completed(futures):
        # ...
```

### 5. Secrets in Logs (Low Risk)

**Status**: Low risk currently because:
- No secrets in config files (API keys, credentials)
- Subprocess STDOUT/STDERR is user-controlled

**Mitigation** (preventive):
```python
# In error handler, redact known patterns
def redact_secrets(text: str) -> str:
    """Remove common secret patterns from logs."""
    import re
    # Redact API keys, tokens, etc.
    text = re.sub(r"api[_-]?key[=:]\s*\S+", "api_key=REDACTED", text, flags=re.I)
    text = re.sub(r"token[=:]\s*\S+", "token=REDACTED", text, flags=re.I)
    return text
```

---

## CI/CD Integration Checklist

### GitHub Actions / GitLab CI Integration

- [ ] **Exit codes**: All scripts return 0 on success, non-zero on any failure
  - Currently: experiment_huber_tumvi.py ✓, experiment_multi_euroc.py ✓, compare_models_statistical.py ✗ (Issue 3.1)

- [ ] **Output artifacts**: Summary JSON and metrics are machine-readable
  - Currently: All three scripts ✓

- [ ] **Timeout handling**: Prevent hung processes from blocking CI
  - Currently: None implement timeouts (Issues 1.2, 2.2, 2.6)

- [ ] **Pre-flight checks**: Validate inputs before long-running tasks
  - Currently: Partial (Issues 1.1, 1.6, 2.1, 2.4)

- [ ] **Graceful degradation**: Continue if some sub-tasks fail
  - Currently: experiment_huber_tumvi.py ✓, experiment_multi_euroc.py ✓, compare_models_statistical.py ✗

- [ ] **Reproducibility**: Deterministic ordering, fixed seeds
  - Currently: Mostly ✓ (Issue 2.5 std dev, Issue 3.8 pairwise sort)

- [ ] **Logging to file**: Capture full run history for post-mortems
  - Currently: Not implemented (subprocess errors only in console)

- [ ] **Dependency checks**: Verify uv, Python version, required scripts exist
  - Currently: Minimal (Issue 1.9)

### Example GitHub Actions workflow:

```yaml
name: Experiment Pipeline

on: [push]

jobs:
  experiments:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: astral-sh/setup-uv@v2

      - name: Run Huber experiment
        run: |
          uv run python scripts/experiment_huber_tumvi.py
          test $? -eq 0 || exit 1

      - name: Upload results
        if: always()
        uses: actions/upload-artifact@v3
        with:
          name: experiment-results
          path: runs/exp_huber_tumvi/

      - name: Comment on PR
        if: github.event_name == 'pull_request'
        run: |
          # Parse summary.json and post table as PR comment
          python scripts/format_pr_comment.py runs/exp_huber_tumvi/summary.json
```

---

## Recommended Fixes by Priority

### CRITICAL (Fix Before Production Use)

1. **experiment_huber_tumvi.py**
   - Add subprocess timeout (Issue 1.2)
   - Add metrics validation (Issue 1.3)
   - Add config file validation (Issue 1.6)

2. **experiment_multi_euroc.py**
   - Fix config file discovery logic (Issue 2.1)
   - Add subprocess error diagnostics (Issue 2.2)
   - Validate data files exist (Issue 2.4)

3. **compare_models_statistical.py**
   - Return proper exit code (Issue 3.1)
   - Validate JSON structure before parsing (Issue 3.3)
   - Add error handling for model_comparison_report (Issue 3.5)

### MAJOR (Fix Before Next Release)

1. **All scripts**
   - Create shared subprocess runner with timeout
   - Add config validation utility
   - Add structured logging to files

2. **experiment_huber_tumvi.py**
   - Use timestamp for race-free output dir (Issue 1.4)
   - Compute std deviation for improvements (Issue 1.7)

3. **experiment_multi_euroc.py**
   - Use sample std (ddof=1) not population (Issue 2.5)
   - Pre-validate all data files (Issue 2.4)
   - Sort pairwise tests for determinism (Issue 3.8)

### MINOR (Nice to Have)

1. **All scripts**
   - Add --verbose flag for debugging
   - Improve error messages with context
   - Add --help examples

2. **experiment_huber_tumvi.py**
   - Check uv availability (Issue 1.9)
   - Add std to per-model statistics (Issue 1.7)

3. **compare_models_statistical.py**
   - Track report provenance (Issue 3.7)
   - Add verbosity control (Issue 3.9)
   - Use pydantic for argument validation (Issue 3.3)

---

## Testing Recommendations

### Unit Tests

```python
# tests/test_experiment_orchestrators.py

def test_experiment_config_tag_format():
    """ExperimentConfig.tag produces valid directory names."""
    cfg = ExperimentConfig("mlp", "huber", 0.001, "config.yaml")
    assert cfg.tag == "mlp_huber0001"
    assert "/" not in cfg.tag  # No path separators
    assert cfg.tag.replace("_", "").replace(".", "").isalnum()  # Safe for filesystem

def test_validate_config_file_missing():
    """validate_config_file returns False for missing file."""
    result = validate_config_file("/nonexistent/config.yaml")
    assert result is False

def test_validate_metrics_structure():
    """validate_metrics catches missing keys."""
    bad_metrics = {"baseline_final_deg": 10.0}  # Missing others
    assert validate_metrics(bad_metrics) is False

def test_subprocess_timeout():
    """run_subprocess respects timeout."""
    success, _, err = run_subprocess(
        ["sleep", "10"],  # Will timeout
        "sleep_test",
        timeout=1
    )
    assert success is False
    assert "Timeout" in err or "exceeded" in err
```

### Integration Tests

```python
def test_experiment_huber_e2e():
    """Full experiment pipeline with mock data."""
    # Create minimal mock config, data, outdir
    # Run one experiment
    # Verify output structure

def test_multi_euroc_handles_missing_sequences():
    """Gracefully handles if some sequences missing."""
    # Create only 3/5 sequence data files
    # Run script
    # Verify returns 0 and only evaluates available sequences
```

### Scenario Tests (CI)

```bash
#!/bin/bash
# tests/ci_orchestrator_scenarios.sh

set -e

# Scenario 1: All configs present, all runs succeed
pytest tests/test_experiment_orchestrators.py -k "test_experiment_huber_e2e"

# Scenario 2: Missing data file
rm data/demo_imu.npz
! python scripts/experiment_huber_tumvi.py  # Should exit 1
echo "✓ Correctly rejected missing data"

# Scenario 3: Corrupted metrics JSON
echo "{ broken json" > runs/demo/metrics.json
! python scripts/compare_models_statistical.py --reports runs/demo/metrics.json --names test --outdir /tmp
echo "✓ Correctly rejected malformed JSON"
```

---

## Performance Optimizations

### 1. Parallel Experiment Execution

**Current**: All 12 experiments in experiment_huber_tumvi.py run serially (1-2 hours).

**Optimization**: Parallelize with ProcessPoolExecutor:
```python
from concurrent.futures import ProcessPoolExecutor, as_completed

def main() -> int:
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(run_experiment, config): config
            for config in EXPERIMENTS
        }
        results = []
        for future in as_completed(futures):
            result = future.result()
            if result:
                results.append(result)
    # ... rest of main
```

**Caveat**: Requires output dirs to be unique per experiment (addresses Issue 1.4).

### 2. Caching Trained Models

**Current**: Each experiment trains from scratch.

**Optimization**: Share trained backbone across loss variants:
```python
# Train base model once
base_model = train_baseline(config)

# Finetune with different loss functions
for delta in [0.001, 0.005, 0.01]:
    finetune_with_loss(base_model, loss_fn="huber", delta=delta)
```

**Requires**: Refactoring training script to support resumption from checkpoint.

### 3. Early Stopping on Poor Folds

**Current**: experiment_multi_euroc.py evaluates all 5 sequences even if early folds fail.

**Optimization**: Stop after first success:
```python
if not seq_results:
    console.print(f"[yellow]No eval results for {model}, skipping[/yellow]")
    continue
```

**Status**: Already partially implemented (continues if seq result is None).

---

## Documentation Improvements

### 1. Add ORCHESTRATION.md

Create `/docs/ORCHESTRATION.md`:

```markdown
# Experiment Orchestration

## Overview
Three orchestrator scripts manage multi-config experiments:
- `experiment_huber_tumvi.py` — 12 loss configurations on TUM-VI
- `experiment_multi_euroc.py` — 3 architectures on 5 EuRoC sequences
- `compare_models_statistical.py` — Cross-model statistical tests

## Pre-flight Checks
Before running orchestrators:
1. Verify data files exist
2. Verify config files exist
3. Check disk space
4. Set GPU memory limits

## Understanding Output
Each orchestrator creates:
- `{outdir}/summary.json` — Top-level results + failed tags
- `{outdir}/{model}/{metrics.json}` — Per-fold or per-model metrics
- `{outdir}/{model}/train_report.json` — Training diagnostics

## Debugging Failures
If orchestrator fails:
1. Check exit code: `echo $?`
2. Examine summary.json for failed tags
3. Inspect subprocess stderr in that tag's metrics.json
4. Re-run single experiment manually
```

### 2. Add Docstrings to Functions

```python
def run_training(config: ExperimentConfig) -> bool:
    """Execute single training job via subprocess.

    Args:
        config: Experiment configuration with model type, loss, hyperparams.

    Returns:
        True if subprocess exited 0, False otherwise.

    Side Effects:
        Writes model.pt, train_report.json, normalizer.npz to outdir.
        Prints progress and error messages to console.

    Raises:
        FileNotFoundError: If config_path or scripts/train_mlp_bias_predictor.py not found.

    Notes:
        - Subprocess timeout is 3600s (1 hour)
        - All output is captured; on failure, stderr is printed to console
    """
```

---

## Summary Table

| Script | Critical Issues | Major Issues | Minor Issues | Est. Fix Time |
|--------|-----------------|--------------|--------------|---------------|
| experiment_huber_tumvi.py | 5 | 3 | 3 | 4-6 hours |
| experiment_multi_euroc.py | 6 | 2 | 2 | 5-7 hours |
| compare_models_statistical.py | 6 | 2 | 2 | 3-5 hours |
| **Total** | **17** | **7** | **7** | **12-18 hours** |

**Overall Assessment**: Production-ready foundation with important edge cases to address. Recommend implementing CRITICAL fixes before running on real infrastructure. MAJOR fixes should follow in next sprint.

---

## Next Steps

1. **Immediate** (next 24 hours):
   - Fix exit code in compare_models_statistical.py (Issue 3.1)
   - Add subprocess timeouts to all scripts (Issues 1.2, 2.6)
   - Add metrics validation to experiment_huber_tumvi.py (Issue 1.3)

2. **Short term** (next week):
   - Create shared orchestration utility module
   - Implement pre-flight checks for all scripts
   - Add comprehensive error context to logs

3. **Medium term** (next sprint):
   - Add unit tests for all orchestrators
   - Implement parallel execution for speed
   - Add GitHub Actions integration examples

4. **Long term** (future):
   - Replace hardcoded parameters with configuration management system
   - Implement experiment result caching/resumption
   - Add web dashboard for monitoring long-running experiments
