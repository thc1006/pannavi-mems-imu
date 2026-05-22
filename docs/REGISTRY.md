# Dataset Registry

The dataset registry automatically tracks all `.npz` datasets with rich metadata.

## Quick Start

### Generate Registry

```python
from pathlib import Path
from mems_ai_calibration.registry import scan_datasets, write_registry

# Scan data/ directory and generate manifest
entries = scan_datasets(Path("data"))
write_registry(entries, Path("dataset_manifest.json"))
```

### Load Registry

```python
from pathlib import Path
from mems_ai_calibration.registry import load_registry

# Load existing registry
entries = load_registry(Path("dataset_manifest.json"))

for entry in entries:
    print(f"{entry.name}: {entry.n_samples} samples @ {1/entry.dt_s:.1f} Hz")
```

## Metadata Fields

Each `DatasetEntry` contains:

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Dataset identifier (e.g., "tumvi_room1") |
| `path` | `str` | Relative path from project root |
| `source` | `str` | Data source: "synthetic", "tumvi", "euroc", "custom" |
| `sha256` | `str` | First 16 chars of SHA256 hash (for integrity checks) |
| `n_samples` | `int` | Number of timesteps |
| `duration_s` | `float` | Duration in seconds (t[-1] - t[0]) |
| `dt_s` | `float` | Median timestep (in seconds) |
| `has_bias_true` | `bool` | True if bias_true contains non-zero values |
| `created_at` | `str` | ISO timestamp (file mtime) |

## CLI Usage

```bash
# Generate registry for data/ directory
uv run python -c "
from pathlib import Path
from mems_ai_calibration.registry import scan_datasets, write_registry

entries = scan_datasets(Path('data'))
write_registry(entries, Path('dataset_manifest.json'))
print(f'Generated registry with {len(entries)} datasets')
"

# Display registry
uv run python -c "
from pathlib import Path
from mems_ai_calibration.registry import load_registry

entries = load_registry(Path('dataset_manifest.json'))
for e in entries:
    hz = 1/e.dt_s if e.dt_s > 0 else 0
    print(f'{e.name:20s} | {e.n_samples:6d} samples | {e.duration_s:6.1f}s | {hz:6.1f} Hz | {e.source:10s}')
"
```

## Source Inference Rules

The `source` field is automatically inferred from filename/path:

- Contains "tumvi" → `"tumvi"`
- Contains "euroc" → `"euroc"`
- Contains "synthetic" or "demo" → `"synthetic"`
- Otherwise → `"custom"`

## Registry File Format

The `dataset_manifest.json` uses a versioned format:

```json
{
  "version": "1.0",
  "generated_at": "2026-02-06T15:34:59.170743+00:00",
  "datasets": [
    {
      "name": "demo_imu",
      "path": "data/demo_imu.npz",
      "source": "synthetic",
      "sha256": "1b6b20b777b3fa8a",
      "n_samples": 12001,
      "duration_s": 120.0,
      "dt_s": 0.01,
      "has_bias_true": true,
      "created_at": "2026-02-06T15:01:41.332561+00:00"
    }
  ]
}
```

## Use Cases

### 1. Dataset Integrity Verification

```python
from pathlib import Path
from mems_ai_calibration.registry import compute_dataset_entry, load_registry

# Load existing registry
entries = load_registry(Path("dataset_manifest.json"))
registry_map = {e.name: e.sha256 for e in entries}

# Verify a dataset hasn't changed
entry = compute_dataset_entry(Path("data/demo_imu.npz"))
if entry.sha256 != registry_map.get(entry.name):
    print(f"WARNING: {entry.name} has been modified!")
```

### 2. Dataset Selection for Training

```python
from pathlib import Path
from mems_ai_calibration.registry import load_registry

# Load registry
entries = load_registry(Path("dataset_manifest.json"))

# Filter for TUM-VI datasets with duration > 120s
tumvi_long = [e for e in entries if e.source == "tumvi" and e.duration_s > 120]
print(f"Found {len(tumvi_long)} TUM-VI sequences > 120s")

# Select datasets with ground truth bias
with_bias = [e for e in entries if e.has_bias_true]
print(f"Found {len(with_bias)} datasets with bias_true")
```

### 3. Dataset Statistics

```python
from pathlib import Path
from mems_ai_calibration.registry import load_registry

entries = load_registry(Path("dataset_manifest.json"))

# Compute aggregate statistics
total_samples = sum(e.n_samples for e in entries)
total_duration = sum(e.duration_s for e in entries)
avg_rate = sum(1/e.dt_s for e in entries) / len(entries)

print(f"Total: {len(entries)} datasets")
print(f"Total samples: {total_samples:,}")
print(f"Total duration: {total_duration:.1f}s ({total_duration/3600:.1f}h)")
print(f"Average rate: {avg_rate:.1f} Hz")
```

## Integration with Training Pipeline

The registry can be used in `training.py` to track which dataset was used:

```python
from mems_ai_calibration.registry import compute_dataset_entry

# In training script
dataset_entry = compute_dataset_entry(Path(data_path))

# Store in manifest.json
manifest = {
    "data": {
        "path": dataset_entry.path,
        "sha256": dataset_entry.sha256,
        "n_samples": dataset_entry.n_samples,
        "duration_s": dataset_entry.duration_s,
        "source": dataset_entry.source,
    }
}
```

## Testing

Run registry tests:

```bash
uv run pytest tests/test_registry.py -v
```

Current test coverage: 14 tests covering:
- Metadata computation
- SHA256 determinism
- Source inference (tumvi, euroc, synthetic, custom)
- Bias detection
- Dataset scanning
- Registry write/load round-trip
- Edge cases (empty dir, missing keys, single sample)
