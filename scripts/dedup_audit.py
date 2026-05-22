#!/usr/bin/env python3
"""Deterministic dedup audit for supplementary/ cv_report.json files.

Two methods:
  1. SHA256 byte-identical dedup
  2. Semantic fingerprint dedup (model, dataset, loss, seed, physics, OOD,
     huber_delta, noise, n_folds, metrics)

Handles two known JSON schemas:
  Schema A: config.{dataset_name, loss_fn, physics_weight, ood_enabled, noise_type, noise_std}
  Schema B: config.train.{loss_fn, physics_loss_weight, enable_ood_gate, huber_delta}
            + dataset inferred from filepath

Run: uv run python3 scripts/dedup_audit.py
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def detect_schema(config: dict) -> str:
    """Detect which JSON schema this cv_report uses."""
    if "dataset_name" in config:
        return "A"
    if "train" in config and isinstance(config["train"], dict) and config["train"]:
        return "B"
    if "train_cfg" in config:
        return "A"  # has train_cfg but dataset_name — still schema A variant
    return "B"  # fallback


def extract_field(r: dict, path_str: str) -> dict:
    """Extract all fingerprint fields from a cv_report.json, handling both schemas."""
    config = r.get("config", {})
    schema = detect_schema(config)
    train = config.get("train", {}) if schema == "B" else {}

    # --- model ---
    model = r.get("model_type", "unknown")

    # --- seed ---
    seed = config.get("seed", train.get("seed", -1))

    # --- dataset ---
    dataset = config.get("dataset_name", "")
    if not dataset:
        pl = path_str.lower()
        if "euroc" in pl:
            dataset = "euroc"
        elif "tumvi" in pl or "tum_vi" in pl or "tum-vi" in pl:
            dataset = "tumvi"
        else:
            dataset = "unknown"

    # --- loss_fn ---
    if schema == "A":
        loss = config.get("loss_fn", "mse")
    else:
        loss = train.get("loss_fn", config.get("loss_fn", "mse"))

    # --- physics (PINN weight) ---
    if schema == "A":
        physics = config.get("physics_weight", 0.0)
    else:
        physics = train.get("physics_loss_weight", 0.0)
    if physics is None:
        physics = 0.0

    # --- OOD ---
    if schema == "A":
        ood = bool(config.get("ood_enabled", False))
    else:
        ood = bool(train.get("enable_ood_gate", False))

    # --- huber_delta ---
    if schema == "A":
        huber_delta = config.get("huber_delta", 1.0)
    else:
        huber_delta = train.get("huber_delta", 1.0)
    if huber_delta is None:
        huber_delta = 1.0

    # --- noise ---
    if schema == "A":
        noise_type = config.get("noise_type", "none")
        noise_std = config.get("noise_std", 0.0)
    else:
        noise_type = train.get("noise_type", "none")
        noise_std = train.get("noise_std", 0.0)
    if noise_type is None:
        noise_type = "none"
    if noise_std is None:
        noise_std = 0.0

    # --- metrics ---
    imp = r.get("mean_improvement_pct", -9999.0)
    err = r.get("mean_final_error_deg", -9999.0)
    folds = r.get("folds", r.get("fold_results", []))
    n_folds = r.get("n_folds", len(folds))

    return {
        "schema": schema,
        "model": model,
        "dataset": dataset,
        "loss": loss,
        "seed": seed,
        "physics": float(physics),
        "ood": ood,
        "huber_delta": float(huber_delta),
        "noise_type": noise_type,
        "noise_std": float(noise_std),
        "n_folds": n_folds,
        "imp": round(float(imp), 4),
        "err": round(float(err), 4),
    }


def make_fingerprint(fields: dict) -> tuple:
    """Create a hashable fingerprint tuple from extracted fields."""
    return (
        fields["model"],
        fields["dataset"],
        fields["loss"],
        fields["seed"],
        fields["physics"],
        fields["ood"],
        fields["huber_delta"],
        fields["noise_type"],
        fields["noise_std"],
        fields["n_folds"],
        fields["imp"],
        fields["err"],
    )


PRE_C8_MARKERS = [
    "mx_confirmatory_lstm10",
    "mx_submission_midhigh",
    "mx_confirmatory_mlp5",
    "mx_confirmatory_tcn5",
    "mx_pinn_sweep_lstm",
    "pre_c8",
]


def get_era(path_str: str) -> str:
    for marker in PRE_C8_MARKERS:
        if marker in path_str:
            return "pre_c8"
    return "post_c8"


def main():
    base = Path("supplementary")
    reports = sorted(base.rglob("cv_report.json"))
    total = len(reports)
    print(f"Total cv_report.json files: {total}")

    # ========== METHOD 1: SHA256 ==========
    sha_groups = defaultdict(list)
    for p in reports:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sha_groups[h].append(str(p))

    sha_unique = len(sha_groups)
    sha_dups = total - sha_unique
    print(f"\n=== Method 1: SHA256 byte-identical ===")
    print(f"  Unique hashes: {sha_unique}")
    print(f"  Duplicate files: {sha_dups}")

    # ========== METHOD 2: Semantic fingerprint ==========
    fp_groups = defaultdict(list)
    parse_errors = []

    for p in reports:
        try:
            r = json.loads(p.read_text())
            fields = extract_field(r, str(p))
            fp = make_fingerprint(fields)
            era = get_era(str(p))
            fp_groups[fp].append({"path": str(p), "era": era, "fields": fields})
        except Exception as e:
            parse_errors.append((str(p), str(e)))

    fp_unique = len(fp_groups)
    fp_dups = total - fp_unique - len(parse_errors)
    print(f"\n=== Method 2: Semantic fingerprint ===")
    print(f"  Unique fingerprints: {fp_unique}")
    print(f"  Duplicate files: {fp_dups}")
    print(f"  Parse errors: {len(parse_errors)}")

    if parse_errors:
        for path, err in parse_errors:
            print(f"    ERROR: {path}: {err}")

    # ========== SELECT KEEP vs DELETE ==========
    to_keep = []
    to_delete = []

    for fp, entries in fp_groups.items():
        if len(entries) == 1:
            to_keep.append(entries[0])
            continue
        # Prefer post_c8, then shorter path
        sorted_entries = sorted(
            entries,
            key=lambda x: (0 if x["era"] == "post_c8" else 1, len(x["path"])),
        )
        to_keep.append(sorted_entries[0])
        to_delete.extend(sorted_entries[1:])

    # ========== VERIFY: every delete has a match in keep ==========
    keep_shas = set()
    for entry in to_keep:
        h = hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()
        keep_shas.add(h)

    # Also build keep fingerprint set
    keep_fps = set()
    for entry in to_keep:
        fp = make_fingerprint(entry["fields"])
        keep_fps.add(fp)

    verified_sha = 0
    verified_fp = 0
    unverified = 0
    for entry in to_delete:
        h = hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()
        if h in keep_shas:
            verified_sha += 1
        else:
            fp = make_fingerprint(entry["fields"])
            if fp in keep_fps:
                verified_fp += 1
            else:
                unverified += 1
                print(f"  *** UNVERIFIED DELETE: {entry['path']}")

    print(f"\n=== Verification ===")
    print(f"  To keep: {len(to_keep)}")
    print(f"  To delete: {len(to_delete)}")
    print(f"  Verified by SHA256: {verified_sha}")
    print(f"  Verified by fingerprint: {verified_fp}")
    print(f"  UNVERIFIED: {unverified}")

    # ========== ERA BREAKDOWN ==========
    keep_post = sum(1 for e in to_keep if e["era"] == "post_c8")
    keep_pre = sum(1 for e in to_keep if e["era"] == "pre_c8")
    print(f"\n=== Era breakdown (kept) ===")
    print(f"  Post-C8: {keep_post}")
    print(f"  Pre-C8 only: {keep_pre}")

    # ========== DIRECTORY SUMMARY ==========
    keep_dirs = Counter()
    del_dirs = Counter()
    for e in to_keep:
        top = e["path"].split("/")[1]
        keep_dirs[top] += 1
    for e in to_delete:
        top = e["path"].split("/")[1]
        del_dirs[top] += 1

    print(f"\n=== Directory summary ===")
    all_dirs = sorted(set(list(keep_dirs.keys()) + list(del_dirs.keys())))
    full_delete_dirs = []
    for d in all_dirs:
        k = keep_dirs.get(d, 0)
        dl = del_dirs.get(d, 0)
        pct = dl / (k + dl) * 100 if (k + dl) > 0 else 0
        tag = " *** 100% DUP ***" if k == 0 and dl > 0 else ""
        print(f"  {d:<55} keep={k:>4}  del={dl:>4}  ({pct:.0f}% dup){tag}")
        if k == 0 and dl > 0:
            full_delete_dirs.append(d)

    # ========== FULL-DELETE DIR SAFETY CHECK ==========
    # For dirs marked 100% dup, verify every file (including the "primary"
    # representative that our algorithm kept IN that dir) has a SHA copy outside
    print(f"\n=== Full-delete directory safety check ===")
    # Build global SHA map
    global_sha = defaultdict(list)
    for p in reports:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        global_sha[h].append(str(p))

    for d in full_delete_dirs:
        dir_reports = [p for p in reports if str(p).split("/")[1] == d]
        all_safe = True
        for p in dir_reports:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            outside = [x for x in global_sha[h] if x.split("/")[1] != d]
            if not outside:
                print(f"  *** UNSAFE: {p} has no copy outside {d}/")
                all_safe = False
        status = "SAFE" if all_safe else "*** UNSAFE ***"
        print(f"  {d}: {len(dir_reports)} files → {status}")

    # ========== SCHEMA DISTRIBUTION ==========
    schema_count = Counter()
    for fp, entries in fp_groups.items():
        for e in entries:
            schema_count[e["fields"]["schema"]] += 1
    print(f"\n=== Schema distribution ===")
    for s, c in schema_count.most_common():
        print(f"  Schema {s}: {c}")

    # ========== FINAL ==========
    print(f"\n{'='*60}")
    print(f"FINAL RESULT")
    print(f"  Total files: {total}")
    print(f"  SHA256 unique: {sha_unique}")
    print(f"  Fingerprint unique: {fp_unique}")
    print(f"  To delete: {len(to_delete)} ({len(to_delete)/total*100:.1f}%)")
    print(f"  Unverified: {unverified}")
    print(f"{'='*60}")

    if unverified > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
