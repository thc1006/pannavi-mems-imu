#!/usr/bin/env python3
"""Deploy PINN confirmatory study to MetaCentrum HPC.

Handles: SSH connect, dir setup, file upload (SFTP), venv creation, PBS submit.
"""

import paramiko
import os
import sys
import stat
from pathlib import Path

HOST = "skirit.ics.muni.cz"
USER = "thc1006"
PASS = "Kinoshita15@"
HOME = "/storage/brno2/home/thc1006"
WORK = f"{HOME}/mems"

# Files to upload
DATA_FILES = [
    "data/euroc_V1_02.npz",
    "data/euroc_V1_03.npz",
    "data/euroc_V2_01.npz",
    "data/euroc_V2_02.npz",
    "data/euroc_V2_03.npz",
    "data/tumvi_room1.npz",
    "data/tumvi_room2.npz",
    "data/tumvi_room3.npz",
    "data/tumvi_room4.npz",
    "data/tumvi_room5.npz",
    "data/tumvi_room6.npz",
]

# Source tree - collect all .py files
def collect_source_files(base: Path) -> list[str]:
    files = []
    for p in sorted(base.rglob("*.py")):
        files.append(str(p.relative_to(base.parent.parent)))
    return files


def ssh_exec(client, cmd, check=True):
    """Execute command and return output."""
    stdin, stdout, stderr = client.exec_command(cmd)
    rc = stdout.channel.recv_exit_status()
    out = stdout.read().decode()
    err = stderr.read().decode()
    if check and rc != 0:
        print(f"  FAIL (rc={rc}): {cmd[:80]}")
        print(f"  stderr: {err[:300]}")
        return None
    return out


def sftp_upload_file(sftp, local_path, remote_path):
    """Upload a single file, creating parent dirs as needed."""
    remote_dir = os.path.dirname(remote_path)
    # Ensure remote directory exists
    _sftp_makedirs(sftp, remote_dir)
    sftp.put(local_path, remote_path)


def _sftp_makedirs(sftp, remote_dir):
    """Recursively create remote directories."""
    dirs_to_create = []
    d = remote_dir
    while d and d != "/":
        try:
            sftp.stat(d)
            break  # exists
        except FileNotFoundError:
            dirs_to_create.append(d)
            d = os.path.dirname(d)
    for d in reversed(dirs_to_create):
        try:
            sftp.mkdir(d)
        except Exception:
            pass  # might already exist in race


def main():
    base = Path(__file__).resolve().parent.parent
    os.chdir(base)

    print(f"=== MetaCentrum Deployment ===")
    print(f"Local base: {base}")
    print(f"Remote: {USER}@{HOST}:{WORK}")
    print()

    # Connect
    print("[1/6] Connecting to MetaCentrum...")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=22, username=USER, password=PASS,
                   timeout=15, look_for_keys=False, allow_agent=False)
    print("  Connected!")

    # Create directory structure
    print("[2/6] Creating directories...")
    dirs = [
        f"{WORK}", f"{WORK}/data", f"{WORK}/src",
        f"{WORK}/src/mems_ai_calibration",
        f"{WORK}/src/mems_ai_calibration/models",
        f"{WORK}/src/mems_ai_calibration/converters",
        f"{WORK}/src/mems_ai_calibration/filters",
        f"{WORK}/src/mems_ai_calibration/smoothing",
        f"{WORK}/src/mems_ai_calibration/analysis",
        f"{WORK}/scripts",
        f"{WORK}/runs/pinn_confirmatory",
        f"{WORK}/runs/pinn_shuffle_control",
        f"{WORK}/logs",
        f"{WORK}/configs",
    ]
    for d in dirs:
        ssh_exec(client, f"mkdir -p {d}", check=False)
    print("  Done!")

    # Upload files via SFTP
    print("[3/6] Uploading files...")
    sftp = client.open_sftp()

    # Data files
    for f in DATA_FILES:
        local = str(base / f)
        remote = f"{WORK}/{f}"
        if os.path.exists(local):
            sftp_upload_file(sftp, local, remote)
            size = os.path.getsize(local)
            print(f"  {f} ({size//1024}KB)")
        else:
            print(f"  SKIP (not found): {f}")

    # Source code
    src_dir = base / "src" / "mems_ai_calibration"
    src_files = collect_source_files(src_dir)
    for f in src_files:
        local = str(base / f)
        remote = f"{WORK}/{f}"
        sftp_upload_file(sftp, local, remote)
    print(f"  {len(src_files)} source files uploaded")

    # Scripts
    scripts = [
        "scripts/run_pinn_confirmatory.py",
    ]
    for f in scripts:
        local = str(base / f)
        remote = f"{WORK}/{f}"
        sftp_upload_file(sftp, local, remote)
        print(f"  {f}")

    # Configs
    for cfg in (base / "configs").glob("*.yaml"):
        sftp_upload_file(sftp, str(cfg), f"{WORK}/configs/{cfg.name}")
    print(f"  configs uploaded")

    # pyproject.toml and setup files
    for f in ["pyproject.toml", "setup.py", "setup.cfg"]:
        local = str(base / f)
        if os.path.exists(local):
            sftp_upload_file(sftp, local, f"{WORK}/{f}")
            print(f"  {f}")

    sftp.close()
    print()

    # Create setup script
    print("[4/6] Setting up Python environment...")
    setup_script = f"""#!/bin/bash
set -e
cd {WORK}

# Use module system
source /etc/profile.d/modules.sh 2>/dev/null || true
export MODULEPATH=/software/modules/:/software/meta-modules/
module load python/3.11.11
module load cuda/12.6.1

# Create venv if not exists
if [ ! -f env/bin/activate ]; then
    echo "Creating venv..."
    python3 -m venv env
    source env/bin/activate
    pip install --upgrade pip
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    pip install numpy scipy pyyaml
    echo "Venv created!"
else
    source env/bin/activate
    echo "Venv exists, checking PyTorch..."
fi

python3 -c "import torch; print(f'PyTorch {{torch.__version__}}, CUDA {{torch.cuda.is_available()}}')"
echo "Setup done!"
"""
    ssh_exec(client, f"cat > {WORK}/setup_env.sh << 'SETUPEOF'\n{setup_script}\nSETUPEOF", check=False)
    ssh_exec(client, f"chmod +x {WORK}/setup_env.sh", check=False)

    # Run setup
    print("  Running setup (installing PyTorch, ~2-3 min)...")
    out = ssh_exec(client, f"bash -l {WORK}/setup_env.sh 2>&1", check=False)
    if out:
        for line in out.strip().split('\n')[-10:]:
            print(f"  {line}")
    print()

    # Create PBS job script
    print("[5/6] Creating PBS job script...")
    pbs_script = f"""#!/bin/bash
#PBS -N pinn-confirmatory
#PBS -l select=1:ncpus=16:ngpus=1:mem=64gb:scratch_local=50gb:gpu_mem=40gb
#PBS -l walltime=24:00:00
#PBS -o {WORK}/logs/pbs_confirmatory.out
#PBS -e {WORK}/logs/pbs_confirmatory.err
#PBS -m ae

set -uo pipefail

# Environment
source /etc/profile.d/modules.sh 2>/dev/null || true
export MODULEPATH=/software/modules/:/software/meta-modules/
module load cuda/12.6.1
source {WORK}/env/bin/activate

export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_CUDAGRAPHS=0
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONPATH={WORK}/src:$PYTHONPATH

cd {WORK}

echo "============================================================"
echo "PINN Confirmatory — MetaCentrum PBS Job $PBS_JOBID"
echo "============================================================"
echo "Date:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "Node:    $(hostname)"
echo "Python:  $(python3 --version 2>&1)"
echo "PyTorch: $(python3 -c 'import torch; print(torch.__version__)' 2>&1)"
echo "CUDA:    $(python3 -c 'import torch; print(torch.cuda.get_device_name(0))' 2>&1)"
echo "GPU Mem: $(python3 -c 'import torch; print(f\"{{torch.cuda.get_device_properties(0).total_mem/1e9:.1f}} GB\")' 2>&1)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null
echo "============================================================"

# Phase 1: PINN confirmatory (150 experiments)
echo ""
echo "[Phase 1] PINN Confirmatory (150 experiments)"
echo "Start: $(date '+%H:%M:%S')"
python3 scripts/run_pinn_confirmatory.py \\
    --machine metacentrum \\
    --data-dir data \\
    --output-dir runs/pinn_confirmatory \\
    2>&1 | tee logs/phase1_confirmatory.log

C1=$(find runs/pinn_confirmatory -name cv_report.json 2>/dev/null | wc -l)
echo "Phase 1 done: $C1/150 completed"
echo ""

# Phase 2: Shuffle control (30 experiments, lambda=0 only, no-shuffle)
echo "[Phase 2] Shuffle Control (30 experiments)"
echo "Start: $(date '+%H:%M:%S')"
python3 scripts/run_pinn_confirmatory.py \\
    --machine metacentrum \\
    --data-dir data \\
    --output-dir runs/pinn_shuffle_control \\
    --lambda 0 \\
    --no-shuffle \\
    2>&1 | tee logs/phase2_shuffle.log

C2=$(find runs/pinn_shuffle_control -name cv_report.json 2>/dev/null | wc -l)
echo "Phase 2 done: $C2/30 completed"
echo ""

# Final report
echo "============================================================"
echo "FINAL REPORT"
echo "============================================================"
echo "Completed: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Confirmatory: $C1/150"
echo "Shuffle ctrl: $C2/30"
echo "TOTAL: $(($C1 + $C2))/180"

for m in lstm tcn transformer; do
    for d in euroc tumvi; do
        cc=$(find runs/pinn_confirmatory -name cv_report.json -path "*/${{m}}_${{d}}_*" 2>/dev/null | wc -l)
        sc=$(find runs/pinn_shuffle_control -name cv_report.json -path "*/${{m}}_${{d}}_*" 2>/dev/null | wc -l)
        echo "  ${{m}}x${{d}}: confirm=$cc/25 shuffle=$sc/5"
    done
done
echo "============================================================"
"""
    ssh_exec(client, f"cat > {WORK}/pbs_pinn.sh << 'PBSEOF'\n{pbs_script}\nPBSEOF", check=False)
    ssh_exec(client, f"chmod +x {WORK}/pbs_pinn.sh", check=False)
    print("  PBS script created!")
    print()

    # Submit
    print("[6/6] Submitting PBS job...")
    out = ssh_exec(client, f"bash -l -c 'cd {WORK} && qsub pbs_pinn.sh' 2>&1", check=False)
    if out:
        print(f"  Job submitted: {out.strip()}")
    else:
        print("  Submit may have failed, checking...")

    # Check queue
    out = ssh_exec(client, "qstat -u thc1006 2>&1", check=False)
    if out:
        print(f"  Queue status:\n{out}")

    client.close()
    print("\n=== Deployment complete! ===")


if __name__ == "__main__":
    main()
