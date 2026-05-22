"""TDD RED: Tests for lora_sweep.py — LoRA sweep planning with finetune/eval job generation."""

from __future__ import annotations

import pytest
from pathlib import Path


class TestPlanLoraSweep:
    """Tests for plan_lora_sweep function that generates LoRA sweep job configurations."""

    def test_returns_list_of_jobs(self, tmp_path):
        """Should return a list of job dictionaries."""
        # Arrange: Create dummy dataset files
        dataset_files = [
            tmp_path / "dataset_a.npz",
            tmp_path / "dataset_b.npz",
        ]
        for f in dataset_files:
            f.touch()
        
        pretrained_path = tmp_path / "pretrained.pt"
        pretrained_path.touch()
        
        # Import will fail since module doesn't exist yet (TDD RED)
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cuda:0",
            epochs=10,
            lr=1e-4,
            batch_size=32,
            seq_len=50,
            num_workers=4,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=True,
        )
        
        # Assert
        assert isinstance(jobs, list)
        assert len(jobs) > 0

    def test_derives_dataset_names_from_file_stems(self, tmp_path):
        """Dataset names should be derived from file stems (filename without extension)."""
        # Arrange
        dataset_files = [
            tmp_path / "euroc_mh01.npz",
            tmp_path / "tumvi_room1.npz",
        ]
        for f in dataset_files:
            f.touch()
        
        pretrained_path = tmp_path / "base_model.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
        )
        
        # Assert: Check that dataset names appear in jobs
        # Jobs should have 'name' or 'dataset_name' field
        job_names = [job.get("name", job.get("dataset_name", "")) for job in jobs]
        assert any("euroc_mh01" in name for name in job_names)
        assert any("tumvi_room1" in name for name in job_names)

    def test_generates_finetune_and_eval_jobs_per_dataset(self, tmp_path):
        """Each dataset should produce both finetune and eval jobs."""
        # Arrange
        dataset_files = [tmp_path / "dataset_x.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "model.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
        )
        
        # Assert: Should have at least 2 jobs per dataset (finetune + eval)
        assert len(jobs) >= 2
        
        # Check job types or names indicate finetune/eval
        job_names = [job.get("name", "") for job in jobs]
        has_finetune = any("finetune" in name.lower() and "eval" not in name.lower() for name in job_names)
        has_eval = any("eval" in name.lower() for name in job_names)
        assert has_finetune, f"No finetune job found in: {job_names}"
        assert has_eval, f"No eval job found in: {job_names}"

    def test_finetune_outdir_naming_convention(self, tmp_path):
        """Finetune job output directory should be named 'finetune_{dataset_name}'."""
        # Arrange
        dataset_files = [tmp_path / "my_dataset.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "model.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
        )
        
        # Assert: Find finetune job(s) and check outdir
        finetune_jobs = [j for j in jobs if "finetune" in j.get("name", "").lower() and "eval" not in j.get("name", "").lower()]
        assert len(finetune_jobs) > 0, "No finetune job found"
        
        for job in finetune_jobs:
            cmd = job.get("command", [])
            outdir_arg = None
            for i, arg in enumerate(cmd):
                if arg == "--outdir" and i + 1 < len(cmd):
                    outdir_arg = cmd[i + 1]
                    break
            
            assert outdir_arg is not None, f"--outdir not found in command: {cmd}"
            assert "finetune_my_dataset" in outdir_arg, f"Expected 'finetune_my_dataset' in outdir: {outdir_arg}"

    def test_eval_outdir_naming_convention(self, tmp_path):
        """Eval job output directory should be named 'finetune_{dataset_name}_eval'."""
        # Arrange
        dataset_files = [tmp_path / "test_data.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "model.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
        )
        
        # Assert: Find eval job(s) and check outdir
        eval_jobs = [j for j in jobs if "eval" in j.get("name", "").lower()]
        assert len(eval_jobs) > 0, "No eval job found"
        
        for job in eval_jobs:
            cmd = job.get("command", [])
            outdir_arg = None
            for i, arg in enumerate(cmd):
                if arg == "--outdir" and i + 1 < len(cmd):
                    outdir_arg = cmd[i + 1]
                    break
            
            assert outdir_arg is not None, f"--outdir not found in command: {cmd}"
            assert "finetune_test_data_eval" in outdir_arg, f"Expected 'finetune_test_data_eval' in outdir: {outdir_arg}"

    def test_command_includes_required_arguments(self, tmp_path):
        """Job commands should include all required CLI arguments."""
        # Arrange
        dataset_files = [tmp_path / "data.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "model.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cuda:0",
            epochs=50,
            lr=2e-4,
            batch_size=64,
            seq_len=100,
            num_workers=8,
            pin_memory=True,
            prefetch_factor=4,
            persistent_workers=True,
        )
        
        # Assert: Check that all required args are present
        required_args = [
            "--dataset",
            "--pretrained",
            "--outdir",
            "--device",
            "--epochs",
            "--lr",
            "--batch-size",
            "--seq-len",
            "--num-workers",
            "--pin-memory",
            "--prefetch-factor",
            "--persistent-workers",
        ]
        
        for job in jobs:
            cmd = job.get("command", [])
            cmd_str = " ".join(cmd)
            
            for arg in required_args:
                assert arg in cmd_str, f"Required argument '{arg}' missing in command: {cmd}"

    def test_command_argument_values_match_inputs(self, tmp_path):
        """Command argument values should match input parameters."""
        # Arrange
        dataset_files = [tmp_path / "sample.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "checkpoint.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cuda:1",
            epochs=25,
            lr=5e-5,
            batch_size=16,
            seq_len=75,
            num_workers=2,
            pin_memory=False,
            prefetch_factor=3,
            persistent_workers=False,
        )
        
        # Assert: Extract and verify argument values
        for job in jobs:
            cmd = job.get("command", [])
            
            # Helper to find arg value
            def get_arg_value(arg_name):
                for i, arg in enumerate(cmd):
                    if arg == arg_name and i + 1 < len(cmd):
                        return cmd[i + 1]
                return None
            
            assert get_arg_value("--device") == "cuda:1"
            assert get_arg_value("--epochs") == "25"
            assert get_arg_value("--lr") == "5e-05" or get_arg_value("--lr") == "0.00005"
            assert get_arg_value("--batch-size") == "16"
            assert get_arg_value("--seq-len") == "75"
            assert get_arg_value("--num-workers") == "2"
            
            # Boolean flags
            if "--pin-memory" in cmd:
                # If flag present, should be False or have value "false"
                pin_mem_val = get_arg_value("--pin-memory")
                if pin_mem_val:
                    assert pin_mem_val.lower() in ["false", "0"]
            
            assert get_arg_value("--prefetch-factor") == "3"
            
            if "--persistent-workers" in cmd:
                persist_val = get_arg_value("--persistent-workers")
                if persist_val:
                    assert persist_val.lower() in ["false", "0"]

    def test_multiple_datasets_generate_multiple_job_pairs(self, tmp_path):
        """Multiple datasets should generate multiple finetune/eval job pairs."""
        # Arrange
        dataset_files = [
            tmp_path / "ds1.npz",
            tmp_path / "ds2.npz",
            tmp_path / "ds3.npz",
        ]
        for f in dataset_files:
            f.touch()
        
        pretrained_path = tmp_path / "model.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
        )
        
        # Assert: Should have at least 2 jobs per dataset (3 datasets = 6 jobs minimum)
        assert len(jobs) >= 6, f"Expected at least 6 jobs (3 datasets × 2), got {len(jobs)}"
        
        # Verify each dataset appears in job names
        job_names_str = " ".join([job.get("name", "") for job in jobs])
        for ds_file in dataset_files:
            ds_name = ds_file.stem
            assert ds_name in job_names_str, f"Dataset '{ds_name}' not found in job names"

    def test_pretrained_path_passed_to_finetune_command(self, tmp_path):
        """Finetune command should reference the pretrained checkpoint path."""
        # Arrange
        dataset_files = [tmp_path / "data.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "my_pretrained.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
        )
        
        # Assert: Finetune job should have --pretrained with correct path
        finetune_jobs = [j for j in jobs if "finetune" in j.get("name", "").lower() and "eval" not in j.get("name", "").lower()]
        assert len(finetune_jobs) > 0
        
        for job in finetune_jobs:
            cmd = job.get("command", [])
            cmd_str = " ".join(cmd)
            assert str(pretrained_path) in cmd_str or "my_pretrained.pt" in cmd_str

    def test_eval_command_references_finetuned_checkpoint(self, tmp_path):
        """Eval command should reference the finetuned checkpoint from finetune job."""
        # Arrange
        dataset_files = [tmp_path / "eval_test.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "base.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
        )
        
        # Assert: Eval job should have --pretrained pointing to finetune output
        eval_jobs = [j for j in jobs if "eval" in j.get("name", "").lower()]
        assert len(eval_jobs) > 0
        
        for job in eval_jobs:
            cmd = job.get("command", [])
            
            # Find --pretrained value
            pretrained_arg = None
            for i, arg in enumerate(cmd):
                if arg == "--pretrained" and i + 1 < len(cmd):
                    pretrained_arg = cmd[i + 1]
                    break
            
            assert pretrained_arg is not None
            # Should reference the finetune output directory
            assert "finetune_" in pretrained_arg, f"Expected eval to reference finetune output: {pretrained_arg}"

    def test_dataset_path_in_command(self, tmp_path):
        """Commands should include the dataset file path."""
        # Arrange
        dataset_files = [tmp_path / "specific_dataset.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "model.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
        )
        
        # Assert
        for job in jobs:
            cmd = job.get("command", [])
            cmd_str = " ".join(cmd)
            assert "specific_dataset.npz" in cmd_str or str(dataset_files[0]) in cmd_str

    def test_label_denoise_savgol_parameters_in_finetune_command(self, tmp_path):
        """When label_denoise='savgol' is specified, finetune command should include savgol parameters."""
        # Arrange
        dataset_files = [tmp_path / "denoise_test.npz"]
        dataset_files[0].touch()
        
        pretrained_path = tmp_path / "model.pt"
        pretrained_path.touch()
        
        from mems_ai_calibration.experiments.lora_sweep import plan_lora_sweep
        
        # Act
        jobs = plan_lora_sweep(
            dataset_files=[str(f) for f in dataset_files],
            pretrained_ckpt=str(pretrained_path),
            output_base=str(tmp_path / "runs"),
            device="cpu",
            label_denoise="savgol",
            savgol_window=21,
            savgol_polyorder=2,
        )
        
        # Assert: Find finetune job(s) and check for label denoise arguments
        finetune_jobs = [j for j in jobs if "finetune" in j.get("name", "").lower() and "eval" not in j.get("name", "").lower()]
        assert len(finetune_jobs) > 0, "No finetune job found"
        
        for job in finetune_jobs:
            cmd = job.get("command", [])
            cmd_str = " ".join(cmd)
            
            # Check that all required label denoise parameters are present
            assert "--label-denoise" in cmd, f"Missing --label-denoise in command: {cmd}"
            assert "savgol" in cmd_str, f"Missing 'savgol' value in command: {cmd_str}"
            assert "--savgol-window" in cmd, f"Missing --savgol-window in command: {cmd}"
            assert "21" in cmd_str, f"Missing savgol_window value '21' in command: {cmd_str}"
            assert "--savgol-polyorder" in cmd, f"Missing --savgol-polyorder in command: {cmd}"
            assert "2" in cmd_str, f"Missing savgol_polyorder value '2' in command: {cmd_str}"
