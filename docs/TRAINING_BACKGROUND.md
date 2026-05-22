# Background Training Jobs

This project supports disconnected/background training with job metadata persisted under `runs/jobs/`.

## Folder Design

Each background launch creates one directory:

```text
runs/jobs/
  20260215_120501_euroc_lstm_maxperf/
    meta.json      # job id, command, pid, cwd, status, log paths
    pid            # process id
    command.sh     # exact command snapshot
    stdout.log     # standard output
    stderr.log     # standard error
  latest -> 20260215_120501_euroc_lstm_maxperf
```

The actual training artifacts remain in normal run dirs (e.g. `runs/20260215_1205_lstm_euroc/`), while job execution state is tracked in `runs/jobs/`.

## Commands

Start detached job:

```bash
uv run python scripts/bg_job.py start \
  --name euroc_lstm_maxperf \
  --cmd "uv run python scripts/train_mlp_bias_predictor.py --config configs/euroc_lstm_rtx3090_maxperf.yaml --data data/euroc_mh01.npz --outdir runs/20260215_1205_lstm_euroc"
```

Check all jobs:

```bash
uv run python scripts/bg_job.py status
```

Check one job:

```bash
uv run python scripts/bg_job.py status --job-id 20260215_120501_euroc_lstm_maxperf
```

Stop a job:

```bash
uv run python scripts/bg_job.py stop --job-id 20260215_120501_euroc_lstm_maxperf
```

Show full metadata:

```bash
uv run python scripts/bg_job.py show --job-id 20260215_120501_euroc_lstm_maxperf
```

Tail logs:

```bash
tail -f runs/jobs/latest/stdout.log
tail -f runs/jobs/latest/stderr.log
```
