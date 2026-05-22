.PHONY: demo gen train eval experiment research-matrix bg-start bg-status bg-stop lint test clean

PY ?= python
DATA ?= data/demo_imu.npz
RUN ?= runs/demo
CFG ?= configs/demo.yaml
TAG ?=

demo: gen train eval

gen:
	$(PY) scripts/generate_synthetic_imu.py --config $(CFG) --out $(DATA)

train:
	$(PY) scripts/train_mlp_bias_predictor.py --config $(CFG) --data $(DATA) --outdir $(RUN)

eval:
	$(PY) scripts/evaluate_drift.py --config $(CFG) --data $(DATA) --ckpt $(RUN)/model.pt --outdir $(RUN)

# Auto-timestamped experiment (never overwrites previous runs)
experiment:
	$(eval EXP_RUN := runs/$(shell date -u +%Y%m%d_%H%M)_mlp_synthetic$(if $(TAG),_$(TAG),))
	@echo ">>> Experiment dir: $(EXP_RUN)"
	$(PY) scripts/generate_synthetic_imu.py --config $(CFG) --out $(DATA)
	$(PY) scripts/train_mlp_bias_predictor.py --config $(CFG) --data $(DATA) --outdir $(EXP_RUN)
	$(PY) scripts/evaluate_drift.py --config $(CFG) --data $(DATA) --ckpt $(EXP_RUN)/model.pt --outdir $(EXP_RUN)
	@echo ">>> Results: $(EXP_RUN)/metrics.json"
	@cat $(EXP_RUN)/metrics.json

research-matrix:
	uv run python scripts/run_research_matrix.py --runs-root runs/research_matrix

# Background training job helpers
JOB_NAME ?= train_job
JOB_CMD ?= $(PY) scripts/train_mlp_bias_predictor.py --config $(CFG) --data $(DATA) --outdir $(RUN)
JOB_ID ?=

bg-start:
	$(PY) scripts/bg_job.py start --name "$(JOB_NAME)" --cmd "$(JOB_CMD)"

bg-status:
	$(PY) scripts/bg_job.py status $(if $(JOB_ID),--job-id $(JOB_ID),)

bg-stop:
	$(PY) scripts/bg_job.py stop --job-id $(JOB_ID)

lint:
	ruff check .

test:
	pytest -q

clean:
	rm -rf runs data/*.npz __pycache__ .pytest_cache
