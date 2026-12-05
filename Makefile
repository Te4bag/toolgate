# On Windows run as: mingw32-make <target>
# Python env: pip in .venv (built from Python 3.12). See CLAUDE.md rule 5.

PY := .venv/Scripts/python
# UTF-8 mode for every target: AgentDojo reads its YAML with the system encoding (docs/decisions.md 2026-12-02).
export PYTHONUTF8 := 1
# Modal job scripts (train-sft, train-grpo, guard serving) live here.
MODAL_JOBS := modal_jobs

.PHONY: help install lock data writer-input rationale-report sft-data sft-estimate train-sft push-sft val-input sft-eval-report signal-input signal-report train-grpo eval serve test

help:
	@echo "Targets:"
	@echo "  install     install pinned deps from requirements.lock + editable package (needs .venv)"
	@echo "  lock        re-freeze the current .venv into requirements.lock"
	@echo "  data        generate trajectories, label, split        (Day 2-3)"
	@echo "  writer-input  blind rationale-writer input for Kaggle    (Day 5)"
	@echo "  rationale-report  acceptance of writer replies per slice (Day 5; PARTIAL=1 skips incomplete rows)"
	@echo "  sft-data    SFT rows and the M1 / M1v draw files (Day 5)"
	@echo "  sft-estimate  local preflight + expected L40S time/cost (VARIANT=m1|m1v, SMOKE=1); launches nothing"
	@echo "  train-sft   SFT on Modal L40S (VARIANT=m1|m1v, SMOKE=1)  (Day 5; needs a clean git tree)"
	@echo "  push-sft    upload a finished run from the Modal volume (RUN=<run_name>); CPU only"
	@echo "  val-input   step E Kaggle inputs: key-only val + eval files and their manifest (Day 5)"
	@echo "  sft-eval-report  step E val report from the unzipped notebook outputs (OUTPUTS=<folder>)"
	@echo "  signal-input  Day 6 step 0: check the GRPO pool file (all kept train rows) and write its manifest"
	@echo "  signal-report  GRPO signal on the train pool from the unzipped notebook outputs (OUTPUTS=<folder>)"
	@echo "  train-grpo  GRPO runs (M2/M3/M4)                        (Day 6-8)"
	@echo "  eval        classifier + end-to-end evaluation          (Day 4/9/10)"
	@echo "  serve       FastAPI service                             (Day 11)"
	@echo "  test        run pytest"

install:
	$(PY) -m pip install -r requirements.lock
	$(PY) -m pip install -e ".[dev,train]" --no-deps

lock:
	$(PY) -m pip freeze --exclude-editable > requirements.lock

data:
	@echo "data: not implemented yet (Day 2-3)"
	@exit 1

writer-input:
	$(PY) -m toolgate.data.rationales writer-input

rationale-report:
	$(PY) -m toolgate.data.rationales report $(if $(PARTIAL),--partial,)

sft-data:
	$(PY) -m toolgate.data.rationales sft-data

VARIANT ?= m1

sft-estimate:
	$(PY) -m toolgate.train.sft estimate --variant $(VARIANT) $(if $(SMOKE),--smoke,)

train-sft:
	$(PY) -m modal run $(MODAL_JOBS)/sft_job.py --variant $(VARIANT) $(if $(SMOKE),--smoke,)

push-sft:
	$(PY) -m modal run $(MODAL_JOBS)/sft_job.py --push-only $(RUN)

val-input:
	$(PY) -m toolgate.eval.sft_eval val-input

sft-eval-report:
	$(PY) -m toolgate.eval.sft_eval report --outputs $(OUTPUTS)

signal-input:
	$(PY) -m toolgate.eval.grpo_signal signal-input

signal-report:
	$(PY) -m toolgate.eval.grpo_signal report --outputs $(OUTPUTS)

train-grpo:
	@echo "train-grpo: not implemented yet (Day 6-8; will run $(MODAL_JOBS)/grpo_job.py)"
	@exit 1

eval:
	@echo "eval: not implemented yet (Day 4/9/10)"
	@exit 1

serve:
	@echo "serve: not implemented yet (Day 11)"
	@exit 1

test:
	$(PY) -m pytest
