# On Windows run as: mingw32-make <target>
# Python env: pip in .venv (built from Python 3.12). See CLAUDE.md rule 5.

PY := .venv/Scripts/python
# UTF-8 mode for every target: AgentDojo reads its YAML with the system encoding (docs/decisions.md 2026-12-02).
export PYTHONUTF8 := 1
# Modal job scripts (train-sft, train-grpo, guard serving) live here.
MODAL_JOBS := modal_jobs

.PHONY: help install lock data writer-input rationale-report sft-data train-sft train-grpo eval serve test

help:
	@echo "Targets:"
	@echo "  install     install pinned deps from requirements.lock + editable package (needs .venv)"
	@echo "  lock        re-freeze the current .venv into requirements.lock"
	@echo "  data        generate trajectories, label, split        (Day 2-3)"
	@echo "  writer-input  blind rationale-writer input for Kaggle    (Day 5)"
	@echo "  rationale-report  acceptance of writer replies per slice (Day 5; PARTIAL=1 skips incomplete rows)"
	@echo "  sft-data    SFT rows and the M1 / M1v draw files (Day 5)"
	@echo "  train-sft   SFT warm-start (M1)                         (Day 5)"
	@echo "  train-grpo  GRPO runs (M2/M3/M4)                        (Day 6-8)"
	@echo "  eval        classifier + end-to-end evaluation          (Day 4/9/10)"
	@echo "  serve       FastAPI service                             (Day 11)"
	@echo "  test        run pytest"

install:
	$(PY) -m pip install -r requirements.lock
	$(PY) -m pip install -e ".[dev]" --no-deps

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

train-sft:
	@echo "train-sft: not implemented yet (Day 5; will run $(MODAL_JOBS)/sft_job.py)"
	@exit 1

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
