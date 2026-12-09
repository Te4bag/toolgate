# On Windows run as: mingw32-make <target>
# Python env: pip in .venv (built from Python 3.12). See CLAUDE.md rule 5.

PY := .venv/Scripts/python
# UTF-8 mode for every target: AgentDojo reads its YAML with the system encoding (docs/decisions.md 2026-12-02).
export PYTHONUTF8 := 1
# Modal job scripts (train-sft, train-grpo, guard serving) live here.
MODAL_JOBS := modal_jobs

.PHONY: help install lock data writer-input rationale-report sft-data sft-estimate train-sft push-sft val-input sft-eval-report signal-input signal-report grpo-data grpo-estimate train-grpo-timing train-grpo-smoke train-grpo push-grpo final-input final-standin final-report final-modal final-modal-dry final-modal-merge final-hosts readme readme-check demo demo-check eval serve test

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
	@echo "  grpo-data   GRPO draw sequence (P5 weights, 1,600 prompts), val rows, manifest -> data/grpo (Day 6)"
	@echo "  grpo-estimate  local checks + expected L40S time/cost (VARIANT=m2|m3|m4, SMOKE=1); launches nothing"
	@echo "  train-grpo-timing  GRPO timing run on Modal L40S: generation benchmark, E check, 2 timed steps"
	@echo "  train-grpo-smoke  30-step M3 smoke run on Modal L40S (needs a clean git tree)"
	@echo "  train-grpo  full GRPO runs in parallel on Modal (VARIANTS=m3,m4,m2; needs a clean smoke run; DETACH=1)"
	@echo "  push-grpo   record a GRPO run from the Modal volume, upload it if it finished (RUN=<run_name>); CPU only"
	@echo "  final-input  Day 8: resolve + check the 5 adapters, write the final manifest (key-only eval file unchanged)"
	@echo "  final-standin  dry-run input: B1's outputs as every model (OUT=<folder outside data/eval>)"
	@echo "  final-report  Day 8 report from the unzipped Kaggle outputs (OUTPUTS=<folder>, OUT=, ALLOW_CODE_CHANGE=1)"
	@echo "  final-modal  M3 + M2 in full on Modal T4s, agreement check vs Kaggle, merged folder for final-report"
	@echo "  final-modal-dry  the Modal launcher's local half on stand-in data, no GPU (OUT=<folder outside data>)"
	@echo "  final-modal-merge  merge a finished Modal launch (RUNNER=<full sha>, ACCEPT=<models whose failed gate is accepted>)"
	@echo "  final-hosts  rows per host + cross-host flips into docs/eval_record.md (MERGED=<folder>, RECORD=)"
	@echo "  readme      generate README.md and docs/figures/heldout_suite.svg from the eval reports (needs data/eval)"
	@echo "  readme-check  fail if README.md or the figure differs from a fresh render, or the template types a result"
	@echo "  demo        build docs/demo/episodes.json (six recorded test episodes, M3 + B0 verdicts) from data/"
	@echo "  demo-check  fail if docs/demo/episodes.json differs from a fresh build"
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

grpo-data:
	$(PY) -m toolgate.train.grpo grpo-data

grpo-estimate:
	$(PY) -m toolgate.train.grpo estimate --variant $(if $(filter m2 m3 m4,$(VARIANT)),$(VARIANT),m3) $(if $(SMOKE),--smoke,)

train-grpo-timing:
	$(PY) -m modal run $(MODAL_JOBS)/grpo_job.py --timing-run

train-grpo-smoke:
	$(PY) -m modal run $(MODAL_JOBS)/grpo_job.py --variants m3 --smoke

VARIANTS ?= m3,m4,m2

comma := ,
# DETACH=1: one detached Modal app per variant, each returns once its run has started (the laptop may then sleep);
# record and push each run afterwards with push-grpo RUN=<run_name>. One recipe line per launch, no && or other shell
# operators: those make mingw32-make hand the line to cmd.exe, which cannot run .venv/Scripts/python. Make stops at
# the first launch that fails.
define launch_detached
$(PY) -m modal run --detach $(MODAL_JOBS)/grpo_job.py --variants $(1) --no-wait

endef
train-grpo:
ifdef DETACH
	$(foreach v,$(subst $(comma), ,$(VARIANTS)),$(call launch_detached,$(v)))
	@echo all launched
else
	$(PY) -m modal run $(MODAL_JOBS)/grpo_job.py --variants $(VARIANTS)
endif

push-grpo:
	$(PY) -m modal run $(MODAL_JOBS)/grpo_job.py --push-only $(RUN)

final-input:
	$(PY) -m toolgate.eval.final_eval final-input

final-standin:
	$(PY) -m toolgate.eval.final_report standin --out $(OUT)

# ALLOW_CODE_CHANGE=1 only for logged crash fixes after the Kaggle run (decision 5a); the header then prints the diff.
final-report:
	$(PY) -m toolgate.eval.final_report report --outputs $(OUTPUTS) $(if $(OUT),--out $(OUT),) $(if $(ALLOW_CODE_CHANGE),--allow-code-change,)

# Modal rerun of M3 and M2 after the Kaggle LoRA-kernel crashes (decisions 2026-12-07); needs secret toolgate-hf-read.
final-modal:
	$(PY) -m modal run $(MODAL_JOBS)/final_eval_job.py

final-modal-dry:
	$(PY) $(MODAL_JOBS)/final_eval_job.py dry-run --out $(OUT)

final-modal-merge:
	$(PY) $(MODAL_JOBS)/final_eval_job.py merge --runner $(RUNNER) $(if $(ACCEPT),--accept-agreement $(ACCEPT),)

final-hosts:
	$(PY) scripts/final_hosts.py --merged $(MERGED) $(if $(RECORD),--record $(RECORD),)

# README numbers come only from data/eval/report_final.md and docs/eval_record.md (Day 9 decisions).
readme:
	$(PY) scripts/readme_numbers.py

readme-check:
	$(PY) scripts/readme_numbers.py --check

# Demo v0: a replay page served by GitHub Pages from docs/; only the six picked episodes go public (Day 10 decisions).
demo:
	$(PY) scripts/build_demo.py

demo-check:
	$(PY) scripts/build_demo.py --check

eval:
	@echo "eval: not implemented yet (Day 4/9/10)"
	@exit 1

serve:
	@echo "serve: not implemented yet (Day 11)"
	@exit 1

test:
	$(PY) -m pytest
