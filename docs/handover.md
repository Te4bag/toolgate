# Handover

How to set the project up from nothing, which secrets it needs, how to retrain the guards and how to republish what is
public. The order of the research steps is in the README's "Reproduce" section; this file does not repeat it.

## Environment setup from zero

1. **Python 3.12 venv in `.venv`.** Any CPython 3.12 works; the project used a conda env only for the interpreter
   (`conda create -n toolgate-py python=3.12`, then `<that python> -m venv .venv`). Everything else is pip. No uv.
2. **Install:** `mingw32-make install` on Windows (`make install` elsewhere). It installs the frozen
   `requirements.lock`, then the package itself in editable mode with the `dev` and `train` extras and `--no-deps`.
   Direct dependencies are pinned with `==` in `pyproject.toml`; after a deliberate change, `make lock` refreezes.
3. **Run tools as** `.venv\Scripts\python -m ...`. The Makefile exports `PYTHONUTF8=1`; set it yourself when running
   modules by hand on Windows.
4. **Check:** `make test`. Without `data/`, the tests that read it skip (34 on a fresh clone) and `make demo-check`
   prints that `data/` is absent and exits 0; `make readme-check` needs `data/eval/report_final.md` and fails without
   it.
5. **`data/` is not in the repo** (gitignored, like `.env` and checkpoints). It holds `raw/` (Kaggle trajectory zips),
   `labelled/`, `splits/`, `guard_inputs/`, `sft/`, `grpo/` and `eval/` (every model's outputs and the reports).
   Rebuilding it from scratch follows README "Reproduce", steps 2–8; the hashes printed there identify the evaluated
   files.
6. **GPU work happens elsewhere:** Kaggle notebooks in `notebooks/` (2×T4, vLLM 0.34.0; each notebook clones the repo at
   a stated commit and checks its own pins) and Modal for training (`modal_jobs/`). Install the Modal CLI from the lock
   and log in with `modal token new`.

## Secrets

Names only; values live in the places below and never in the repo.

| Where | Name | Keys | Used by |
|---|---|---|---|
| `.env` (repo root, gitignored) | – | `HF_TOKEN` (read) | `make final-input`, to resolve adapter commits (`eval/final_eval.py`) |
| `.env` | – | `JUDGE_API_KEY`, `JUDGE_BASE_URL` | B2 judge (`eval/judge.py`); evaluation only, outputs never committed |
| Modal secret | `toolgate-hf` | `HF_TOKEN` (write) | SFT and GRPO jobs push adapters (`modal_jobs/sft_job.py`, `grpo_job.py`) |
| Modal secret | `toolgate-hf-read` | `HF_READ_TOKEN` (read-only) | final evaluation on Modal (`modal_jobs/final_eval_job.py`) |
| Modal secret | `toolgate-wandb` | `WANDB_API_KEY`, `WANDB_ENTITY` | training logs; the W&B host is pinned in the run metadata |
| Kaggle notebook secret | – | `HF_TOKEN` (read) | `kaggle_sft_eval`, `kaggle_grpo_signal`, `kaggle_final_eval` |

The adapter repos are public now, so read tokens are only needed for private repos or rate limits.

## Retraining

The full sequence is README "Reproduce", steps 5–8. Points that are easy to get wrong:

- **Clean git tree.** `make train-sft`, `make train-grpo-smoke` and `make train-grpo` refuse to launch with uncommitted
  changes, because each run records the commit it was launched from.
- **Estimate first.** `make sft-estimate` and `make grpo-estimate` check the inputs locally and print the expected
  L40S time and cost without launching anything. Actual costs are in `docs/eval_record.md` (Day 7).
- **Fixed budgets.** The adapter used is the final checkpoint of the fixed step budget unless a collapse alarm fires.
  Val is for monitoring only; never choose a checkpoint on test data.
- **GRPO order.** The smoke run must finish cleanly before `make train-grpo VARIANTS=m3,m4,m2 DETACH=1`; M3 and M4
  start from the pushed M1 and M1v adapters.
- **Push** with `make push-sft RUN=<run>` / `make push-grpo RUN=<run>` (CPU only, from the Modal volume), then
  `make final-input` to pin the new commits in a fresh final manifest before any evaluation.
- **Evaluation hosts.** vLLM LoRA on T4 has crashed with "illegal memory access" (Kaggle and Modal); the Modal
  launcher restarts the failed container. Keep one host per model and run `make final-hosts` when hosts are mixed.

## Redeploying

Nothing is served yet: `serve/api.py`, `modal_jobs/serve_vllm.py` and `modal_jobs/api_app.py` are stubs (Phase 3).
What is public and how to update it:

- **README.** Edit `docs/readme.template.md`, never `README.md`; then `make readme` and `make readme-check`. Every
  result number is a placeholder filled from `data/eval/report_final.md` or `docs/eval_record.md`.
- **Demo** (https://te4bag.github.io/toolgate/demo/). GitHub Pages serves branch `main`, folder `/docs`;
  `docs/.nojekyll` must stay, or Jekyll tries to render the `{{…}}` placeholders in the README template. After any
  change to `data/` or `scripts/build_demo.py`, run `make demo` and `make demo-check`, then commit
  `docs/demo/episodes.json`. Pages updates a minute or two after the push.
- **Adapters.** `te4bag/toolgate-{m1,m1v,m2,m3,m4}-v1` on Hugging Face (public, Apache-2.0). The evaluated commits are
  in the README table and the final manifest; a new push creates a new commit and does not change those.
