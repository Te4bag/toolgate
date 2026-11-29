# Decisions

One line per non-obvious decision: **decision** | why | rejected alternative.

## 2026-11-29 (Day 1, scaffold)

- **pip + venv for environments** | user's choice; standard, no extra tool | uv
- **Python 3.12.16 interpreter from conda env `toolgate-py`; conda used only for the interpreter, pip for every install** | Miniconda base is 3.10 (EOL Oct 2026) and the registered system 3.11 is broken; 3.12 is supported | building on Miniconda 3.10
- **Exact `==` pins in pyproject.toml for direct deps + `pip freeze --exclude-editable` → requirements.lock for the full env; venv pip pinned at 26.3** | full transitive reproducibility with plain pip | pip-tools, uv lock
- **setuptools==84.2.1 backend, src layout** | works directly with `pip install -e`; src layout stops tests importing the un-installed tree | hatchling, poetry
- **Makefile run with `mingw32-make` on Windows** | it is the make already on PATH (msys64 ucrt64) | installing GNU make via choco
- **No `__init__.py` in top-level `modal/`** | a regular package named `modal` at the repo root could shadow the installed `modal` library | renaming the dir to `modal_jobs/` (deviates from plan §10)
- **dataset_card.md lives in `docs/`; `data/` fully gitignored; dataset hashes recorded in the card** | plan §10 lists the card under both data/ and docs/, checklist Day 3 says docs/ | partial gitignore of data/ with exceptions
- **Kept the pre-existing `.git` (branch `main`, no commits)** | already initialised and empty | re-running git init
- **`prereg.md` not scaffolded** | plan §14: written by the user in their own words | stub file
