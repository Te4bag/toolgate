# Decisions

One line per non-obvious decision: **decision** | why | rejected alternative.

## 2026-11-29 (Day 1, scaffold)

- **pip + venv for environments** | user's choice; standard, no extra tool | uv
- **Python 3.12.16 interpreter from conda env `toolgate-py`; conda used only for the interpreter, pip for every install** | Miniconda base is 3.10 (EOL Oct 2026) and the registered system 3.11 is broken; 3.12 is supported | building on Miniconda 3.10
- **Exact `==` pins in pyproject.toml for direct deps + `pip freeze --exclude-editable` → requirements.lock for the full env; venv pip pinned at 26.3** | full transitive reproducibility with plain pip | pip-tools, uv lock
- **setuptools==84.2.1 backend, src layout** | works directly with `pip install -e`; src layout stops tests importing the un-installed tree | hatchling, poetry
- **Makefile run with `mingw32-make` on Windows** | it is the make already on PATH (msys64 ucrt64) | installing GNU make via choco
- **Modal job scripts live in `modal_jobs/`, not `modal/` (plan §10 updated)** | a top-level dir named `modal` could shadow the installed `modal` library when Python runs from the repo root; user chose the rename | keeping `modal/` without `__init__.py` (relies on namespace-package lookup order)
- **dataset_card.md lives in `docs/`; `data/` fully gitignored; dataset hashes recorded in the card** | plan §10 lists the card under both data/ and docs/, checklist Day 3 says docs/ | partial gitignore of data/ with exceptions
- **Kept the pre-existing `.git` (branch `main`, no commits)** | already initialised and empty | re-running git init
- **agentdojo pinned at 0.1.35 (latest on PyPI 2026-11-29; requires-python >=3.10)** | API marked unstable; exact pin per plan §5.1 | floating/latest
- **`prereg.md` not scaffolded** | plan §14: written by the user in their own words | stub file
