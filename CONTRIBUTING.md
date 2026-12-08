# Working on this repository

How to set it up, run the checks and make a change. Why each tool and setting is
there: [DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12
pip install -r requirements-dev.txt
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit
pytest -q                                            # the gt4py tests skip without gt4py
mypy && vulture && lint-imports                      # strict types, dead code, module boundaries
coverage run -m pytest -q && coverage report         # with coverage, as in CI
python scripts/make_tables.py --check                # the README tables match results/
python scripts/recount.py                            # every README number is in results/ or the config
pre-commit run --all-files                           # every hook, as CI runs them
```

With `pip install -r requirements-gt4py.txt`, `MPS_GT4PY_COMPILED=1 pytest -q tests/test_portability.py` also checks the compiled gt4py backend, as the `gt4py` job in CI does.

## Layout

- `mpstencils/`: `engine.py`, the precision variants and the time loop; the three cases `advection.py`, `diffusion.py` and `shallow_water.py`; `nonlinear.py`, the product-flux check; `reference.py`, the exact answers; `portability.py`, the gt4py version; `run.py`, the command line.
- `configs/`: `full.json`, the published linear run and the product-flux grid, and `smoke.json`.
- `results/`: one file per case, the per-case values in `results/cases/`, and `nonlinear_flux.json`.
- `scripts/`: `make_tables.py` writes the README tables, `recount.py` checks every README number, `msvc.bat` runs a command with the Visual Studio compiler that gt4py needs on Windows.
- `tests/`: the tests.

## Rules for every change

- Every number in the README comes from a file in `results/` or from the config. `scripts/make_tables.py` writes the tables and `scripts/recount.py` finds any number that does not; never type a number by hand.
- Result files are written by the code. Never edit one by hand; run the code again.
- No dead code: no unused functions, arguments, settings or commented-out code.
- Comments say why the code does something, not what it does.
- A new dependency, tool, limit or threshold gets a short entry in DECISIONS.md: why, and which alternative was rejected.
