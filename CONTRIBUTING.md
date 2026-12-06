# Contributing

Issues and pull requests are welcome. A few things that keep the repo in
a state where the numbers in the README stay true:

- Run `ruff check .` and `PYTHONPATH=. python -m pytest` before opening a PR.
- If a change touches `ai_models/`, rerun the experiments
  (`python -m experiments.benchmark` etc., see the README) and update
  `results/` and any README numbers that moved. If a number got worse,
  say so in the PR; that is useful too.
- New behaviour types go in `ai_models/sim/scene.py` with a `subtlety`
  setting, and get a test that the generated tracks actually show the
  behaviour (see `test_intrusion_actually_enters_zone_and_normals_do_not`).
- Keep `ai_models/` free of web framework imports. The backend depends on
  it, not the other way round.

Good first things to work on are in the Limitations section of the
README, especially anything that brings in labelled real footage.
