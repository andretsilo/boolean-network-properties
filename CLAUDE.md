# Boolean Network Properties Project Instructions

## Save tokens

- Minimize token usage when replying to prompts.
- Use concise and clear language to reduce token usage.
- Avoid unnecessary repetition and verbosity.
- Prefer direct and straightforward expressions over elaborate phrasing.

## Maintainability

- Maintainability is a feature.
- Strive for code that is easy to read, understand, and modify by humans.

## Workflow

- The project is developed by one student (a team may be added later) for the course *Analysis of Complex Networks* (University of Luxembourg). It is a Kaggle competition: predict from graph structure and edge features whether a Boolean network satisfies property psi.
- Grading (project.pdf, 10 pts): report 4, presentation 2 (10 min, 2026/12/17), code with complete ML pipeline 2, ranking 2 (-0.25 per rank below 1st). Graders reward understanding of the graph, own model design, comparisons of multiple models, explainability, and reproducible modular code. Every kept model should be explainable and every result reportable.
- Deliverables: Kaggle CSV upload (local training, no code runs on Kaggle) and `Student_X.zip` on Moodle with code + report. The zipped code must reproduce the last Kaggle submission, so every submission is traceable to a config, seed and commit.
- Hard deadline: Kaggle ends 2026/12/16 23:00, Moodle 2026/12/17 14:00. Late submissions do not count. Favor a working submission early over a perfect one late.
- Comments must be short, simple and state intent in plain words (graders penalize "ChatGPT-style" comments). Docstrings stay concise.
- Only graph learning techniques are allowed for the final model (no tabular-only shortcuts that ignore the graph). Handcrafted graph features are fine when they are computed from the graph.
- New functionality created should be easily and independently accessible.
- New functionality should strive to solve the class of problem rather than the specific instance needed for the particular functionality being added.
- New experiments should be easily trackable and have a clear purpose of WHY the experiment is being done (a hypothesis, not just "try model X").
- Experiment outcomes should be clear, concise and self-contained: metric (CV AUROC mean +- std), what it means, decision taken.

## Keep It Stupid Simple

- Favor simplicity and clarity over cleverness and over-engineering.
- Break down complex problems into smaller, manageable pieces.
- Avoid unnecessary abstractions and premature optimizations.
- Maintainability stems from simplicity and clear design choices.
- Design for expert callers: prefer documented assumptions and native library behavior over defensive checks. New input restrictions require explicit authorization.

## Project Context

- Data: 8000 labeled train graphs, 2000 test graphs, all over the same 53 nodes (no node features). Edges are directed with 3 features: sign (+1/-1), necessary (0/1), sufficient (0/1). About 36% of graphs are positive. Metric: ROC AUC. Submission: CSV with header `id,Label` (as `data/sample_submission.csv`; overview.md wrongly says `id,prediction`), Label = probability of class 1.
- Treat `src/` as the production-quality code, `test/` as its pytest suite, `notebooks/` as executable examples and analyses, `experiments/` for kept experiments (purpose, config, notebook and a short outcome note each), `configs/` for experiment definitions, `artifacts/` for stored outputs and `docs/` as theory notes and report material.
- `exercises/` (course homework) and `slides/` (course theory) are read-only reference material; never import from them.
- Anything in `experiments/` or `notebooks/` should never become a hidden dependency of training or evaluation pipelines.
- Prefer existing project dependencies (torch, torch_geometric, scikit-learn, numpy, pandas, networkx) and established helpers over introducing new packages or parallel abstractions.
- Model selection uses stratified K-fold cross-validation on the train set (out-of-fold AUROC), never the Kaggle public leaderboard alone. The test set has no labels.

## Change Discipline

- Make the smallest change that solves the requested problem and preserve public behavior unless a breaking change is explicit.
- Read the owning implementation and its nearest tests or callers before editing.
- Keep tensor/array shapes, edge direction (`edge_index[0]` = source, `edge_index[1]` = target), feature column order (sign, necessary, sufficient) and dtypes explicit.
- Do not edit raw files under `data/` (train/test graphs, labels, sample submission).
- Keep temporary and generated artifacts in `tmp/` or `artifacts/`; do not commit incidental outputs, datasets or checkpoints.
- Every random process (splits, init, loaders) takes a seed; results must be reproducible from a config.

## Architecture

```text
project/
|
+-- README.md                 # CV-facing overview: problem, approach, results, how to run
+-- pyproject.toml            # Packaging and tooling (incl. [tool.pylint], 100 columns)
+-- requirements.txt          # Direct dependencies
|
+-- configs/                  # One YAML per experiment/model (hyperparameters, seed, folds)
|
+-- src/bnp/                  # Flat single-file modules; each opens with a docstring
|   +-- fileio.py             # The only module that reads/writes files (pt, csv, yaml, json, npy)
|   +-- data.py               # Load graphs + labels, stratified folds
|   +-- features.py           # Graph -> handcrafted feature vector (degree, motifs, spectral, ...)
|   +-- models.py             # GNN models (edge-aware message passing, pooling, readout)
|   +-- baselines.py          # Classical models on handcrafted features (LogReg, GBM)
|   +-- training.py           # Train/eval loop, K-fold CV, out-of-fold + test predictions
|   +-- ensemble.py           # Blend out-of-fold predictions from several runs
|   +-- explain.py            # Interpretability: feature importance, edge/motif attribution
|   +-- submission.py         # Predictions -> Kaggle CSV
|   +-- plotting.py           # Reusable plots (ROC, importance, graphs)
|
+-- scripts/                  # Entry points: train.py (config -> CV run), make_submission.py
|
+-- test/                     # pytest suite: test/test_<module>.py (+ conftest.py, tiny fixtures)
|
+-- notebooks/                # EDA and explainability, outputs kept in git
|
+-- experiments/              # Kept experiments: <nn>-<topic>/ with purpose (hypothesis),
|                             # config, notebook, and a short self-contained outcome note
|
+-- artifacts/                # Generated outputs: OOF/test predictions, submissions (never committed)
+-- data/                     # Raw competition files (never committed, never edited)
+-- docs/                     # Theory primer, report and presentation material
+-- exercises/, slides/       # Course material (reference only)
```

### Module rules

- One concept per module. Add a folder only for a family of interchangeable implementations; do not create folders for code that does not exist yet.
- Modules may import each other, but lower layers never import higher ones and there are no cycles: `fileio` (imports nothing from `bnp`) < `data` < `features`, `models`, `baselines` < `training` < `ensemble`, `explain`, `submission`. `plotting` imports nothing from `bnp`. Scripts may import any module.
- Only `fileio` touches files. Other modules call `fileio.read` / `fileio.write`.
- Every module has a leading docstring saying what it does; `bnp/__init__.py` lists them all.
- A model is added by config + a class in `models.py`; `training.py` must work for any model with the same interface (graph batch in, logit/probability out).

## Dependencies and Compatibility

- Python 3.12 on Windows (primary), CPU only unless a GPU is available; keep models small enough to train 5-fold CV on CPU within minutes.
- `torch_geometric` is required and must be added to `requirements.txt`.

## Validation

- Run the narrowest relevant pytest file first: `python -m pytest test/test_<module>.py`.
- Run `python -m pytest test` when a change affects shared behavior or multiple modules.
- Run Pylint with the repository configuration (`[tool.pylint]` in `pyproject.toml`) for changed Python files: `python -m pylint <paths>`.
- Add or update tests for behavior changes, edge cases, regressions, and shape or dtype contracts. Use tiny synthetic graphs, never the full dataset.
- Report validation commands and any checks that could not run because of missing data or dependencies.

## Test-Driven Development

AI-generated production code must follow the TDD red-green-refactor cycle: first add the smallest meaningful pytest test and run it to confirm it fails for the expected reason, then implement only enough code to pass, and finally refactor while keeping the suite green. Add focused unit tests to the corresponding `test/test_<module>.py` file for isolated functions, shape contracts, edge cases, and regressions; add integration tests under `test/` for behavior that crosses various modules (e.g. a 2-fold CV run on 20 synthetic graphs).
