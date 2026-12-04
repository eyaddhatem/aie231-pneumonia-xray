# M10 - Report, slides and repository

*Spec sections 6.1 to 6.4, plus 4 (roles) · **Status: partly met: the content is written, the team-side items and the full repository are open** · Owner role: all six members*

## What the spec asks

> 6.1 GitHub repository: "The code must be modular. A single monolithic notebook will not be accepted; notebooks are for EDA and for presenting results, and they import from `src/`." Plus the required tree (README, requirements.txt, configs/, data/, notebooks/, src/data.py, models.py, train.py, evaluate.py, predict.py, experiments/, models/, app/, report/), and: README with problem statement, dataset link, results table and exact commands; reproducibility with fixed seeds, pinned versions and one command that reproduces the test metrics; "Commit history: meaningful commits from every member's own account throughout the project"; code quality with docstrings, no hard-coded paths, no duplicated preprocessing.

> 6.2 "A PDF of 8 to 10 pages in IEEE conference format (or an equivalent corporate white-paper layout), excluding references and appendix", with ten numbered items (abstract, introduction, dataset and EDA, methodology, experiments, results and error analysis, deployment, limitations and ethics, team contributions table, references). "Every figure and table is numbered, captioned and discussed in the text. Every number in the report must be reproducible from the repository."

> 6.3 Pitch: 10 minutes, every member speaks; live demo reviewed on Canvas; 10 minutes of individual questions.

> 6.4 "Submit one link to the repository and tag the final commit v1.0. The report PDF and slides must be inside `report/`."

## Bullet by bullet

| # | What the spec asks for | Where it stands | Status |
|---|---|---|---|
| 1 | Modular code, notebooks import from `src/` | the staged tree has `src/{data,models,train,evaluate,predict}.py`, `app/`, `configs/`, `experiments/`, `models/`, `report/`, and eight notebooks that import from `src/` | **met in the staged tree** |
| 2 | README: problem, dataset link, results table, exact commands | `README.md`: problem, dataset link with licence, results table, install/train/evaluate/demo commands, layout, limitations | **met** |
| 3 | Reproducibility: fixed seeds, pinned versions, one command for the test metrics | seeds 42 / 7 / 123, `requirements.txt` pinned, `python -m src.evaluate --predictions experiments/m7_predictions.csv --threshold 0.15` | **met and verified** (it reproduces the report's table) |
| 4 | Commit history from every member's own account | the public repository holds 9 files by one author, and no member has pushed their work package yet | **open** (gap 1) |
| 5 | Code quality: docstrings, no hard-coded paths, no duplicated preprocessing | docstrings throughout, `find_data_root` instead of paths, scaling inside the model | **met** |
| 6 | Report of 8 to 10 pages, IEEE-style, ten numbered items | 8 pages of body text, two-column A4; all ten items present (mapping below) | **met** |
| 7 | Every figure and table numbered, captioned, discussed | 7 figures and 8 tables, each referred to in the prose | **met** |
| 8 | Every number reproducible from the repository | the test table is reproduced by one command from the saved probabilities; tuning and ablation tables come from the CSVs | **met for the results tables** |
| 9 | Pitch: 10 minutes, every member speaks | `report/AIE231_slides.pptx`, 10 slides with speaker notes, one per minute | **slides met; the speaking split is a team item** |
| 10 | Live demo reviewed on Canvas | the app exists; it needs the saved weights and a recording | **open** (M9) |
| 11 | One repository link, final commit tagged v1.0, report PDF and slides inside `report/` | not tagged; `report/` exists in the staged tree but not yet in the public repository | **open** (gap 1) |

## 1. The report

8 pages of body text, excluding references and appendix, inside the 8 to 10 requirement. Mapping from the spec's numbered items to our sections:

| Spec 6.2 item | Our section |
|---|---|
| 1 Abstract | abstract |
| 2 Introduction and problem statement | 1 |
| 3 Dataset and exploratory analysis | 3 |
| 4 Methodology (preprocessing, baselines, architectures, hand counts) | 4 |
| 5 Experiments (setup, tuning, ablations) | 5 |
| 6 Results and error analysis | 6 |
| 7 Deployment: inference pipeline and demo | 9 |
| 8 Limitations, ethics, future work | 10 |
| 9 Team contributions table | 11, deliberately empty until the team fills it |
| 10 References | references |

We added three sections the spec does not require: 2 Related Work, 7 Reproducibility and Code, and 8 Discussion. Everything the spec lists is present; nothing in the list is missing.

## 2. The slides

`report/AIE231_slides.pptx`: 10 slides with speaker notes, one per minute, including a demo slide with a fallback plan if the live app fails, and a failures slide (viral misses, calibration) because the rubric rewards honest analysis over a leaderboard score.

## 3. The repository, as it actually is

The staged tree is 62 files and matches the spec's layout. **The public repository is not that tree yet:** `github.com/eyaddhatem/aie231-pneumonia-xray` currently holds 9 files (README, requirements, `configs/base.yaml`, `data/README.md`, `notebooks/01_eda.ipynb`, `notebooks/02_preprocessing.ipynb`, `notebooks/README_M1.md`, `notebooks/README_M2.md`, `src/data.py`), all from one author, with no `report/`, no `app/`, no `models/`, no `experiments/` and no tag.

That is the biggest open item in the project, and it is a team action, not a technical one:

- the remaining modules (`src/models.py`, `src/train.py`, `src/evaluate.py`, `src/predict.py`, `app/app.py`, the notebooks, the CSVs and curves) still have to be pushed;
- each member has to commit their own work package from their own account, on a branch, through a pull request, because 6.1 grades the history, not only the files;
- the report PDF and the slides have to land in `report/` inside the repository (6.4);
- the final commit needs the `v1.0` tag.

`PUSH_GUIDE.md` in the staged zip splits the push into six work-package commits with the exact commands and the pull-request order, so nobody has to guess what belongs to whom.

## 4. The two team items that cannot be written by an assistant

- **Contribution table (report section 11).** Empty on purpose. It needs the six members: Eyad Hatem, Yasmine Ahmed, Retaj Gaballa, reem nabeel, haneen ehab. Roles and file ownership are already drafted in `report/team_division.md`.
- **AI-use paragraph (appendix A).** Written, but marked as a proposal, because the spec requires the team to state where AI tools were used and only the team can confirm that.

## What we deliver

| File | What it contains |
|---|---|
| `report/AIE231_report.pdf` | 8 pages of body text, 7 figures, 8 tables, all numbered, captioned and discussed |
| `report/AIE231_report.tex` | the LaTeX source, so the report can be rebuilt |
| `report/AIE231_slides.pptx` | 10 slides with speaker notes |
| the staged repository zip | 62 files in the spec's tree, plus `PUSH_GUIDE.md` |
| `README.md`, `requirements.txt`, `configs/`, `tests/` | problem, results, pinned versions, one YAML per experiment, 6 passing tests |

## Open gaps

- **The public repository is 9 files, not 62**, by one author, with no tag. The staged tree is ready; the push is not done.
- **Contribution table and AI-use paragraph** need the team.
- **The live demo** needs the saved weights (M9) and a recording for Canvas.
