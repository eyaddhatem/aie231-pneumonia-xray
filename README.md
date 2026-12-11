# Pneumonia detection from pediatric chest X-rays

Course project for AIE231 Neural Networks, Alamein International University.

This repository follows the five checkpoints of the course spec (section 5): **Topic settled, Baselines ready, Models training, Results frozen, Final discussion**. The code is split the same way. Nothing here is a diagnostic tool.

## What is here

| Path | What it is |
|---|---|
| `src/data.py` | download, inventory, cleaning, leak-free split, class weights, `tf.data` pipeline, NORMAL case-key leakage report |
| `src/metrics.py` | `binary_metrics` (recall on both classes, F1, AUC, counts) |
| `src/tracking.py` | `log_run`: one row per experiment in a CSV |
| `src/models.py` | small CNN, VGG16 transfer model, `unfreeze_last_block`, hand parameter counts (`layer_table`) |
| `src/predict.py` | one image in, probability and decision out (`python -m src.predict image.jpeg`) |
| `notebooks/01_eda.ipynb`, `notebooks/02_preprocessing.ipynb` | milestone 1 and 2 notebooks that import from `src/` |
| `notebooks/milestones/AIE231_Notebook_1_...` to `_5_...` | five self-contained Colab notebooks, one per spec checkpoint (see below) |
| `notebooks/milestones/AIE231_full_project_fixed_single_notebook.ipynb` | the same work in one notebook |
| `experiments/` | frozen test probabilities and saved tuning and ablation tables (`experiments/README.md`) |
| `tests/` | fast checks: `python -m pytest -q` (no dataset, no GPU) |
| `docs/milestones/` | one PDF per checkpoint: spec wording, evidence, open items |
| `docs/RUNTIME.md`, `docs/BUGS_FIXED.md` | measured and estimated run times; bugs found by running the code |

## The five checkpoints and their notebooks

| # | Checkpoint (spec section 5) | Notebook | T4 estimate |
|---|---|---|---|
| 1 | Topic settled | `AIE231_Notebook_1_Topic_settled` | 3 to 4 min |
| 2 | Baselines ready | `AIE231_Notebook_2_Baselines_ready` | 4 to 5 min |
| 3 | Models training | `AIE231_Notebook_3_Models_training` | about 12 min |
| 4 | Results frozen | `AIE231_Notebook_4_Results_frozen` | 10 to 11 min |
| 5 | Final discussion | `AIE231_Notebook_5_Final_discussion` | about 1 min |

Run them in order in one Colab session (Runtime > T4 GPU > Run all), or upload the `aie231_handoff_*.zip` the previous notebook downloads. Every member sets `AUTHOR` in the setup cell. All five together are planned at **about 30 minutes on a T4**: every training run has a time budget, VGG16 uses mixed precision, and the images are decoded once. These are caps, not yet T4 measurements: see `docs/RUNTIME.md`.

## Status

Tested: all helper code and the five notebooks run end to end on a small synthetic dataset (0 failed cells); `python -m pytest -q` passes; the report's final test numbers reproduce from `experiments/`.
Not yet done by the team: a run on the real data on a T4 (times, section 8b studies, baselines on the test set, leakage sensitivity), the architecture drawings, the demo app and recording, `report/` (PDF), slides, commits from every member, the contribution table, the AI-use paragraph, tag `v1.0`.

## What you need

- Python 3.9 to 3.12, and Jupyter (or Google Colab, which needs nothing installed). TensorFlow 2.17.0, the version pinned here, supports that range and no newer Python.
- The packages: `pip install -r requirements.txt`
- Internet access, to download the dataset.
- The dataset: Kaggle "Chest X-Ray Images (Pneumonia)" (`paultimothymooney/chest-xray-pneumonia`), 5,856 pediatric chest X-rays, about 73% pneumonia, licence CC BY 4.0. Original data: Kermany et al., Cell 2018. The notebooks fetch it with `kagglehub`, so it is not in the repository. If `kagglehub` asks for credentials, put your Kaggle API token at `~/.kaggle/kaggle.json` (Kaggle account, Create New Token).

You can also download the dataset once by hand, from the repository root:

```
python -m src.data --download
```

It prints the resolved data folder and the image count per original split and class.

## How to run it

Run the two notebooks in order. Each one is "Run all" from top to bottom; there is nothing to edit.

**On Google Colab**

The clone and the package install have to happen inside the same runtime as the notebook you are running. A clone or a `pip install` done in another Colab tab, or in a runtime that has since been recycled, is not guaranteed to exist, and the notebook will fail on the import of `src.data` or on a missing package. Two ways that both work:

*One runtime for both notebooks.* Run these three commands once in a cell:

```
!git clone https://github.com/eyaddhatem/aie231-pneumonia-xray.git
%cd aie231-pneumonia-xray
!pip -q install -r requirements.txt
```

Then open `notebooks/01_eda.ipynb` from the file browser of that same runtime, run all cells, then open `notebooks/02_preprocessing.ipynb` and run all cells. Colab keeps the cloned folder for the life of the session.

*One runtime per notebook.* If you open each notebook in its own runtime, run the same three commands at the top of each one before running the cells, and skip the clone in the second if the folder is already there (just `%cd` into it).

`%cd` matters in both cases, because `pip install -r requirements.txt` looks for the file in the current folder.

The setup cell at the top of both notebooks finds the repository root itself: it works from the repo root, from inside `notebooks/`, or from a parent folder that holds the clone (Colab starts you in `/content`, with the clone one level below). It puts the repo root on `sys.path` and moves into `notebooks/`, so `inventory.csv` and `splits.csv` always land next to the notebooks. If you keep the project in Google Drive instead, uncomment the two Drive lines at the top of that cell and set your own path.

**Locally**

```
git clone https://github.com/eyaddhatem/aie231-pneumonia-xray.git
cd aie231-pneumonia-xray
python -m venv .venv && source .venv/bin/activate    # optional
pip install -r requirements.txt
jupyter lab notebooks/01_eda.ipynb
```

Run all cells, then do the same with `notebooks/02_preprocessing.ipynb`. The `cd` matters: the setup cell looks in the current folder, its parent and its immediate children for a folder that holds `src/` and `notebooks/`.

## Milestone 1: problem formulation and EDA (`01_eda.ipynb`)

What it does, in order:

1. Downloads the dataset and finds the folder that actually holds `train/`, `test/` and `val/`.
2. Builds an inventory of every image: path, class, original split, pixel size, colour mode, file size, MD5 of the file bytes, patient id where the file name carries one.
3. Class distribution per original split, and the majority-class accuracy that comes with it.
4. Duplicates and patient overlap: identical images, and patients that appear in more than one original split.
5. Image sizes, aspect ratios and file sizes, per class.
6. A sample of images per class, looked at by eye.
7. Pixel brightness and contrast statistics, and the extreme images worth checking.
8. A findings-to-decisions table that the report reuses.

What it produces: `notebooks/inventory.csv` (one row per image), and the figures and printed tables in the notebook output. The inventory step reads every image header and file bytes, which takes a few minutes; the rest is fast.

Two findings drive everything after it: pneumonia is the majority class, so accuracy alone is misleading and the main metric becomes recall on pneumonia read together with recall on normal; and the official `val/` folder has only 16 images while the official `test/` folder has a different class ratio from `train/`, so milestone 2 builds its own split.

## Milestone 2: data engineering and preprocessing (`02_preprocessing.ipynb`)

What it does, in order:

1. Loads the inventory from milestone 1, or rebuilds it if `inventory.csv` is missing (so this notebook also runs on its own). Saved absolute paths are re-based on the dataset folder of the current session.
2. Removes exact duplicates, which is what stops the same image sitting in both train and test.
3. Builds a stratified, grouped 70/15/15 split with seed 42, and runs a leakage check that raises an error if any file, hash or patient appears in two splits.
4. Measures the imbalance and computes class weights from the training split only.
5. Shows the resize and scaling decision: every image to 224x224, three channels, pixels kept in [0, 255], with the scaling done inside the model so training and inference preprocess identically.
6. Shows augmentation on training images only: small rotation, zoom and contrast. No horizontal flip, because a flipped chest X-ray moves the heart to the wrong side.
7. Builds the three `tf.data` datasets and checks the batch shapes and pixel range.

What it produces: `notebooks/splits.csv` (one row per image with its split), the class weights, the augmentation figure, and the three ready datasets. This is the pipeline the later milestones train on.

## Known limitations, stated up front

- NORMAL file names carry no patient id, so the grouping is exact only for the pneumonia images. This is written into the notebook and the report rather than hidden.
- The official Kaggle `val/` split is too small to use, so the split here is our own. Numbers from this pipeline are therefore not directly comparable with papers that use the official split.
- The test split is built here but not looked at: it is untouched until the final evaluation.

## Data and licence

Dataset: Kaggle, `paultimothymooney/chest-xray-pneumonia`, licence CC BY 4.0. Original data: Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning", Cell, 2018. No image data is committed to this repository.

## AI-tool use

An AI assistant (Claude) was used to review the code, find the bugs listed in `docs/BUGS_FIXED.md`, write the tests, and draft the milestone documents. The team must read this paragraph and confirm or edit it before the report is submitted.
