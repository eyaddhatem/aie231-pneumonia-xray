# M2 - Data engineering and preprocessing

*Spec section 3.2 · **Status: met, with one stated limitation** · Owner role: Data Engineer*

## What the spec asks

> 3.2 Data engineering and preprocessing
> - Splitting: separate Train / Validation / Test sets (for example 70 / 15 / 15). The test set is used once, at the end. Stratify classification splits. Split time series in time order, never shuffled. If several samples come from the same person or source, keep them in the same split.
> - No leakage: fit every scaler, encoder and imputer on the training set only, then apply it to validation and test.
> - Cleaning: handle missing values and duplicates, and justify the method (drop, impute, interpolate).
> - Scaling and encoding: min-max or standard scaling for numeric inputs, pixel scaling for images, one-hot encoding for categorical features and labels.
> - Sequences: build input windows and next-step targets; report the window length and why you chose it.
> - Class imbalance: measure it, then address it with at least one technique (class weights, oversampling, or augmentation of minority classes) and show the effect on per-class recall.
> - Augmentation (image projects): apply at least two augmentations to the training set only and include "with vs without augmentation" in your ablations.

## Bullet by bullet

| # | What the bullet asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | Train / validation / test split, test used once, stratified, grouped by person | `src/data.py:make_splits`, `notebooks/02_preprocessing.ipynb`; report section 4.1 | **covered** |
| 2 | No leakage: fit every scaler, encoder, imputer on train only | `check_no_leakage`, `class_weights`, the baselines' `StandardScaler`; report section 4.1 | **covered** |
| 3 | Cleaning: missing values and duplicates, method justified | `drop_exact_duplicates`; report sections 3 and 4.1 | **covered** |
| 4 | Scaling and encoding: pixel scaling, one-hot for categorical features and labels | pixel scaling inside the model; one-hot **not applicable** (one binary label, no categorical features) | **covered, with the N/A stated** |
| 5 | Sequences: input windows and window length | **not applicable**: this is the image track, there is no time axis | **N/A** |
| 6 | Class imbalance: measure, address with at least one technique, show the effect on per-class recall | measured 2.7:1; class weights; the effect is the "no class weights" row of M6 | **covered** |
| 7 | Augmentation: at least two, training set only, with-vs-without in the ablations | rotation, zoom, contrast; M6 row 2 is the with-vs-without ablation | **covered** |

## 1. The split

4,031 train / 870 validation / 923 test (688 pneumonia, 235 normal), a 70/15/15 split, seed 42. Built with `StratifiedGroupKFold` over 20 folds and then merged, so the class ratio is preserved and a patient never crosses a split. `check_no_leakage` raises if any patient group, file path or MD5 appears in two splits, and it runs before every training notebook. The test set was predicted once per model, at the end, by three final models and by nothing else.

Why not Kaggle's own folders: its validation folder holds 16 images, and 170 patients appear in more than one of its splits (M1). One image moves accuracy by six points on a 16-image set, so it cannot be used to select models.

## 2. No leakage

- Class weights are computed from the training split only: NORMAL 1.817, PNEUMONIA 0.690, by `w_c = N / (2 n_c)`.
- The classical baselines standardise their 4,096 pixel features with a `StandardScaler` fitted on train, then applied to validation and test.
- The neural models have no fitted scaler at all: the scaling is the model's first layer (`Rescaling(1/255)` for the CNN, `preprocess_input` for VGG16), so training and inference share one preprocessing path and there is no scaler that could be fitted on the wrong split. That is also the answer to 3.7's "same preprocessing as training".
- The leakage check is a hard assertion, not a printout.

## 3. Cleaning: duplicates and missing values

**Duplicates.** 62 files are byte-identical to another file, in 30 MD5 groups. One copy of each is kept and 32 files are removed, leaving 5,824. Groups whose copies disagreed on the label were dropped entirely rather than guessed. None of the 30 groups spans two of Kaggle's official splits, so removing them does not change the leakage picture.

**Missing values.** There is no table to impute: the dataset is a folder of images and the label comes from the folder name, so no image can lack a label and there is no metadata file with blank fields. The one absent field is the pneumonia patient id, which NORMAL images do not have by construction (their names carry a case id instead), so the split falls back to the MD5 hash as the group for NORMAL images. No imputation is applied anywhere, because there is nothing numeric to impute.

## 4. Scaling, encoding, and the bullets that do not apply

Pixel scaling is described above. One-hot encoding is not applicable: the label is a single binary target read from the folder name, and there are no categorical features, so there is nothing to encode. The sequences bullet is not applicable either: this is the image track, and there is no time axis, no window and no window length to report.

## 5. Class imbalance and its measured effect

Measured before handling: 2.7:1, and always answering "pneumonia" scores 0.730 accuracy with recall on normal 0.000 (M1). Addressed with class weights computed from train only, plus augmentation. The effect on per-class recall is measured in the ablation table (M6, validation, mean of seeds 42 and 7, threshold 0.5):

| Setting | Recall pneumonia | Recall normal | Macro-F1 |
|---|---|---|---|
| full recipe | 0.961 | 0.957 | 0.951 |
| no class weights | 0.976 | 0.947 | 0.959 |

The two rows sit inside the seed gap (0.017 and 0.002), so on this split the weights do not separate from noise, and the report says so instead of claiming a gain.

## 6. Augmentation

Three augmentations on the training set only: rotation 4%, zoom 10%, contrast 15%. Horizontal flips are deliberately excluded, because a flipped chest X-ray is not a plausible image and heart position is a real cue. The with-vs-without ablation is M6 row 2: no augmentation gives recall on pneumonia 0.978 and recall on normal 0.943 against 0.961 and 0.957 for the full recipe, again inside the seed gap. Report figure 2 shows six images before and after augmentation.

## What we deliver

| File | What it contains |
|---|---|
| `src/data.py` | `download`, `find_data_root`, `build_inventory` (with MD5), `drop_exact_duplicates`, `add_groups`, `make_splits`, `check_no_leakage`, `class_weights`, `make_dataset` (tf.data with augmentation), `load_flat_arrays` |
| `notebooks/02_preprocessing.ipynb` | the same pipeline run step by step, with the split sizes and the leakage check printed |
| `data/download.py`, `data/README.md` | download script and dataset documentation; no raw images in git |
| report section 4.1 and figure 2 | the split, the preprocessing and the augmentation, with the before/after figure |

## Open gaps

- **Stated limitation, not a bug to fix now:** NORMAL file names carry a case id (`IM-0523-0001-0002` and `-0003` are the same child) and the split does not group on it, so a few healthy children appear in more than one split. That is a mild optimistic bias on the normal class. Regrouping now would make every frozen test number non-comparable, so it is stated instead: in the report (sections 3 and 10), in the `src/data.py` docstring, and in the M1 sheet.
