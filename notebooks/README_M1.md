# Milestone 1 - problem formulation and EDA (spec 3.1)

Where each bullet of spec 3.1 is answered, with the answer in one line. The numbers here come from `notebooks/01_eda.ipynb` and from the report (sections 1 and 3); nothing here is estimated.

## Bullet 1 - the problem in one paragraph

The user is a radiology team in a paediatric clinic that wants a **screening aid, not a diagnosis**: the model flags chest X-rays that may show pneumonia so a doctor looks at those first. The input is one chest X-ray image; the output is a probability of pneumonia, turned into `NORMAL` or `PNEUMONIA` by a threshold. A **false negative** (a sick child called normal) delays treatment and is the costly error; a **false positive** (a healthy child flagged) costs a doctor a second look. This is a course project, not a diagnostic device.

Answered in: notebook section 1, report section 1.

## Bullet 2 - input, output, loss and primary metric

| Item | Choice | Why |
|---|---|---|
| Input | RGB image, 224 x 224 x 3 | what VGG16 and ResNet-50 expect; the data is greyscale, so the channel is repeated |
| Scaling | raw pixels in [0, 255]; the scaling is the model's first layer (`Rescaling(1/255)` for the small CNN, `preprocess_input` for VGG16) | the network sees [0, 1]-style inputs, and training and inference share one preprocessing path |
| Output | one unit, sigmoid, P(pneumonia) | binary task |
| Loss | binary cross-entropy, class-weighted from the training split only | matches the sigmoid output and the 2.7:1 imbalance |
| **Primary metric** | **recall on pneumonia**, always reported next to recall on normal | a missed case is the costly error |
| Secondary | precision, F1, macro-F1, ROC-AUC, confusion matrix | recall alone can be gamed by always answering "pneumonia" |

The metric is justified by the arithmetic, not by preference: always answering "pneumonia" scores **0.730 accuracy** with recall on normal **0.000**. That is why accuracy is not the headline number and why every result is a pair of recalls.

Answered in: notebook section 1, report section 1.

## Bullet 3 - the EDA, item by item

| The bullet asks for | Notebook | What it found |
|---|---|---|
| Class distribution | section 3 | 5,856 files: 1,583 normal, 4,273 pneumonia, a 2.7:1 ratio; majority-class accuracy 0.730 |
| Missing values | section 4 | there is no table to impute: the label comes from the folder name, so no image lacks one; the only absent field is the pneumonia patient id, which NORMAL images do not have by construction (their names carry a case id instead) - those rows are dropped with `dropna` before the patient check, and the split falls back to the MD5 hash as the group, which is the stated split limitation |
| Duplicates | section 4 | 62 byte-identical files in 30 MD5 groups; 32 removed; no group spans two official splits |
| Outliers | section 7 | pixel statistics on 300 sampled images, with the extreme brightness and contrast images printed as quality outliers; the size scatter in section 5 shows the tail of very large and very wide images |
| Feature ranges | section 5 | width, height, megapixels, aspect ratio and file size all described; median 1281 x 888, mean 1.42 megapixels, aspect 0.84 to 3.38, 283 files stored as RGB although every image is visually greyscale |
| Correlations | sections 5 and 7 | no correlation matrix, because the only numeric features are geometry and pixel statistics; the relation that matters is checked directly: per-class size scatter and histograms, and per-class mean and standard deviation of intensity. Mean intensity is 0.489 for normal against 0.484 for pneumonia (sd 0.051 and 0.080), so the distributions overlap almost completely - no brightness or file-size shortcut |
| Sample images per class | section 6 | a 2x6 grid, six random images per class with their dimensions |

Answered in: notebook sections 3 to 7, report section 3 and figures 1 and 2.

## Bullet 4 - findings, each tied to a decision

1. **Imbalance 2.7:1.** Decision: class weights from the training split only (NORMAL 1.817, PNEUMONIA 0.690) and per-class recall as the reported metrics.
2. **The official validation folder holds 16 images.** Decision: ignore the official splits and rebuild a stratified, patient-grouped 70/15/15 split.
3. **Duplicate files, and 170 patients spread across Kaggle's official splits.** Decision: remove exact duplicates, group by patient, and state the NORMAL case-id limitation.
4. **Image sizes vary widely and every image is greyscale.** Decision: resize to 224 x 224, repeat the channel, scale inside the model.
5. **Size, file size and brightness could be shortcuts.** Decision: check them explicitly (bullet 3 above), augment only with rotation, zoom and contrast, and revisit them in the error analysis.

Answered in: notebook section 8, report section 3.

## Five things to be able to say in the oral exam

1. Why recall on pneumonia: missing a sick child costs more than a wasted second look. Accuracy lies when one class is about three quarters of the data (always-pneumonia scores 0.730).
2. Why we count duplicates and patients: the same child's X-rays in train and test would inflate the test score (leakage). 62 duplicate files, 170 patients across the official splits.
3. Why we look at image size, file size and brightness per class: a CNN can cheat on non-medical clues. We checked, and the classes overlap, so there is no cheap shortcut.
4. Why there is no imputation and no correlation matrix: the data is a folder of images with folder-derived labels, so there are no missing fields to fill and only two families of numeric features, both checked directly against the label.
5. The findings table at the end of the notebook is the bridge from the EDA to every later decision, including the threshold used at test time.
