# M1 - Problem formulation and exploratory data analysis

*Spec section 3.1, plus 6.1 for the repository skeleton · **Status: met** · Owner role: Tech Lead with the Baseline/EDA engineer*

## What the spec asks

> 3.1 Problem formulation and EDA
> - State the problem in one paragraph: who the user is, what the model predicts, and what a wrong prediction costs.
> - Define the input shape, the output, the loss function and the primary metric, and justify the metric from the cost of errors (for example recall for a medical screening task).
> - Explore the data before modelling: class or target distribution, missing values, duplicates, outliers, feature ranges and correlations, sample images or sequences per class.
> - End the EDA with a short list of findings and the modelling decision each one leads to.

> 6.1: "README.md: problem statement, dataset link, final results table, and exact commands to install, train, evaluate and run the demo."

## Bullet by bullet

| # | What the bullet asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | One paragraph: the user, what the model predicts, what a wrong prediction costs | `notebooks/01_eda.ipynb` section 1; report section 1 | **covered** |
| 2 | Input shape, output, loss, primary metric, justified from the cost of errors | notebook section 1 (technical definition table); report section 1 (Formulation) | **covered** |
| 3 | EDA: class distribution, missing values, duplicates, outliers, feature ranges and correlations, sample images per class | notebook sections 3 to 7; report section 3 and figures 1 and 2 | **covered**, with the two notes below on missing values and correlations |
| 4 | Closing list of findings, each tied to a modelling decision | notebook section 8; report section 3 (Findings and decisions) | **covered**, five findings |

## 1. The problem in one paragraph

The user is a radiology team in a paediatric clinic that wants a screening aid, not a diagnosis: the model flags chest X-rays that may show pneumonia so a doctor looks at those first. The input is one chest X-ray image; the output is a probability of pneumonia, turned into NORMAL or PNEUMONIA by a threshold. A false negative (a sick child called normal) delays treatment and is the costly error; a false positive (a healthy child flagged) costs a doctor a second look. The full statement is in `notebooks/01_eda.ipynb` section 1 and report section 1, including the required limitation statement for health data: this is a course project, not a diagnostic device.

## 2. Input, output, loss and metric

| Item | Choice | Why |
|---|---|---|
| Input | RGB image, 224 x 224 x 3 | what VGG16 and ResNet-50 expect; the dataset is greyscale so the channel is repeated |
| Scaling | raw pixels in [0,255]; the scaling is the model's first layer (`Rescaling(1/255)` for the small CNN, `preprocess_input` for VGG16) | the network sees [0,1]-style inputs, and training and inference share exactly one preprocessing path |
| Output | one unit, sigmoid, P(pneumonia) | binary task |
| Loss | binary cross-entropy, with class weights computed from the training split only | matches the sigmoid output and the 2.7:1 imbalance |
| **Primary metric** | **recall on pneumonia**, always reported next to recall on normal | a missed case is the costly error; accuracy is misleading when 73% of the images are pneumonia |
| Secondary | precision, F1, macro-F1, ROC-AUC, confusion matrix | recall alone can be gamed by always answering "pneumonia" |

The metric justification is the arithmetic, not an opinion: always answering "pneumonia" scores 0.730 accuracy with recall on normal 0.000. That is why accuracy is not the headline number and why every result is reported as a pair of recalls.

## 3. What the EDA found

| The bullet | Where | What it found |
|---|---|---|
| Class distribution | notebook section 3, report figure 1 | 5,856 files: 1,583 normal, 4,273 pneumonia, a 2.7:1 ratio; majority-class accuracy 0.730 |
| Duplicates | notebook section 4 | 62 byte-identical files in 30 MD5 groups; 32 removed; no group spans two official splits |
| Patient overlap (leakage) | notebook section 4 | 1,674 pneumonia patients, 1,110 with more than one image, and 170 of them appear in more than one of Kaggle's official splits; the official validation folder holds 16 images |
| Feature ranges | notebook section 5 | width, height, megapixels, aspect ratio and file size all described; median 1281x888, mean 1.42 megapixels, aspect 0.84 to 3.38, 283 files stored as RGB although every image is visually greyscale |
| Outliers | notebook section 7 | pixel statistics on 300 sampled images with the extreme brightness and contrast images printed as quality outliers; the size scatter in section 5 shows the tail of very large and very wide images |
| Sample images per class | notebook section 6 | a 2x6 grid, six random images per class with their dimensions |
| Findings to decisions | notebook section 8, report section 3 | five findings, each with the decision it drove |

The five findings and the decisions they drove:

1. Imbalance 2.7:1. Decision: class weights from the training split only (NORMAL 1.817, PNEUMONIA 0.690) and per-class recall as the reported metrics.
2. The official validation folder holds 16 images. Decision: ignore the official splits and rebuild a stratified, patient-grouped 70/15/15 split.
3. Duplicate files and patients spread across splits. Decision: remove exact duplicates, group by patient, and state the NORMAL case-id limitation (M2).
4. Image sizes vary widely and every image is greyscale. Decision: resize to 224x224, repeat the channel, scale inside the model.
5. Size, file size and brightness could be shortcuts. Decision: check them explicitly (below), augment only with rotation, zoom and contrast, and revisit them in the error analysis (M8).

## 4. Two parts of the third bullet that needed a second look

**Missing values.** There is no table to impute. The dataset is a folder of images, the label comes from the parent folder name in `src/data.py:build_inventory`, so no image can lack a label, and there is no metadata file whose fields could be blank. The one genuinely absent field is the pneumonia patient id: it is parsed from the file name (`person<ID>`), which NORMAL images do not have, so `patient_id` is empty for every NORMAL image by construction. The notebook drops those rows with `dropna` before the patient-overlap check, and the split falls back to the MD5 hash as the group for NORMAL images. That fallback is the origin of the stated limitation carried into M2. No imputation is applied anywhere, because there is nothing numeric to impute: the model reads pixels.

**Correlations.** No correlation matrix is computed, and the honest reason is that there are only two families of numeric features here: image geometry (width, height, megapixels, aspect, file size) and pixel statistics (mean and standard deviation of intensity). The question that matters is whether either correlates with the label, and that question is answered directly instead of through a coefficient: notebook section 5 plots width against height and the per-class distributions of aspect ratio and file size, section 7 plots the per-class distributions of mean brightness and contrast, and report section 3 summarises the result. Mean intensity is 0.489 for normal against 0.484 for pneumonia, with standard deviations 0.051 and 0.080, so the two distributions overlap almost completely. The geometry distributions overlap heavily as well. There is no brightness or file-size shortcut, the signal is spatial, and that is why a convolutional model is the right tool.

## What we deliver

| File | What it contains |
|---|---|
| `notebooks/01_eda.ipynb` | the four bullets above, section by section: problem statement and technical definition (1), inventory and class distribution (3), duplicates and patient overlap (4), size and quality (5), sample images per class (6), pixel statistics and outliers (7), findings to decisions (8) |
| `report/AIE231_report.tex` sections 1 and 3 | the same content in prose, with figures 1 and 2 and the shortcut check |
| `README.md` | problem statement, dataset link with licence, results table, install and run commands |
| `notebooks/README_M1.md` | the four points to be able to explain in the oral exam |

## Open gaps

None for this milestone. One correction is carried forward: an earlier draft said NORMAL file names carry no patient id, which is wrong (they carry a case id such as `IM-0523-0001-0002`). The EDA notebook, the code and the report now say the correct thing, and the consequence is handled in M2.
