# AIE231 Neural Networks: Chest X-ray pneumonia classification

Binary classification of paediatric chest X-rays as **NORMAL** or **PNEUMONIA** with a custom CNN, a frozen VGG16 and a block5 fine-tuned VGG16, following the AIE231 course project specification (`docs/`).

> **Educational course project. Not a medical device; do not use it for diagnosis.**

## Problem and metric
A missed pneumonia (false negative) is the costly error, so the **primary metric is recall on pneumonia**, always reported next to recall on normal, macro-F1 and AUC. A model that always answers “pneumonia” reaches 0.730 accuracy with recall on normal 0.000, which is why accuracy alone is not used. Input 224×224×3, one sigmoid output, weighted binary cross-entropy.

## Data
Chest X-Ray Images (Pneumonia), Kermany et al., *Cell* 2018; Mendeley Data v2, CC BY 4.0; Kaggle mirror `paultimothymooney/chest-xray-pneumonia`. 5,856 images (1,583 normal, 4,273 pneumonia). 32 duplicate files removed; stratified, patient-grouped 70/15/15 split with seed 42 (4,031 / 870 / 923). The data is **not** in this folder (1.2 GB): every notebook downloads it with `kagglehub`. See `data/README.md`.

## Results (held-out test, 923 images, final recipe, seeds 42 / 7 / 123)

| Model | Threshold | Recall pneumonia | Recall normal | Macro-F1 | AUC |
|---|---|---:|---:|---:|---:|
| VGG16 block5 fine-tuned, mean ± SD of 3 single models | 0.5 | 0.920 ± 0.027 | 0.980 ± 0.009 | 0.920 ± 0.020 | 0.989 |
| VGG16 block5 fine-tuned, mean ± SD of 3 single models | **0.15** (fixed on validation) | **0.968 ± 0.018** | 0.923 ± 0.041 | 0.943 ± 0.007 | 0.989 |
| 3-seed ensemble (a different predictor) | 0.15 | 0.977 | 0.915 | 0.948 | 0.990 |
| Majority-class baseline | 0.5 | 1.000 | 0.000 | 0.427 | n/a |
| Logistic regression (64×64 grey pixels) | 0.5 | 0.968 | 0.889 | 0.931 | 0.982 |
| One-hidden-layer MLP (64×64 grey pixels) | 0.5 | 0.970 | 0.906 | 0.939 | 0.984 |

Validation baselines: majority accuracy 0.730; logistic regression macro-F1 0.934; one-hidden-layer MLP macro-F1 0.940 (`python -m src.baselines` reproduces these and the test rows above; `experiments/baselines.csv`).

**Reading the baselines honestly.** On this dataset the simple baselines are strong: a one-hidden-layer MLP on 64×64 pixels already reaches 0.970 recall on pneumonia at threshold 0.5. VGG16 is better on ranking (AUC 0.989 vs 0.984) and, at its operating threshold 0.15, on recall on normal (0.923 vs 0.906) and macro-F1 (0.943 vs 0.939) at the same recall on pneumonia, but the margins are small. Likely reasons: pneumonia shows as large, low-frequency opacities that survive down-sampling, and the patient-level split cannot group NORMAL images (see the leakage-sensitivity check in M4b, section 10c).

**Reproduce the test table with one command:** `python -m src.evaluate`. It recomputes every number above from the frozen test probabilities in `experiments/frozen_test_predictions.csv` (3 seeds, 923 images), so the test images are not predicted again, and it writes `experiments/test_results_*.csv`, `experiments/error_analysis.csv` and the ROC/confusion figure. A unit test checks these numbers on every push.

Dataset: <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia> (original: <https://data.mendeley.com/datasets/rscbjbr9sj/2>).

## Folder map

| Folder | Contents |
|---|---|
| `notebooks/` | The 8 notebooks to run, in order: M1, M2, M3, **M4a, M4b, M5a, M5b**, Bonus. They import all project code from `src/` (in Colab they clone this repository first) |
| `data/` | `download.py` (downloads the dataset) and a README; no images in git |
| `src/` | `data.py` (loading, cleaning, leak-free split, tf.data), `models.py` (builders, hand parameter counts), `train.py` (training entry point, GradientTape step, early stopping, logging), `baselines.py` (majority, logistic regression and MLP baselines), `evaluate.py` (test metrics, ROC, confusion matrix, error analysis), `predict.py` (single inference entry point), `metrics.py`, `explog.py` (experiment log), `optimize.py` (bonus B1: TFLite size and speed) |
| `app/` | `app.py`, the Gradio live demo on top of `src/predict.py`; `web/` the public in-browser demo (bonus B3, live at <https://huggingface.co/spaces/eyaddhatem/aie231-pneumonia-demo>); `make_space.py` builds a Gradio Space folder |
| `tests/` + `.github/workflows/` | 22 pytest unit tests and the GitHub Actions workflow (bonus B2) |
| `configs/` | One file per experiment: `model_a_cnn`, `model_b_vgg16_frozen`, `model_c_vgg16_block5`, `tuning_vgg16_finetune`, `studies_cnn_one_factor`, `ablations_vgg16`, and `final_recipe` (frozen on validation in M4a) |
| `experiments/` | Saved results: `frozen_test_predictions.csv` (test probabilities, 3 seeds), `tuning_val.csv`, `ablations_val.csv`; the notebooks and `src/` add the experiment log, studies, test results and error analysis |
| `models/` | `vgg16_inference.weights.h5` (58.9 MB, weights only): the demo model, a retrain of seed 42 with `python -m src.train --seeds 42` on a Colab T4 (validation: recall pneumonia 0.970, recall normal 0.894, AUC 0.983). Notebook M5a also writes this file |
| `report/` | Final presentation (PDF) and speaker notes; put `report.pdf` here |
| `docs/` | The course project specification; `docs/milestones/` holds one review PDF per milestone (M1, M2, M3, 4a, 4b, 5a, 5b) |

## How to run (Google Colab, T4 GPU)
Runtime › Change runtime type › T4 GPU, then Runtime › Run all. Set `AUTHOR = 'your name'` in the first code cell. Each notebook downloads an `aie231_handoff_*.zip`; upload it when a later notebook asks.

| Step | Notebook | Time | Needs |
|---|---|---|---|
| 1 | `AIE231_M1_Topic_settled` | 5–8 min | nothing |
| 2 | `AIE231_M2_Baselines_ready` | ~10 min | nothing |
| 3 | `AIE231_M3_Models_training` | ~30 min | nothing |
| 4a | `AIE231_M4a_Tuning_and_ablations` | 40–60 min | nothing (validation only) |
| 4b | `AIE231_M4b_Test_evaluation_and_error_analysis` | ~5 min | m4a + m2 zips (test set, once) |
| 5a | `AIE231_M5a_Inference_pipeline` | 2–13 min | m3 zip |
| 5b | `AIE231_M5b_Repository_demo_submission` | ~3 min | m5a zip |
| Bonus | `AIE231_Bonus` (optional) | 15–25 min | m5a zip, same session as 5b |

**Test-set discipline:** M4a chooses on validation only and writes `configs/final_recipe.json`; M4b reads the test set once and cannot change any choice. The Bonus notebook uses validation only and changes no required result.

## Run the code locally

Python 3.12. Run every command from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pytest -q                                   # 22 unit tests, no dataset needed
python -m src.evaluate                                # reproduce the final test table (frozen predictions)
python -m src.train --author "Your Name"              # train the final recipe, 3 seeds (GPU; downloads the data)
python -m src.train --author "Your Name" --predict-test && python -m src.evaluate --frozen experiments/reproduced_test_predictions.csv
python -m src.predict path/to/xray.jpeg               # needs models/vgg16_inference.weights.h5 from M5a
python app/app.py                                     # Gradio demo
```

## Bonus work (spec section 7)

| Item | What | Command / evidence |
|---|---|---|
| B1 | Model-size and speed optimization: TFLite float32, dynamic-range int8, float16 and full int8, measured on validation (size, CPU ms per image, AUC, recall, identical decisions) with a decision rule fixed before the run | `python -m src.optimize` → `experiments/bonus_size_speed.csv` (also the Bonus notebook). Result on 200 stratified validation images, laptop CPU: dynamic-range int8 is **14.8 MB instead of 58.9 MB (3.98× smaller) and 557 ms vs 1,644 ms per image**, AUC 0.9795 vs 0.9793, **100% identical decisions** at threshold 0.15; it meets the rule and is the chosen variant |
| B2 | Unit tests with continuous integration: 22 pytest tests, including regression tests for the block5 trainable count, Dropout at inference and the README test numbers | `python -m pytest -q`; GitHub Actions on every push and pull request |
| B3 | Deployed public demo: **<https://huggingface.co/spaces/eyaddhatem/aie231-pneumonia-demo>**. A static web page (`app/web/index.html`) runs the model in the visitor's browser with ONNX Runtime Web (images never leave the device), with four example X-rays, two of them known test-set failures. Checked: the browser gives the same probabilities as Keras (0.987, 0.003, 0.970, 0.004 on the four examples) | `app/web/`; the ONNX model was converted from the trained Keras weights with `tf2onnx` (opset 17) and checked against Keras before upload. The Gradio Space route (`app/make_space.py`) now needs a paid Hugging Face plan, so the free static Space is used |
| B4 | Second dataset for generalization | not done, not claimed |

## Team

| Role (team of five: roles 1 and 3 merged) | Member | Files | Experiments |
|---|---|---|---|
| Tech Lead + Baselines and EDA | [name] | configs, `src/train.py`, M1, M2 | 3-seed final model |
| Data Engineer | [name] | `src/data.py` | augmentation and class-weight ablations |
| Model Architect | [name] | `src/models.py`, M3 | architecture ablations, GradientTape |
| Experimentation Engineer | [name] | M4a, `src/explog.py` | learning-rate, batch-size, optimizer studies |
| Evaluation and Deployment | [name] | M4b, M5a, M5b, `src/evaluate.py`, `src/predict.py`, `src/optimize.py`, `app/` | test evaluation, error analysis, demo, bonus |

## References
1. Kermany et al., *Cell* (2018), DOI 10.1016/j.cell.2018.02.010.
2. Kermany, Zhang, Goldbaum, Mendeley Data v2 (2018), DOI 10.17632/rscbjbr9sj.2, CC BY 4.0.
3. Simonyan and Zisserman, VGG16; ImageNet weights via `tf.keras.applications`.
4. AI assistance: [state where AI tools were used; the team reviewed and can explain all code].
