# M9 - Inference pipeline and demo

*Spec section 3.7 · **Status: partly met: the pipeline and the demo exist, the saved weights and a recorded demo are pending** · Owner role: Evaluation and Deployment Engineer*

## What the spec asks

> 3.7 Inference pipeline and demo
> - Save the final model and every preprocessing object it needs.
> - Provide a single entry point, `predict.py` or a function, that takes raw input (an image file, a CSV row, a sequence), applies the same preprocessing as training, and returns the prediction with its confidence.
> - Build a small live demo on top of it: a Gradio or Streamlit app, or a clean command-line tool.
> - Measure and report the inference time per sample and the model size on disk.

## Bullet by bullet

| # | What the bullet asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | Save the final model and every preprocessing object it needs | the weights file `models/vgg16_final.weights.h5` is produced by the save cell, but is **not** in the repository yet; there are no separate preprocessing objects to save, because the scaling lives inside the model | **open** (gap 1) |
| 2 | One entry point that takes raw input and returns a prediction with its confidence | `src/predict.py`: `load_image`, `load_model`, `predict`, plus a CLI | **covered** |
| 3 | The same preprocessing as training | one path only: `preprocess_input` inside the model; `predict.py` feeds raw pixels at 224x224 | **covered** |
| 4 | A small live demo | `app/app.py`, Gradio: upload an X-ray, move a threshold slider, see the probability and the decision | **covered** (needs the weights to start) |
| 5 | Measure and report inference time per sample and model size on disk | report section 9: 58.9 MB and 0.34 s per image on CPU | **covered**, with the CPU/GPU distinction stated |

## 1. One preprocessing path, and why there is nothing else to save

The model owns its preprocessing: `Rescaling(1/255)` in the small CNN, `vgg16.preprocess_input` in the VGG16. `predict.py` therefore opens the image, resizes it to 224x224, converts to a 3-channel array and calls the model; there is no scaler, encoder or imputer to pickle, and no second implementation that could drift from the training path. This is the same design that answers 3.2's no-leakage bullet and 6.1's "no duplicated preprocessing between training and inference".

**The one thing that is not saved:** the weights. The three models behind the frozen test numbers were trained in a Colab session whose weights were not written out. The repository therefore documents the exact recipe and the save cell, but `models/` holds only a README. Part 4 of `AIE231_extra_runs.ipynb` trains the same recipe once (about 11 minutes on a T4), saves the file and prints its size, and after that the app starts. `models/README.md` says this plainly rather than implying a file that is not there.

## 2. The entry point

`python -m src.predict path/to/xray.jpeg` prints the probability and the decision at the default threshold, and `src/predict.py:predict` returns the same numbers for the app. The threshold default is 0.15, the same value recorded in `configs/m7_final.yaml` before the test run, so the demo behaves like the reported model rather than like a different operating point.

## 3. The demo

`app/app.py` is a Gradio interface: upload an image, move the threshold slider, read the probability and the label. It is deliberately a decision aid with the threshold exposed, because the calibration analysis (M8) says the score is not a risk estimate and the operating point is a choice.

## 4. Size and speed, measured

- **Parameters:** 14,715,201, which is **58.9 MB** as float32 weights. Exact arithmetic on the parameter count, not an estimate from a file.
- **Inference time:** median **0.34 s per image on CPU** (20 single-image runs after a warm-up call) and 0.32 s per image at batch 32 on the same CPU.
- The CPU figures are what we could measure without a GPU; on a free Colab T4 the same forward pass is faster and the notebook prints that number when the demo section runs. Neither figure includes JPEG decode and resize, which `PIL` does before the model is called.
- For a screening use case, 0.34 s per image is not the bottleneck; the reader is.

## What we deliver

| File | What it contains |
|---|---|
| `src/predict.py` | `load_image`, `load_model`, `predict`, and the CLI |
| `app/app.py` | the Gradio app |
| `models/README.md` | what the weights file is, its size, its preprocessing contract and its threshold |
| report section 9 | the deployment description with the measured numbers |
| `notebooks/07_final_evaluation.ipynb`, section 12 of the single Colab notebook | the code that saves the weights and prints size and per-image time |

## Open gaps

- **The weights file.** Not in the repository. Part 4 of `AIE231_extra_runs.ipynb` produces `models/vgg16_final.weights.h5` and prints its size; until then the app cannot start and the README says so.
- **A recorded demo.** The spec reviews the demo on Canvas, so a short screen recording of one correct prediction and one failure is worth having. It needs the weights above.
- The saved weights will reproduce the pipeline; they are not a re-measurement of the frozen test numbers, and the report says that.
