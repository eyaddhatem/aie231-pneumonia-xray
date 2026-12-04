# M4 - Neural network design and implementation

*Spec section 3.4 · **Status: met except the optimizer comparison and the printed loss trace** · Owner role: Model Architect*

## What the spec asks

> 3.4 Neural network design and implementation. Implement at least three neural models of increasing sophistication, all in Keras:
> [Image track: Model A, custom CNN built from scratch; Model B, pretrained VGG16 or ResNet-50 with frozen base and a new classifier; Model C, fine-tuned pretrained model, last block unfrozen, small learning rate]
> - Draw the architecture and give the output shape of every layer.
> - Compute the number of parameters of each layer by hand and check it against `model.summary()`. Use the standard formulas: Dense = inputs x units + units; Conv2D = (F x F x C_in + 1) x filters.
> - Justify each choice in one or two sentences: activation function, output layer and loss, kernel size, padding, pooling, number of units, window length.
> - Apply and justify regularization: Dropout at minimum, plus early stopping based on validation loss.
> - Choose the optimizer from evidence: compare at least SGD, SGD with momentum and Adam on your own data.
> - Demonstrate understanding of training: for one model, write one manual training step with `tf.GradientTape` (forward pass, loss, gradients, update) and show the loss decreases.
> Weight initialization (for example He vs Glorot), Batch Normalization and a custom or weighted loss function are strongly recommended additions and count as ablations in 3.5.

## Bullet by bullet

| # | What the spec asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | Three models of increasing sophistication, in Keras | `src/models.py`: `build_cnn`, `build_vgg`, `unfreeze_block5` | **covered** |
| 2 | Output shape of every layer | report table 1, read from the built models | **covered** |
| 3 | Hand parameter count per layer with the standard formulas, checked against `model.summary()` | table below; the counts match `count_params()` exactly | **covered** |
| 4 | Justify activation, output layer and loss, kernel size, padding, pooling, units | report section 4.3 | **covered** |
| 5 | Regularization: Dropout plus early stopping on validation loss | `Dropout` 0.3 / 0.5 and `EarlyStopping(monitor="val_loss", restore_best_weights=True)` | **covered** |
| 6 | Optimizer chosen from evidence: SGD, SGD + momentum, Adam | not measured yet | **open** |
| 7 | Recurrent-model specifics (vanishing gradients, `clipnorm`) | **not applicable**: image track, no recurrent model | **N/A** |
| 8 | One manual `tf.GradientTape` step showing the loss decreases | `src/train.py:train_step_manual`, `fit_manual`; notebook 04 section on the manual loop | **code covered, printed trace pending** |
| 9 | Recommended additions: BatchNorm, weighted loss, initialisation | weighted binary cross-entropy used in every run; BatchNorm available in `build_cnn` and used in the CNN tuning runs; default Glorot/He initialisation kept | **covered** |

## 1. The three models

| Model | Spec role | Total params | Trainable | Notes |
|---|---|---|---|---|
| Small CNN from scratch | Model A | 27,809 | 27,809 | 3 x (Conv3x3 + MaxPool) with 16 / 32 / 64 filters, GlobalAveragePooling, Dense(64), Dropout, sigmoid |
| VGG16, frozen base | Model B | 14,715,201 | 513 | ImageNet base frozen, new head: GlobalAveragePooling, Dropout(0.5), Dense(1, sigmoid) |
| VGG16, block5 fine-tuned | Model C | 14,715,201 | 7,079,937 | block5 unfrozen, learning rate dropped to 1e-5 / 3e-5 for that run |

## 2. Parameter counts by hand, and the check

Using the spec's formulas, Dense = inputs x units + units and Conv2D = (F x F x C_in + 1) x filters:

| Layer | Hand count | `count_params()` |
|---|---|---|
| Conv2D 16 filters, 3x3, input 224x224x3 | (3x3x3 + 1) x 16 = 448 | 448 |
| Conv2D 32 filters, 3x3, 16 channels in | (3x3x16 + 1) x 32 = 4,640 | 4,640 |
| Conv2D 64 filters, 3x3, 32 channels in | (3x3x32 + 1) x 64 = 18,496 | 18,496 |
| Dense 64 after GlobalAveragePooling | 64 x 64 + 64 = 4,160 | 4,160 |
| Output Dense 1 | 64 x 1 + 1 = 65 | 65 |
| **CNN total** | **27,809** | **27,809** |
| VGG16 base | 14,714,688 | 14,714,688 |
| New head (GAP, Dropout, Dense 1) | 513 | 513 |
| **VGG16 total** | **14,715,201** | **14,715,201** |
| block5 unfrozen | 3 x 2,359,808 = 7,079,424, plus the 513 head | 7,079,937 trainable |

The CNN is the plain version (no BatchNorm). With BatchNorm the count would rise by two parameters per channel, which is why the tuning runs that used it are logged separately.

## 3. Justifications

- **Activation:** ReLU in hidden layers, because it does not saturate on the positive side and trains fast on image inputs.
- **Output and loss:** one sigmoid unit with binary cross-entropy, because the task is two-class and the output is a probability that a threshold can turn into a decision. A softmax with two units would be the same model with one redundant parameter.
- **Kernel size and padding:** 3x3 with `same` padding, the smallest kernel that still sees a neighbourhood, and padding so the spatial size only shrinks at pooling.
- **Pooling:** 2x2 max pooling after each conv block, to halve the resolution and keep the parameter count small.
- **Head:** GlobalAveragePooling instead of a large dense layer, so the head adds 513 parameters rather than millions, and Dropout before the output to slow memorisation.
- **Transfer learning:** VGG16 because it is the spec's first named option and its 224x224 input matches our preprocessing; block5 is the last block, so unfreezing it is the "last block unfrozen, small learning rate" case the spec describes.

## 4. Regularization

Dropout at 0.3 (CNN) and 0.5 (VGG16 head), plus early stopping on `val_loss` with `restore_best_weights=True`, patience 3 for the CNN and 2 for VGG16, plus the augmentation from M2. The curves in report figure 4 show both failure modes: the small CNN starts overfitting around epoch 6 (validation loss turns up to 0.57 while training loss keeps falling), and the frozen-base VGG16 bottoms at epoch 5 (0.184) and is restored there.

## 5. The manual training step

`src/train.py` implements the training loop twice on purpose: `fit_manual` is an explicit loop with `tf.GradientTape` (forward pass, loss, `tape.gradient`, `optimizer.apply_gradients`) that records train and validation loss per epoch, and `train_model` is the Keras `fit` path with callbacks that every reported run uses. Notebook 04 walks through the manual loop and prints the loss per epoch.

**What is missing here:** the repository copy of notebook 04 has its outputs cleared, so the printed decreasing-loss trace is not stored in the repo. Part 6 of `AIE231_extra_runs.ipynb` prints it on the real data, and the report will quote that trace. The code path itself is exercised by the tests and by every training run.

## What we deliver

| File | What it contains |
|---|---|
| `src/models.py` | `build_cnn`, `build_vgg`, `unfreeze_block5`, with the parameter counts in the docstrings |
| `src/train.py` | `train_step_manual`, `fit_manual` (GradientTape loop), `train_model` (Keras fit with callbacks), `make_optimizer`, `log_run` |
| `notebooks/04_models.ipynb` | the three models trained on validation, and the manual loop written out |
| report table 1 and section 4.3 | layer-by-layer output shapes, parameter counts, trainable flags and the justifications |
| `configs/m7_final.yaml`, `configs/m_extra_optimizers.yaml` | the final recipe and the optimizer-comparison settings |

## Open gaps

- **Optimizer from evidence (bullet 6):** SGD, SGD + momentum and Adam are not yet compared on our data. The settings and the code are ready (`make_optimizer`, `configs/m_extra_optimizers.yaml`, notebook 08); the run is part 1 of `AIE231_extra_runs.ipynb`.
- **Printed loss trace (bullet 8):** the code exists and runs, but the stored notebook has no outputs. Part 6 of the extra-runs notebook produces the trace on real data.
