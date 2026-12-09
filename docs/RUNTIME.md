# Run time

Two kinds of numbers are kept apart here. **Measured** means a timer ran. **Estimate** means it was worked out from measured numbers and has not been timed on the target machine.

## Measured in the test sandbox (2 CPU cores, no GPU, real image size 224x224, batch 32)

One training step, random data, after a warm-up step (`bench` script: `src/models.py` builders):

| Model | Seconds per step | Minutes per epoch (127 steps) |
|---|---|---|
| Small CNN, width 8 | 0.10 | 0.2 |
| Small CNN, width 16 (reference) | 0.22 | 0.5 |
| Small CNN, width 32 | 0.59 | 1.3 |
| VGG16, frozen base (head only) | 4.39 | 9.3 |
| VGG16, block5 fine-tuning | 4.50 | 9.5 |

So VGG16 on CPU needs about 10 minutes per epoch, which is why the notebooks say to use a GPU.
The width ratio (0.45 : 1 : 2.7) is the cost ratio between the three width runs of section 8b on any hardware that is compute-bound.

All five milestone notebooks, run in order on a 135-image synthetic dataset with 64x64 images and 1 to 3 epochs, finish with 0 failed cells (total about 1 minute). That only proves the code paths work; it says nothing about T4 time.

## Estimates for a Colab T4 (not measured by us)

Anchors are the times your team measured in the earlier T4 runs: data download 4 min, EDA 1, baselines 4, small CNN about 8 (up to 15 epochs, about 32 s per epoch), VGG16 frozen about 9, VGG16 fine-tuned about 11, and 5 to 14 minutes per tuning run.

| Notebook | Estimate | What takes the time |
|---|---|---|
| 1 Topic settled | 5 to 8 min | download, one pass over 5,856 images |
| 2 Baselines ready | about 10 min | EDA 1, baselines 4; the inventory is reused from notebook 1 |
| 3 Models training | about 30 min | CNN 8, VGG16 frozen 9, VGG16 fine-tuned 11 |
| 4 Results frozen, default | 45 to 70 min | section 8b: 9 runs x at most 10 epochs x about 32 s, worst case 48 min, plus batch size 16 overhead |
| 4 with `FULL_REPRODUCTION = True` | add about 3 h 45 min | 6 tuning and 12 ablation runs live |
| 5 Final discussion | 2 min (13 min if it must train the model) | |
| **All five, default** | **about 1 h 45 min to 2 h 15 min** | |

The spec limit is one training run under 30 minutes on a free Colab GPU: every single run above is under 15 minutes.

## How to replace the estimates with measurements

The last cell of every notebook prints how long that notebook took and appends a row to `experiments/runtimes.csv` (notebook, minutes, GPU yes or no, date, author). Run the five notebooks once on a T4, then copy the real minutes into the table above.
