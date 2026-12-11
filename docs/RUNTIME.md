# Run time of milestones 1 and 2

Measured on the course spec's target, a free Colab T4, these are **plans, not yet measurements**: the last cell of each notebook prints the real minutes and appends them to `work/experiments/runtimes.csv`. Write the real numbers here after the first run.

| Notebook | Plan | Where the time goes |
|---|---|---|
| `milestone_1_topic_settled.ipynb` | 3 to 4 min | dataset download 1 to 2, reading and hashing the 5,856 images 1 to 2 |
| `milestone_2_baselines_ready.ipynb` | 5 to 7 min | EDA 1, baselines (64x64 grey arrays, logistic regression, one-hidden-layer MLP) about 3, train and validation images decoded once for the pipeline 1 to 3 |

Run both in the same Colab session: notebook 2 then reuses the download and the image inventory from notebook 1. The image cache notebook 2 writes (`work/cache/`, about 700 MB as uint8) is reused by the later milestone notebooks.

Measured in the test sandbox (2 CPU cores, no GPU): JPEG decode and resize to 224x224 at 253 images per second on X-ray-sized files (train and validation in about 0.3 min; Colab's CPU is slower, hence 1 to 3 min); saving and loading the 704 MB cache 0.4 s each. Both notebooks run end to end on a synthetic dataset with 0 failed cells.

The whole project (five milestone notebooks) is planned at about 30 minutes on a T4.
