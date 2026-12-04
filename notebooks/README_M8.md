# M8 - Error analysis

*Spec section 3.6, error analysis · **Status: partly met: the analysis is done, the image figure is pending** · Owner role: Evaluation and Deployment Engineer*

## What the spec asks

> - Error analysis: inspect at least 20 misclassified or worst-predicted samples. Group them into failure categories, show examples with the predicted probabilities, and explain why the model failed on them (similar classes, poor image quality, rare class, label noise, unusual pattern).
> - Identify the most common confusion and propose one concrete fix; test the fix if time allows.

## Bullet by bullet

| # | What the bullet asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | At least 20 misclassified or worst-predicted samples inspected | 20 images wrong at threshold 0.15: all 16 ensemble misses plus the four most confident false alarms | **covered** |
| 2 | Grouped into failure categories | four categories: viral misses, bacterial misses, confident false alarms, seed-dependent borderline cases | **covered** |
| 3 | Shown with their predicted probabilities | report table 7 lists each image with its probability and its three per-seed probabilities | **covered as a table; the picture is pending** (gap 1) |
| 4 | Explain why the model failed | per category, with the viral/bacterial subtype counts and the calibration evidence; the viral explanation is labelled a hypothesis | **covered** |
| 5 | Identify the most common confusion | pneumonia called normal, and inside it viral more than bacterial | **covered** |
| 6 | Propose one concrete fix, test it if time allows | weight or oversample viral cases and report recall per subtype | **proposed, not tested** (allowed by the bullet) |

## The numbers the analysis rests on

923 test images at threshold 0.15. The three-seed ensemble misses 16 pneumonia images and raises 20 false alarms; the single models average 22.3 misses and 18.0 false alarms, and the two views are never mixed.

- **Subtype:** viral pneumonia is missed 10 times out of 222 (4.5%) against 6 of 466 bacterial (1.3%), and the same direction appears in every seed.
- **The 16 misses** come from 16 different patients and are confident, not borderline: median probability 0.044, maximum 0.136.
- **Stability:** 20 images are wrong in all three seeds (11 misses, 9 false alarms), which points at hard cases or label noise; a further 45 are wrong in only one or two seeds, and those are what the seed spread is made of.
- **Confident false alarms:** four normal images sit above 0.6 in all three seeds. For a screening tool these are the most worrying errors, because they are not borderline.
- **Calibration:** expected calibration error 0.070 for the ensemble (0.043 / 0.073 / 0.093 per seed). The probabilities are not calibrated, so a score is a ranking, not a risk.
- **Triage:** 211 images below 0.05, 652 above 0.4, and 60 in between holding 31 pneumonia and 29 normal, which is where a second reader would earn their time.

## Failure categories and the fix

1. **Viral pneumonia with a very low probability** (about 10 images). Viral disease is often diffuse and less dense than bacterial consolidation, and the training set has fewer viral examples. This is a hypothesis from the subtype counts, not a proven mechanism.
2. **Missed bacterial pneumonia** (6 images). Nothing more can be said without a radiologist reading the images.
3. **Normal images above threshold** (20, four of them above 0.6 in every seed). Confident false alarms, not borderline.
4. **Seed-dependent borderline cases** (45 images wrong in one or two seeds).

**Most common confusion:** pneumonia called normal, and within it viral more than bacterial. **Concrete fix:** weight or oversample the viral cases and report recall per subtype. Not tested, which the bullet explicitly allows.

## What we deliver

| File | What it contains |
|---|---|
| `m8_error_analysis.md` | the written analysis: counts, subtypes, per-seed stability, categories, the proposed fix |
| `experiments/curves/probability_histogram_test.png` | the probability histogram by true class, with the 0.15 threshold |
| report table 7 and section 6 | the 20 images with their probabilities, the categories, the triage and the fix |
| `notebooks/07_final_evaluation.ipynb` | the code that produces the error lists from the saved predictions |

## Open gaps

- **The image figure.** The table of 20 exists with file names and probabilities, but the spec asks to "show examples", and the dataset is not in the repository. Part 5 of `AIE231_extra_runs.ipynb` finds those 20 files in the downloaded data and draws them with true label and predicted probability; when it comes back the figure replaces the placeholder next to report table 7.
- **The fix is untested.** Stated as such everywhere it appears.
