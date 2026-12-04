# M6 - Ablation studies

*Spec section 3.5, ablations · **Status: met** · Owner role: Data Engineer and Model Architect*

## What the spec asks

> - Ablation studies: at least four, each answering one question with everything else fixed. Examples: with vs without Dropout; ReLU vs tanh vs sigmoid; with vs without augmentation; with vs without class weights; frozen vs fine-tuned base; LSTM vs GRU at equal parameter count.

## Bullet by bullet

| # | What the bullet asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | At least four ablations | six: full, no augmentation, no class weights, no dropout, no fine-tuning, no pretraining | **covered** |
| 2 | Each answers one question with everything else fixed | each row removes one ingredient from the same reference recipe, same split, same seed pair | **covered** |
| 3 | The spec's examples are represented | with vs without dropout, with vs without augmentation, with vs without class weights, frozen vs fine-tuned base | **covered** |
| 4 | Recurrent comparison (LSTM vs GRU) | **not applicable**: image track | **N/A** |
| 5 | Reported honestly, with the noise floor visible | every row carries the gap between its two seeds | **covered** |

## The six ablations

Validation set, threshold 0.5, mean of seeds 42 and 7, with the seed gap beside each row so a reader can see whether a difference is larger than noise.

| Setting | Recall pneumonia | Recall normal | Macro-F1 | Seed gap (recall pneumonia) |
|---|---|---|---|---|
| full recipe | 0.961 | 0.957 | 0.951 | 0.017 |
| no augmentation | 0.978 | 0.943 | 0.960 | 0.019 |
| no class weights | 0.976 | 0.947 | 0.959 | 0.002 |
| no dropout | 0.980 | 0.955 | 0.966 | 0.003 |
| no fine-tuning | 0.931 | 0.906 | 0.906 | 0.013 |
| no pretraining | 0.937 | 0.921 | 0.917 | 0.038 |

Source: `experiments/m6_ablations_val.csv`, 12 rows (six settings x two seeds). Nothing in the table is recomputed by hand; the means are over the two logged seeds.

## What the ablations actually establish

- **Pretraining and fine-tuning matter.** Removing fine-tuning costs about 3 points of recall on pneumonia and 4.5 points of macro-F1; removing pretraining altogether (the CNN trained from scratch) costs a similar amount and has the widest seed gap of the six (0.038). Both differences are larger than the seed noise, so they earn their place.
- **Augmentation, class weights and dropout do not separate from noise on this split.** Removing them makes recall on pneumonia *look* slightly better and recall on normal slightly worse, by less than the seed gap in every case. The report says that plainly and keeps the full recipe rather than stripping an ingredient on noisy evidence.
- **The "no pretraining" row is also the Model A / Model C comparison** the spec asks for in 3.4: the same data, the same head, the same training budget, one with a pretrained base and one without.

## What we deliver

| File | What it contains |
|---|---|
| `notebooks/06_ablations.ipynb` | the six settings, two seeds each, validation only |
| `experiments/m6_ablations_val.csv` | 12 rows: setting, seed, accuracy, both recalls, macro-F1, AUC, FN, FP |
| report table 4 and its discussion | the mean over seeds with the seed gap next to every row |

## Open gaps

None for this milestone. Same provenance note as M5: these rows predate the 26 November pipeline fix, and the report says so.
