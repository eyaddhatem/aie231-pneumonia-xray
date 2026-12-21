# Data

Not stored here (1.2 GB). Download it with `python data/download.py`; every notebook and `src/train.py` also download it automatically:

```python
import kagglehub
path = kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia')
```

Source: Kermany et al., Cell 2018; Mendeley Data v2, DOI 10.17632/rscbjbr9sj.2, CC BY 4.0.
Kaggle page: <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>.

Kaggle's own train/val/test folders are NOT used as splits: the code rebuilds a stratified, patient-grouped 70/15/15 split with seed 42 (`src/data.py`, `make_splits`) and stops if a patient, file or hash appears in two splits.
