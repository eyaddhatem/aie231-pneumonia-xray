# Models

`vgg16_inference.weights.h5` (58.9 MB, weights only, no optimizer state) is the trained model used by
`src/predict.py`, `app/app.py` and the public demo. It is not stored in git (GitHub warns above 50 MB); download it
from the public Hugging Face Space:

```bash
curl -L -o models/vgg16_inference.weights.h5 https://huggingface.co/spaces/eyaddhatem/aie231-pneumonia-demo/resolve/main/keras/vgg16_inference.weights.h5
```

Or make it yourself: `python -m src.train --seeds 42 --author "Your Name"` (Colab T4, about 7 minutes), then rename
`models/vgg16_seed42.weights.h5`. Notebook M5a also writes it.

This file is a retrain of seed 42 (validation: recall pneumonia 0.970, recall normal 0.894, AUC 0.983). The test
results in the README come from the three frozen models of notebook M4b (`experiments/frozen_test_predictions.csv`).
