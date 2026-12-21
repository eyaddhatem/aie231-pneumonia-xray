---
title: AIE231 Pneumonia X-ray Demo
emoji: 🫁
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: cc-by-4.0
short_description: Pneumonia screening from chest X-rays, in your browser
---
Educational course project (AIE231 Neural Networks, Alamein International University).

VGG16 (ImageNet) with block5 fine-tuned on Chest X-Ray Images (Pneumonia), Kermany et al., Cell 2018,
Mendeley Data v2, CC BY 4.0. Decision threshold 0.15, fixed on the validation set. The model (ONNX, converted
from the trained Keras weights) runs entirely in the browser with ONNX Runtime Web: images never leave the
visitor's device. Example files starting with FAIL_ are test images the model gets wrong.

Code: https://github.com/eyaddhatem/aie231-pneumonia-xray

**Not a medical device; do not use it for diagnosis.**
