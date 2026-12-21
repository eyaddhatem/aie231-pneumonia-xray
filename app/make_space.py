"""Bonus B3: build (and optionally publish) the public Hugging Face Space for the demo.

The Space folder holds app.py at its root, src/, the trained weights, a CPU requirements file, the Space
README, and four example X-rays from the test set: one correct NORMAL, one correct PNEUMONIA, the most
confident missed pneumonia and the most confident false alarm of the frozen 3-seed ensemble (so the demo
shows a failure case). The dataset is CC BY 4.0 (Kermany et al. 2018), which allows sharing with credit.

Run from the repository root:
    python app/make_space.py                                   # build hf_space/ (downloads the dataset for the examples)
    python app/make_space.py --no-examples                     # build without example images
    hf auth login                                              # YOU log in with your own token (once)
    python app/make_space.py --push your-username/aie231-pneumonia-demo
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

SPACE_REQUIREMENTS = """tensorflow==2.21.0
numpy==2.1.3
pandas==2.3.3
scikit-learn==1.7.2
pillow==11.3.0
"""

SPACE_README = """---
title: AIE231 Pneumonia X-ray Demo
emoji: 🫁
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: {gradio}
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-4.0
---
Educational course project (AIE231 Neural Networks, Alamein International University). VGG16 (ImageNet) with
block5 fine-tuned on Chest X-Ray Images (Pneumonia), Kermany et al., Cell 2018, Mendeley Data v2, CC BY 4.0.
Decision threshold 0.15, fixed on the validation set. Example files starting with FAIL_ are test images the
model gets wrong.

**Not a medical device; do not use it for diagnosis.**
"""


def pick_examples(frozen_csv: str, threshold: float) -> dict:
    """Example file names from the frozen test probabilities: {target name: original file name}."""
    import pandas as pd

    from src.evaluate import error_table
    f = pd.read_csv(frozen_csv)
    p = f[[c for c in f.columns if c.startswith("p") and c[1:].isdigit()]].mean(1)
    err = error_table(f, threshold)
    ok_normal = f[(f.label == 0) & (p < 0.05)].iloc[0].file
    ok_pneu = f[(f.label == 1) & (p > 0.95)].iloc[0].file
    fn = err[err.label == 1].iloc[0]
    fp = err[err.label == 0].iloc[0]
    return {"NORMAL_correct.jpeg": ok_normal, "PNEUMONIA_correct.jpeg": ok_pneu,
            f"FAIL_true_PNEUMONIA_{fn.subtype}_missed.jpeg": fn.file, "FAIL_true_NORMAL_false_alarm.jpeg": fp.file}


def copy_examples(dest: str, threshold: float) -> list:
    """Find the example images in the downloaded dataset and copy them under readable names."""
    from pathlib import Path

    from src.data import download, find_data_root
    wanted = pick_examples(os.path.join(ROOT, "experiments", "frozen_test_predictions.csv"), threshold)
    index = {(p.parent.name, p.name): p for p in Path(find_data_root(download())).rglob("*.jpeg")
             if "__MACOSX" not in p.parts}                    # keyed by class folder too: names repeat across classes
    os.makedirs(dest, exist_ok=True)
    done = []
    for target, name in wanted.items():
        cls = "NORMAL" if "true_NORMAL" in target or target.startswith("NORMAL") else "PNEUMONIA"
        if (cls, name) in index:
            shutil.copy(index[(cls, name)], os.path.join(dest, target))
            done.append(f"{target} <- {cls}/{name}")
    return done


def build(out: str, weights: str, examples: bool = True) -> str:
    """Assemble the Space folder at `out` and return its path."""
    import gradio

    from src.predict import THRESHOLD
    if not os.path.exists(weights):
        sys.exit(f"Weights not found: {weights}. Run notebook M5a and put vgg16_inference.weights.h5 in models/.")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "models"))
    shutil.copytree(os.path.join(ROOT, "src"), os.path.join(out, "src"), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(HERE, "app.py"), os.path.join(out, "app.py"))          # Spaces run app.py at the root
    shutil.copy(weights, os.path.join(out, "models", "vgg16_inference.weights.h5"))
    with open(os.path.join(out, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(SPACE_REQUIREMENTS)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(SPACE_README.format(gradio=gradio.__version__))
    if examples:
        for line in copy_examples(os.path.join(out, "examples"), THRESHOLD):
            print("example:", line)
    return out


def push(folder: str, space_id: str) -> str:
    """Upload the folder to a Hugging Face Space. Uses the token saved by `hf auth login` (your own account)."""
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=space_id, repo_type="space")
    return f"https://huggingface.co/spaces/{space_id}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "hf_space"))
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "vgg16_inference.weights.h5"))
    ap.add_argument("--no-examples", action="store_true")
    ap.add_argument("--push", metavar="USER/SPACE", help="upload after building (log in first with `hf auth login`)")
    a = ap.parse_args()
    folder = build(a.out, a.weights, not a.no_examples)
    print("Space folder ready:", folder)
    if a.push:
        print("public demo:", push(folder, a.push), "(the first build on Hugging Face takes a few minutes)")


if __name__ == "__main__":
    main()
