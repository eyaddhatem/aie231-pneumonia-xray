"""Live demo (spec 3.7): a Gradio app on top of src.predict.

Run from the repository root:  python app/app.py        (set AIE231_SHARE=1 for a temporary public link)
The same file runs at the root of the Hugging Face Space (bonus B3, built by app/make_space.py).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE)):          # works in app/ inside the repo and at the root of a Hugging Face Space
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gradio as gr
from src.predict import THRESHOLD, load_model, predict

_CANDIDATES = [os.environ.get("AIE231_WEIGHTS", ""), os.path.join(HERE, "models", "vgg16_inference.weights.h5"),
               os.path.join(os.path.dirname(HERE), "models", "vgg16_inference.weights.h5")]
_WEIGHTS = next((p for p in _CANDIDATES if p and os.path.exists(p)), None)
if _WEIGHTS is None:
    sys.exit("Trained weights not found. Run notebook AIE231_M5a_Inference_pipeline and put "
             "vgg16_inference.weights.h5 in models/ (or set AIE231_WEIGHTS to its path).")
MODEL = load_model(_WEIGHTS)
SIZE_MB = os.path.getsize(_WEIGHTS) / 1e6

# Optional example X-rays (written by app/make_space.py): two correct cases and two known test-set failures,
# so the demo can show where the model fails (rubric: "shows a failure case").
_EXAMPLES_DIR = next((d for d in (os.path.join(HERE, "examples"), os.path.join(os.path.dirname(HERE), "examples"))
                      if os.path.isdir(d)), None)
EXAMPLES = (sorted(os.path.join(_EXAMPLES_DIR, f) for f in os.listdir(_EXAMPLES_DIR)
                   if f.lower().endswith((".jpeg", ".jpg", ".png"))) or None) if _EXAMPLES_DIR else None


def example_label(path: str) -> str:
    """Readable caption from the example file name, e.g. FAIL_true_NORMAL_false_alarm.jpeg -> 'Known failure: false alarm'."""
    n = os.path.splitext(os.path.basename(path))[0]
    if n.startswith("FAIL_"):
        return "Known failure: " + ("missed pneumonia" if "missed" in n else "false alarm")
    return "Correct: " + n.split("_")[0].capitalize()


IDLE = """<div class="verdict idle"><div class="v-title">Waiting for an X-ray</div>
<div class="v-sub">Upload a chest X-ray or pick an example to see the prediction.</div></div>"""


def verdict_html(p: float, label: str, ms: float) -> str:
    """Result card: decision, probability bar with the threshold marker, and timing."""
    pos = label == "PNEUMONIA"
    title = "Pneumonia suspected" if pos else "No pneumonia detected"
    side = "above" if pos else "below"
    return f"""<div class="verdict {'pos' if pos else 'neg'}">
  <div class="v-chip">{label}</div>
  <div class="v-title">{title}</div>
  <div class="v-sub">p(pneumonia) = <b>{p:.3f}</b>, {side} the decision threshold {THRESHOLD}</div>
  <div class="bar"><div class="fill" style="width:{p * 100:.1f}%"></div>
    <div class="thr" style="left:{THRESHOLD * 100:.0f}%" title="decision threshold {THRESHOLD}"></div></div>
  <div class="scale"><span>0 normal</span><span>threshold {THRESHOLD}</span><span>1 pneumonia</span></div>
  <div class="v-meta">The threshold is low on purpose: a missed pneumonia costs more than a false alarm.
    &middot; {ms:.0f} ms &middot; model {SIZE_MB:.1f} MB</div>
</div>"""


def classify(path):
    """Gradio callback: image file -> verdict card (decision at the fixed threshold, not at 0.5)."""
    if path is None:
        return IDLE
    r = predict(path, MODEL)
    return verdict_html(r["p_pneumonia"], r["label"], r["ms"])


HEADER = """<div class="hero">
  <div class="badge">AIE231 Neural Networks &middot; Course project</div>
  <h1>Pneumonia screening from chest X-rays</h1>
  <p>VGG16 (ImageNet) with the last block fine-tuned on 5,856 paediatric chest X-rays. Tuned for <b>recall</b>:
  a missed pneumonia is the costly error, so the decision threshold is 0.15, fixed on the validation set.</p>
</div>"""

ABOUT = f"""
| Item | Detail |
|---|---|
| **Model** | VGG16 (ImageNet weights), block5 fine-tuned, dropout 0.5, class weights, rotation/zoom/contrast augmentation |
| **Data** | Chest X-Ray Images (Pneumonia), Kermany et al., *Cell* 2018, CC BY 4.0; patient-grouped 70/15/15 split |
| **Test set (923 images, 3 seeds, threshold 0.15)** | recall pneumonia 0.968 &plusmn; 0.018 &middot; recall normal 0.923 &plusmn; 0.041 &middot; AUC 0.989 |
| **This demo's model** | a retrain of seed 42 (validation: recall pneumonia 0.970, recall normal 0.894, AUC 0.983) |
| **Input** | any JPEG/PNG, resized to 224&times;224, same preprocessing as training (`src/data.py`) |
| **Size / speed** | {SIZE_MB:.1f} MB of weights; the time of each prediction is shown on the result card |

**Known weaknesses:** viral pneumonia is missed more often than bacterial, and some healthy children are flagged
(false alarms), the price of the low threshold. The examples marked *Known failure* are real test-set mistakes.
"""

FOOTER = """<div class="foot">Educational project &middot; <b>not a medical device</b>; never use it for diagnosis.
Data: Kermany et al. 2018 (CC BY 4.0).</div>"""

CSS = """
.gradio-container {max-width: 1120px !important; margin: auto;}
.hero {padding: 28px 30px; border-radius: 20px; color: #fff;
  background: radial-gradient(circle at 85% 15%, rgba(255,255,255,.18), transparent 40%), linear-gradient(135deg, #4f46e5, #0ea5e9);}
.hero h1 {margin: 10px 0 6px; font-size: 2rem; font-weight: 750; letter-spacing: -.02em; color: #fff;}
.hero p {margin: 0; opacity: .92; max-width: 760px; line-height: 1.5;}
.badge {display: inline-block; padding: 4px 12px; border-radius: 999px; background: rgba(255,255,255,.2);
  font-size: .78rem; font-weight: 600; letter-spacing: .02em;}
.verdict {padding: 22px; border-radius: 18px; border: 1px solid var(--border-color-primary); background: var(--block-background-fill);}
.verdict.pos {border-color: #f97316; background: linear-gradient(180deg, rgba(249,115,22,.12), transparent 70%);}
.verdict.neg {border-color: #10b981; background: linear-gradient(180deg, rgba(16,185,129,.12), transparent 70%);}
.verdict.idle {text-align: center; padding: 38px 22px;}
.v-chip {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .72rem; font-weight: 700;
  letter-spacing: .06em; color: #fff; background: #64748b;}
.pos .v-chip {background: #f97316;} .neg .v-chip {background: #10b981;}
.v-title {font-size: 1.55rem; font-weight: 750; margin-top: 8px; letter-spacing: -.01em;}
.v-sub {opacity: .8; margin-top: 2px;}
.bar {position: relative; height: 12px; border-radius: 999px; margin-top: 18px; background: var(--neutral-200);}
.dark .bar {background: var(--neutral-700);}
.fill {height: 100%; border-radius: 999px; background: linear-gradient(90deg, #10b981, #f59e0b 45%, #f97316);}
.thr {position: absolute; top: -5px; width: 3px; height: 22px; border-radius: 2px; background: var(--body-text-color);}
.scale {display: flex; justify-content: space-between; font-size: .75rem; opacity: .7; margin-top: 6px;}
.v-meta {font-size: .8rem; opacity: .65; margin-top: 12px;}
.foot {text-align: center; font-size: .85rem; opacity: .7; padding: 6px 0 2px;}
"""

THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="sky", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])

with gr.Blocks(title="AIE231 · Pneumonia X-ray demo") as demo:
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=6):
            image = gr.Image(type="filepath", label="Chest X-ray (JPEG or PNG)", height=420,
                             sources=["upload", "clipboard"])
            with gr.Row():
                gr.ClearButton(image, value="Clear")
                run = gr.Button("Analyze X-ray", variant="primary")
            if EXAMPLES:
                gr.Examples([[p] for p in EXAMPLES], inputs=image, label="Try an example",
                            example_labels=[example_label(p) for p in EXAMPLES])
        with gr.Column(scale=5):
            verdict = gr.HTML(IDLE)
            with gr.Accordion("About this model", open=True):
                gr.Markdown(ABOUT)
    gr.HTML(FOOTER)
    run.click(classify, image, verdict)
    image.change(classify, image, verdict)      # also runs when an example is picked or the image is cleared

if __name__ == "__main__":
    demo.launch(share=os.environ.get("AIE231_SHARE") == "1", theme=THEME, css=CSS)
