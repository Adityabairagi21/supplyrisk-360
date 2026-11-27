"""Build a narrated demo video (MP4, 1920x1080) from the project's real outputs.

Scenes are rendered with the project design system; narration uses the offline Windows
voice (System.Speech); ffmpeg comes from imageio-ffmpeg. Run after the pipeline:
    python tools/make_demo_video.py            ->  reports/SupplyRisk360_demo.mp4
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imageio_ffmpeg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.image import imread  # noqa: E402

from supplyrisk import config  # noqa: E402
from supplyrisk.viz import theme as T  # noqa: E402

FIG = config.FIGURES
RES = config.RESULTS
OUT = ROOT / "reports" / "SupplyRisk360_demo.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1920, 1080


# --------------------------------------------------------------------------- numbers (never hand-typed)
def numbers():
    n = {}
    for k in config.TASKS:
        r = pd.read_csv(RES / f"{k}_experiments.csv")
        s = r[r.selected].iloc[0]
        n[k] = dict(model=s.model, roc=s.test_roc_auc, lo=s.roc_auc_lo, hi=s.roc_auc_hi, pr=s.test_pr_auc,
                    base=json.load(open(RES / f"{k}_majority_baseline.json"))["pr_auc"])
    n["leak"] = json.load(open(RES / "naive_window_leakage.json"))
    ab = pd.read_csv(RES / "eval_global_weather_ablation.csv").set_index("model")
    n["noweather"] = ab.loc["Logistic Regression", "test_roc_auc_without_weather"]
    g = pd.read_csv(config.EXPORTS / "global_shipments.csv")
    n["ship"] = len(g)
    n["rate"] = g.Disrupted.mean()
    n["high"] = int((pd.read_csv(config.EXPORTS / "global_predictions.csv").RiskTier == "High").sum())
    return n


# --------------------------------------------------------------------------- frame rendering
def frame(title: str, caption: str, *, image: Path | None = None, crop=None, body=None, kicker="SUPPLYRISK 360"):
    T.apply()
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(T.BG)
    fig.text(0.04, 0.945, kicker, fontsize=13, color=T.ACCENT, fontweight="bold", fontfamily=T.HEAD_FONT)
    fig.text(0.04, 0.895, title, fontsize=30, color=T.TEXT, fontweight="bold", fontfamily=T.HEAD_FONT, va="center")
    if image is not None:
        img = imread(str(image))
        if crop:
            x0, y0, x1, y1 = crop
            img = img[y0:y1, x0:x1]
        ih, iw = img.shape[:2]
        box_w, box_h = 0.92, 0.66
        scale = min(box_w * W / iw, box_h * H / ih)
        w, h = iw * scale / W, ih * scale / H
        ax = fig.add_axes([(1 - w) / 2, 0.18 + (box_h - h) / 2, w, h])
        ax.imshow(img)
        ax.axis("off")
    if body:
        body(fig)
    # caption band
    fig.add_artist(plt.Rectangle((0, 0), 1, 0.13, transform=fig.transFigure, color=T.BG2, zorder=0))
    fig.add_artist(plt.Rectangle((0, 0.13), 1, 0.002, transform=fig.transFigure, color=T.BORDER))
    fig.text(0.04, 0.065, "\n".join(textwrap.wrap(caption, 150)[:2]), fontsize=17, color=T.TEXT2, va="center",
             linespacing=1.5)
    path = Path(tempfile.mkdtemp()) / "f.png"
    fig.savefig(path, dpi=100, facecolor=T.BG)
    plt.close(fig)
    return path


def tiles(items, y=0.42, h=0.22):
    def draw(fig):
        n = len(items)
        w = (0.92 - 0.02 * (n - 1)) / n
        for i, (label, value, sub, color) in enumerate(items):
            x = 0.04 + i * (w + 0.02)
            fig.add_artist(plt.Rectangle((x, y), w, h, transform=fig.transFigure, color=T.CARD, ec=T.BORDER, lw=1))
            fig.add_artist(plt.Rectangle((x, y + 0.02), 0.003, h - 0.04, transform=fig.transFigure, color=T.ACCENT))
            fig.text(x + 0.015, y + h - 0.04, label.upper(), fontsize=13, color=T.TEXT2, fontweight="semibold")
            fig.text(x + 0.015, y + h / 2 - 0.01, value, fontsize=40, color=color, fontweight="semibold", va="center")
            fig.text(x + 0.015, y + 0.03, sub, fontsize=13, color=T.TEXT2)
    return draw


def bullets(lines, y0=0.74, step=0.085, size=22):
    def draw(fig):
        for i, (head, text) in enumerate(lines):
            y = y0 - i * step
            fig.add_artist(plt.Rectangle((0.06, y - 0.03), 0.003, 0.055, transform=fig.transFigure, color=T.ACCENT))
            fig.text(0.075, y + 0.008, head, fontsize=size, color=T.TEXT, fontweight="semibold")
            fig.text(0.075, y - 0.025, text, fontsize=size - 6, color=T.TEXT2)
    return draw


# --------------------------------------------------------------------------- audio / video
def speak(text: str, path: Path, voice="Microsoft Zira Desktop"):
    ps = (
        "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"try {{ $s.SelectVoice('{voice}') }} catch {{}}; $s.Rate = 0; "
        f"$s.SetOutputToWaveFile('{path}'); $s.Speak([IO.File]::ReadAllText('{path.with_suffix('.txt')}')); $s.Dispose()"
    )
    path.with_suffix(".txt").write_text(text, encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True)
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def segment(img: Path, wav: Path, dur: float, out: Path):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-i", str(img), "-i", str(wav),
                    "-af", "apad=pad_dur=0.8", "-t", f"{dur + 0.8:.2f}", "-r", "24",
                    "-c:v", "libx264", "-tune", "stillimage", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1", str(out)], check=True)


def scenes():
    n = numbers()
    g, d, c = n["global"], n["dataco"], n["casra"]
    pbi = Path(tempfile.gettempdir()).parent / "claude"  # live captures are optional
    S = []
    S.append(("SupplyRisk 360", "Early supply chain disruption intelligence · temporal risk analytics, explainable ML and Power BI",
              dict(body=tiles([("Datasets", "3", "kept as separate tasks", T.TEXT),
                               ("Models", "3", "LogReg · Random Forest · XGBoost", T.TEXT),
                               ("Power BI pages", "6", "executive to explainable AI", T.TEXT),
                               ("Tests", "40", "leakage, splits, exports", T.LOW)])),
              "This is SupplyRisk 360, an early warning system for supply chain disruption. It combines temporal risk "
              "analytics, explainable machine learning and a six page Power BI report."))
    S.append(("Three datasets, three separate questions", "Never merged · scores are not compared across tasks",
              dict(body=bullets([
                  ("Global Supply Chain Risk 2024–26  ·  synthetic", "Will this shipment be disrupted?   5,000 shipments"),
                  ("DataCo Smart Supply Chain", "Will this order ship later than scheduled?   172,765 order lines"),
                  ("CaSRA supplier dataset  ·  simulated", "Will this supplier be high-disruption tomorrow?   10 suppliers × 60 days")])),
              "We use three public datasets for three different questions: shipment disruption, late delivery, and "
              "next day supplier risk. They are never merged, and synthetic data is labelled everywhere."))
    S.append(("Data integrity first: removing leakage", "Lead time is measured after the outcome, so it is excluded",
              dict(image=FIG / "01_global_leadtime_leakage.png"),
              "Before modelling, every column was audited. Lead time looks predictive, but disrupted shipments take "
              "about twice as long per kilometre in every mode. It is recorded after the outcome, so it was removed."))
    S.append(("History features that never see the future", "Only outcomes already known at prediction time are used",
              dict(body=tiles([("Naive window leak · Global", f"{n['leak']['Global']:.1%}", "of outcomes not yet known", T.HIGH),
                               ("Naive window leak · DataCo", f"{n['leak']['DataCo']:.1%}", "of outcomes not yet known", T.HIGH),
                               ("Our features", "0%", "verified by brute force", T.LOW)])),
              f"A naive thirty day rolling rate would have used outcomes that were still unknown: "
              f"{n['leak']['Global']*100:.0f} percent on the global data. Our history features only count outcomes "
              "that were already known, and a test proves it."))
    S.append(("What drives disruption", "Descriptive view of the Global data · association, not causation",
              dict(image=FIG / "02_global_drivers.png"),
              "Weather and geopolitical risk dominate. Transport mode barely matters in this synthetic dataset."))
    S.append(("Model results on untouched test data", "Chronological split · threshold chosen on validation · 95% bootstrap CI",
              dict(body=tiles([
                  ("Shipment disruption", f"{g['roc']:.3f}", f"{g['model']} · CI {g['lo']:.2f}–{g['hi']:.2f}", T.ACCENT),
                  ("Late delivery", f"{d['roc']:.3f}", f"{d['model']} · CI {d['lo']:.2f}–{d['hi']:.2f}", T.ACCENT),
                  ("Supplier next-day", f"{c['roc']:.3f}", f"{c['model']} · CI {c['lo']:.2f}–{c['hi']:.2f}", T.ACCENT2)])),
              f"On untouched test data, the selected models reach a ROC A U C of {g['roc']:.2f} for shipment disruption, "
              f"{d['roc']:.2f} for late delivery, and {c['roc']:.2f} for next day supplier risk. "
              "Every model was chosen on validation data only."))
    S.append(("Reported honestly", "Weak or null results are shown, not hidden",
              dict(body=bullets([
                  ("Weather dependence", f"Without the weather field, Global ROC-AUC falls to {n['noweather']:.3f}"),
                  ("History features", "No gain on synthetic Global data, neutral on DataCo"),
                  ("Small supplier sample", "Wide confidence interval on 90 test supplier-days")])),
              f"The results are reported honestly. Without the weather field, performance drops to "
              f"{n['noweather']:.2f}, history features did not help on synthetic data, and the supplier task has a wide "
              "confidence interval."))
    S.append(("Explainable AI with SHAP", "Contributions in probability points · SHAP explains the model, not causes",
              dict(image=FIG / "06_global_shap_global.png"),
              "SHAP shows what each model relies on, in probability points an executive can read. "
              "It explains the model, not the cause of a disruption."))
    S.append(("Why one shipment is flagged", "From the average shipment to this one, factor by factor",
              dict(image=FIG / "06_global_waterfall.png"),
              "For any single shipment, we show exactly which factors pushed its risk up or down."))
    S.append(("Supplier risk intelligence", "CaSRA data is simulated and labelled as such",
              dict(image=FIG / "07_supplier_ranking.png"),
              "Suppliers are ranked by risk level, with a fourteen day trend to spot rising risk early."))
    for i, (key, name, line) in enumerate([
        ("01_overview", "Executive Risk Overview", f"The executive page: {n['ship']:,} shipments, a {n['rate']:.0%} disruption rate, and {n['high']} high risk shipments in the test period."),
        ("02_temporal", "Temporal Risk Intelligence", "Rolling seven and thirty day rates, quarterly change, and weekday patterns."),
        ("03_supplier", "Supplier & Carrier Intelligence", "Supplier ranking and trends, with carrier, weather and geopolitical indicators."),
        ("04_network", "Transportation & Geography", "A lane matrix and the highest risk routes."),
        ("05_models_global", "Machine Learning Performance", "Model comparison, curves, confusion matrix and the imbalance study, for one task at a time."),
        ("06_xai_global", "Explainable AI Intelligence", "Global importance, high risk records with plain English drivers, and an individual explanation."),
    ]):
        S.append((f"Power BI · {name}", f"Page 0{i+1} of the six-page Power BI report · rendered from the report's exported data",
                  dict(image=FIG / f"powerbi_preview_{key}.png"), line))
    S.append(("Reproducible end to end", "github.com/Adityabairagi21/supplyrisk-360",
              dict(body=bullets([
                  ("One command", "python run_pipeline.py  →  notebooks, models, exports, report"),
                  ("Guarded by tests", "40 tests: leakage, temporal cut-off, split purging, SMOTE scope, schemas"),
                  ("Power BI project", "Generated from code, verified in Power BI Desktop")])),
              "Everything is reproducible with one command, guarded by forty tests. Thank you."))
    return S


def main():
    tmp = Path(tempfile.mkdtemp(prefix="srdemo_"))
    parts = []
    for i, (title, caption, kw, narration) in enumerate(scenes()):
        img = frame(title, caption, **kw)
        wav = tmp / f"s{i:02d}.wav"
        dur = speak(narration, wav)
        seg = tmp / f"s{i:02d}.mp4"
        segment(img, wav, dur, seg)
        parts.append(seg)
        print(f"scene {i+1:02d} {dur:5.1f}s  {title}")
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(OUT)], check=True)
    print(f"video: {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
