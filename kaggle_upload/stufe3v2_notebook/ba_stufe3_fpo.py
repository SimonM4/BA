"""Kaggle-Notebook (Skript): Stufe 3, Version 2.

Vortrainiertes Kennzeichen-OCR fast-plate-ocr (cct-s-v2-global, MIT-Lizenz,
Compact Convolutional Transformer nach Hassani et al. 2021, segmentierungsfrei)
wird auf deutsche Kennzeichen nachtrainiert (Transfer Learning):
  - synthetische deutsche Kennzeichen aus synth_plates.py (50.000, mit JPEG)
  - echte, von Hand beschriftete Roboflow-Kennzeichen (Trainingsteil, 40-fach)
Validierung nur auf echten Kennzeichen (getrennter Teil, keine gleiche
Kennzeichennummer in beiden Teilen).

ACHTUNG Methodik: Die echten Labels sind mit Vorschlaegen GENAU DIESES
vortrainierten Modells entstanden (von Hand geprueft). Die Validierung ist
daher fuer das Ausgangsmodell zu guenstig. Unabhaengiger Test: eigene Fotos,
ohne Vorschlaege beschriftet.
"""
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"
PY = [sys.executable, "-u"]


def run(cmd, check=True):
    print("\n$ " + " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=check)


if not os.environ.get("BA_KEIN_PIP"):
    run(PY[:1] + ["-m", "pip", "install", "-q", "fast-plate-ocr[train]", "onnxruntime-gpu"])

E = Path(os.environ.get("BA_EINGABE", "/kaggle/input"))
W = Path(os.environ.get("BA_ARBEIT", "/kaggle/working"))
N_SYNTH = os.environ.get("BA_N_SYNTH", "50000")
EPOCHEN = os.environ.get("BA_EPOCHEN", "30")
WDH = int(os.environ.get("BA_WDH_ECHT", "40"))
code = next(E.rglob("synth_plates.py")).parent
schrift = next(E.rglob("GL-Nummernschild-Mtl.ttf")).parent
beschr = next(E.rglob("beschriftung.csv"))
zips = list(E.rglob("german-license-plates*.zip"))
roboflow = zips[0] if zips else next(p.parent for p in E.rglob("data.yaml")
                                     if (p.parent / "train" / "images").is_dir() and (p.parent / "valid").is_dir())
sys.path.insert(0, str(code))
from train_stage3_crnn import syntax_korrektur, kennzahlen  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Vortrainiertes Modell holen
# ---------------------------------------------------------------------------
basis = W / "basis"
basis.mkdir(exist_ok=True)
URL = "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/"
for f in ("cct_s_v2_global.keras", "cct_s_v2_global_model_config.yaml", "cct_s_v2_global_plate_config.yaml"):
    urllib.request.urlretrieve(URL + f, basis / f)
    print("geladen", f, flush=True)
MODELL_CFG = basis / "cct_s_v2_global_model_config.yaml"
PLATE_CFG = basis / "cct_s_v2_global_plate_config.yaml"

# ---------------------------------------------------------------------------
# 2. Echte Kennzeichen: Ausschnitt wie im Beschriftungs-Tool, Aufteilung
# ---------------------------------------------------------------------------
import cv2  # noqa: E402
import numpy as np  # noqa: E402

daten = W / "s3v2"
(daten / "echt").mkdir(parents=True, exist_ok=True)
lies = (lambda n: (roboflow / n).read_bytes()) if roboflow.is_dir() else zipfile.ZipFile(roboflow).read
zeilen = [r for r in csv.DictReader(open(beschr, encoding="utf-8")) if r["status"] == "ok"]
for r in zeilen:
    img = cv2.imdecode(np.frombuffer(lies(f"{r['split']}/images/{r['bild']}"), np.uint8), cv2.IMREAD_COLOR)
    H, Wd = img.shape[:2]
    stem = r["bild"].rsplit(".", 1)[0]
    boxen = [l.split() for l in lies(f"{r['split']}/labels/{stem}.txt").decode().split("\n") if len(l.split()) >= 5]
    cx, cy, bw, bh = (float(v) for v in boxen[int(r["box"])][1:5])
    bw, bh = bw * Wd, bh * H
    x0 = max(0, int(cx * Wd - bw / 2 - 0.08 * bw)); x1 = min(Wd, int(cx * Wd + bw / 2 + 0.08 * bw))
    y0 = max(0, int(cy * H - bh / 2 - 0.15 * bh)); y1 = min(H, int(cy * H + bh / 2 + 0.15 * bh))
    cv2.imwrite(str(daten / "echt" / r["ausschnitt"]), img[y0:y1, x0:x1])

# Aufteilung nach Kennzeichennummer (gleiche Nummer = gleiches Auto -> gleicher Teil)
nummern = sorted({r["normalisiert"] for r in zeilen})
random.Random(42).shuffle(nummern)
n_train = round(0.6 * len(nummern))
train_nr = set(nummern[:n_train])
echt_train = [r for r in zeilen if r["normalisiert"] in train_nr]
echt_val = [r for r in zeilen if r["normalisiert"] not in train_nr]
print(f"echt: train {len(echt_train)} | val {len(echt_val)} (Nummern {n_train}/{len(nummern) - n_train})", flush=True)

# ---------------------------------------------------------------------------
# 3. Synthetische Kennzeichen
# ---------------------------------------------------------------------------
synth = daten / "synth"
run(PY + [code / "synth_plates.py", "--n", N_SYNTH, "--val-anteil", "0", "--seed", "7", "--workers", "4",
          "--out", synth, "--font", schrift / "GL-Nummernschild-Mtl.ttf",
          "--font-narrow", schrift / "GL-Nummernschild-Eng.ttf", "--jpeg",
          "--height", "8", "60", "--height-dist", "log", "--pitch", "0", "80", "--yaw", "-30", "30"])

with open(daten / "train.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_path", "plate_text", "plate_region"])
    for r in csv.DictReader(open(synth / "labels.csv", encoding="utf-8")):
        w.writerow([f"synth/{r['filename']}", r["normalized"], "Germany"])
    for _ in range(WDH):
        for r in echt_train:
            w.writerow([f"echt/{r['ausschnitt']}", r["normalisiert"], "Germany"])
with open(daten / "val.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_path", "plate_text", "plate_region"])
    for r in echt_val:
        w.writerow([f"echt/{r['ausschnitt']}", r["normalisiert"], "Germany"])

# ---------------------------------------------------------------------------
# 4. Ausgangsmodell auf echter Validierung (Referenz)
# ---------------------------------------------------------------------------
run(["fast-plate-ocr", "valid", "--model", basis / "cct_s_v2_global.keras",
     "--plate-config-file", PLATE_CFG, "--annotations", daten / "val.csv"], check=False)

# ---------------------------------------------------------------------------
# 5. Nachtrainieren
# ---------------------------------------------------------------------------
aus = W / "runs_stage3_fpo"
run(["fast-plate-ocr", "train", "--model-config-file", MODELL_CFG, "--plate-config-file", PLATE_CFG,
     "--annotations", daten / "train.csv", "--val-annotations", daten / "val.csv",
     "--weights-path", basis / "cct_s_v2_global.keras",
     "--epochs", EPOCHEN, "--batch-size", "128", "--lr", "0.0003",
     "--early-stopping-patience", "8", "--early-stopping-metric", "val_plate_acc",
     "--output-dir", aus])

best = max(aus.rglob("*.keras"), key=lambda p: ("best" in p.name, p.stat().st_mtime))
print("Bestes Modell:", best, flush=True)
run(["fast-plate-ocr", "valid", "--model", best, "--plate-config-file", PLATE_CFG,
     "--annotations", daten / "val.csv"], check=False)

# ---------------------------------------------------------------------------
# 6. Export nach ONNX und Einzelauswertung (mit/ohne Syntaxregeln)
# ---------------------------------------------------------------------------
(aus / "onnx").mkdir(parents=True, exist_ok=True)
run(["fast-plate-ocr", "export", "--model", best, "--format", "onnx", "--plate-config-file", PLATE_CFG,
     "--save-dir", aus / "onnx"], check=False)
from fast_plate_ocr import LicensePlateRecognizer  # noqa: E402

def auswerten(rec, name):
    pfade = [str(daten / "echt" / r["ausschnitt"]) for r in echt_val]
    ziele = [r["normalisiert"] for r in echt_val]
    roh = [re.sub(r"[^A-Z0-9]", "", p.plate.upper()) for p in rec.run(pfade)]
    syn = [syntax_korrektur(t) for t in roh]
    erg = {"modell": name, "n": len(ziele), "roh": kennzahlen(roh, ziele), "syntax": kennzahlen(syn, ziele)}
    with open(aus / f"vorhersagen_val_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ausschnitt", "box_hoehe_px", "ziel", "roh", "mit_syntax", "richtig"])
        for r, a, b, z in zip(echt_val, roh, syn, ziele):
            w.writerow([r["ausschnitt"], r["box_hoehe_px"], z, a, b, int(b == z)])
    print(json.dumps(erg), flush=True)
    return erg

ergebnisse = [auswerten(LicensePlateRecognizer("cct-s-v2-global-model"), "ausgang")]
onnx = list((aus / "onnx").rglob("*.onnx"))
if onnx:
    ergebnisse.append(auswerten(LicensePlateRecognizer(onnx_model_path=onnx[0], plate_config_path=PLATE_CFG),
                                "nachtrainiert"))
json.dump({"echt_train": len(echt_train), "echt_val": len(echt_val), "ergebnisse": ergebnisse},
          open(aus / "bericht_val.json", "w"), indent=2)
shutil.copy(daten / "val.csv", aus / "val.csv")
shutil.rmtree(daten / "synth", ignore_errors=True)
