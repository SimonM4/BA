"""Kaggle-Notebook (Skript) fuer Stufe 3: CRNN-Training auf der GPU.

Erwartet das Kaggle-Dataset "ba-stufe3-daten" mit Code/, Daten/Schrift/,
Daten/beschriftung/ und dem Roboflow-Datensatz (als ZIP oder von Kaggle
entpackt). Alle Ergebnisse landen in /kaggle/working/runs_stage3_crnn/.
"""
import subprocess
import sys
from pathlib import Path

EINGABE = Path("/kaggle/input")
code = next(EINGABE.rglob("train_stage3_crnn.py"))
basis = code.parents[1]
print("Projektordner:", basis)

# Roboflow-Daten: ZIP oder entpackter Ordner (erkennbar an data.yaml + train/images)
zip_kandidaten = list(EINGABE.rglob("german-license-plates*.zip"))
if zip_kandidaten:
    roboflow = zip_kandidaten[0]
else:
    roboflow = next(p.parent for p in EINGABE.rglob("data.yaml") if (p.parent / "train" / "images").is_dir())
print("Roboflow-Daten:", roboflow)

subprocess.run(["nvidia-smi"], check=False)
befehl = [sys.executable, str(code),
          "--basis", str(basis), "--arbeit", "/kaggle/working",
          "--zip", str(roboflow),
          "--beschriftung", str(next(EINGABE.rglob("beschriftung.csv"))),
          "--name", "crnn_kaggle_v1",
          "--n-synth", "200000", "--epochs", "40", "--batch", "256",
          "--device", "cuda", "--workers", "4", "--time", "8"]
print(" ".join(befehl), flush=True)
subprocess.run(befehl, check=True)

# Synthetische Bilder nicht als Output behalten (zu gross), nur den Lauf
import shutil
for p in Path("/kaggle/working").glob("synth_stage3_*"):
    shutil.rmtree(p, ignore_errors=True)
