"""Kaggle-Notebook (Skript) fuer Stufe 2: Datensatz aus Fahrzeugausschnitten
bauen (build_stage2_dataset.py) und YOLO26n trainieren (Lauf A+).

Eingaben: Dataset ba-stufe3-daten (Roboflow, Schrift, Handbeschriftung) und
ba-stufe2-daten (Code, datensatz1, models/yolo26n.pt).
Ausgabe: /kaggle/working/runs_stage2/a_plus/ und stage2_meta/.
"""
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)

E = Path("/kaggle/input")
code = next(E.rglob("build_stage2_dataset.py")).parent
schrift = next(E.rglob("GL-Nummernschild-Mtl.ttf")).parent
zips = list(E.rglob("german-license-plates*.zip"))
roboflow = zips[0] if zips else next(p.parent for p in E.rglob("data.yaml")
                                     if (p.parent / "train" / "images").is_dir() and (p.parent / "valid").is_dir())
d1 = next(p for p in E.rglob("datensatz1") if (p / "images" / "train").is_dir())
modell = next(E.rglob("yolo26n.pt"))
beschr = next(E.rglob("beschriftung.csv"))
print("Code", code, "\nRoboflow", roboflow, "\ndatensatz1", d1, "\nModell", modell, flush=True)

W = Path("/kaggle/working")
daten = W / "stage2_ausschnitte"
subprocess.run([sys.executable, str(code / "build_stage2_dataset.py"), "--out", str(daten),
                "--roboflow", str(roboflow), "--datensatz1", str(d1), "--beschriftung", str(beschr),
                "--code", str(code), "--font", str(schrift / "GL-Nummernschild-Mtl.ttf"),
                "--font-narrow", str(schrift / "GL-Nummernschild-Eng.ttf")], check=True)

subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, str(code / "train_stage2_plate_detection.py"),
                "--data", str(daten / "data.yaml"), "--model", str(modell),
                "--epochs", "150", "--patience", "25", "--imgsz", "640", "--batch", "32",
                "--device", "0", "--project", str(W / "runs_stage2"), "--name", "a_plus"], check=True)

# Auswertung auf dem echten Testsplit (Roboflow-test, Fahrzeugausschnitte)
from ultralytics import YOLO
best = next((W / "runs_stage2").rglob("a_plus*/weights/best.pt"))
m = YOLO(str(best))
r = m.val(data=str(daten / "data.yaml"), split="test", imgsz=640, batch=32, device=0,
          project=str(W / "runs_stage2"), name="a_plus_test")
print("TEST mAP50", r.box.map50, "mAP50-95", r.box.map, "P", r.box.mp, "R", r.box.mr)

# Bilder nicht als Output behalten, nur Metadaten
meta = W / "stage2_meta"
meta.mkdir(exist_ok=True)
for f in ("meta.csv", "zusammenfassung.json", "data.yaml"):
    shutil.copy(daten / f, meta / f)
shutil.rmtree(daten, ignore_errors=True)
