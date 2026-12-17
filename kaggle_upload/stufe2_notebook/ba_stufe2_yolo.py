"""Kaggle-Notebook (Skript) fuer Stufe 2 (Lauf A+ v2: mit Perspektive und Unschaerfe): Datensatz aus Fahrzeugausschnitten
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
subprocess.run([sys.executable, "-u", str(code / "build_stage2_dataset.py"), "--out", str(daten),
                "--roboflow", str(roboflow), "--datensatz1", str(d1), "--beschriftung", str(beschr),
                "--code", str(code), "--font", str(schrift / "GL-Nummernschild-Mtl.ttf"),
                "--font-narrow", str(schrift / "GL-Nummernschild-Eng.ttf")], check=True)

# Der Upload enthaelt eine eigene Kopie des Datensatzgenerators. Bei
# veralteter Version vor dem GPU-Training abbrechen.
if not (daten / "duplikate.csv").is_file():
    raise RuntimeError("Split-Pruefung fehlt. Zuerst ba-stufe2-daten aktualisieren.")
subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "-u", str(code / "train_stage2_plate_detection.py"),
                "--data", str(daten / "data.yaml"), "--model", str(modell),
                "--epochs", "150", "--patience", "25", "--imgsz", "640", "--batch", "32",
                "--device", "0", "--project", str(W / "runs_stage2"), "--name", "a_plus_v3"], check=True)

# Auswertung auf dem echten Testsplit (Roboflow-test, Fahrzeugausschnitte)
from ultralytics import YOLO
best = next((W / "runs_stage2").rglob("a_plus_v3*/weights/best.pt"))
m = YOLO(str(best))
import csv, json, os
ergebnis = {}
for sp in ("val", "test"):
    r = m.val(data=str(daten / "data.yaml"), split=sp, imgsz=640, batch=32, device=0,
              project=str(W / "runs_stage2"), name=f"a_plus_v3_{sp}")
    ergebnis[sp] = {"P": float(r.box.mp), "R": float(r.box.mr), "mAP50": float(r.box.map50),
                    "mAP50-95": float(r.box.map)}
    # Recall (conf 0.25, IoU >= 0.5) nach Kennzeichenhoehe und Neigung
    meta = [x for x in csv.DictReader(open(daten / "meta.csv")) if x["split"] == sp]
    def iou(a, b):
        ax0, ay0, ax1, ay1 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
        bx0, by0, bx1, by1 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
        i = max(0, min(ax1, bx1)-max(ax0, bx0)) * max(0, min(ay1, by1)-max(ay0, by0))
        return i / (a[2]*a[3] + b[2]*b[3] - i + 1e-9)
    nach_h, nach_p = {}, {}
    for x in meta:
        bild = daten / "images" / x["datei"]
        gt = [list(map(float, l.split()[1:])) for l in open(str(bild).replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt")]
        pr = m.predict(str(bild), imgsz=640, conf=0.25, device=0, verbose=False)[0].boxes.xywhn.cpu().numpy()
        hoehe = float(x["kz_hoehe_px"] or 0)
        pitch = float(x["pitch_deg"] or 0)
        for g in gt:
            treffer = any(iou(g, q) >= 0.5 for q in pr)
            h = g[3] * int(x["hoehe"])
            kh = "<6" if h < 6 else "6-7" if h < 8 else "8-9" if h < 10 else "10-13" if h < 14 else "14-19" if h < 20 else "20-29" if h < 30 else ">=30"
            kp = "0" if pitch == 0 else "1-19" if pitch < 20 else "20-39" if pitch < 40 else "40-59" if pitch < 60 else "60-69" if pitch < 70 else "70-80"
            for d, k in ((nach_h, kh), (nach_p, kp)):
                v = d.setdefault(k, [0, 0]); v[0] += treffer; v[1] += 1
    ergebnis[sp + "_recall_nach_hoehe"] = {k: {"gefunden": a, "n": n, "recall": round(a / n, 3)} for k, (a, n) in sorted(nach_h.items())}
    ergebnis[sp + "_recall_nach_neigung"] = {k: {"gefunden": a, "n": n, "recall": round(a / n, 3)} for k, (a, n) in sorted(nach_p.items())}
json.dump(ergebnis, open(W / "runs_stage2" / "ergebnis_a_plus_v3.json", "w"), indent=2)
print(json.dumps(ergebnis, indent=2), flush=True)

# Bilder nicht als Output behalten, nur Metadaten
meta = W / "stage2_meta"
meta.mkdir(exist_ok=True)
for f in ("meta.csv", "zusammenfassung.json", "data.yaml", "duplikate.csv"):
    shutil.copy(daten / f, meta / f)
shutil.rmtree(daten, ignore_errors=True)
