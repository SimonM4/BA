#!/usr/bin/env python3
"""
versuch_simulation.py  --  HAUPTVERSUCH: Grenzen von Aufloesung, Blickwinkel und Unschaerfe

===========================================================================
WAS WIRD GEMESSEN?
===========================================================================
Ausgangspunkt sind Bodenaufnahmen deutscher Pkw-Kennzeichen mit bekannter
Kennzeichennummer und bekannten vier Eckpunkten des Schildes (Testmenge,
testmenge.csv). Jedes Bild wird gezielt so veraendert, wie es die
Drohnenperspektive bewirken wuerde, und dann von der Pipeline verarbeitet:

  Stufe 2  Kennzeichen im Fahrzeugausschnitt finden (YOLO26, best.pt)
  Stufe 3  Kennzeichen lesen (fast-plate-ocr, nachtrainiert, best.onnx)

Je Bild und Versuchsbedingung wird festgehalten:
  gefunden        Stufe 2 meldet eine Box mit IoU >= 0,5 zur wahren Box
                  (Konfidenz >= --conf)
  gelesen_ref     Stufe 3 liest auf dem Ausschnitt um die WAHRE Box exakt
                  richtig (Lesen unabhaengig vom Finden)
  gelesen_det     Stufe 3 liest auf dem Ausschnitt um die DETEKTOR-Box exakt
                  richtig (nur wenn gefunden)
  gesamt          gefunden UND gelesen_det (Ende-zu-Ende)
Exakt richtig heisst: Zeichenfolge ohne Trennzeichen identisch
(Syntaxregeln nach FZV angewandt, siehe train_stage3_crnn.syntax_korrektur).

===========================================================================
WIE WERDEN DIE BEDINGUNGEN ERZEUGT? (Grundlage fuer Abschnitt 4.4)
===========================================================================
Reihenfolge je Bedingung: Geometrie (ganzes Bild) -> Verkleinerung ->
Unschaerfe -> Fahrzeugausschnitt.

1. Blickwinkel (TF2): Homographie mit synth_plates.project, also erst
   Drehung um die senkrechte Achse (yaw), dann Neigung von oben (pitch),
   Kamera ohne Roll, Projektionsabstand 20 m (nahezu parallel). Das ganze
   Bild wird als ebene Flaeche behandelt (Naeherung: das Schild ist eben,
   das Fahrzeug nicht). Der Massstab bleibt so, dass die Schildbreite
   erhalten bleibt (fester Abstand): mit steilerem Blick wird das Schild
   flacher und damit kleiner.
2. Aufloesung (TF1): Der Massstab wird ueber die FRONTALE Kennzeichenhoehe
   h_f festgelegt, d. h. die Hoehe, die das Schild bei 0 Grad in derselben
   Entfernung haette. Verkleinert wird mit INTER_AREA (Flaechenmittel).
   Bedingungen, die eine Vergroesserung des Originals erfordern wuerden,
   entfallen (keine erfundene Bildinformation).
3. Unschaerfe (TF3): Gauss-Unschaerfe (sigma in px) oder lineare
   Bewegungsunschaerfe (Laenge L in px, Richtung in Grad), jeweils in
   Pixeln des fertigen, verkleinerten Bildes.
4. Fahrzeugausschnitt: Breite 4,5 x Schildbreite, Hoehe 0,75 x Breite
   (mit der Neigung gestaucht), Schild mittig bei 70 % der Hoehe. Ersetzt
   Stufe 1 (bekannte Fahrzeugposition), damit Finden und Lesen der
   Kennzeichen ohne Einfluss der Fahrzeugdetektion gemessen werden.

Kennzeichenhoehe (fuer die Auswertung): mittlere Laenge der linken und
rechten Schildkante im fertigen Bild (in px). Sie entspricht naeherungsweise
der Zeichenhoehe und haengt kaum von der seitlichen Drehung ab.

===========================================================================
AUSWERTUNG
===========================================================================
Je Bedingung: Anteile mit 95-%-Wilson-Intervall. Zuverlaessig (Kriterium aus
dem Expose, vor dem Versuch festgelegt): untere Wilson-Grenze >= 0,95 fuer
Finden bzw. >= 0,90 fuer Lesen. Grenzwert TF1 = kleinste Hoehe, ab der alle
groesseren Stufen zuverlaessig sind; TF2/TF3 = groesster Winkel bzw. groesste
Unschaerfe, bis zu der alle kleineren Stufen zuverlaessig sind.

Aufruf:
  python Code/versuch_simulation.py --testmenge Daten/testmenge/testmenge.csv --out Tests/versuch_<datum>
  Probelauf mit Roboflow-Testbildern (KEIN Ergebnis fuer die Arbeit):
  python Code/versuch_simulation.py --probelauf-roboflow --out Tests/probelauf_<datum>
"""

import argparse
import csv
import json
import math
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

BASIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


# ---------------------------------------------------------------------------
# Statistik
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.959964):
    """95-%-Wilson-Intervall fuer einen Anteil k/n (Wilson 1927)."""
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    nenner = 1 + z * z / n
    mitte = (p + z * z / (2 * n)) / nenner
    halb = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / nenner
    return p, max(0.0, mitte - halb), min(1.0, mitte + halb)


# ---------------------------------------------------------------------------
# Versuchsbedingungen
# ---------------------------------------------------------------------------
def bedingungen(args):
    """Liste von Dicts: reihe, h_f, pitch, yaw, sigma, bewegung, richtung."""
    b = []
    for h in args.tf1_hoehen:                                   # TF1
        b.append(dict(reihe="TF1", h_f=h, pitch=0, yaw=0, sigma=0, bewegung=0, richtung=0))
    for p in args.tf2_winkel:                                   # TF2
        for y in args.tf2_yaw:
            b.append(dict(reihe="TF2", h_f=args.ref_hoehe, pitch=p, yaw=y, sigma=0, bewegung=0, richtung=0))
    for s in args.tf3_sigma:                                    # TF3 Gauss
        b.append(dict(reihe="TF3_gauss", h_f=args.ref_hoehe, pitch=0, yaw=0, sigma=s, bewegung=0, richtung=0))
    for L in args.tf3_bewegung:                                 # TF3 Bewegung
        for r in args.tf3_richtung:
            b.append(dict(reihe="TF3_bewegung", h_f=args.ref_hoehe, pitch=0, yaw=0, sigma=0, bewegung=L, richtung=r))
    for h in args.kombi_hoehen:                                 # Kombination
        for p in args.kombi_winkel:
            for s in args.kombi_sigma:
                b.append(dict(reihe="KOMBI", h_f=h, pitch=p, yaw=0, sigma=s, bewegung=0, richtung=0))
    return b


# ---------------------------------------------------------------------------
# Bildveraenderung
# ---------------------------------------------------------------------------
def homographie(W, H, ecken, pitch, yaw, sp, abstand_mm):
    """Homographie fuer Blickwinkel (yaw -> pitch, ohne Roll); Schildbreite bleibt."""
    if pitch == 0 and yaw == 0:
        return np.eye(3, dtype=np.float64)
    breite = 0.5 * (np.linalg.norm(ecken[1] - ecken[0]) + np.linalg.norm(ecken[2] - ecken[3]))
    k = 520.0 / max(breite, 1) * sp.PX
    rahmen = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    quad = sp.project(rahmen * k, H, pitch, yaw, abstand_mm).astype(np.float32)
    M = cv2.getPerspectiveTransform(rahmen, quad).astype(np.float64)
    e = cv2.perspectiveTransform(ecken[None].astype(np.float64), M)[0]
    f = breite / max(0.5 * (np.linalg.norm(e[1] - e[0]) + np.linalg.norm(e[2] - e[3])), 1e-9)
    return np.diag([f, f, 1.0]) @ M


def kante_hoehe(e):
    """Mittlere Laenge der linken und rechten Schildkante (px)."""
    return 0.5 * (np.linalg.norm(e[3] - e[0]) + np.linalg.norm(e[2] - e[1]))


def bewegungskern(L, richtung):
    r = int(math.ceil(L / 2)) + 1
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    a = math.radians(richtung)
    for t in np.linspace(-L / 2, L / 2, max(9, int(8 * L))):
        k[int(round(r + t * math.sin(a))), int(round(r + t * math.cos(a)))] += 1
    return k / k.sum()


def erzeuge(img, ecken, bed, sp, args):
    """Gibt (Bild, Ecken, Kennzeichenhoehe) oder None (Vergroesserung noetig)."""
    H, W = img.shape[:2]
    h0 = kante_hoehe(ecken)
    s = bed["h_f"] / h0                      # Massstab ueber die FRONTALE Hoehe
    if s > 1.0 + 1e-6:
        return None
    M = homographie(W, H, ecken, bed["pitch"], bed["yaw"], sp, args.abstand_mm)
    M = np.diag([s, s, 1.0]) @ M
    rahmen = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    q = cv2.perspectiveTransform(rahmen[None].astype(np.float64), M)[0]
    T = np.array([[1, 0, -q[:, 0].min()], [0, 1, -q[:, 1].min()], [0, 0, 1]])
    M = T @ M
    q = cv2.perspectiveTransform(rahmen[None].astype(np.float64), M)[0]
    groesse = (max(8, int(math.ceil(q[:, 0].max()))), max(8, int(math.ceil(q[:, 1].max()))))
    if bed["pitch"] == 0 and bed["yaw"] == 0:
        bild = cv2.resize(img, groesse, interpolation=cv2.INTER_AREA)
    else:
        # erst in voller Aufloesung entzerren, dann mit Flaechenmittel verkleinern
        M0 = np.linalg.inv(np.diag([s, s, 1.0])) @ M
        q0 = cv2.perspectiveTransform(rahmen[None].astype(np.float64), M0)[0]
        g0 = (int(math.ceil(q0[:, 0].max())), int(math.ceil(q0[:, 1].max())))
        if max(g0) > 12000:
            return None
        gross = cv2.warpPerspective(img, M0, g0, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        bild = cv2.resize(gross, groesse, interpolation=cv2.INTER_AREA)
    e = cv2.perspectiveTransform(ecken[None].astype(np.float64), M)[0]
    if bed["sigma"] > 0:
        bild = cv2.GaussianBlur(bild, (0, 0), bed["sigma"])
    if bed["bewegung"] > 0:
        bild = cv2.filter2D(bild, -1, bewegungskern(bed["bewegung"], bed["richtung"]))
    return bild, e, kante_hoehe(e)


def fahrzeugausschnitt(bild, e, pitch):
    """Ersetzt Stufe 1: fester Ausschnitt um das Schild (Fahrzeuggroesse)."""
    H, W = bild.shape[:2]
    x0, x1 = e[:, 0].min(), e[:, 0].max()
    y0, y1 = e[:, 1].min(), e[:, 1].max()
    bw = x1 - x0
    cw = 4.5 * bw
    ch = cw * 0.75 * max(0.15, math.cos(math.radians(pitch)))
    ax = int(round(max(0, min(W - cw, (x0 + x1) / 2 - cw / 2))))
    ay = int(round(max(0, min(H - ch, (y0 + y1) / 2 - 0.7 * ch))))
    bx, by = int(round(min(W, ax + cw))), int(round(min(H, ay + ch)))
    return bild[ay:by, ax:bx], (ax, ay), [x0 - ax, y0 - ay, x1 - ax, y1 - ay]


def lese_ausschnitt(bild, box):
    """Ausschnitt fuer Stufe 3 wie im Training: seitlich 8 %, oben/unten 15 % Rand."""
    H, W = bild.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    a = (max(0, int(x0 - .08 * bw)), max(0, int(y0 - .15 * bh)),
         min(W, int(math.ceil(x1 + .08 * bw))), min(H, int(math.ceil(y1 + .15 * bh))))
    if a[2] - a[0] < 2 or a[3] - a[1] < 2:
        return None
    return cv2.cvtColor(bild[a[1]:a[3], a[0]:a[2]], cv2.COLOR_BGR2RGB)


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


# ---------------------------------------------------------------------------
# Testmenge
# ---------------------------------------------------------------------------
def lade_testmenge(args):
    """Testmenge: Liste (Bild BGR, Ecken 4x2 [lo, ro, ru, lu], Text, Kennung)."""
    if args.probelauf_roboflow:
        z = zipfile.ZipFile(args.roboflow)
        out = []
        for r in csv.DictReader(open(args.beschriftung, encoding="utf-8")):
            if r["status"] != "ok" or r["split"] != "test":
                continue
            img = cv2.imdecode(np.frombuffer(z.read(f"test/images/{r['bild']}"), np.uint8), cv2.IMREAD_COLOR)
            Hh, Ww = img.shape[:2]
            zeilen = [l.split() for l in z.read(f"test/labels/{r['bild'].rsplit('.', 1)[0]}.txt").decode().split("\n")
                      if len(l.split()) >= 5]
            cx, cy, bw, bh = (float(v) for v in zeilen[int(r["box"])][1:5])
            x0, x1 = (cx - bw / 2) * Ww, (cx + bw / 2) * Ww
            y0, y1 = (cy - bh / 2) * Hh, (cy + bh / 2) * Hh
            ecken = np.float64([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            out.append((img, ecken, r["normalisiert"], r["ausschnitt"]))
        return out
    out = []
    basis = Path(args.testmenge).parent
    for r in csv.DictReader(open(args.testmenge, encoding="utf-8")):
        if r.get("status", "ok") != "ok":
            continue
        img = cv2.imread(str(basis / r["bild"]), cv2.IMREAD_COLOR)
        ecken = np.float64([[float(r[f"x{i}"]), float(r[f"y{i}"])] for i in range(1, 5)])
        out.append((img, ecken, re.sub(r"[^A-Z0-9ÄÖÜ]", "", r["text"].upper()), r["bild"]))
    return out


# ---------------------------------------------------------------------------
# Hauptablauf
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Hauptversuch TF1-TF3")
    ap.add_argument("--testmenge", type=Path, default=BASIS / "Daten" / "testmenge" / "testmenge.csv")
    ap.add_argument("--probelauf-roboflow", action="store_true",
                    help="Roboflow-Testsplit statt eigener Testmenge (nur Funktionstest)")
    ap.add_argument("--roboflow", type=Path, default=BASIS / "Daten" / "german-license-plates.v7i.yolo26.zip")
    ap.add_argument("--beschriftung", type=Path, default=BASIS / "Daten" / "beschriftung" / "beschriftung.csv")
    ap.add_argument("--stufe2", type=Path, default=BASIS / "runs_stage2" / "aktuell" / "best.pt")
    ap.add_argument("--stufe3", type=Path, default=BASIS / "runs_stage3_fpo" / "v2" / "best.onnx")
    ap.add_argument("--stufe3-config", type=Path, default=BASIS / "runs_stage3_fpo" / "v2" / "plate_config.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--abstand-mm", type=float, default=20000)
    ap.add_argument("--ref-hoehe", type=float, default=30, help="frontale Hoehe fuer TF2/TF3 (px)")
    ap.add_argument("--tf1-hoehen", type=float, nargs="+",
                    default=[5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 24, 28, 32, 40])
    ap.add_argument("--tf2-winkel", type=float, nargs="+", default=[0, 10, 20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85])
    ap.add_argument("--tf2-yaw", type=float, nargs="+", default=[0])
    ap.add_argument("--tf3-sigma", type=float, nargs="+", default=[0, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3])
    ap.add_argument("--tf3-bewegung", type=float, nargs="+", default=[1, 2, 3, 4, 5, 6, 8])
    ap.add_argument("--tf3-richtung", type=float, nargs="+", default=[0, 90])
    ap.add_argument("--kombi-hoehen", type=float, nargs="+", default=[10, 14, 20, 28])
    ap.add_argument("--kombi-winkel", type=float, nargs="+", default=[0, 30, 50, 70])
    ap.add_argument("--kombi-sigma", type=float, nargs="+", default=[0, 1, 2])
    ap.add_argument("--finden-min", type=float, default=0.95)
    ap.add_argument("--lesen-min", type=float, default=0.90)
    ap.add_argument("--max-bilder", type=int, default=None)
    args = ap.parse_args()

    import synth_plates as sp
    from train_stage3_crnn import syntax_korrektur
    from ultralytics import YOLO
    from fast_plate_ocr import LicensePlateRecognizer

    args.out.mkdir(parents=True, exist_ok=True)
    det = YOLO(str(args.stufe2))
    ocr = LicensePlateRecognizer(onnx_model_path=args.stufe3, plate_config_path=args.stufe3_config)
    menge = lade_testmenge(args)[:args.max_bilder]
    beds = bedingungen(args)
    print(f"[versuch] {len(menge)} Kennzeichen x {len(beds)} Bedingungen", flush=True)
    json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              open(args.out / "parameter.json", "w"), indent=2)

    def lies(teil):
        if teil is None:
            return ""
        t = re.sub(r"[^A-Z0-9]", "", ocr.run(teil)[0].plate.upper())
        return syntax_korrektur(t)

    zeilen, t0 = [], time.time()
    for n, (img, ecken, text, kennung) in enumerate(menge, 1):
        for bed in beds:
            r = erzeuge(img, ecken, bed, sp, args)
            if r is None:
                continue
            bild, e, h_px = r
            teil, (ax, ay), wahr = fahrzeugausschnitt(bild, e, bed["pitch"])
            pred = det.predict(teil, imgsz=640, conf=args.conf, device=args.device, verbose=False)[0]
            boxen = pred.boxes.xyxy.cpu().numpy() if len(pred.boxes) else np.zeros((0, 4))
            ious = [iou(wahr, b) for b in boxen]
            gefunden = bool(ious) and max(ious) >= 0.5
            gelesen_ref = lies(lese_ausschnitt(bild, [wahr[0] + ax, wahr[1] + ay, wahr[2] + ax, wahr[3] + ay])) == text
            gelesen_det = False
            if gefunden:
                b = boxen[int(np.argmax(ious))]
                gelesen_det = lies(lese_ausschnitt(teil, b)) == text
            zeilen.append({"kennung": kennung, "text": text, **bed, "kz_hoehe_px": round(h_px, 2),
                           "fehlalarme": int(sum(i < 0.5 for i in ious)), "gefunden": int(gefunden),
                           "gelesen_ref": int(gelesen_ref), "gelesen_det": int(gelesen_det),
                           "gesamt": int(gefunden and gelesen_det)})
        if n % 5 == 0 or n == len(menge):
            print(f"[versuch] {n}/{len(menge)} Kennzeichen, {time.time() - t0:.0f} s", flush=True)

    with open(args.out / "einzelergebnisse.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0].keys()))
        w.writeheader(); w.writerows(zeilen)
    auswerten(zeilen, args)


def auswerten(zeilen, args):
    schluessel = ("reihe", "h_f", "pitch", "yaw", "sigma", "bewegung", "richtung")
    gruppen = {}
    for z in zeilen:
        gruppen.setdefault(tuple(z[k] for k in schluessel), []).append(z)
    tab = []
    for k, g in gruppen.items():
        n = len(g)
        zeile = dict(zip(schluessel, k), n=n, kz_hoehe_median=round(float(np.median([x["kz_hoehe_px"] for x in g])), 2))
        for m in ("gefunden", "gelesen_ref", "gesamt"):
            p, lo, hi = wilson(sum(x[m] for x in g), n)
            zeile[m] = round(p, 4); zeile[m + "_lo"] = round(lo, 4); zeile[m + "_hi"] = round(hi, 4)
        zeile["fehlalarme_je_bild"] = round(sum(x["fehlalarme"] for x in g) / n, 3)
        zeile["zuverl_finden"] = int(zeile["gefunden_lo"] >= args.finden_min)
        zeile["zuverl_lesen"] = int(zeile["gelesen_ref_lo"] >= args.lesen_min)
        zeile["zuverl_gesamt"] = int(zeile["gesamt_lo"] >= args.lesen_min)
        tab.append(zeile)
    tab.sort(key=lambda z: (z["reihe"], z["h_f"], z["pitch"], z["yaw"], z["sigma"], z["bewegung"], z["richtung"]))
    with open(args.out / "bedingungen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tab[0].keys()))
        w.writeheader(); w.writerows(tab)

    def grenze(reihe, var, aufsteigend_gut, spalte):
        """TF1: kleinste Hoehe, ab der alle groesseren zuverlaessig sind (aufsteigend_gut=True).
        TF2/3: groesster Wert, bis zu dem alle kleineren zuverlaessig sind."""
        werte = sorted({z[var]: z[spalte] for z in tab if z["reihe"] == reihe and
                        (reihe != "TF2" or z["yaw"] == 0) and (reihe != "TF3_bewegung" or z["richtung"] == 0)}.items())
        if not werte:
            return None
        if aufsteigend_gut:
            g = None
            for v, ok in reversed(werte):
                if not ok:
                    break
                g = v
            return g
        g = None
        for v, ok in werte:
            if not ok:
                break
            g = v
        return g

    grenzen = {}
    for name, spalte in (("finden", "zuverl_finden"), ("lesen", "zuverl_lesen"), ("gesamt", "zuverl_gesamt")):
        grenzen[name] = {"TF1_min_hoehe_px": grenze("TF1", "h_f", True, spalte),
                         "TF2_max_winkel_grad": grenze("TF2", "pitch", False, spalte),
                         "TF3_max_sigma_px": grenze("TF3_gauss", "sigma", False, spalte),
                         "TF3_max_bewegung_px_waagerecht": grenze("TF3_bewegung", "bewegung", False, spalte)}
    json.dump(grenzen, open(args.out / "grenzwerte.json", "w"), indent=2)
    print(json.dumps(grenzen, indent=2), flush=True)

    # kurzer Bericht
    with open(args.out / "bericht.md", "w", encoding="utf-8") as f:
        f.write(f"# Versuch {time.strftime('%d.%m.%Y %H:%M')}\n\n")
        f.write(f"Testmenge: {'Roboflow-Test (PROBELAUF, kein Ergebnis)' if args.probelauf_roboflow else args.testmenge}, "
                f"{len({z['kennung'] for z in zeilen})} Kennzeichen. Kriterium: untere 95-%-Wilson-Grenze "
                f">= {args.finden_min} (Finden) bzw. >= {args.lesen_min} (Lesen).\n\n")
        f.write("## Grenzwerte\n\n```\n" + json.dumps(grenzen, indent=2) + "\n```\n\n")
        for reihe in ("TF1", "TF2", "TF3_gauss", "TF3_bewegung", "KOMBI"):
            f.write(f"## {reihe}\n\n| h_f | pitch | yaw | sigma | L | Richtung | n | KZ-Hoehe | Finden | Lesen (Ref.) | Gesamt |\n"
                    "|---|---|---|---|---|---|---|---|---|---|---|\n")
            for z in tab:
                if z["reihe"] != reihe:
                    continue
                fm = lambda m: f"{z[m]:.2f} [{z[m + '_lo']:.2f}-{z[m + '_hi']:.2f}]"
                f.write(f"| {z['h_f']} | {z['pitch']} | {z['yaw']} | {z['sigma']} | {z['bewegung']} | {z['richtung']} | "
                        f"{z['n']} | {z['kz_hoehe_median']} | {fm('gefunden')} | {fm('gelesen_ref')} | {fm('gesamt')} |\n")
            f.write("\n")


if __name__ == "__main__":
    main()
