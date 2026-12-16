#!/usr/bin/env python3
"""
build_stage2_dataset.py  --  DATENSATZ FUER STUFE 2: Kennzeichen im Fahrzeugausschnitt

===========================================================================
WOZU?
===========================================================================
In der Pipeline sieht Stufe 2 nicht das Gesamtbild, sondern den
Fahrzeugausschnitt, den Stufe 1 liefert. Dieser Ausschnitt ist bei einer
Drohne oft klein (das Kennzeichen darin nur wenige Pixel hoch) und wird vor
dem Netz auf 640 px vergroessert. Genau so sollen die Trainingsbilder
aussehen. Dieses Skript erzeugt sie aus Bodenaufnahmen.

===========================================================================
METHODE (Grundlage fuer Kapitel 5)
===========================================================================
1. Fahrzeugausschnitt: Um ein Kennzeichen mit Breite b wird ein Bereich
   der Breite 3,5 b bis 6 b ausgeschnitten (typische Pkw-Breite relativ zum
   520-mm-Schild). Seitenverhaeltnis Hoehe/Breite 0,6 bis 0,9. Das
   Kennzeichen liegt horizontal bei 35-65 % und vertikal bei 55-85 % des
   Ausschnitts (unten im Fahrzeug), zufaellig wie bei einer ungenauen
   Stufe-1-Box. Ragt der Bereich ueber den Bildrand, wird er ins Bild
   verschoben bzw. begrenzt. Wird er dadurch schmaler als 2,5 b oder
   niedriger als 2 h (Quellbild zeigt fast nur das Kennzeichen), entfaellt
   er.
2. Verkleinerung: Ziel-Kennzeichenhoehe logarithmisch gleichverteilt
   zwischen 6 und 60 px, hoechstens die Originalhoehe (keine
   Vergroesserung, da sie keine Bildinformation hinzufuegt). Verkleinert
   wird mit INTER_AREA. Beim Training vergroessert Ultralytics das Bild
   wieder auf 640 px, wie in der Pipeline.
3. Alle Kennzeichen, die zu mindestens 50 % im Ausschnitt liegen, werden
   als Label uebernommen (abgeschnitten auf den Ausschnitt).
4. Eingesetzte deutsche Kennzeichen (nur Training): In Bilder aus
   "datensatz1" (auslaendische Kennzeichen) wird an Stelle jedes
   Kennzeichens mit passendem Seitenverhaeltnis (3,5 bis 6) ein mit
   synth_plates.py gerendertes deutsches Kennzeichen gesetzt: leichte
   Perspektive (Eckpunkte um bis zu 4 % der Boxhoehe verschoben),
   Helligkeit und Kontrast an die Umgebung angeglichen, weiche Kante,
   leichte Unschaerfe und Rauschen. Die Box bleibt unveraendert.
   Hoechstens --synth-anteil des Trainings ist synthetisch.
5. Negativbeispiele: Fahrzeugausschnitte ohne Kennzeichen (oberer Teil des
   Fahrzeugs, z. B. Motorhaube und Scheibe), leere Label-Datei. Stufe 2
   soll dort nichts melden.
6. Fehlerhafte Rahmen: Rahmen, die bei der Handbeschriftung als "Rahmen
   falsch" markiert wurden (beschriftung.csv, Status rahmen_falsch), werden
   entfernt.
7. Aufteilung: train aus Roboflow-train (echt) + datensatz1 (eingesetzt) +
   Negative. val und test ausschliesslich aus den echten Roboflow-Splits
   valid und test (gleiches Ausschnittverfahren, keine synthetischen Bilder).

Aufruf:
  python Code/build_stage2_dataset.py --out Daten/stage2_ausschnitte
"""

import argparse
import csv
import io
import json
import math
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

BASIS = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Quellen lesen
# ---------------------------------------------------------------------------
class Quelle:
    """Liest Bilder und YOLO-Labels aus ZIP oder Ordner."""

    def __init__(self, pfad):
        self.pfad = Path(pfad)
        self.zip = None if self.pfad.is_dir() else zipfile.ZipFile(self.pfad)

    def lies(self, name):
        return self.zip.read(name) if self.zip else (self.pfad / name).read_bytes()

    def namen(self):
        if self.zip:
            return self.zip.namelist()
        return [str(p.relative_to(self.pfad)).replace("\\", "/") for p in self.pfad.rglob("*") if p.is_file()]

    def bild(self, name):
        return cv2.imdecode(np.frombuffer(self.lies(name), np.uint8), cv2.IMREAD_COLOR)

    def boxen(self, name, w, h):
        """YOLO-Label -> Liste [x0, y0, x1, y1] in Pixeln."""
        try:
            text = self.lies(name).decode()
        except KeyError:
            return []
        except FileNotFoundError:
            return []
        out = []
        for z in text.split("\n"):
            p = z.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        return out


def roboflow_bilder(q, split):
    """(Bildname, Labelname) fuer einen Roboflow-Split (train/valid/test)."""
    namen = [n for n in q.namen() if n.startswith(f"{split}/images/")
             and n.lower().endswith((".jpg", ".jpeg", ".png"))]
    return [(n, f"{split}/labels/" + n.rsplit("/", 1)[1].rsplit(".", 1)[0] + ".txt") for n in sorted(namen)]


def datensatz1_bilder(q):
    namen = [n for n in q.namen() if n.startswith("images/train/datensatz1_")
             and n.lower().endswith((".jpg", ".jpeg", ".png"))]
    return [(n, "labels/train/" + n.rsplit("/", 1)[1].rsplit(".", 1)[0] + ".txt") for n in sorted(namen)]


# ---------------------------------------------------------------------------
# Ausschnitt und Verkleinerung
# ---------------------------------------------------------------------------
def ausschnitt(img, boxen, i, rng, args):
    """Fahrzeugausschnitt um Box i, verkleinert. Gibt (Bild, Labels YOLO, Hoehe) oder None."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = boxen[i]
    bw, bh = x1 - x0, y1 - y0
    if bw < 6 or bh < 3:
        return None
    cw = bw * rng.uniform(3.5, 6.0)
    ch = cw * rng.uniform(0.6, 0.9)
    cx = (x0 + x1) / 2 - cw * (rng.uniform(0.35, 0.65) - 0.5)
    cy = (y0 + y1) / 2 - ch * (rng.uniform(0.55, 0.85) - 0.5)
    cw, ch = min(cw, W), min(ch, H)
    # Quellbild fast nur Kennzeichen -> kein Fahrzeugausschnitt moeglich
    if cw < 2.5 * bw or ch < 2.0 * bh:
        return None
    ax = int(round(min(max(cx - cw / 2, 0), W - cw)))
    ay = int(round(min(max(cy - ch / 2, 0), H - ch)))
    bx, by = ax + int(round(cw)), ay + int(round(ch))
    teil = img[ay:by, ax:bx]

    ziel_h = math.exp(rng.uniform(math.log(args.h_min), math.log(args.h_max)))
    s = min(1.0, ziel_h / bh)
    if s < 1.0:
        teil = cv2.resize(teil, (max(8, round(teil.shape[1] * s)), max(8, round(teil.shape[0] * s))),
                          interpolation=cv2.INTER_AREA)
    th, tw = teil.shape[:2]
    sx, sy = tw / (bx - ax), th / (by - ay)

    labels = []
    for b in boxen:
        fl = (b[2] - b[0]) * (b[3] - b[1])
        u0, v0, u1, v1 = max(b[0], ax), max(b[1], ay), min(b[2], bx), min(b[3], by)
        if u1 <= u0 or v1 <= v0 or (u1 - u0) * (v1 - v0) < 0.5 * fl:
            continue
        u0, u1 = (u0 - ax) * sx, (u1 - ax) * sx
        v0, v1 = (v0 - ay) * sy, (v1 - ay) * sy
        labels.append(((u0 + u1) / 2 / tw, (v0 + v1) / 2 / th, (u1 - u0) / tw, (v1 - v0) / th))
    return teil, labels, bh * sy


def negativ(img, boxen, rng, args):
    """Ausschnitt in Fahrzeuggroesse OHNE Kennzeichen (oberhalb des Kennzeichens)."""
    H, W = img.shape[:2]
    if not boxen:
        return None
    x0, y0, x1, y1 = rng.choice(boxen)
    bw, bh = x1 - x0, y1 - y0
    for _ in range(10):
        cw = min(W, bw * rng.uniform(3.5, 6.0))
        ch = min(H, cw * rng.uniform(0.45, 0.8))
        ax = (x0 + x1) / 2 - cw * rng.uniform(0.2, 0.8)
        ay = y0 - ch * rng.uniform(1.02, 1.6)
        ax, ay = min(max(ax, 0), W - cw), max(ay, 0)
        bx, by = ax + cw, ay + ch
        frei = all(b[2] <= ax or b[0] >= bx or b[3] <= ay or b[1] >= by for b in boxen)
        if frei and ch > 16 and cw > 16:
            teil = img[int(ay):int(by), int(ax):int(bx)]
            ziel_h = math.exp(rng.uniform(math.log(args.h_min), math.log(args.h_max)))
            s = min(1.0, ziel_h / max(bh, 1))
            if s < 1.0:
                teil = cv2.resize(teil, (max(8, round(teil.shape[1] * s)), max(8, round(teil.shape[0] * s))),
                                  interpolation=cv2.INTER_AREA)
            return teil
    return None


# ---------------------------------------------------------------------------
# Deutsches Kennzeichen einsetzen
# ---------------------------------------------------------------------------
def lade_renderer(args):
    sys.path.insert(0, str(args.code))
    import synth_plates as sp
    alt = sys.argv
    sys.argv = ["synth_plates.py", "--out", "_unbenutzt", "--font", str(args.font),
                "--font-narrow", str(args.font_narrow)]
    try:
        cfg = sp.parse_args()
    finally:
        sys.argv = alt
    sp.initialize(cfg)
    return sp


def einsetzen(img, box, sp, rng):
    """Gerendertes deutsches Kennzeichen in die Box setzen (in place)."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    platte, ecken = sp.render_plate(sp.draw_text(rng), rng)
    # erst grob verkleinern (Flaechenmittel), dann perspektivisch einpassen
    f = min(1.0, 2 * bw / platte.shape[1])
    if f < 1.0:
        platte = cv2.resize(platte, (max(4, round(platte.shape[1] * f)), max(2, round(platte.shape[0] * f))),
                            interpolation=cv2.INTER_AREA)
        ecken = ecken * f
    j = 0.04 * bh
    ziel = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) + np.float32(
        [[rng.uniform(-j, j), rng.uniform(-j, j)] for _ in range(4)])
    M = cv2.getPerspectiveTransform(np.float32(ecken), ziel)
    H, W = img.shape[:2]
    warp = cv2.warpPerspective(platte, M, (W, H), flags=cv2.INTER_LINEAR)
    maske = cv2.warpPerspective(np.full(platte.shape[:2], 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
    maske = cv2.GaussianBlur(maske, (3, 3), 0.7).astype(np.float32)[..., None] / 255.0

    # Helligkeit/Kontrast an das Original im Boxbereich angleichen
    r0, r1 = max(0, int(y0)), min(H, int(math.ceil(y1)))
    c0, c1 = max(0, int(x0)), min(W, int(math.ceil(x1)))
    if r1 - r0 < 2 or c1 - c0 < 2:
        return False
    orig = cv2.cvtColor(img[r0:r1, c0:c1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    neu = cv2.cvtColor(warp[r0:r1, c0:c1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = maske[r0:r1, c0:c1, 0] > 0.5
    if m.sum() < 4:
        return False
    po, pn = np.percentile(orig[m], [10, 90]), np.percentile(neu[m], [10, 90])
    gain = float(np.clip((po[1] - po[0]) / max(pn[1] - pn[0], 1), 0.5, 1.3))
    warp = warp.astype(np.float32)
    warp = (warp - pn[1]) * gain + po[1]
    sigma = rng.uniform(0, 0.8)
    if sigma > 0.1:
        warp = cv2.GaussianBlur(warp, (0, 0), sigma)
    warp += np.random.default_rng(rng.randrange(2 ** 31)).normal(0, rng.uniform(1, 4), warp.shape)
    out = img.astype(np.float32) * (1 - maske) + warp * maske
    img[:] = np.clip(out, 0, 255).astype(np.uint8)
    return True


# ---------------------------------------------------------------------------
# Hauptablauf
# ---------------------------------------------------------------------------
def speichern(args, split, name, bild, labels, meta, zeilen):
    cv2.imwrite(str(args.out / "images" / split / f"{name}.jpg"), bild, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(args.out / "labels" / split / f"{name}.txt", "w") as f:
        for l in labels:
            f.write("0 " + " ".join(f"{v:.6f}" for v in l) + "\n")
    zeilen.append({"datei": f"{split}/{name}.jpg", "split": split, **meta,
                   "anzahl_kz": len(labels), "breite": bild.shape[1], "hoehe": bild.shape[0]})


def rahmen_falsch(args):
    """{(roboflow_bild, boxindex)} aus der Handbeschriftung."""
    if not args.beschriftung or not Path(args.beschriftung).exists():
        return set()
    return {(r["bild"], int(r["box"])) for r in csv.DictReader(open(args.beschriftung, encoding="utf-8"))
            if r["status"] == "rahmen_falsch"}


def main():
    ap = argparse.ArgumentParser(description="Stufe-2-Datensatz aus Fahrzeugausschnitten")
    ap.add_argument("--roboflow", type=Path, default=BASIS / "Daten" / "german-license-plates.v7i.yolo26.zip")
    ap.add_argument("--datensatz1", type=Path, default=BASIS / "Daten" / "kennzeichen_detection_dataset",
                    help="Ordner mit images/train/datensatz1_* und labels/train/datensatz1_*")
    ap.add_argument("--beschriftung", type=Path, default=BASIS / "Daten" / "beschriftung" / "beschriftung.csv")
    ap.add_argument("--code", type=Path, default=BASIS / "Code")
    ap.add_argument("--font", type=Path, default=BASIS / "Daten" / "Schrift" / "GL-Nummernschild-Mtl.ttf")
    ap.add_argument("--font-narrow", type=Path, default=BASIS / "Daten" / "Schrift" / "GL-Nummernschild-Eng.ttf")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ausschnitte-je-kz", type=int, default=3, help="echte Ausschnitte je Kennzeichen (train)")
    ap.add_argument("--ausschnitte-je-kz-val", type=int, default=2)
    ap.add_argument("--synth-anteil", type=float, default=0.33, help="max. Anteil synthetischer Bilder im Training")
    ap.add_argument("--neg-anteil", type=float, default=0.15, help="Anteil Negativbeispiele im Training")
    ap.add_argument("--h-min", type=float, default=6)
    ap.add_argument("--h-max", type=float, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-bilder", type=int, default=None, help="nur zum Testen")
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"Ausgabeordner nicht leer: {args.out}")
    for s in ("train", "val", "test"):
        (args.out / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / s).mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    falsch = rahmen_falsch(args)
    rob = Quelle(args.roboflow)
    zeilen, k, entfernt = [], 0, 0

    def boxen_roboflow(bildname, labelname, img):
        nonlocal entfernt
        b = rob.boxen(labelname, img.shape[1], img.shape[0])
        kurz = bildname.rsplit("/", 1)[1]
        rein = [x for j, x in enumerate(b) if (kurz, j) not in falsch]
        entfernt += len(b) - len(rein)
        return rein

    # 1. echte Roboflow-Ausschnitte (train, val, test)
    negativ_quellen = []
    for split, ziel, n_je in (("train", "train", args.ausschnitte_je_kz),
                              ("valid", "val", args.ausschnitte_je_kz_val),
                              ("test", "test", args.ausschnitte_je_kz_val)):
        liste = roboflow_bilder(rob, split)[:args.max_bilder]
        for bildname, labelname in liste:
            img = rob.bild(bildname)
            if img is None:
                continue
            boxen = boxen_roboflow(bildname, labelname, img)
            if ziel == "train":
                negativ_quellen.append(("roboflow", bildname, None))
            for i in range(len(boxen)):
                for _ in range(n_je):
                    r = ausschnitt(img, boxen, i, rng, args)
                    if r:
                        k += 1
                        speichern(args, ziel, f"r{k:06d}", r[0], r[1],
                                  {"quelle": "roboflow", "synthetisch": 0, "kz_hoehe_px": round(r[2], 1),
                                   "original": bildname}, zeilen)
    n_echt_train = sum(1 for z in zeilen if z["split"] == "train")
    print(f"[stufe2] echt: train {n_echt_train}, val {sum(z['split'] == 'val' for z in zeilen)}, "
          f"test {sum(z['split'] == 'test' for z in zeilen)}; entfernte Rahmen: {entfernt}")

    # 2. eingesetzte deutsche Kennzeichen in datensatz1 (nur train)
    n_synth_max = int(args.synth_anteil / (1 - args.synth_anteil) * n_echt_train)
    n_synth = 0
    if args.datensatz1 and Path(args.datensatz1).exists() and n_synth_max > 0:
        sp = lade_renderer(args)
        d1 = Quelle(args.datensatz1)
        liste = datensatz1_bilder(d1)
        rng.shuffle(liste)
        for bildname, labelname in liste[:args.max_bilder]:
            if n_synth >= n_synth_max:
                break
            img = d1.bild(bildname)
            if img is None:
                continue
            boxen = d1.boxen(labelname, img.shape[1], img.shape[0])
            passend = [i for i, b in enumerate(boxen)
                       if 3.5 <= (b[2] - b[0]) / max(b[3] - b[1], 1e-6) <= 6.0 and (b[3] - b[1]) >= 8]
            if not passend:
                continue
            ok = [i for i in passend if einsetzen(img, boxen[i], sp, rng)]
            # Nur Bilder, in denen ALLE Kennzeichen deutsch sind, sonst lernt
            # das Netz auslaendische neben eingesetzten Schildern.
            if len(ok) != len(boxen):
                continue
            negativ_quellen.append(("datensatz1", bildname, img.copy()))
            r = ausschnitt(img, boxen, rng.choice(ok), rng, args)
            if r:
                k += 1; n_synth += 1
                speichern(args, "train", f"s{k:06d}", r[0], r[1],
                          {"quelle": "datensatz1_eingesetzt", "synthetisch": 1, "kz_hoehe_px": round(r[2], 1),
                           "original": bildname}, zeilen)
    print(f"[stufe2] eingesetzt: {n_synth} (Obergrenze {n_synth_max})")

    # 3. Negativbeispiele (nur train)
    n_pos = n_echt_train + n_synth
    n_neg_ziel = int(args.neg_anteil / (1 - args.neg_anteil) * n_pos)
    n_neg, versuche = 0, 0
    while n_neg < n_neg_ziel and versuche < 20 * max(1, n_neg_ziel) and negativ_quellen:
        versuche += 1
        quelle, bildname, img = rng.choice(negativ_quellen)
        if img is None:
            img = rob.bild(bildname)
            labelname = bildname.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            boxen = rob.boxen(labelname, img.shape[1], img.shape[0])
        else:
            boxen = d1.boxen(bildname.replace("images/", "labels/").rsplit(".", 1)[0] + ".txt",
                             img.shape[1], img.shape[0])
        teil = negativ(img, boxen, rng, args)
        if teil is not None:
            k += 1; n_neg += 1
            speichern(args, "train", f"n{k:06d}", teil, [],
                      {"quelle": quelle + "_negativ", "synthetisch": 0, "kz_hoehe_px": "", "original": bildname},
                      zeilen)
    print(f"[stufe2] negativ: {n_neg} (Ziel {n_neg_ziel})")

    with open(args.out / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0].keys()))
        w.writeheader(); w.writerows(zeilen)
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: 1\nnames: ['license_plate']\n", encoding="utf-8")
    zusammen = {"train_echt": n_echt_train, "train_eingesetzt": n_synth, "train_negativ": n_neg,
                "val": sum(z["split"] == "val" for z in zeilen), "test": sum(z["split"] == "test" for z in zeilen),
                "entfernte_rahmen": entfernt, "args": {a: str(v) for a, v in vars(args).items()}}
    json.dump(zusammen, open(args.out / "zusammenfassung.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps({k2: v for k2, v in zusammen.items() if k2 != "args"}, indent=2))


if __name__ == "__main__":
    main()
