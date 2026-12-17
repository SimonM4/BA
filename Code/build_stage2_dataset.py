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
2b. Perspektive und Unschaerfe (seit 16.12.2026, Lauf A+ v2): Bei 70 % der
   Ausschnitte wird der Blick schraeg von oben (Neigung 0-80 Grad) und von der
   Seite (+-30 Grad) mit derselben Geometrie wie im Generator und im Versuch
   simuliert (synth_plates.project, erst Drehung, dann Neigung, ohne Roll).
   Der Ausschnitt gilt dabei als ebene Flaeche (Naeherung). Die Kennzeichenbox
   wird mittransformiert (achsenparallele Huelle). Nach dem Verkleinern
   erhalten 50 % Gauss- (sigma 0,3-2 px) oder Bewegungsunschaerfe (1-6 px).
   Grund: Stufe 2 soll die in TF2/TF3 untersuchten Bedingungen kennen, sonst
   misst der Versuch nur fehlende Trainingsdaten. val/test enthalten dieselben
   Stoerungen (Option --nur-echt-geometrie schaltet sie dort ab).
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
   Vor allen Transformationen wird der SHA-256-Wert aus Bildform und
   dekodierten Farbpixeln gebildet. Bei identischen Ausgangsbildern hat
   test Vorrang vor val und val vor train. Zusaetzlich wird der
   Roboflow-Originalname verglichen (leicht veraenderte Kopien desselben Fotos). Mehrere Ausschnitte desselben
   Originals innerhalb eines Splits bleiben erlaubt. Ausgeschlossene
   Quelldateien stehen in duplikate.csv. Die Rohdaten bleiben unveraendert.

Aufruf:
  python Code/build_stage2_dataset.py --out Daten/stage2_ausschnitte
"""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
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


def bildschluessel(img):
    """Gleiche Pixel auch bei verschiedenen Namen oder Dateimetadaten erkennen."""
    digest = hashlib.sha256(str(img.shape).encode("ascii"))
    digest.update(np.ascontiguousarray(img))
    return digest.hexdigest()


def split_quellen(rob, d1, out):
    """Zuerst die Pruefbilder reservieren, dann erst Trainingsbilder zulassen.

    Die Zuordnung gilt auch fuer eingesetzte Schilder und Negativbeispiele.
    Ein Vergleich nach dem Zuschneiden wuerde diese Verwandtschaft verlieren.
    Die Reihenfolge der zugelassenen Bilder und der Zufallsgenerator bleiben
    bei der Pruefung unveraendert.
    """
    listen = {}
    besitzer = {}
    hashes = {}
    entfernt = {}
    quellen = [(sp, ziel, rob, roboflow_bilder(rob, sp))
               for sp, ziel in (("test", "test"), ("valid", "val"), ("train", "train"))]
    if d1 is not None:
        quellen.append(("datensatz1", "train", d1, datensatz1_bilder(d1)))

    with (out / "duplikate.csv").open("w", newline="", encoding="utf-8") as datei:
        log = csv.writer(datei)
        log.writerow(["sha256_pixel", "entfernt_split", "entfernt_datei",
                      "behalten_split", "behalten_datei"])
        for quelle, ziel, daten, paare in quellen:
            listen[quelle] = []
            entfernt[quelle] = 0
            for name, label in paare:
                img = daten.bild(name)
                if img is None:
                    raise ValueError(f"Unlesbares Ausgangsbild: {name}")
                key = bildschluessel(img)
                # Zusaetzlich der Roboflow-Originalname ("<name>_jpg.rf.<zufall>.jpg"):
                # erkennt dasselbe Foto auch dann, wenn Roboflow es leicht veraendert hat.
                m = re.match(r"^(?:train|valid|test)/images/(.+?)_(?:jpg|jpeg|png)\.rf\.", name)
                schluessel = [key] + ([f"roboflow:{m.group(1)}"] if m else [])
                vorhanden = next((besitzer[k] for k in schluessel if k in besitzer), None)
                split, original = vorhanden or (ziel, name)
                for k in schluessel:
                    besitzer.setdefault(k, (split, original))
                if split != ziel:
                    log.writerow([key, ziel, name, split, original])
                    entfernt[quelle] += 1
                    continue
                listen[quelle].append((name, label))
                hashes[name] = key
    return listen, hashes, entfernt


def datensatz1_bilder(q):
    namen = [n for n in q.namen() if n.startswith("images/train/datensatz1_")
             and n.lower().endswith((".jpg", ".jpeg", ".png"))]
    return [(n, "labels/train/" + n.rsplit("/", 1)[1].rsplit(".", 1)[0] + ".txt") for n in sorted(namen)]


# ---------------------------------------------------------------------------
# Ausschnitt und Verkleinerung
# ---------------------------------------------------------------------------
SP = None   # synth_plates, wird in main() geladen (Geometrie und Renderer)


def perspektive(img, boxen, i, rng, args):
    """Blick schraeg von oben bzw. von der Seite wie im Versuch (synth_plates.project:
    erst Drehung um die senkrechte Achse, dann Neigung, Kamera ohne Roll). Das GANZE
    Bild wird als ebene Flaeche abgebildet (Naeherung, das Fahrzeug ist nicht eben),
    erst danach wird der Fahrzeugausschnitt genommen, wie Stufe 1 es im Drohnenbild
    tut. Massstab: Breite des Kennzeichens i bleibt erhalten.
    Gibt (Bild, Maske gueltiger Pixel, Boxen, Neigung, Drehung)."""
    if rng.random() >= args.geo_anteil:
        return img, None, boxen, 0.0, 0.0
    pitch = rng.uniform(0, args.pitch_max)
    yaw = rng.uniform(-args.yaw_max, args.yaw_max)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = boxen[i]
    ecken = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    k = 520.0 / max(x1 - x0, 1) * SP.PX                 # Bildpixel -> Schildraster (mm * PX)
    quad = SP.project(ecken * k, H, pitch, yaw, args.abstand_mm).astype(np.float32)
    M = cv2.getPerspectiveTransform(ecken, quad)
    hb = boxen_transformieren([boxen[i]], M)[0]
    f = (x1 - x0) / max(hb[2] - hb[0], 1e-6)             # Kennzeichenbreite erhalten
    M = np.float32([[f, 0, 0], [0, f, 0], [0, 0, 1]]) @ M
    q = cv2.perspectiveTransform(ecken[None], M)[0]
    M = np.float32([[1, 0, -q[:, 0].min()], [0, 1, -q[:, 1].min()], [0, 0, 1]]) @ M
    q = cv2.perspectiveTransform(ecken[None], M)[0]
    groesse = (int(math.ceil(q[:, 0].max())), int(math.ceil(q[:, 1].max())))
    if max(groesse) > 6000 or min(groesse) < 8:
        return img, None, boxen, 0.0, 0.0
    bild = cv2.warpPerspective(img, M, groesse, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
    maske = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, groesse, flags=cv2.INTER_NEAREST)
    return bild, maske, boxen_transformieren(boxen, M), pitch, yaw


def unschaerfe(teil, rng, args):
    """Gauss- oder Bewegungsunschaerfe in Pixeln des fertigen (verkleinerten) Ausschnitts."""
    if rng.random() >= args.blur_anteil:
        return teil, 0.0, 0.0
    if rng.random() < 0.5:
        sigma = rng.uniform(0.3, args.sigma_max)
        return cv2.GaussianBlur(teil, (0, 0), sigma), sigma, 0.0
    laenge = rng.uniform(1.0, args.bewegung_max)
    r = int(math.ceil(laenge / 2)) + 1
    kern = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    a = math.radians(rng.uniform(0, 180))
    for t in np.linspace(-laenge / 2, laenge / 2, max(9, int(8 * laenge))):
        kern[int(round(r + t * math.sin(a))), int(round(r + t * math.cos(a)))] += 1
    return cv2.filter2D(teil, -1, kern / kern.sum()), 0.0, laenge


def boxen_transformieren(boxen, M):
    out = []
    for b in boxen:
        p = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])[None]
        q = cv2.perspectiveTransform(p, M)[0]
        out.append([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])
    return out


def ausschnitt(img, boxen, i, rng, args):
    """Fahrzeugausschnitt um Box i: Perspektive (ganzes Bild) -> Ausschnitt ->
    Verkleinerung -> Unschaerfe. Gibt (Bild, Labels YOLO, KZ-Hoehe px, Zusatzinfo) oder None."""
    bw0, bh0 = boxen[i][2] - boxen[i][0], boxen[i][3] - boxen[i][1]
    if bw0 < 6 or bh0 < 3:
        return None
    img, maske, boxen, pitch, yaw = perspektive(img, boxen, i, rng, args)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = boxen[i]
    bw, bh = x1 - x0, y1 - y0
    stauchung = (bh / bw) / (bh0 / bw0)                  # Hoehe des Fahrzeugs schrumpft mit
    faktor = rng.uniform(3.5, 6.0)
    for versuch in range(8):
        # Bei geneigten Bildern ragt ein grosser Ausschnitt oft ueber das geneigte
        # Originalbild hinaus. Dann denselben Blickwinkel mit kleinerem bzw.
        # verschobenem Ausschnitt erneut versuchen (nicht neu wuerfeln, sonst
        # wuerden starke Winkel seltener).
        cw = bw * max(2.5, faktor * 0.88 ** versuch)
        ch = cw * rng.uniform(0.6, 0.9) * min(1.0, stauchung)
        cx = (x0 + x1) / 2 - cw * (rng.uniform(0.35, 0.65) - 0.5)
        cy = (y0 + y1) / 2 - ch * (rng.uniform(0.55, 0.85) - 0.5)
        cw, ch = min(cw, W), min(ch, H)
        # Quellbild fast nur Kennzeichen -> kein Fahrzeugausschnitt moeglich
        if cw < 2.5 * bw or ch < 2.0 * bh:
            return None
        ax = int(round(min(max(cx - cw / 2, 0), W - cw)))
        ay = int(round(min(max(cy - ch / 2, 0), H - ch)))
        bx, by = ax + int(round(cw)), ay + int(round(ch))
        if maske is None or (maske[ay:by, ax:bx] > 0).mean() >= 0.98:
            break
    else:
        return None   # Ausschnitt ragt ueber das (geneigte) Originalbild hinaus
    teil = img[ay:by, ax:bx]

    labels_px = []
    for b in boxen:
        fl = (b[2] - b[0]) * (b[3] - b[1])
        u0, v0, u1, v1 = max(b[0], ax), max(b[1], ay), min(b[2], bx), min(b[3], by)
        if u1 <= u0 or v1 <= v0 or (u1 - u0) * (v1 - v0) < 0.5 * fl:
            continue
        labels_px.append([u0 - ax, v0 - ay, u1 - ax, v1 - ay])

    ziel_h = math.exp(rng.uniform(math.log(args.h_min), math.log(args.h_max)))
    s = min(1.0, ziel_h / bh)
    vh, vw = teil.shape[:2]
    if s < 1.0:
        teil = cv2.resize(teil, (max(8, round(vw * s)), max(8, round(vh * s))), interpolation=cv2.INTER_AREA)
    th, tw = teil.shape[:2]
    sx, sy = tw / vw, th / vh
    teil, sigma, bewegung = unschaerfe(teil, rng, args)
    labels = []
    for b in labels_px:
        u0, u1, v0, v1 = b[0] * sx, b[2] * sx, b[1] * sy, b[3] * sy
        if u1 - u0 < 1 or v1 - v0 < 1:
            continue
        labels.append(((u0 + u1) / 2 / tw, (v0 + v1) / 2 / th, (u1 - u0) / tw, (v1 - v0) / th))
    info = {"pitch_deg": round(pitch, 1), "yaw_deg": round(yaw, 1),
            "sigma_px": round(sigma, 2), "bewegung_px": round(bewegung, 1)}
    return teil, labels, bh * sy, info


def negativ(img, boxen, rng, args):
    """Ausschnitt in Fahrzeuggroesse OHNE Kennzeichen (oberhalb des Kennzeichens),
    mit derselben Perspektive und Unschaerfe wie die positiven Beispiele."""
    if not boxen:
        return None
    i = rng.randrange(len(boxen))
    img, maske, boxen, _, _ = perspektive(img, boxen, i, rng, args)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = boxen[i]
    bw, bh = x1 - x0, y1 - y0
    for _ in range(10):
        cw = min(W, bw * rng.uniform(3.5, 6.0))
        ch = min(H, cw * rng.uniform(0.45, 0.8) * min(1.0, 4.7 * bh / max(bw, 1)))
        ax = (x0 + x1) / 2 - cw * rng.uniform(0.2, 0.8)
        ay = y0 - ch * rng.uniform(1.02, 1.6)
        ax, ay = min(max(ax, 0), W - cw), max(ay, 0)
        bx, by = ax + cw, ay + ch
        frei = all(b[2] <= ax or b[0] >= bx or b[3] <= ay or b[1] >= by for b in boxen)
        if frei and ch > 16 and cw > 16:
            if maske is not None and (maske[int(ay):int(by), int(ax):int(bx)] > 0).mean() < 0.98:
                continue
            teil = img[int(ay):int(by), int(ax):int(bx)]
            ziel_h = math.exp(rng.uniform(math.log(args.h_min), math.log(args.h_max)))
            s = min(1.0, ziel_h / max(bh, 1))
            if s < 1.0:
                teil = cv2.resize(teil, (max(8, round(teil.shape[1] * s)), max(8, round(teil.shape[0] * s))),
                                  interpolation=cv2.INTER_AREA)
            return unschaerfe(teil, rng, args)[0]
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
    ap.add_argument("--geo-anteil", type=float, default=0.7, help="Anteil mit Neigung/Drehung")
    ap.add_argument("--pitch-max", type=float, default=80, help="max. Neigung von oben in Grad")
    ap.add_argument("--yaw-max", type=float, default=30, help="max. seitliche Drehung in Grad")
    ap.add_argument("--abstand-mm", type=float, default=20000, help="Projektionsabstand (fast parallel)")
    ap.add_argument("--blur-anteil", type=float, default=0.5, help="Anteil mit Unschaerfe")
    ap.add_argument("--sigma-max", type=float, default=2.0, help="max. Gauss-Sigma in px")
    ap.add_argument("--bewegung-max", type=float, default=6.0, help="max. Bewegungslaenge in px")
    ap.add_argument("--nur-echt-geometrie", action="store_true",
                    help="val/test OHNE Perspektive und Unschaerfe (Vergleich mit Lauf A+ v1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-bilder", type=int, default=None, help="nur zum Testen")
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"Ausgabeordner nicht leer: {args.out}")
    for s in ("train", "val", "test"):
        (args.out / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / s).mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    global SP
    SP = lade_renderer(args)
    falsch = rahmen_falsch(args)
    rob = Quelle(args.roboflow)
    d1 = (Quelle(args.datensatz1) if args.datensatz1 and args.datensatz1.exists()
          and args.synth_anteil > 0 else None)
    listen, hashes, duplikate = split_quellen(rob, d1, args.out)
    print(f"[stufe2] Wegen Split-Ueberschneidung entfernte Quelldateien: {duplikate}")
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
        liste = listen[split][:args.max_bilder]
        geo, blur = args.geo_anteil, args.blur_anteil
        if ziel != "train" and args.nur_echt_geometrie:
            args.geo_anteil = args.blur_anteil = 0.0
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
                                   **r[3], "original": bildname}, zeilen)
        args.geo_anteil, args.blur_anteil = geo, blur
    n_echt_train = sum(1 for z in zeilen if z["split"] == "train")
    print(f"[stufe2] echt: train {n_echt_train}, val {sum(z['split'] == 'val' for z in zeilen)}, "
          f"test {sum(z['split'] == 'test' for z in zeilen)}; entfernte Rahmen: {entfernt}")

    # 2. eingesetzte deutsche Kennzeichen in datensatz1 (nur train)
    n_synth_max = int(args.synth_anteil / (1 - args.synth_anteil) * n_echt_train)
    n_synth = 0
    if d1 is not None and n_synth_max > 0:
        sp = SP
        liste = listen["datensatz1"]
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
                           **r[3], "original": bildname}, zeilen)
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
                      {"quelle": quelle + "_negativ", "synthetisch": 0, "kz_hoehe_px": "", "pitch_deg": "",
                       "yaw_deg": "", "sigma_px": "", "bewegung_px": "", "original": bildname},
                      zeilen)
    print(f"[stufe2] negativ: {n_neg} (Ziel {n_neg_ziel})")

    # Abschliessend die tatsaechlich geschriebenen Ausschnitte pruefen.
    # Damit fallen auch spaeter hinzugefuegte Quellen ohne Zuordnung auf.
    verwendet = {}
    for zeile in zeilen:
        key = hashes[zeile["original"]]
        zeile["sha256_pixel"] = key
        if verwendet.setdefault(key, zeile["split"]) != zeile["split"]:
            raise RuntimeError(f"Ausgangsbild in mehreren Splits: {zeile['original']}")
    with open(args.out / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0].keys()))
        w.writeheader(); w.writerows(zeilen)
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: 1\nnames: ['license_plate']\n", encoding="utf-8")
    zusammen = {"train_echt": n_echt_train, "train_eingesetzt": n_synth, "train_negativ": n_neg,
                "val": sum(z["split"] == "val" for z in zeilen), "test": sum(z["split"] == "test" for z in zeilen),
                "entfernte_duplikate": duplikate,
                "eindeutige_originale": {s: list(verwendet.values()).count(s) for s in ("train", "val", "test")},
                "entfernte_rahmen": entfernt, "args": {a: str(v) for a, v in vars(args).items()}}
    json.dump(zusammen, open(args.out / "zusammenfassung.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps({k2: v for k2, v in zusammen.items() if k2 != "args"}, indent=2))


if __name__ == "__main__":
    main()
