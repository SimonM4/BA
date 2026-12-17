#!/usr/bin/env python3
"""
stufe1_nach_groesse.py -- Stufe 1 (Fahrzeugerkennung) nach Objektgroesse auswerten.

Frage: Wie gut findet das VisDrone-Modell Autos in Abhaengigkeit davon, wie gross
sie im Bild sind? Fuer die Kennzeichenerkennung zaehlen nur Autos, die so gross
abgebildet sind, dass ihr Kennzeichen ueberhaupt lesbar sein kann.

Groessenmass: s = sqrt(Breite * Hoehe) der Ground-Truth-Box.
  - s_orig : in Pixeln des Originalbilds
  - s_netz : in Pixeln am Netzeingang (YOLO skaliert das ganze Bild so, dass die
             laengere Seite = imgsz ist). Das ist die Aufloesung, die das Netz
             tatsaechlich sieht, und macht Bilder verschiedener Kameras
             (960x540 ... 2000x1500) vergleichbar.

Zuordnung: gierig nach Konfidenz, IoU >= 0,5, je Ground-Truth hoechstens ein
Treffer (wie COCO/Ultralytics). Klasse "car" (VisDrone-Klasse 4).
Variante "Fahrzeug": Treffer zaehlt auch, wenn das Modell van/truck/bus sagt
(fuer die Pipeline reicht jeder Fahrzeugausschnitt).
Ignorierte Regionen (score=0 bzw. Klasse 0): Vorhersagen, deren Flaeche zu mehr
als 50 % darin liegt, werden nicht als Fehlalarm gezaehlt (VisDrone-Protokoll,
Zhu et al. 2022).
Intervalle: Wilson, 95 %.
"""
import argparse, csv, json, math, os, glob
from collections import defaultdict
import numpy as np

CAR = 3            # YOLO-Index von "car" (VisDrone 4)
FAHRZEUG = {3, 4, 5, 8}   # car, van, truck, bus
BINS_NETZ = [0, 8, 12, 16, 24, 32, 48, 64, 96, 1e9]
BINS_ORIG = [0, 16, 24, 32, 48, 64, 96, 128, 192, 1e9]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def iou(a, b):
    """a: (4,), b: (N,4) xyxy"""
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def ioa(a, b):
    """Anteil der Flaeche von a, der in Boxen b liegt (max)."""
    if len(b) == 0:
        return 0.0
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return float((inter / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)).max())


def lade_gt(pfad):
    gt, ign = [], []
    for z in open(pfad):
        f = z.strip().split(",")
        if len(f) < 6:
            continue
        x, y, w, h, s, k = map(int, f[:6])
        box = [x, y, x + w, y + h]
        if s == 0 or k == 0:
            ign.append(box)
        elif 1 <= k <= 10:
            gt.append(box + [k - 1])
    return np.array(gt, float).reshape(-1, 5), np.array(ign, float).reshape(-1, 4)


def bin_label(b, i):
    lo, hi = b[i], b[i + 1]
    return f">={lo:g}" if hi > 1e8 else f"{lo:g}-{hi:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modell", required=True)
    ap.add_argument("--bilder", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=None,
                    help="Schwelle; Standard: Schwelle mit max. F1 fuer car")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    bilder = sorted(glob.glob(os.path.join(a.bilder, "*.jpg")))
    # --- Vorhersagen (mit Cache, damit Auswertungsvarianten schnell sind) ---
    if a.cache and os.path.exists(a.cache):
        pred = {k: np.array(v, float).reshape(-1, 6) for k, v in json.load(open(a.cache))["pred"].items()}
        groesse = json.load(open(a.cache))["groesse"]
    else:
        from ultralytics import YOLO
        m = YOLO(a.modell)
        pred, groesse = {}, {}
        for i, p in enumerate(bilder):
            r = m.predict(p, imgsz=a.imgsz, conf=0.001, max_det=1000, verbose=False)[0]
            b = r.boxes
            pred[os.path.basename(p)] = np.concatenate(
                [b.xyxy.numpy(), b.conf.numpy()[:, None], b.cls.numpy()[:, None]], 1)
            groesse[os.path.basename(p)] = list(r.orig_shape)  # h, w
            if i % 100 == 0:
                print(f"{i}/{len(bilder)}", flush=True)
        if a.cache:
            json.dump({"pred": {k: v.tolist() for k, v in pred.items()}, "groesse": groesse},
                      open(a.cache, "w"))

    gts = {}
    for p in bilder:
        n = os.path.basename(p)
        gts[n] = lade_gt(os.path.join(a.labels, n[:-4] + ".txt"))

    def auswerten(conf, klassen_ok):
        """liefert Liste GT-cars (s_orig, s_netz, gefunden) und Preds (s_orig, s_netz, tp)"""
        g_list, p_list = [], []
        for n, (gt, ign) in gts.items():
            h, w = groesse[n]
            skal = a.imgsz / max(h, w)
            pr = pred[n]
            pr = pr[(pr[:, 4] >= conf) & np.isin(pr[:, 5], list(klassen_ok))]
            pr = pr[np.argsort(-pr[:, 4])]
            cars = gt[gt[:, 4] == CAR][:, :4]
            andere = gt[gt[:, 4] != CAR][:, :4]
            benutzt = np.zeros(len(cars), bool)
            for q in pr:
                tp = False
                if len(cars):
                    io = iou(q[:4], cars)
                    io[benutzt] = -1
                    j = int(io.argmax())
                    if io[j] >= 0.5:
                        benutzt[j] = True
                        tp = True
                s = math.sqrt(max(q[2] - q[0], 0) * max(q[3] - q[1], 0))
                if not tp:
                    # nicht als Fehlalarm zaehlen: in ignorierter Region
                    if ioa(q[:4], ign) > 0.5:
                        continue
                    # Variante Fahrzeug: Treffer auf van/truck/bus ist kein Fehlalarm
                    if klassen_ok != {CAR} and len(andere):
                        ka = gt[gt[:, 4] != CAR]
                        ka = ka[np.isin(ka[:, 4], list(FAHRZEUG))][:, :4]
                        if len(ka) and iou(q[:4], ka).max() >= 0.5:
                            continue
                p_list.append((s, s * skal, tp))
            for c, ok in zip(cars, benutzt):
                s = math.sqrt((c[2] - c[0]) * (c[3] - c[1]))
                g_list.append((s, s * skal, bool(ok), n))
        return g_list, p_list

    # --- Schwelle mit max. F1 bestimmen (nur car) ---
    if a.conf is None:
        best = (0, 0.25)
        for c in np.arange(0.05, 0.80, 0.025):
            g, p = auswerten(c, {CAR})
            tp = sum(x[2] for x in g); P = tp / max(len(p), 1); R = tp / max(len(g), 1)
            f1 = 2 * P * R / max(P + R, 1e-9)
            if f1 > best[0]:
                best = (f1, float(c))
        conf = best[1]
    else:
        conf = a.conf

    erg = {"conf": conf, "imgsz": a.imgsz, "bilder": len(bilder)}
    tabellen = {}
    for name, kl in [("car", {CAR}), ("fahrzeug", FAHRZEUG)]:
        g, p = auswerten(conf, kl)
        tp = sum(x[2] for x in g)
        erg[name] = {"gt": len(g), "pred": len(p), "tp": tp,
                     "recall": tp / len(g), "precision": sum(x[2] for x in p) / max(len(p), 1)}
        for mass, idx, bins in [("netz", 1, BINS_NETZ), ("orig", 0, BINS_ORIG)]:
            zeilen = []
            for i in range(len(bins) - 1):
                gi = [x for x in g if bins[i] <= x[idx] < bins[i + 1]]
                pi = [x for x in p if bins[i] <= x[idx] < bins[i + 1]]
                k = sum(x[2] for x in gi); kp = sum(x[2] for x in pi)
                zeilen.append({
                    "groesse_px": bin_label(bins, i), "n_gt": len(gi), "recall": k / len(gi) if gi else None,
                    "recall_ci": wilson(k, len(gi)), "n_pred": len(pi),
                    "precision": kp / len(pi) if pi else None, "precision_ci": wilson(kp, len(pi))})
            tabellen[f"{name}_{mass}"] = zeilen
        if name == "car":
            with open(os.path.join(a.out, "gt_cars.csv"), "w", newline="") as f:
                wr = csv.writer(f); wr.writerow(["bild", "s_orig", "s_netz", "gefunden"])
                for x in g:
                    wr.writerow([x[3], f"{x[0]:.1f}", f"{x[1]:.1f}", int(x[2])])
    # Kameras / Bildgroessen
    zaehl = defaultdict(int)
    for h, w in groesse.values():
        zaehl[f"{w}x{h}"] += 1
    erg["bildgroessen"] = dict(sorted(zaehl.items(), key=lambda kv: -kv[1]))
    erg["tabellen"] = tabellen
    json.dump(erg, open(os.path.join(a.out, "ergebnis.json"), "w"), indent=1)

    def fmt(v):
        return "–" if v is None else f"{v:.3f}"
    md = [f"# Stufe 1 nach Objektgroesse (VisDrone test-dev, {len(bilder)} Bilder)", "",
          f"Schwelle conf = {conf:.3f} (max. F1 fuer car), imgsz = {a.imgsz}", ""]
    for name in ["car", "fahrzeug"]:
        e = erg[name]
        md += [f"## {name}: Recall {e['recall']:.3f} ({e['tp']}/{e['gt']}), Precision {e['precision']:.3f}", ""]
        for mass in ["netz", "orig"]:
            md += [f"### Groesse sqrt(B*H) in px ({'Netzeingang' if mass=='netz' else 'Original'})", "",
                   "| Groesse | n GT | Recall | 95%-KI | n Pred | Precision | 95%-KI |", "|---|---|---|---|---|---|---|"]
            for z in tabellen[f"{name}_{mass}"]:
                md.append(f"| {z['groesse_px']} | {z['n_gt']} | {fmt(z['recall'])} | "
                          f"{z['recall_ci'][0]:.3f}–{z['recall_ci'][1]:.3f} | {z['n_pred']} | {fmt(z['precision'])} | "
                          f"{z['precision_ci'][0]:.3f}–{z['precision_ci'][1]:.3f} |")
            md.append("")
    md += ["## Bildgroessen (Kameras)", ""] + [f"- {k}: {v}" for k, v in erg["bildgroessen"].items()]
    open(os.path.join(a.out, "bericht.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
