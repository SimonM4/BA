#!/usr/bin/env python3
"""
train_stage3_crnn.py  --  TRAINING STUFE 3: Kennzeichen lesen (segmentierungsfrei)

===========================================================================
WOZU GIBT ES STUFE 3?
===========================================================================
  Stufe 1  Gesamtbild       ->  Fahrzeug-Boxen
  Stufe 2  Fahrzeugausschnitt ->  Kennzeichen-Box (achsenparallel)
  Stufe 3  Kennzeichenausschnitt ->  Zeichenfolge, z. B. "LIPJL919"  (dieses Skript)

Stufe 3 bekommt den Ausschnitt, den Stufe 2 liefert. Bei schraegem Blick ist
das Schild darin perspektivisch verzerrt. Es wird NICHT entzerrt. Das Modell
lernt, verzerrte Ausschnitte direkt zu lesen.

===========================================================================
METHODE (Grundlage fuer Kapitel 5)
===========================================================================
1. Modell: CRNN nach Shi et al. (2015). Ein Faltungsnetz (CNN) verdichtet
   das Graustufenbild (48 x 192 px) zu einer Folge von 48 Merkmalsvektoren
   entlang der Bildbreite. Ein zweilagiges bidirektionales LSTM liest diese
   Folge in beide Richtungen. Eine lineare Schicht gibt fuer jede der 48
   Positionen Wahrscheinlichkeiten fuer 37 Klassen aus: 0-9, A-Z und das
   CTC-Leerzeichen ("blank").
   Die Zeichen werden also NICHT vorher einzeln ausgeschnitten
   (segmentierungsfrei). Die Zuordnung von Bildpositionen zu Zeichen lernt
   das Netz selbst ueber den CTC-Verlust (Connectionist Temporal
   Classification, Graves et al. 2006).

2. Ziel-Text: die Zeichenfolge OHNE Trennzeichen ("LIP-JL 919" -> "LIPJL919").
   Die Gliederung wird nicht gelernt. Sie ergibt sich spaeter aus den
   Syntaxregeln.

3. Trainingsdaten: ausschliesslich synthetisch, erzeugt mit synth_plates.py
   (FE-Schrift, Format nach FZV, Perspektive, Verkleinerung, Gauss- und
   Bewegungsunschaerfe, Rauschen, achsenparalleler Ausschnitt wie aus
   Stufe 2). Das Skript ruft den Generator selbst auf. Das Modell wird von
   Null trainiert (kein vortrainiertes Netz).

4. Modellauswahl auf ECHTEN Kennzeichen: Nach jeder Epoche wird das Modell
   auf den von Hand beschrifteten Roboflow-Kennzeichen
   (Daten/beschriftung/beschriftung.csv, Status "ok") ausgewertet. Gespeichert
   wird als best.pt das Modell mit der hoechsten Exact-Match-Rate dort (mit
   Syntaxregeln). Bei gleicher Rate entscheidet die niedrigere CER, bei
   erneutem Gleichstand bleibt die fruehere Epoche erhalten. Die Boxen
   werden ohne zusaetzlichen Rand ausgeschnitten. Weitere Modellstaende:
   best_cer.pt (kleinste reale CER mit Syntax), best_synth.pt (hoechste
   synthetische Exact-Match-Rate ohne Syntax), last.pt (letzte Epoche).
   Early Stopping greift standardmaessig fruehestens nach Epoche 25 und
   nach mindestens 12 Epochen ohne Verbesserung von best.pt.
   ACHTUNG Methodik: Diese echten Kennzeichen dienen der Modellauswahl. Die
   dort gemessene Rate ist deshalb leicht optimistisch. Die eigentliche
   Pruefung erfolgt an unabhaengigen Testdaten (eigene Fotos).

5. Syntaxregeln (FZV, Abschnitt 4.2 der Arbeit): Ein deutsches Kennzeichen
   besteht ohne Trennzeichen aus 2-5 Buchstaben (Unterscheidungszeichen
   1-3 + Erkennungsbuchstaben 1-2) gefolgt von einer Zahl 1-9999 ohne
   fuehrende Null, hoechstens 8 Zeichen. Ist die Ausgabe ungueltig, werden
   leicht verwechselbare Zeichen (0/O, 1/I, 2/Z, 5/S, 6/G, 8/B) an der
   Grenze zwischen Buchstaben- und Zahlenteil getauscht, sofern das
   Ergebnis dadurch gueltig wird. Gewaehlt wird die gueltige Variante mit
   den wenigsten Tauschen. Ist keine gueltig, bleibt die Ausgabe unveraendert.
   Gemeldet werden beide Raten: ohne und mit Syntaxregeln.

6. Metriken: Exact Match (ganze Zeichenfolge richtig) und CER (Character
   Error Rate = Summe der Levenshtein-Abstaende / Summe der Ziellaengen).

===========================================================================
AUFRUF
===========================================================================
Lokal kurzer Test (CPU):
  python Code/train_stage3_crnn.py --n-synth 5000 --epochs 2 --device cpu

Kaggle (GPU), Ordnerstruktur wie C:\\BA (Code/, Daten/Schrift/,
Daten/beschriftung/, Daten/german-license-plates.v7i.yolo26.zip):
  python Code/train_stage3_crnn.py --basis /kaggle/input/<dataset> \\
      --arbeit /kaggle/working --n-synth 200000 --epochs 40 --device cuda

Nur auswerten (z. B. best.pt auf den echten Kennzeichen):
  python Code/train_stage3_crnn.py --nur-auswerten runs_stage3_crnn/<lauf>/best.pt
"""

import argparse
import csv
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Grundeinstellungen
# ---------------------------------------------------------------------------
H, W = 48, 192                     # Eingabegroesse des Netzes (Hoehe x Breite)
ZEICHEN = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0                          # Klasse 0 = CTC-Blank, Zeichen ab 1
Z2I = {c: i + 1 for i, c in enumerate(ZEICHEN)}
I2Z = {i + 1: c for i, c in enumerate(ZEICHEN)}
MAX_LEN = 8


# ===========================================================================
# 1. Modell
# ===========================================================================
def block(cin, cout, bn=True):
    schichten = [nn.Conv2d(cin, cout, 3, 1, 1, bias=not bn)]
    if bn:
        schichten.append(nn.BatchNorm2d(cout))
    schichten.append(nn.ReLU(inplace=True))
    return schichten


class CRNN(nn.Module):
    """CNN (VGG-artig) -> BiLSTM -> lineare Schicht.
    48x192 -> nach dem CNN 1 x 48 Positionen mit je 512 Merkmalen."""

    def __init__(self, n_klassen=len(ZEICHEN) + 1, versteckt=256):
        super().__init__()
        self.cnn = nn.Sequential(
            *block(1, 64), nn.MaxPool2d(2, 2),                 # 24 x 96
            *block(64, 128), nn.MaxPool2d(2, 2),               # 12 x 48
            *block(128, 256), *block(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),                      # 6 x 48
            *block(256, 384), *block(384, 384),
            nn.MaxPool2d((2, 1), (2, 1)),                      # 3 x 48
            nn.Conv2d(384, 512, (3, 1), 1, 0, bias=False),     # 1 x 48
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(512, versteckt, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.2)
        self.fc = nn.Linear(2 * versteckt, n_klassen)

    def forward(self, x):                      # x: (B, 1, 48, 192), Werte 0..1
        f = self.cnn(x).squeeze(2)             # (B, 512, 48)
        f = f.permute(0, 2, 1)                 # (B, 48, 512)
        f, _ = self.rnn(f)
        return self.fc(f)                      # (B, 48, Klassen) -> Logits


# ===========================================================================
# 2. Dekodierung, Syntaxregeln, Metriken
# ===========================================================================
def greedy_dekodieren(logits):
    """Je Position die wahrscheinlichste Klasse, dann Wiederholungen
    zusammenfassen und Blanks entfernen (CTC-Standarddekodierung)."""
    ids = logits.argmax(-1).cpu().numpy()
    texte = []
    for folge in ids:
        t, vorher = [], BLANK
        for k in folge:
            if k != vorher and k != BLANK:
                t.append(I2Z[int(k)])
            vorher = k
        texte.append("".join(t))
    return texte


GUELTIG = re.compile(r"^[A-Z]{2,5}[1-9][0-9]{0,3}$")
ZU_BUCHSTABE = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
ZU_ZIFFER = {v: k for k, v in ZU_BUCHSTABE.items()}


def gueltig(t):
    return len(t) <= MAX_LEN and bool(GUELTIG.match(t))


def syntax_korrektur(t):
    """Gueltige Variante mit den wenigsten Tauschen verwechselbarer Zeichen.
    Fuer jede moegliche Grenze k gilt: t[:k] muss aus Buchstaben bestehen,
    t[k:] aus Ziffern. Zeichen auf der falschen Seite werden, wenn moeglich,
    getauscht."""
    if gueltig(t):
        return t
    beste, kosten_min = t, 10 ** 9
    for k in range(2, min(5, len(t) - 1) + 1):
        links, rechts, kosten, ok = [], [], 0, True
        for c in t[:k]:
            if c.isalpha():
                links.append(c)
            elif c in ZU_BUCHSTABE:
                links.append(ZU_BUCHSTABE[c]); kosten += 1
            else:
                ok = False; break
        if not ok:
            continue
        for c in t[k:]:
            if c.isdigit():
                rechts.append(c)
            elif c in ZU_ZIFFER:
                rechts.append(ZU_ZIFFER[c]); kosten += 1
            else:
                ok = False; break
        kandidat = "".join(links + rechts)
        if ok and gueltig(kandidat) and kosten < kosten_min:
            beste, kosten_min = kandidat, kosten
    return beste


def levenshtein(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        vorher, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            vorher, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, vorher + (ca != cb))
    return d[len(b)]


def kennzahlen(vorhersagen, ziele):
    n = len(ziele)
    exakt = sum(p == z for p, z in zip(vorhersagen, ziele))
    fehler = sum(levenshtein(p, z) for p, z in zip(vorhersagen, ziele))
    return {"n": n, "exact": exakt / max(1, n),
            "cer": fehler / max(1, sum(len(z) for z in ziele))}


# ===========================================================================
# 3. Daten
# ===========================================================================
def vorbereiten(img_grau):
    """Graustufenbild beliebiger Groesse -> 48x192 uint8.
    Verkleinern mit INTER_AREA, Vergroessern mit INTER_CUBIC."""
    h, w = img_grau.shape[:2]
    interp = cv2.INTER_AREA if (w > W or h > H) else cv2.INTER_CUBIC
    return cv2.resize(img_grau, (W, H), interpolation=interp)


def _lade_eins(pfad):
    img = cv2.imread(str(pfad), cv2.IMREAD_GRAYSCALE)
    return vorbereiten(img)


def lade_synth(ordner, teil, workers):
    """Liest labels.csv des Generators, gibt (Bilder uint8 N x 48 x 192, Texte)."""
    zeilen = [r for r in csv.DictReader(open(ordner / "labels.csv", encoding="utf-8"))
              if r["filename"].startswith(teil + "/")]
    pfade = [ordner / r["filename"] for r in zeilen]
    with Pool(workers) as pool:
        bilder = pool.map(_lade_eins, pfade, chunksize=256)
    return np.stack(bilder), [r["normalized"] for r in zeilen], zeilen


def lade_echt(zip_pfad, csv_pfad):
    """Echte Kennzeichen mit Status "ok" direkt aus den Roboflow-Boxen.
    Der Rand des Beschriftungs-Tools dient der manuellen Sichtkontrolle.
    Beim Skalieren auf 48 x 192 wuerde er die Schrift im Netz verkleinern.
    """
    zip_pfad = Path(zip_pfad)
    if zip_pfad.is_dir():            # Kaggle entpackt hochgeladene ZIPs teils selbst
        lies = lambda name: (zip_pfad / name).read_bytes()
    else:
        z = zipfile.ZipFile(zip_pfad)
        lies = z.read
    zeilen = [r for r in csv.DictReader(open(csv_pfad, encoding="utf-8")) if r["status"] == "ok"]
    bilder, texte, info = [], [], []
    for r in zeilen:
        roh = np.frombuffer(lies(f"{r['split']}/images/{r['bild']}"), np.uint8)
        img = cv2.imdecode(roh, cv2.IMREAD_GRAYSCALE)
        Hh, Ww = img.shape
        stem = r["bild"].rsplit(".", 1)[0]
        boxen = [l.split() for l in lies(f"{r['split']}/labels/{stem}.txt").decode().split("\n")]
        boxen = [b for b in boxen if len(b) >= 5]
        cx, cy, bw, bh = [float(v) for v in boxen[int(r["box"])][1:5]]
        bw, bh = bw * Ww, bh * Hh
        x0, x1 = max(0, int(cx * Ww - bw / 2)), min(Ww, int(cx * Ww + bw / 2))
        y0, y1 = max(0, int(cy * Hh - bh / 2)), min(Hh, int(cy * Hh + bh / 2))
        bilder.append(vorbereiten(img[y0:y1, x0:x1]))
        texte.append(r["normalisiert"])
        info.append(r)
    return np.stack(bilder), texte, info


class Datensatz(torch.utils.data.Dataset):
    """Leichte zusaetzliche Augmentierung nur im Training: Helligkeit,
    Kontrast, Invertierung NEIN (Kennzeichen sind immer dunkel auf hell)."""

    def __init__(self, bilder, texte, training):
        self.b, self.t, self.training = bilder, texte, training

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        x = self.b[i].astype(np.float32) / 255.0
        if self.training:
            x = np.clip((x - 0.5) * random.uniform(0.7, 1.3) + 0.5 + random.uniform(-0.15, 0.15), 0, 1)
        ziel = [Z2I[c] for c in self.t[i] if c in Z2I]
        return torch.from_numpy(x)[None], torch.tensor(ziel, dtype=torch.long), len(ziel)


def buendeln(batch):
    x = torch.stack([b[0] for b in batch])
    ziele = torch.cat([b[1] for b in batch])
    laengen = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return x, ziele, laengen


# ===========================================================================
# 4. Auswertung und Lesen
# ===========================================================================
@torch.no_grad()
def vorhersagen(modell, bilder, device, batch=512):
    modell.eval()
    texte = []
    for i in range(0, len(bilder), batch):
        x = torch.from_numpy(bilder[i:i + batch].astype(np.float32) / 255.0)[:, None].to(device)
        texte += greedy_dekodieren(modell(x))
    return texte


def auswerten(modell, bilder, ziele, device):
    roh = vorhersagen(modell, bilder, device)
    syn = [syntax_korrektur(t) for t in roh]
    return roh, syn, kennzahlen(roh, ziele), kennzahlen(syn, ziele)


def lade_modell(pfad, device="cpu"):
    ck = torch.load(pfad, map_location=device, weights_only=False)
    m = CRNN(versteckt=ck.get("versteckt", 256)).to(device)
    m.load_state_dict(ck["modell"])
    m.eval()
    return m


def lese(modell, ausschnitte_bgr_oder_grau, device="cpu", syntax=True):
    """Fuer die Pipeline: Liste von Kennzeichenausschnitten -> Liste von Texten."""
    bilder = []
    for a in ausschnitte_bgr_oder_grau:
        g = a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        bilder.append(vorbereiten(g))
    texte = vorhersagen(modell, np.stack(bilder), device)
    return [syntax_korrektur(t) for t in texte] if syntax else texte


# ===========================================================================
# 5. Training
# ===========================================================================
def erzeuge_synth(args, ziel):
    if (ziel / "labels.csv").exists():
        print(f"[stage3] Synthetische Daten vorhanden: {ziel}")
        return
    befehl = [sys.executable, str(args.basis / "Code" / "synth_plates.py"),
              "--n", str(args.n_synth), "--val-anteil", str(args.val_anteil_synth),
              "--seed", str(args.seed), "--workers", str(args.workers), "--out", str(ziel),
              "--font", str(args.basis / "Daten" / "Schrift" / "GL-Nummernschild-Mtl.ttf"),
              "--font-narrow", str(args.basis / "Daten" / "Schrift" / "GL-Nummernschild-Eng.ttf"),
              ] + args.gen_args.split()
    print("[stage3] Erzeuge synthetische Daten:\n  " + " ".join(befehl))
    t0 = time.time()
    subprocess.run(befehl, check=True)
    print(f"[stage3]   fertig in {time.time() - t0:.0f} s")


def speichere_modelle(lauf, zustand, bestwerte):
    """Vergleiche ungerundete Messwerte und merke pro Datei Wert und Epoche.
    Python vergleicht Tupel von links nach rechts. Das Minuszeichen sorgt
    dafuer, dass bei gleicher Leserate eine kleinere CER gewinnt. Striktes
    '>' behaelt bei Gleichstand die erste Epoche. Nur best.pt bestimmt,
    wann das Training wegen ausbleibender Verbesserung endet.
    """
    cer = zustand["echt_cer_syntax"]
    kriterien = {
        "best.pt": (zustand["echt_exact_syntax"], -cer),
        "best_cer.pt": (-cer,),
        "best_synth.pt": (zustand["synth_exact"],),
    }
    torch.save(zustand, lauf / "last.pt")
    for datei, wert in kriterien.items():
        if datei not in bestwerte or wert > bestwerte[datei][0]:
            torch.save(zustand, lauf / datei)
            bestwerte[datei] = (wert, zustand["epoche"])


def trainieren(args):
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    lauf = args.arbeit / "runs_stage3_crnn" / args.name
    lauf.mkdir(parents=True, exist_ok=False)
    json.dump({k: str(v) for k, v in vars(args).items()}, open(lauf / "args.json", "w"), indent=2)

    synth = args.arbeit / f"synth_stage3_n{args.n_synth}_s{args.seed}"
    erzeuge_synth(args, synth)
    print("[stage3] Lade synthetische Bilder ...")
    xb, yb, _ = lade_synth(synth, "train", args.workers)
    xv, yv, _ = lade_synth(synth, "val", args.workers)
    print("[stage3] Lade echte Kennzeichen ...")
    xe, ye, _ = lade_echt(args.zip, args.beschriftung)
    print(f"[stage3] train {len(yb)} | val synthetisch {len(yv)} | echt {len(ye)}")

    lader = torch.utils.data.DataLoader(
        Datensatz(xb, yb, True), batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=min(4, args.workers), collate_fn=buendeln, pin_memory=device.type == "cuda",
        persistent_workers=True)

    modell = CRNN(versteckt=args.versteckt).to(device)
    print(f"[stage3] Parameter: {sum(p.numel() for p in modell.parameters()) / 1e6:.2f} Mio.")
    opt = torch.optim.AdamW(modell.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(lader), pct_start=0.15)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    bestwerte = {}
    t_start = time.time()
    protokoll = open(lauf / "results.csv", "w", newline="", encoding="utf-8")
    schreiber = csv.writer(protokoll)
    schreiber.writerow(["epoche", "loss", "lr", "synth_exact", "synth_cer",
                        "echt_exact_roh", "echt_cer_roh", "echt_exact_syntax", "echt_cer_syntax", "sekunden"])
    for ep in range(1, args.epochs + 1):
        modell.train()
        t0, summe, n = time.time(), 0.0, 0
        for x, ziele, laengen in lader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                logits = modell(x)
            logp = F.log_softmax(logits.float(), -1).permute(1, 0, 2)   # (T, B, K)
            eingabe_l = torch.full((x.size(0),), logp.size(0), dtype=torch.long)
            verlust = ctc(logp, ziele, eingabe_l, laengen)
            opt.zero_grad(set_to_none=True)
            scaler.scale(verlust).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(modell.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            summe += verlust.item() * x.size(0); n += x.size(0)

        _, _, ks, _ = auswerten(modell, xv, yv, device)
        _, _, ke_roh, ke_syn = auswerten(modell, xe, ye, device)
        dauer = time.time() - t0
        schreiber.writerow([ep, f"{summe / n:.4f}", f"{sched.get_last_lr()[0]:.6f}",
                            f"{ks['exact']:.4f}", f"{ks['cer']:.4f}",
                            f"{ke_roh['exact']:.4f}", f"{ke_roh['cer']:.4f}",
                            f"{ke_syn['exact']:.4f}", f"{ke_syn['cer']:.4f}", f"{dauer:.0f}"])
        protokoll.flush()
        print(f"[stage3] Ep {ep:3d} | loss {summe / n:.3f} | synth EM {ks['exact']:.3f} | "
              f"echt EM {ke_roh['exact']:.3f} / mit Syntax {ke_syn['exact']:.3f} "
              f"CER {ke_syn['cer']:.3f} | {dauer:.0f} s")

        zustand = {"modell": modell.state_dict(), "epoche": ep, "versteckt": args.versteckt,
                   "zeichen": ZEICHEN, "eingabe": [H, W],
                   "echt_exact_syntax": ke_syn["exact"], "echt_cer_syntax": ke_syn["cer"],
                   "synth_exact": ks["exact"], "synth_cer": ks["cer"]}
        speichere_modelle(lauf, zustand, bestwerte)
        ohne_besserung = ep - bestwerte["best.pt"][1]
        if ep >= args.min_epochs and ohne_besserung >= args.patience:
            print(f"[stage3] Early Stopping nach {ep} Epochen "
                  f"({ohne_besserung} ohne Verbesserung)")
            break
        if args.time and (time.time() - t_start) / 3600 > args.time:
            print("[stage3] Zeitlimit erreicht")
            break
    protokoll.close()
    (exakt, neg_cer), beste_epoche = bestwerte["best.pt"]
    print(f"[stage3] Bestes Modell (echt, mit Syntax): Epoche {beste_epoche}, "
          f"Exact Match {exakt:.3f}, CER {-neg_cer:.3f} -> {lauf / 'best.pt'}")
    bericht(lauf / "best.pt", args, lauf)


def bericht(modell_pfad, args, ordner):
    """Auswertung des besten Modells auf den echten Kennzeichen, auch nach
    Kennzeichenhoehe, mit Liste aller Fehler."""
    device = torch.device(args.device)
    modell = lade_modell(modell_pfad, device)
    xe, ye, info = lade_echt(args.zip, args.beschriftung)
    roh, syn, k_roh, k_syn = auswerten(modell, xe, ye, device)
    gruppen = {}
    for r, p, z in zip(info, syn, ye):
        h = int(float(r["box_hoehe_px"]))
        g = "<12" if h < 12 else "12-15" if h < 16 else "16-19" if h < 20 else "20-29" if h < 30 else ">=30"
        gruppen.setdefault(g, []).append((p, z))
    nach_hoehe = {g: kennzahlen([p for p, _ in v], [z for _, z in v]) for g, v in gruppen.items()}
    lip = [(p, z) for p, z in zip(syn, ye) if z.startswith("LIP")]
    rest = [(p, z) for p, z in zip(syn, ye) if not z.startswith("LIP")]
    zusammenfassung = {
        "modell": str(modell_pfad), "echt_roh": k_roh, "echt_syntax": k_syn,
        "echt_syntax_nur_LIP": kennzahlen([p for p, _ in lip], [z for _, z in lip]),
        "echt_syntax_ohne_LIP": kennzahlen([p for p, _ in rest], [z for _, z in rest]),
        "nach_boxhoehe_px": nach_hoehe}
    json.dump(zusammenfassung, open(ordner / "bericht_echt.json", "w", encoding="utf-8"), indent=2)
    with open(ordner / "vorhersagen_echt.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ausschnitt", "box_hoehe_px", "ziel", "roh", "mit_syntax", "richtig"])
        for r, a, b, z in zip(info, roh, syn, ye):
            w.writerow([r["ausschnitt"], r["box_hoehe_px"], z, a, b, int(b == z)])
    print(json.dumps(zusammenfassung, indent=2, ensure_ascii=False))


# ===========================================================================
# 6. Kommandozeile
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    basis = Path(__file__).resolve().parents[1]
    ap.add_argument("--basis", type=Path, default=basis, help="Projektordner (enthaelt Code/ und Daten/)")
    ap.add_argument("--arbeit", type=Path, default=basis, help="Ausgabeordner fuer Daten und Laeufe")
    ap.add_argument("--zip", type=Path, default=None, help="Roboflow-ZIP oder entpackter Ordner (Standard: <basis>/Daten/...)")
    ap.add_argument("--beschriftung", type=Path, default=None, help="beschriftung.csv (Standard: <basis>/Daten/beschriftung/)")
    ap.add_argument("--name", default=time.strftime("crnn_%Y%m%d_%H%M"), help="Name des Laufs")
    ap.add_argument("--n-synth", type=int, default=200000, help="Anzahl synthetischer Ausschnitte")
    ap.add_argument("--val-anteil-synth", type=float, default=0.02)
    ap.add_argument("--gen-args", default="--height 8 60 --height-dist log --pitch 0 80 --yaw -30 30",
                    help="Zusaetzliche Parameter fuer synth_plates.py")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--versteckt", type=int, default=256, help="Groesse des LSTM")
    ap.add_argument("--patience", type=int, default=12, help="Epochen ohne Verbesserung von best.pt")
    ap.add_argument("--min-epochs", type=int, default=25, help="Frueheste Epoche fuer Early Stopping")
    ap.add_argument("--time", type=float, default=None, help="Zeitlimit in Stunden")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nur-auswerten", type=Path, default=None, help="Pfad zu best.pt: nur Bericht erstellen")
    args = ap.parse_args()
    if args.min_epochs < 1 or args.patience < 1:
        ap.error("--min-epochs und --patience muessen positiv sein")
    args.zip = args.zip or args.basis / "Daten" / "german-license-plates.v7i.yolo26.zip"
    args.beschriftung = args.beschriftung or args.basis / "Daten" / "beschriftung" / "beschriftung.csv"

    if args.nur_auswerten:
        bericht(args.nur_auswerten, args, args.nur_auswerten.parent)
    else:
        trainieren(args)


if __name__ == "__main__":
    main()
