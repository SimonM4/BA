#!/usr/bin/env python3
"""
beschriftung_tool.py  --  Kennzeichennummern von Hand erfassen und pruefen

===========================================================================
WOZU?
===========================================================================
Stufe 3 (Lesen) wird synthetisch trainiert. Um zu pruefen, ob das Training
auf ECHTEN Kennzeichen wirkt, braucht es echte Kennzeichen mit bekannter
Nummer. Der Roboflow-Datensatz "german-license-plates" (v7) enthaelt nur
die Position der Kennzeichen (Boxen), nicht die Nummer. Dieses Tool zeigt
jedes Kennzeichen an und laesst die Nummer von Hand erfassen.

===========================================================================
WIE?
===========================================================================
- Ausschnitte werden direkt aus der ZIP-Datei erzeugt (Box + kleiner Rand).
- Ein fertiges, frei verfuegbares OCR-Modell (fast-plate-ocr, Modell
  cct-s-v2-global) hat jedes Kennzeichen vorab gelesen. Sein Ergebnis steht
  als VORSCHLAG im Eingabefeld. Es ist bewusst NICHT das Modell, das spaeter
  gemessen wird (Stufe 3), damit dessen Fehler nicht ins Label wandern.
  Jedes Label wird trotzdem von Hand geprueft und bei Bedarf korrigiert.
- Reihenfolge: zufaellig mit festem Seed (42). Die ersten N beschrifteten
  Kennzeichen sind damit eine Zufallsstichprobe des Datensatzes.
- Gespeichert wird nach JEDEM Kennzeichen in beschriftung.csv. Das Tool
  kann jederzeit geschlossen werden und macht beim naechsten Start weiter.

===========================================================================
EINGABE
===========================================================================
Format:  Unterscheidungszeichen-Buchstaben Zahl,  z. B.  LIP-JL 919
  (Bindestrich nach dem Ortskuerzel, Leerzeichen vor der Zahl. Gross-/
   Kleinschreibung egal. Ohne Bindestrich getippt (z. B. LIPJL919) gliedert
   das Tool selbst anhand der Ortskuerzel-Liste. Fuer die Auswertung zaehlt
   der Text ohne Trennzeichen, die Gliederung wird aber mit erfasst.)

Tasten:
  Enter        speichern und weiter (Status "ok")
  F2           unleserlich (auch fuer Menschen nicht sicher lesbar)
  F3           kein deutsches einzeiliges Pkw-Kennzeichen (zweizeilig,
               auslaendisch, Sonderkennzeichen, E/H-Kennzeichen ...)
  F4           Rahmen falsch (Box schneidet das Kennzeichen ab oder liegt
               nicht auf einem Kennzeichen). Eine getippte Nummer wird
               mitgespeichert, wenn sie im Format stimmt, sonst leer.
  Bild auf     zum vorherigen Kennzeichen (zum Korrigieren)
  Bild ab      zum naechsten, ohne zu speichern
  Esc          Eingabe auf den Vorschlag zuruecksetzen

Aufruf (aus C:\\BA):  python Code\\beschriftung_tool.py [--ohne-lip]
  --ohne-lip  noch nicht erfasste Kennzeichen, deren OCR-Vorschlag mit LIP
              (bzw. den typischen Fehllesungen LJP, LLP, LIR, L1P) beginnt,
              werden uebersprungen. Grund: Der Datensatz besteht zu etwa
              einem Drittel aus LIP-Kennzeichen (Kreis Lippe), die echte
              Validierung soll mehr Ortskuerzel abdecken. Bereits erfasste
              Kennzeichen bleiben unveraendert.
Benoetigt nur Python mit Tkinter und Pillow.
"""

import csv
import datetime
import random
import re
import sys
import tkinter as tk
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageTk

BASIS = Path(__file__).resolve().parents[1]
ZIP = BASIS / "Daten" / "german-license-plates.v7i.yolo26.zip"
ORDNER = BASIS / "Daten" / "beschriftung"
VORSCHLAEGE = ORDNER / "vorschlaege.csv"
AUSGABE = ORDNER / "beschriftung.csv"
SEED = 42
FELDER = ["ausschnitt", "split", "bild", "box", "box_hoehe_px", "vorschlag",
          "text", "normalisiert", "status", "zeit"]

# Format nach FZV: 1-3 Buchstaben, 1-2 Buchstaben, Zahl 1-9999 ohne fuehrende Null
MUSTER = re.compile(r"^([A-ZÄÖÜ]{1,3})-([A-Z]{1,2}) ([1-9][0-9]{0,3})$")


def ortskuerzel():
    """Liste der Ortskuerzel aus synth_plates.py lesen (ohne Import, damit
    das Tool kein OpenCV/NumPy braucht). Dient nur dazu, den Vorschlag
    sinnvoll in Gruppen zu zerlegen."""
    try:
        text = (BASIS / "Code" / "synth_plates.py").read_text(encoding="utf-8")
        block = text.split('CODES = """', 1)[1].split('"""', 1)[0]
        return set(block.split())
    except Exception:
        return set()


CODES = ortskuerzel()


def gliedern(roh):
    """'LIPJL919' -> 'LIP-JL 919', wenn eine gueltige Zerlegung existiert.
    Bevorzugt Zerlegungen, deren Ortskuerzel in der Liste steht, und dort
    das laengste Kuerzel."""
    roh = re.sub(r"[^A-Z0-9]", "", roh.upper())
    m = re.match(r"^([A-Z]{2,5})([1-9][0-9]{0,3})$", roh)
    if not m:
        return roh
    buchst, zahl = m.groups()
    kandidaten = []
    for n in (3, 2, 1):
        ort, rest = buchst[:n], buchst[n:]
        if 1 <= len(rest) <= 2:
            kandidaten.append((ort in CODES, n, f"{ort}-{rest} {zahl}"))
    if not kandidaten:
        return roh
    kandidaten.sort(reverse=True)
    return kandidaten[0][2]


def lade_csv(pfad):
    if not pfad.exists():
        return []
    with open(pfad, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Tool:
    def __init__(self, root):
        if not ZIP.exists():
            sys.exit(f"ZIP nicht gefunden: {ZIP}")
        if not VORSCHLAEGE.exists():
            sys.exit(f"Vorschlaege nicht gefunden: {VORSCHLAEGE}")
        self.zip = zipfile.ZipFile(ZIP)
        self.eintraege = lade_csv(VORSCHLAEGE)
        random.Random(SEED).shuffle(self.eintraege)
        self.labels = {r["ausschnitt"]: r for r in lade_csv(AUSGABE)}
        if "--ohne-lip" in sys.argv:
            lip = ("LIP", "LJP", "LLP", "LIR", "L1P")
            self.eintraege = [e for e in self.eintraege if e["ausschnitt"] in self.labels
                              or not e["vorschlag"].upper().startswith(lip)]
        self.i = next((k for k, e in enumerate(self.eintraege)
                       if e["ausschnitt"] not in self.labels), len(self.eintraege) - 1)

        self.root = root
        root.title("Kennzeichen beschriften")
        root.configure(bg="#f2f2f2")
        self.info = tk.Label(root, font=("Segoe UI", 11), bg="#f2f2f2", anchor="w", justify="left")
        self.info.pack(fill="x", padx=12, pady=(10, 4))
        self.crop_lbl = tk.Label(root, bg="#f2f2f2")
        self.crop_lbl.pack(padx=12, pady=6)
        self.vorschlag_lbl = tk.Label(root, font=("Consolas", 13), bg="#f2f2f2", fg="#555")
        self.vorschlag_lbl.pack()
        self.eingabe = tk.Entry(root, font=("Consolas", 26), width=16, justify="center")
        self.eingabe.pack(pady=8)
        self.meldung = tk.Label(root, font=("Segoe UI", 11), bg="#f2f2f2", fg="#b00020")
        self.meldung.pack()
        self.bild_lbl = tk.Label(root, bg="#f2f2f2")
        self.bild_lbl.pack(padx=12, pady=(6, 4))
        tk.Label(root, bg="#f2f2f2", fg="#555", font=("Segoe UI", 10),
                 text="Enter = ok   F2 = unleserlich   F3 = kein dt. einzeiliges Pkw-KZ   F4 = Rahmen falsch   "
                      "Bild auf/ab = zurueck/weiter   Esc = Vorschlag").pack(pady=(0, 10))

        root.bind("<Return>", lambda e: self.speichern("ok"))
        root.bind("<F2>", lambda e: self.speichern("unleserlich"))
        root.bind("<F3>", lambda e: self.speichern("kein_dt_einzeilig"))
        root.bind("<F4>", lambda e: self.speichern("rahmen_falsch"))
        root.bind("<Prior>", lambda e: self.gehe(-1))
        root.bind("<Next>", lambda e: self.gehe(1))
        root.bind("<Escape>", lambda e: self.setze_eingabe(gliedern(self.akt["vorschlag"])))
        self.zeige()

    @property
    def akt(self):
        return self.eintraege[self.i]

    def bild_und_box(self, e):
        split, bild = e["split"], e["bild"]
        img = Image.open(BytesIO(self.zip.read(f"{split}/images/{bild}"))).convert("RGB")
        stem = bild.rsplit(".", 1)[0]
        zeilen = [z.split() for z in self.zip.read(f"{split}/labels/{stem}.txt").decode().split("\n")]
        zeilen = [z for z in zeilen if len(z) >= 5]
        cx, cy, w, h = [float(v) for v in zeilen[int(e["box"])][1:5]]
        W, H = img.size
        bw, bh = w * W, h * H
        box = (max(0, int(cx * W - bw / 2 - 0.08 * bw)), max(0, int(cy * H - bh / 2 - 0.15 * bh)),
               min(W, int(cx * W + bw / 2 + 0.08 * bw)), min(H, int(cy * H + bh / 2 + 0.15 * bh)))
        return img, box

    def setze_eingabe(self, text):
        self.eingabe.delete(0, "end")
        self.eingabe.insert(0, text)
        self.eingabe.icursor("end")
        self.eingabe.focus_set()

    def zeige(self):
        self._doppelt_ok = None
        e = self.akt
        img, box = self.bild_und_box(e)
        crop = img.crop(box)
        f = max(1, min(14, 140 // max(1, crop.height), 700 // max(1, crop.width)))
        crop = crop.resize((crop.width * f, crop.height * f), Image.LANCZOS)
        self._crop = ImageTk.PhotoImage(crop)
        self.crop_lbl.configure(image=self._crop)

        ganz = img.copy()
        ImageDraw.Draw(ganz).rectangle(box, outline=(255, 0, 0), width=2)
        ganz.thumbnail((620, 360))
        self._ganz = ImageTk.PhotoImage(ganz)
        self.bild_lbl.configure(image=self._ganz)

        fertig = sum(1 for r in self.labels.values() if r["status"] == "ok")
        alle = len(self.labels)
        self.info.configure(text=f"Kennzeichen {self.i + 1} von {len(self.eintraege)}   |   "
                                 f"erfasst: {alle} (davon lesbar: {fertig})   |   "
                                 f"Boxhoehe {e['box_hoehe_px']} px   |   {e['split']}")
        self.vorschlag_lbl.configure(text=f"Vorschlag OCR: {e['vorschlag'] or '(leer)'}")
        alt = self.labels.get(e["ausschnitt"])
        self.setze_eingabe(alt["text"] if alt else gliedern(e["vorschlag"]))
        self.meldung.configure(text=f"bereits erfasst: {alt['status']}" if alt else "", fg="#555")

    def gehe(self, schritt):
        self.i = max(0, min(len(self.eintraege) - 1, self.i + schritt))
        self.zeige()

    def speichern(self, status):
        e = self.akt
        text = self.eingabe.get().strip().upper()
        text = re.sub(r"\s+", " ", text)
        if status == "ok" and "-" not in text:
            text = gliedern(text)  # ohne Trennzeichen getippt -> selbst gliedern
        if status == "ok":
            if not MUSTER.match(text):
                self.meldung.configure(fg="#b00020",
                    text="Format: LIP-JL 919  (Ortskuerzel-Buchstaben Zahl). Sonst F2/F3.")
                return
            norm = re.sub(r"[^A-Z0-9ÄÖÜ]", "", text)
            doppelt = [r["ausschnitt"] for r in self.labels.values()
                       if r["normalisiert"] == norm and r["ausschnitt"] != e["ausschnitt"]]
            if doppelt and self._doppelt_ok != (e["ausschnitt"], norm):
                self._doppelt_ok = (e["ausschnitt"], norm)
                self.meldung.configure(fg="#b00020",
                    text=f"Diese Nummer gibt es schon ({', '.join(doppelt[:3])}). "
                         f"Gleiches Auto? Nochmal Enter zum Speichern.")
                return
        elif status == "rahmen_falsch":
            text = text if "-" in text else gliedern(text)
            text = text if MUSTER.match(text) else ""
            norm = re.sub(r"[^A-Z0-9ÄÖÜ]", "", text)
        else:
            norm = ""
            text = "" if status == "kein_dt_einzeilig" else text
        self.labels[e["ausschnitt"]] = {
            "ausschnitt": e["ausschnitt"], "split": e["split"], "bild": e["bild"], "box": e["box"],
            "box_hoehe_px": e["box_hoehe_px"], "vorschlag": e["vorschlag"], "text": text,
            "normalisiert": norm, "status": status,
            "zeit": datetime.datetime.now().isoformat(timespec="seconds")}
        self.schreibe()
        if self.i < len(self.eintraege) - 1:
            self.i += 1
        self.zeige()

    def schreibe(self):
        # Reihenfolge = Bearbeitungsreihenfolge (Zufallsstichprobe)
        reihenfolge = {e["ausschnitt"]: k for k, e in enumerate(self.eintraege)}
        zeilen = sorted(self.labels.values(), key=lambda r: reihenfolge.get(r["ausschnitt"], 0))
        tmp = AUSGABE.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FELDER)
            w.writeheader()
            w.writerows(zeilen)
        tmp.replace(AUSGABE)


if __name__ == "__main__":
    root = tk.Tk()
    Tool(root)
    root.mainloop()
