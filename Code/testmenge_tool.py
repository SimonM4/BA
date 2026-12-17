#!/usr/bin/env python3
"""
testmenge_tool.py  --  Eigene Fotos fuer die Testmenge beschriften (OHNE Vorschlaege)

===========================================================================
WOZU?
===========================================================================
Die Testmenge des Hauptversuchs besteht aus eigenen, hochaufloesenden,
moeglichst frontalen Fotos deutscher Pkw-Kennzeichen. Fuer jedes Foto werden
die vier Eckpunkte des Schildes und die tatsaechliche Kennzeichennummer von
Hand erfasst. Es gibt bewusst KEINE Vorschlaege eines OCR-Modells, damit die
Labels unabhaengig von der gemessenen Pipeline sind.

Die Eckpunkte braucht versuch_simulation.py fuer die Perspektive (TF2) und
fuer die Kennzeichenhoehe (mittlere Laenge der linken und rechten Kante).

===========================================================================
BEDIENUNG
===========================================================================
Fotos nach  C:\\BA\\Daten\\testmenge\\fotos\\  legen (jpg/png, beliebige Groesse).
Start:  python Code\\testmenge_tool.py   (oder Start\\17_testmenge_beschriften.bat)

1. Linkes Bild (Uebersicht): mit gedrueckter Maustaste ein Rechteck um das
   Kennzeichen ziehen. Rechts erscheint der Bereich vergroessert.
2. Rechtes Bild (Lupe): die vier Ecken des SCHILDES (Aussenkante des
   schwarzen Randes) anklicken, Reihenfolge: links oben, rechts oben,
   rechts unten, links unten.
3. Nummer eintippen (z. B. DA-SM 123 oder DASM123) und Enter.

Tasten:  Enter = speichern und weiter   F2 = unleserlich   F3 = kein dt.
einzeiliges Pkw-Kennzeichen (E/H, Kurzzeit, zweizeilig, ...)   Entf = Ecken
zuruecksetzen   Bild auf/ab = vorheriges/naechstes Foto
Ein Foto = ein Kennzeichen. Bei zwei Kennzeichen im Bild das Foto kopieren.

Ausgabe: Daten\\testmenge\\testmenge.csv (nach jedem Foto gespeichert).
Benoetigt: Python mit Tkinter und Pillow.
"""

import csv
import datetime
import re
import sys
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps, ImageTk

BASIS = Path(__file__).resolve().parents[1]
ORDNER = BASIS / "Daten" / "testmenge"
FOTOS = ORDNER / "fotos"
AUSGABE = ORDNER / "testmenge.csv"
FELDER = ["bild", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4", "text", "normalisiert", "status",
          "breite", "hoehe", "kz_hoehe_px", "zeit"]
MUSTER = re.compile(r"^([A-ZÄÖÜ]{1,3})-([A-Z]{1,2}) ([1-9][0-9]{0,3})$")
UEBERSICHT, LUPE = (760, 620), (760, 620)


def gliedern(t):
    """'DASM123' -> 'DA-SM 123' (Vorschlag fuer die Gliederung, Bindestrich gewinnt)."""
    t = re.sub(r"\s+", " ", t.strip().upper())
    if "-" in t:
        return t
    roh = re.sub(r"[^A-Z0-9ÄÖÜ]", "", t)
    m = re.match(r"^([A-ZÄÖÜ]{2,5})([1-9][0-9]{0,3})$", roh)
    if not m:
        return t
    b, z = m.groups()
    n = 2 if len(b) >= 4 else 1          # einfache Annahme, Bindestrich mittippen fuer Genauigkeit
    return f"{b[:len(b) - n]}-{b[len(b) - n:]} {z}"


class Tool:
    def __init__(self, root):
        ORDNER.mkdir(parents=True, exist_ok=True)
        FOTOS.mkdir(parents=True, exist_ok=True)
        self.fotos = sorted(p for p in FOTOS.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not self.fotos:
            sys.exit(f"Keine Fotos in {FOTOS}")
        self.labels = {}
        if AUSGABE.exists():
            self.labels = {r["bild"]: r for r in csv.DictReader(open(AUSGABE, encoding="utf-8"))}
        self.i = next((k for k, p in enumerate(self.fotos) if self.rel(p) not in self.labels), 0)
        self.root = root
        root.title("Testmenge beschriften (eigene Fotos)")
        oben = tk.Frame(root); oben.pack(fill="x")
        self.info = tk.Label(oben, font=("Segoe UI", 11), anchor="w"); self.info.pack(fill="x", padx=10, pady=4)
        mitte = tk.Frame(root); mitte.pack()
        self.c1 = tk.Canvas(mitte, width=UEBERSICHT[0], height=UEBERSICHT[1], bg="#222", cursor="crosshair")
        self.c2 = tk.Canvas(mitte, width=LUPE[0], height=LUPE[1], bg="#222", cursor="tcross")
        self.c1.pack(side="left", padx=4); self.c2.pack(side="left", padx=4)
        unten = tk.Frame(root); unten.pack(fill="x")
        self.eingabe = tk.Entry(unten, font=("Consolas", 24), width=16, justify="center")
        self.eingabe.pack(pady=6)
        self.meldung = tk.Label(unten, font=("Segoe UI", 11), fg="#b00020"); self.meldung.pack()
        tk.Label(unten, fg="#555", font=("Segoe UI", 10),
                 text="Links Rechteck ziehen -> rechts 4 Ecken klicken (lo, ro, ru, lu) -> Nummer -> Enter   |   "
                      "F2 unleserlich   F3 kein dt. einzeilig   Entf Ecken neu   Bild auf/ab").pack(pady=4)
        self.c1.bind("<ButtonPress-1>", self.start_rahmen)
        self.c1.bind("<B1-Motion>", self.zieh_rahmen)
        self.c1.bind("<ButtonRelease-1>", self.ende_rahmen)
        self.c2.bind("<Button-1>", self.ecke)
        root.bind("<Return>", lambda e: self.speichern("ok"))
        root.bind("<F2>", lambda e: self.speichern("unleserlich"))
        root.bind("<F3>", lambda e: self.speichern("kein_dt_einzeilig"))
        root.bind("<Delete>", lambda e: self.ecken_neu())
        root.bind("<Prior>", lambda e: self.gehe(-1))
        root.bind("<Next>", lambda e: self.gehe(1))
        self.zeige()

    def rel(self, p):
        return p.relative_to(ORDNER).as_posix()

    # ------------------------------------------------------------------ Anzeige
    def zeige(self):
        p = self.fotos[self.i]
        self.img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        W, H = self.img.size
        self.s1 = min(UEBERSICHT[0] / W, UEBERSICHT[1] / H)
        self._t1 = ImageTk.PhotoImage(self.img.resize((int(W * self.s1), int(H * self.s1)), Image.LANCZOS))
        self.c1.delete("all"); self.c1.create_image(0, 0, anchor="nw", image=self._t1)
        self.c2.delete("all")
        self.region, self.ecken, self.rahmen_id = None, [], None
        alt = self.labels.get(self.rel(p))
        self.eingabe.delete(0, "end")
        if alt:
            self.eingabe.insert(0, alt["text"])
            if alt["x1"]:
                self.ecken = [(float(alt[f"x{k}"]), float(alt[f"y{k}"])) for k in range(1, 5)]
                xs, ys = [e[0] for e in self.ecken], [e[1] for e in self.ecken]
                w, h = max(xs) - min(xs), max(ys) - min(ys)
                self.setze_region(min(xs) - w * .4, min(ys) - h * 1.2, max(xs) + w * .4, max(ys) + h * 1.2)
        fertig = sum(r["status"] == "ok" for r in self.labels.values())
        self.info.configure(text=f"Foto {self.i + 1}/{len(self.fotos)}: {p.name}  ({W}x{H})   |   "
                                 f"erfasst {len(self.labels)}, davon lesbar {fertig}"
                                 + (f"   |   bereits: {alt['status']}" if alt else ""))
        self.meldung.configure(text="")
        self.eingabe.focus_set()

    def start_rahmen(self, e):
        self.r0 = (e.x, e.y)

    def zieh_rahmen(self, e):
        if self.rahmen_id:
            self.c1.delete(self.rahmen_id)
        self.rahmen_id = self.c1.create_rectangle(*self.r0, e.x, e.y, outline="red", width=2)

    def ende_rahmen(self, e):
        x0, x1 = sorted((self.r0[0], e.x)); y0, y1 = sorted((self.r0[1], e.y))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        self.ecken = []
        self.setze_region(x0 / self.s1, y0 / self.s1, x1 / self.s1, y1 / self.s1)

    def setze_region(self, x0, y0, x1, y1):
        W, H = self.img.size
        self.region = (max(0, x0), max(0, y0), min(W, x1), min(H, y1))
        self.male_lupe()

    def male_lupe(self):
        x0, y0, x1, y1 = self.region
        teil = self.img.crop((int(x0), int(y0), int(x1), int(y1)))
        self.s2 = min(LUPE[0] / teil.width, LUPE[1] / teil.height)
        teil = teil.resize((max(1, int(teil.width * self.s2)), max(1, int(teil.height * self.s2))), Image.LANCZOS)
        d = ImageDraw.Draw(teil)
        pts = [((x - int(x0)) * self.s2, (y - int(y0)) * self.s2) for x, y in self.ecken]
        for k, q in enumerate(pts):
            d.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], outline=(255, 0, 0), width=2)
            d.text((q[0] + 6, q[1] - 14), "lo ro ru lu".split()[k], fill=(255, 0, 0))
        if len(pts) == 4:
            d.line(pts + [pts[0]], fill=(0, 255, 0), width=2)
        self._t2 = ImageTk.PhotoImage(teil)
        self.c2.delete("all"); self.c2.create_image(0, 0, anchor="nw", image=self._t2)

    def ecke(self, e):
        if not self.region or len(self.ecken) >= 4:
            return
        x0, y0 = int(self.region[0]), int(self.region[1])
        self.ecken.append((x0 + e.x / self.s2, y0 + e.y / self.s2))
        self.male_lupe()
        self.eingabe.focus_set()

    def ecken_neu(self):
        self.ecken = []
        if self.region:
            self.male_lupe()

    def gehe(self, schritt):
        self.i = max(0, min(len(self.fotos) - 1, self.i + schritt))
        self.zeige()

    # ------------------------------------------------------------------ Speichern
    def speichern(self, status):
        p = self.fotos[self.i]
        text = gliedern(self.eingabe.get())
        if status == "ok":
            if len(self.ecken) != 4:
                self.meldung.configure(text="Bitte erst die 4 Ecken anklicken (lo, ro, ru, lu).")
                return
            if not MUSTER.match(text):
                self.meldung.configure(text="Format: DA-SM 123 (Bindestrich nach dem Ortskuerzel). Sonst F2/F3.")
                return
        e = self.ecken if len(self.ecken) == 4 else [("", "")] * 4
        kz_h = ""
        if len(self.ecken) == 4:
            import math
            l = math.dist(self.ecken[0], self.ecken[3]); r = math.dist(self.ecken[1], self.ecken[2])
            kz_h = round((l + r) / 2, 1)
        zeile = {"bild": self.rel(p), "text": text if status == "ok" else "",
                 "normalisiert": re.sub(r"[^A-Z0-9ÄÖÜ]", "", text) if status == "ok" else "",
                 "status": status, "breite": self.img.width, "hoehe": self.img.height, "kz_hoehe_px": kz_h,
                 "zeit": datetime.datetime.now().isoformat(timespec="seconds")}
        for k in range(4):
            zeile[f"x{k + 1}"] = round(e[k][0], 1) if e[k][0] != "" else ""
            zeile[f"y{k + 1}"] = round(e[k][1], 1) if e[k][1] != "" else ""
        self.labels[zeile["bild"]] = zeile
        tmp = AUSGABE.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FELDER)
            w.writeheader()
            w.writerows(sorted(self.labels.values(), key=lambda r: r["bild"]))
        tmp.replace(AUSGABE)
        if self.i < len(self.fotos) - 1:
            self.i += 1
        self.zeige()


if __name__ == "__main__":
    root = tk.Tk()
    Tool(root)
    root.mainloop()
