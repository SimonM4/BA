#!/usr/bin/env python3
"""
synth_plates.py  --  Synthetische deutsche Pkw-Kennzeichen für Stufe 3

===========================================================================
METHODE UND BEZUG ZUR FORSCHUNGSFRAGE
===========================================================================
Für das segmentierungsfreie Lesen mit CRNN und CTC wird der gesamte Text
eines einzeiligen Schildes als Zielsequenz verwendet. Ein gemeinsamer
Zufallszug legt Ortskürzel, Buchstabengruppe und Zahl für Bild und Label
fest. Der Generator setzt die Zeichen mit 75 mm Versalhöhe auf eine
520 x 110 mm große Vorlage mit Euro-Feld, Rand und stilisierten Plaketten.
Das Raster löst 0,5 mm auf. Die Abstände zwischen sichtbaren Zeichen
betragen innerhalb einer Gruppe 8 mm, vor der Zahl 24 mm und zwischen
den Buchstabengruppen 63,5 oder 64 mm. Der gesamte Block ist zentriert.
Reicht die Breite für Mittelschrift nicht aus, werden die Gruppen in
Engschrift gesetzt. Ohne separate Engschriftdatei werden deren Breiten
mit der Hauptschrift angenähert. Die FE-Schrift wird über --font oder
als einzige TTF/OTF in Daten/Schrift gewählt. Die Auswahl der Kürzel und
Zahlen bildet keine empirische Häufigkeitsverteilung im Straßenverkehr ab.

Stufe 3: Ein Lochkameramodell projiziert die vier Ecken des Schildes nach
Drehung um die vertikale und anschließender Neigung um die horizontale
Kameraachse. Die daraus
bestimmte Homographie überträgt das Schriftbild auf eine simulierte
Lackfläche. Als Kennzeichenhöhe gilt die vertikale Spannweite der vier
projizierten Ecken VOR der Störung der Detektorbox. Die Skalierung auf
diese Höhe ermöglicht es, Blickwinkel und Auflösung unabhängig vorzugeben.
Sie entspricht folglich keiner Kamerafahrt mit festem Objektabstand.
Nach der Flächenmittelung folgen Gauß- und Bewegungsunschärfe, Rauschen
und Farbabweichungen in der Zielauflösung. Die achsenparallele Hüllbox
wird in Lage und Größe variiert. Der gespeicherte Ausschnitt bleibt
perspektivisch verzerrt, wie bei der Übergabe von Stufe 2 an Stufe 3.
Das Label beschreibt auch bei schlechter Lesbarkeit den ursprünglichen
Text. Die Parameter sind Simulationsgrößen, keine Messwerte realer Kameras.

Training und Validierung enthalten disjunkte normalisierte Texte.
Wiederholte Sequenzen werden bei der Erzeugung verworfen. Ein synthetischer
Testsplit entfällt, da die abschließende Prüfung an realen Bildern erfolgt.
Die Pfade in labels.csv sind relativ zum Ausgabeordner (train/ bzw. val/).

Beispiele (vom Projektordner aus, jeweils mit neuem Zielordner):
  python Code/synth_plates.py --n 48 --out Tests/synth_vorschau --preview
  python Code/synth_plates.py --n 200000 --font FE.ttf --out synth3
  python Code/synth_plates.py --help

Für eine feste Versuchsbedingung beide Grenzen gleich setzen, z.B.
--height 18 18 --pitch 45 45 --yaw 0 0 --sigma 1 1 --motion 0 0.
"""

import argparse
import csv
import math
import multiprocessing as mp
import os
import random
import string
import sys
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PX = 2  # Pixel pro Millimeter
W, H = 520 * PX, 110 * PX
BORDER, EURO = 9, 90  # 4,5 mm Rand und 45 mm Euro-Feld in Rasterpixeln
ALPHABET = string.ascii_uppercase + string.digits

# Offline-Auswahl aus https://github.com/offene-daten/kennzeichen (de.yaml,
# CC0 1.0). Ohne Umlaute und Behördenkürzel, einschließlich Altkennzeichen.
# Keine Aussage darüber, ob eine konkrete Kombination heute zuteilbar ist.
CODES = """
A AA AB ABG ABI AC AE AH AIB AIC AK ALF ALZ AM AN ANA ANG ANK AP APD ARN ART AS ASL
ASZ AT AU AUR AW AZ AZE B BA BAD BAR BB BBG BC BCH BE BED BER BF BGD BGL BH BI BID
BIN BIR BIT BIW BK BKS BL BLB BLK BM BN BNA BO BOH BOR BOT BRA BRB BRG BRK BRL BRV
BS BT BTF BUL BZ C CA CAS CB CE CHA CLP CLZ CO COC COE CR CUX CW D DA DAH DAN DAU
DBR DD DE DEG DEL DGF DH DI DIL DIN DIZ DKB DL DLG DM DN DO DON DU DUD DW DZ E EA EB
EBE EBN EBS ECK ED EE EF EG EH EI EIC EIL EIN EIS EL EM EMD EMS EN ER ERB ERH ERK
ERZ ES ESB ESW EU EW F FB FD FDB FDS FEU FF FFB FG FI FKB FL FN FO FOR FR FRG FRI
FRW FS FT FTL FZ G GA GAN GAP GC GD GDB GE GEL GEO GER GF GG GHA GHC GI GK GL GLA GM
GMN GN GNT GOA GOH GP GR GRA GRH GRI GRM GRZ GS GT GTH GUB GUN GV GVM GW GZ H HA HAB
HAL HAM HAS HB HBN HBS HC HCH HD HDH HDL HE HEB HEF HEI HER HET HF HG HGN HGW HH HHM
HI HIG HIP HK HL HM HN HO HOG HOH HOL HOM HOR HOT HP HR HRO HS HSK HST HU HV HVL HWI
HX HY HZ IGB IK IL ILL IN IZ J JE JL K KA KB KC KE KEH KEL KEM KF KG KH KI KIB KK KL
KLE KLZ KM KN KO KR KRU KS KT KU KUS KW KY KYF L LA LAN LAU LB LBS LBZ LC LD LDK LDS
LEO LER LEV LF LG LH LI LIB LIF LIP LL LM LN LOS LP LR LRO LSZ LU LUP LWL M MA MAB
MAI MAK MAL MB MC MD ME MED MEG MEI MEK MER MET MG MGH MGN MH MHL MI MIL MK MKK ML
MM MN MO MOD MOL MON MOS MQ MR MS MSE MSH MSP MST MTK MTL MW MY MYK MZ MZG N NAB NAI
NAU NB ND NDH NE NEA NEB NEC NEN NES NEW NF NH NI NK NM NMB NMS NOH NOL NOM NOR NP
NR NT NU NVP NW NWM NY NZ OA OAL OB OBG OC OCH OD OE OF OG OH OHA OHV OHZ OK OL OP
OPR OS OSL OTW OVI OVL OVP OZ P PA PAF PAN PAR PB PCH PE PEG PF PI PIR PL PM PN PR
PS PW PZ QFT QLB R RA RC RD RDG RE REG REH REI RG RH RI RID RIE RL RM RN RO ROD ROF
ROK ROL ROS ROT ROW RP RS RSL RT RU RV RW RY RZ S SAB SAD SAN SAW SB SBG SBK SC SCZ
SDH SDL SDT SE SEB SEE SEF SEL SFA SFB SFT SG SGH SHA SHG SHK SHL SI SIG SIM SK SL
SLE SLF SLK SLN SLS SLZ SM SN SO SOB SOG SOK SON SP SPB SPN SR SRB SRO ST STA STB
STD STE STL SU SUL SW SWA SZ SZB TBB TDO TE TET TF TG TIR TO TP TR TS TUT UE UEM UER
UFF UH UL UM UN USI V VAI VB VEC VER VG VIB VIE VK VOH VR VS W WA WAF WAK WAN WAT WB
WBS WDA WE WEL WEN WER WES WF WHV WI WIL WIS WIT WIZ WK WL WLG WM WMS WN WND WO WOB
WOH WOL WOR WOS WR WRN WS WSF WST WSW WT WTM WUG WUN WUR WW WZ WZL Z ZE ZEL ZI ZIG
ZP ZR ZW
ZZ
""".split()


def draw_text(rng):
    """§ 9 FZV, Anlage 1 Nr. 1/2 und Anlage 4 Abschnitt 1 (acht Stellen).
    https://www.gesetze-im-internet.de/fzv_2023/anlage_4.html
    Bindestrich und Leerzeichen dienen nur der Darstellung in der CSV.
    """
    district = rng.choice(CODES)
    while True:
        letters = "".join(rng.choices(string.ascii_uppercase, k=rng.randint(1, 2)))
        # Häufig gesperrte Kombinationen auslassen. Regionale Vergaberegeln
        # und alle denkbaren anstößigen Kombinationen sind nicht modelliert.
        if letters not in {"HJ", "KZ", "NS", "SA", "SS"} and district + letters not in {
            "AH", "HH", "HJ", "KZ", "NS", "SA", "SS", "NPD", "NSU", "IS"
        }:
            break
    limit = min(4, 8 - len(district) - len(letters))
    # Kurze Nummern wären bei einer Gleichverteilung über 1..9999 selten.
    digits = rng.choices(range(1, limit + 1), weights=[1, 2, 4, 4][:limit])[0]
    return district, letters, str(rng.randint(10 ** (digits - 1), 10 ** digits - 1))


# ===========================================================================
# 1. Vorlage und Zeichenvorrat einmal je Prozess aufbauen
# ===========================================================================
FONT_DIR = Path(__file__).resolve().parents[1] / "Daten" / "Schrift"


def choose_font(path):
    if path is None and FONT_DIR.is_dir():
        candidates = [p for p in FONT_DIR.iterdir()
                      if p.is_file() and p.suffix.lower() in {".ttf", ".otf"}]
        if len(candidates) == 1:
            path = candidates[0]
            print(f"Automatisch gewählte Schrift: {path}")
        elif candidates:
            print(f"WARNUNG: Mehrere Schriften in {FONT_DIR}. Bitte --font angeben.",
                  file=sys.stderr)
    if path:
        try:
            ImageFont.truetype(str(path), 100)
            return str(path)
        except OSError:
            print(f"WARNUNG: Schrift nicht lesbar: {path}", file=sys.stderr)
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(name, 100)
        except OSError:
            continue
        print(f"WARNUNG: KEINE FE-SCHRIFT! Ersatzschrift {font.getname()} "
              f"({font.path}). Für FE-Mittelschrift --font angeben.", file=sys.stderr)
        return font.path
    raise ValueError("Keine Ersatzschrift gefunden. Bitte --font angeben.")


def glyphs(path, narrow=False):
    """Nur die sichtbare Tinte messen, damit die Oberkante nicht von
    unsichtbaren Rändern in der TTF-Datei abhängt. Die FE-Ziffer 1 hat
    einen breiten Fuß. Nur beim I die geringere Tintenbreite erhalten.
    """
    font = ImageFont.truetype(str(path), 160)
    result = {}
    seen = {}
    for char in ALPHABET:
        left, top, right, bottom = font.getbbox(char)
        mask = Image.new("L", (right - left, bottom - top))
        ImageDraw.Draw(mask).text((-left, -top), char, font=font, fill=255)
        if not mask.getbbox():
            raise ValueError(f"{path}: Zeichen {char} fehlt.")
        ink = np.asarray(mask.crop(mask.getbbox()))
        key = ink.shape, ink.tobytes()
        if key in seen:
            raise ValueError(f"{path}: {char} und {seen[key]} sind identisch. Schrift prüfen.")
        seen[key] = char
        width = (40.5 if narrow else 47.5) if char.isalpha() else (38.5 if narrow else 44.5)
        if char == "I":
            width = min(width, 75 * ink.shape[1] / ink.shape[0])
        result[char] = cv2.resize(ink, (round(width * PX), 75 * PX), interpolation=cv2.INTER_AREA)
    return result


def blank_plate():
    plate = np.full((H, W, 3), 239, np.uint8)
    plate[:BORDER] = plate[-BORDER:] = 18
    plate[:, :BORDER] = plate[:, -BORDER:] = 18
    plate[BORDER:-BORDER, BORDER:BORDER + EURO] = (160, 55, 9)
    for i in range(12):
        angle = i * math.pi / 6
        center = np.array([54 + 30 * math.cos(angle), 73 + 30 * math.sin(angle)])
        theta = np.arange(10) * math.pi / 5 - math.pi / 2
        star = np.stack((np.cos(theta), np.sin(theta)), axis=1)
        points = center + star * np.tile([5, 2], 5)[:, None]
        cv2.fillPoly(plate, [np.rint(points).astype(np.int32)], (0, 221, 255), cv2.LINE_AA)
    cv2.putText(plate, "D", (35, 174), cv2.FONT_HERSHEY_SIMPLEX, 1.68, (255,) * 3, 5, cv2.LINE_AA)
    return plate


def initialize(args):
    # Unter Windows startet spawn für jeden Prozess einen neuen Interpreter.
    # Keine Bilder zwischen Prozessen kopieren und keine weiteren OpenCV-
    # Threadpools pro CPU-Kern anlegen.
    global CFG, BASE, NORMAL, NARROW
    cv2.setNumThreads(1)
    CFG = args
    BASE = blank_plate()
    NORMAL = glyphs(args.font)
    NARROW = glyphs(args.font_narrow or args.font, True)


def layout(parts):
    """FZV Anlage 4, Abschnitt 2 Nr. 1, Maßzeichnung j01990_0110.jpg.
    Alle Lücken werden zwischen den Tintenrändern gemessen. 8 bis 10 mm
    innerhalb einer Gruppe, 24 bis 30 mm vor der Zahl, 63,5 bis 67,5 mm
    für die Plaketten. Die Außenabstände müssen gleich und >= 8 mm sein.
    """
    available = W - 2 * BORDER - EURO
    for masks in (NORMAL, NARROW):
        widths = [sum(masks[c].shape[1] for c in group) + (len(group) - 1) * 8 * PX
                  for group in parts]
        # Bei ungerader Pixelzahl die Plakettenlücke um 0,5 mm verkleinern.
        # Damit verbleibt beidseits exakt gleich viel freie Fläche.
        gap = 64 * PX - sum(widths) % 2
        margin = (available - sum(widths) - gap - 24 * PX) // 2
        if margin >= 8 * PX:
            left = BORDER + EURO + margin
            second = left + widths[0] + gap
            third = second + widths[1] + 24 * PX
            return masks, (left, second, third), second - gap // 2
    raise ValueError(f"Text passt auch in Engschrift nicht auf das Schild: {parts}")


def render_plate(parts, rng, *, clean=False):
    """Erzeugt nach initialize(args) ein BGR-Bild und vier Außenkantenpunkte
    (links oben beginnend im Uhrzeigersinn, Pixelmitten bei ganzen Zahlen).
    Beispiel: render_plate(("LIP", "YE", "351"), random.Random(42)).
    Keine Kamerageometrie, kein Zuschnitt. Damit bleibt dieselbe Vorlage
    für das spätere Einsetzen in Fahrzeugbilder nutzbar.
    """
    masks, starts, stamp_x = layout(parts)
    plate = BASE.copy()
    top = BORDER + 13 * PX
    for group, x in zip(parts, starts):
        for char in group:
            ink = masks[char]
            h, w = ink.shape
            plate[top:top + h, x:x + w] = cv2.convertScaleAbs(ink, alpha=-.88, beta=239)[:, :, None]
            x += w + 8 * PX

    # Felder mit 35 und 45 mm Durchmesser, innerhalb des 101-mm-Innenraums.
    for y, radius, probability in [(66, 35, CFG.hu), (156, 45, CFG.stamp)]:
        if rng.random() >= probability:
            continue
        color = rng.choice([(80, 196, 246), (110, 184, 108), (220, 159, 93),
                            (173, 112, 194), (85, 143, 222), (161, 168, 177)])
        center = (stamp_x, y)
        cv2.circle(plate, center, radius, color, -1, cv2.LINE_AA)
        cv2.circle(plate, center, radius, (61,) * 3, 1, cv2.LINE_AA)
        cv2.circle(plate, center, radius - 5, (210,) * 3, 2, cv2.LINE_AA)
        for k in range(12):
            a = k * math.pi / 6
            p = (stamp_x + round((radius - 3) * math.sin(a)), y + round((radius - 3) * math.cos(a)))
            cv2.circle(plate, p, 1, (62,) * 3, -1)
        cv2.putText(plate, str(rng.randint(24, 32)) if y == 66 else "+",
                    (stamp_x - 16, y + 10), 0, .8, (45,) * 3, 2, cv2.LINE_AA)
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]]) - .5
    return (plate if clean else weather(plate, rng)), corners


def weather(plate, rng):
    """Alle Effekte vor der Abbildung wirken in Schildkoordinaten (mm)."""
    for _ in range(round(rng.random() * CFG.wear)):
        x, y = rng.randrange(W), rng.choice([4, H - 5])
        cv2.line(plate, (x, y), (x + rng.randint(2, 12) * PX, y), (170,) * 3, 4)
    for _ in range(round(rng.random() * CFG.dirt)):
        p = rng.randrange(W), rng.randrange(H)
        cv2.circle(plate, p, rng.choice([1, 1, 2, 3]) * PX, (107, 125, 137), -1, cv2.LINE_AA)
    # Ein breiter Lichtreflex hellt auch dunkle Striche auf.
    x = np.linspace(-1, 1, W, dtype=np.float32)
    glare = rng.uniform(0, CFG.glare) * np.exp(-18 * (x - rng.uniform(-1, 1)) ** 2)
    contrast = rng.uniform(*CFG.contrast)
    offset = 128 * (1 - contrast) + rng.uniform(*CFG.brightness)
    result = cv2.addWeighted(plate, contrast, plate, 0, offset)
    if CFG.glare:
        light = np.broadcast_to(glare[None, :, None], plate.shape)
        result = cv2.add(result, cv2.multiply(255 - result, light, dtype=cv2.CV_8U))
    if CFG.bend:
        # In der Mitte maximal, an beiden Enden null: die vier Eckpunkte
        # für die anschließende Homographie bleiben erhalten.
        shift = PX * rng.uniform(-CFG.bend, CFG.bend) * (1 - x ** 2)
        grid = np.arange(H, dtype=np.float32)[:, None] + shift
        result = cv2.remap(result, np.broadcast_to(np.arange(W, dtype=np.float32), grid.shape),
                           grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return result


# ===========================================================================
# 2. Abbildung, Hintergrund und Störungen auf dem Sensor
# ===========================================================================
def sample(rng, limits, distribution):
    low, high = limits
    if distribution == "log":
        return math.exp(rng.uniform(math.log(low), math.log(high)))
    if distribution == "low":
        return low + (high - low) * rng.random() ** 2
    return rng.uniform(low, high)


def project(corners, height, pitch, yaw, distance):
    """Projektion für Training und Versuch ohne Kameraroll.

    Erst um die senkrechte y-Achse drehen (yaw), dann um die waagerechte
    Kameraachse x neigen (pitch). So bleibt die x-Koordinate entlang jeder
    senkrechten Schildkante vor der Perspektivdivision konstant. Erst die
    unterschiedliche Tiefe lässt die Seiten im Bild zusammenlaufen.

    corners: vier Eckpunkte wie von render_plate in Rasterpixeln (PX/mm).
    Winkel in Grad, distance in mm bis zur Schildmitte, Blickrichtung +z.
    Rückgabe in derselben Eckreihenfolge, Ursprung an der linken oberen
    Ecke der Hüllbox. Ihre vertikale Spannweite beträgt height Bildpixel.
    Der gemeinsame Faktor der Brennweite kürzt sich dabei heraus.
    """
    corners = np.asarray(corners, dtype=np.float64)
    x, y = (corners - corners.mean(axis=0)).T / PX
    a, b = math.radians(pitch), math.radians(yaw)
    x_side = x * math.cos(b)
    z_side = -x * math.sin(b)
    y_cam = y * math.cos(a) - z_side * math.sin(a)
    depth = distance + y * math.sin(a) + z_side * math.cos(a)
    uv = np.column_stack((x_side / depth, y_cam / depth))
    uv -= uv.min(axis=0)
    return uv * (height / uv[:, 1].max())


def scene(plate, corners, quad, rng):
    """Lack mit Helligkeitsverlauf und Lichtkante bzw. dunkler Lamellengrill.
    Den Rand mitrendern, damit Unschärfe über die Schildgrenze hinaus wirkt.
    """
    width, height = quad.max(axis=0)
    pad = math.ceil(max(width, height) * (CFG.shift + CFG.scale / 2)
                    + 3 * CFG.sigma[1] + CFG.motion[1] / 2 + 3)
    w, h = math.ceil(width) + 2 * pad, round(height) + 2 * pad
    quad = quad + pad
    # In doppelter Zielauflösung projizieren. INTER_AREA integriert danach
    # jeweils vier Abtastwerte, auch entlang schräger Schildkanten.
    rows = np.linspace(0, 1, 2 * h, dtype=np.float32)[:, None]
    paint = rng.choice([(48, 47, 45), (155, 151, 148), (207, 211, 210),
                        (37, 37, 122), (103, 65, 38), (26, 26, 27)])
    light = .55 + .4 * rows + .45 * np.exp(-100 * (rows - rng.random()) ** 2)
    if rng.random() < .35:
        paint = (65, 62, 60)
        light = .25 + .65 * ((rows * rng.randint(4, 12)) % 1) ** 4
    background = np.repeat((light * paint).clip(0, 255).astype(np.uint8)[:, None, :],
                           2 * w, axis=1)
    matrix = cv2.getPerspectiveTransform(corners, (quad * 2 - .5).astype(np.float32))
    cv2.warpPerspective(plate, matrix, (2 * w, 2 * h), dst=background,
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return cv2.resize(background, (w, h), interpolation=cv2.INTER_AREA), quad


def degrade(image, rng, noise_rng):
    """Unschärfen in Pixeln des späteren Kamerabildes angeben.
    Bewegungsrichtung 0° = waagerecht, 90° = senkrecht. Für kurze Wege
    die Belichtung entlang einer Linie mit Subpixelpositionen integrieren.
    """
    sigma = sample(rng, CFG.sigma, CFG.blur_dist)
    length = sample(rng, CFG.motion, CFG.blur_dist)
    angle = rng.uniform(*CFG.direction)
    if sigma > 0:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    if length > 0:
        radius = math.ceil(length / 2)
        kernel = np.zeros((2 * radius + 1,) * 2, np.float32)
        t = np.linspace(-length / 2, length / 2, max(9, math.ceil(8 * length)))
        x = radius + t * math.cos(math.radians(angle))
        y = radius + t * math.sin(math.radians(angle))
        # Bilineare Gewichte vermeiden Sprünge bei kleinen Winkeländerungen.
        for i in (0, 1):
            for j in (0, 1):
                u, v = x.astype(int) + i, y.astype(int) + j
                weight = (1 - abs(x - u)) * (1 - abs(y - v))
                np.add.at(kernel, (v.clip(0, 2 * radius), u.clip(0, 2 * radius)), weight)
        image = cv2.filter2D(image, -1, kernel / kernel.sum())
    noise = rng.uniform(*CFG.noise)
    values = noise_rng.standard_normal(image.shape, dtype=np.float32) * noise
    values += image
    values += [rng.uniform(-CFG.color, CFG.color) for _ in range(3)]
    image = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    quality = ""
    if CFG.jpeg:
        quality = rng.randint(*CFG.quality)
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError("JPEG-Kodierung fehlgeschlagen")
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image, (sigma, length, angle, noise, quality)


def detector_crop(image, quad, rng):
    """Die relative Verschiebung bezieht sich je Achse auf die Boxgröße.
    Die Box darf auch etwas kleiner werden und den Rand anschneiden.
    """
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    size = hi - lo
    center = (hi + lo) / 2 + size * [rng.uniform(-CFG.shift, CFG.shift) for _ in range(2)]
    half = size / 2 * [1 + rng.uniform(-CFG.scale, CFG.scale) for _ in range(2)]
    x1, y1 = np.rint(center - half).astype(int)
    x2, y2 = np.maximum(np.rint(center + half).astype(int), [x1 + 1, y1 + 1])
    return image[y1:y2, x1:x2]


# ===========================================================================
# 3. Datensatz und Sichtkontrolle
# ===========================================================================
FIELDS = ("filename", "text", "normalized", "height_px", "pitch_deg", "yaw_deg",
          "sigma_px", "motion_px", "motion_deg", "noise_std", "jpeg_quality",
          "crop_width_px", "crop_height_px")


def jobs(args):
    # Die Texte entstehen im Hauptprozess. Auch bei anderer Prozesszahl
    # sind Auswahl, Reihenfolge und Split damit identisch.
    rng = random.Random(args.seed)
    used = set()
    n_val = round(args.val_anteil * args.n)
    if args.val_anteil and args.n > 1:
        n_val = max(1, min(args.n - 1, n_val))
    for index in range(args.n):
        while True:
            parts = draw_text(rng)
            key = "".join(parts)
            if key not in used:
                used.add(key)
                break
        yield index, "val" if index < n_val else "train", parts


def generate(job):
    index, split, parts = job
    seed = (CFG.seed << 32) + index
    rng = random.Random(seed)
    plate, corners = render_plate(parts, rng)
    height = round(sample(rng, CFG.height, CFG.height_dist))
    pitch = sample(rng, CFG.pitch, CFG.pitch_dist)
    yaw = rng.uniform(*CFG.yaw)
    quad = project(corners, height, pitch, yaw, CFG.distance)
    image, quad = scene(plate, corners, quad, rng)
    image, params = degrade(image, rng, np.random.default_rng(seed))
    crop = detector_crop(image, quad, rng)
    filename = f"{split}/{index:07d}.png"
    # PNG auch bei --jpeg, damit keine zweite verlustbehaftete Kodierung
    # hinzukommt. tofile unterstützt auch Windows-Pfade mit Umlauten.
    ok, buf = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(filename)
    buf.tofile(CFG.out / filename)
    text = f"{parts[0]}-{parts[1]} {parts[2]}"
    row = (filename, text, "".join(parts), height, pitch, yaw, *params,
           crop.shape[1], crop.shape[0])
    return [round(v, 5) if isinstance(v, float) else v for v in row]


def preview(args):
    """Direkt aus CSV und gespeicherten PNGs lesen. Daneben die saubere
    Vorlage aus dem gleichen Zufallszug zeigen, auch für unlesbare Fälle.
    """
    with (args.out / "labels.csv").open(encoding="utf-8", newline="") as file:
        rows = list(islice(csv.DictReader(file), 48))
    grid = np.full((math.ceil(len(rows) / 4) * 148, 4 * 356, 3), 244, np.uint8)
    for i, row in enumerate(rows):
        y, x = divmod(i, 4)
        tile = grid[y * 148:(y + 1) * 148, x * 356:(x + 1) * 356]
        parts = row["text"].replace("-", " ").split()
        if "".join(parts) != row["normalized"]:
            raise ValueError(row)
        clean, _ = render_plate(parts, random.Random((args.seed << 32) + i), clean=True)
        crop = cv2.imdecode(np.fromfile(args.out / row["filename"], np.uint8), 1)
        title = f"{i:02}  {row['text']}    {row['height_px']} px   {float(row['pitch_deg']):.1f} deg"
        cv2.putText(tile, title, (12, 19), 0, .51, (62, 45, 28), 1, cv2.LINE_AA)
        for img, cy, limit in [(clean, 50, 240), (crop, 111, 330)]:
            h, w = img.shape[:2]
            factor = min(limit / w, 62 / h)
            a, b = round(w * factor), round(h * factor)
            left, top = (356 - a) // 2, cy - b // 2
            tile[top:top + b, left:left + a] = cv2.resize(
                img, (a, b), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        tile[-1] = 192
    cv2.imencode(".png", grid)[1].tofile(args.out / "uebersicht.png")


# ===========================================================================
# 4. Kommandozeile
# ===========================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="Synthetische Kennzeichenausschnitte für CRNN/CTC",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="Neuer oder leerer Ausgabeordner")
    ap.add_argument("--n", type=int, default=1000, help="Gesamtzahl inklusive Validierung")
    ap.add_argument("--seed", type=int, default=42, help="Nichtnegativer Startwert")
    ap.add_argument("--val-anteil", type=float, default=.1, help="Anteil Validierung, 0 bis unter 1")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="Prozesse")
    ap.add_argument("--font", type=Path, help="FE-Mittelschrift (TTF/OTF)")
    ap.add_argument("--font-narrow", type=Path, help="FE-Engschrift bei Platzmangel")
    ap.add_argument("--preview", action="store_true", help="Raster der ersten 48 Beispiele")
    ap.add_argument("--jpeg", action="store_true", help="JPEG vor dem Zuschnitt simulieren")
    ap.add_argument("--height-dist", choices=("uniform", "log", "low"), default="uniform",
                    help="Höhenverteilung, log = logarithmisch gleichverteilt, low = mehr kleine Werte")
    ap.add_argument("--pitch-dist", choices=("uniform", "low"), default="uniform",
                    help="Neigung, low bevorzugt kleine Winkel")
    ap.add_argument("--blur-dist", choices=("uniform", "low"), default="low",
                    help="Sigma und Bewegungslänge, low quadriert die gleichverteilte Zufallszahl")

    # Gleiche Grenzen schalten die Variation der jeweiligen Größe ab.
    ranges = [
        ("height", (6, 60), 1, 512, "Höhe der projizierten Box in px"),
        ("pitch", (0, 70), 0, 80, "Neigung in Grad"),
        ("yaw", (-10, 10), -60, 60, "Seitliche Drehung in Grad"),
        ("sigma", (0, 1.3), 0, 50, "Gauß-Sigma in px"),
        ("motion", (0, 4), 0, 100, "Bewegungsweg in px"),
        ("direction", (0, 180), -360, 360, "Bewegungsrichtung in Grad"),
        ("noise", (0, 7), 0, 255, "Standardabweichung des Sensorrauschens"),
        ("quality", (65, 95), 1, 100, "JPEG-Qualität bei --jpeg"),
        ("brightness", (-32, 12), -255, 255, "Helligkeitsänderung in Graustufen"),
        ("contrast", (.8, 1.08), 0, 4, "Kontrastfaktor um Mittelgrau"),
    ]
    for name, default, _, _, help_text in ranges:
        ap.add_argument("--" + name, nargs=2, metavar=("MIN", "MAX"), default=default,
                        type=int if name in ("height", "quality") else float, help=help_text)
    strengths = [
        ("hu", .55, 1, "Wahrscheinlichkeit HU-Plakette"),
        ("stamp", .95, 1, "Wahrscheinlichkeit Stempelplakette"),
        ("dirt", 22, 10000, "Maximale Anzahl Schmutzpunkte"),
        ("wear", 9, 1000, "Maximale Zahl der Randabriebe"),
        ("bend", 1.6, 15, "Maximale Wölbung in mm"),
        ("glare", .22, 1, "Maximaler Weißanteil im Reflex"),
        ("color", 7, 255, "Maximaler Versatz je Farbkanal"),
        ("shift", .025, .25, "Maximale Verschiebung relativ zur Box je Achse"),
        ("scale", .06, .5, "Maximale relative Größenänderung je Achse"),
    ]
    for name, default, _, help_text in strengths:
        ap.add_argument("--" + name, type=float, default=default, help=help_text)
    ap.add_argument("--distance", type=float, default=2200, help="Projektionsabstand in mm (> 320)")
    args = ap.parse_args()
    for name, _, low, high, _ in ranges:
        a, b = getattr(args, name)
        if not low <= a <= b <= high:
            ap.error(f"--{name}: Grenzen aufsteigend innerhalb [{low}, {high}] wählen")
    for name, _, high, _ in strengths:
        if not 0 <= getattr(args, name) <= high:
            ap.error(f"--{name}: Wert zwischen 0 und {high} wählen")
    if args.n < 1 or args.workers < 1 or args.seed < 0 or not 0 <= args.val_anteil < 1:
        ap.error("n und workers positiv, seed >= 0 und 0 <= val-anteil < 1 erforderlich")
    if not math.isfinite(args.distance) or args.distance <= 320:
        ap.error("Projektionsabstand muss endlich und größer als 320 mm sein")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error("Ziel ist nicht leer. Bitte neuen Ausgabeordner wählen.")
    return args


def main():
    args = parse_args()
    args.font = choose_font(args.font)
    if not args.font_narrow:
        print("WARNUNG: Engschrift wird bei Platzmangel nur durch Anpassung der "
              "Zeichenbreiten angenähert. Für echte Engschrift --font-narrow angeben.", file=sys.stderr)
    initialize(args)  # Schriftfehler vor dem Start des Prozesspools erkennen
    for split in ("train", "val"):
        (args.out / split).mkdir(parents=True, exist_ok=True)
    with (args.out / "labels.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        if args.workers == 1:
            writer.writerows(map(generate, jobs(args)))
        else:
            # imap liefert die Ergebnisse in Auftragsreihenfolge. Nur der
            # Hauptprozess schreibt die CSV. Jeder Worker speichert sein PNG.
            with mp.Pool(min(args.n, args.workers), initialize, (args,)) as pool:
                batch = min(32, max(1, args.n // (4 * args.workers)))
                writer.writerows(pool.imap(generate, jobs(args), chunksize=batch))
    if args.preview:
        preview(args)
    print(f"Fertig: {args.n} Ausschnitte in {args.out}")


if __name__ == "__main__":
    main()
