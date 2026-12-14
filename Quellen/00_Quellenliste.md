# Quellenliste Bachelorarbeit – Arbeitsliste für Claude (Stand 09.12.2026)

## Regeln
- Nummer = Dateipräfix in C:\BA\Quellen = `shorthand` in LaTeX/literatur.bib = Zitat [n] im Text. Nummern NIE ändern, auch nicht bei gestrichenen Quellen.
- Nächste freie Nummer: **66**. (Shen 2026 vorgemerkt, PDF fehlt) Neue Quellen immer hinten anfügen.
- Neue Quelle in literatur.bib → sofort PDF herunterladen (`NN_Autor_Jahr_Kurztitel.pdf`), Eintrag hier ergänzen, Nummer oben hochzählen.
- Nur Quellen zitieren, deren Datei vorhanden ist (Simon zitiert nur, was er selbst einsehen kann).
- Preprint im Ordner, aber Verlagsfassung zitiert → abweichende Seitenzählung, deshalb nach Abschnitt/Tabelle zitieren, nicht nach Seite.
- Beschaffung: Springer und IEEE über h_da-Login (Simon gibt die Hochschule selbst ein, Claude öffnet nur die Seite). Bücher über die h_da-Zentralbibliothek.
- Status: ✅ Datei vorhanden · ❌ Datei fehlt (Platzhalter `…_FEHLT_….txt`) · ⏸ Nummer reserviert, derzeit nicht zitiert.
- „zitiert“ = tatsächlich per \cite in LaTeX/kapitel/*.tex (nur Dateien, die thesis.tex einbindet). Geprüft am 09.12.2026.

## Übersicht
| Nr | Kurzbeleg | Datei | bib-Schlüssel | zitiert in | geplant für |
|---|---|---|---|---|---|
| 1 | Shashirangana 2021 | ✅ | shashirangana2021 | 2.5, 3.3 | 3.1, 3.2 |
| 2 | Laroca 2021 | ✅ | laroca2021 | 2.5 | 3.1, 3.2 |
| 3 | Zhu 2022 (VisDrone) | ✅ | zhu2022 | 3.2 | 4.2 |
| 4 | FZV 2023 | ✅ | fzv2023 | 2.1, 2.2 | – |
| 5 | DJI Dock 3 / Matrice 4TD | ✅ | dji2026dock3 | – | Kap. 7 |
| 6 | Dodge & Karam 2016 | ✅ | dodge2016 | 3.3 | 3.4 |
| 7 | Hendrycks & Dietterich 2019 | ✅ | – | – | 3.4 |
| 8 | Mokayed 2021 | ✅ | mokayed2021 | 3.2 | – |
| 9 | Maisuria 2024 | ✅ | maisuria2024 | 3.2, 3.4 | – |
| 10 | Kaimkhani 2022 | ✅ | kaimkhani2022 | 3.2, 3.3 | – |
| 11 | Hartley & Zisserman 2004 | ❌ | – | – | (2.1.1, ersetzt durch 32/33) |
| 12 | Colomina & Molina 2014 | ✅ | colomina2014 | – | 2.1.1, Kap. 7 |
| 13 | Johnson 1958 | ❌ | – | – | 4.6, 8.1 |
| 14 | IEC 62676-4:2014 | ❌ | – | – | 4.6, 8.1 |
| 15 | Gonzalez & Woods 2018 | ❌ | gonzalez2018 | – | 4.5 |
| 16 | Redmon 2016 (YOLO) | ✅ | redmon2016 | 2.3.2, 2.3.3, 2.5 | 3.3 |
| 17 | Jocher 2026 (YOLO26) | ✅ | jocher2026 | 2.3.3 | – |
| 18 | LeCun 1998 | ✅ | lecun1998 | 2.3.1 | – |
| 19 | Wilson 1927 | ❌ | wilson1927 | – | 4.6, Kap. 6 |
| 20 | McNemar 1947 | ✅ | – | – | 4.6, Kap. 6 |
| 21 | Levenshtein 1966 | ❌ ⏸ | – | – | ersetzt durch 43 |
| 22 | Safran 2024 | ✅ | – | – | 3.2 |
| 23 | Silva & Jung 2018 | ✅ | silva2018 | 3.3 | 3.1 |
| 24 | Xu 2018 (CCPD) | ✅ | xu2018 | – | 3.1, 3.2 |
| 25 | Arvidsson 2024 | ✅ | arvidsson2024 | 3.2 | – |
| 26 | Bugeja 2025 (MRTMD) | ✅ | bugeja2025 | 3.3 | 3.3, 3.4 |
| 27 | Laroca 2023 (Near-Duplicates) | ✅ | – | – | 3.4, 4.2 |
| 28 | Laroca 2022 (Cross-Dataset) | ✅ | – | – | 3.4 |
| 29 | EU 2019/947 | ✅ | – | – | 8.3 |
| 30 | Luhmann 2019 | ❌ | – | – | (2.1.1) |
| 31 | Maset & Fusiello 2024 | ✅ | maset2024 | 2.1 | – |
| 32 | Szeliski 2022 | ✅ | szeliski2022 | 2.1, 2.3.1–2.3.3 | – |
| 33 | Torralba 2024 | ✅ | torralba2024 | 2.1 | – |
| 34 | del Pino (Folien) | ⏸ | delpino | – | – |
| 35 | TDS MNIST | ⏸ | tds2019mnist | – | – |
| 36 | TDS Transfer Learning | ❌ | tds2019transfer | 2.3.1 (Abb. 2.4) | – |
| 37 | Ren 2017 (Faster R-CNN) | ✅ | ren2017 | 2.3.2 | – |
| 38 | Yurdakul 2026 | ✅ ⏸ | yurdakul2026 | – | – |
| 39 | Redmon 2017 (YOLO9000) | ✅ ⏸ | redmon2017 | – | – |
| 40 | Bochkovskiy 2020 (YOLOv4) | ✅ ⏸ | bochkovskiy2020 | – | – |
| 41 | Wang 2024 (YOLOv10) | ✅ ⏸ | wang2024 | – | – |
| 42 | Lin 2014 (COCO) | ✅ ⏸ | lin2014 | – | – |
| 43 | Navarro 2001 | ✅ | navarro2001 | 2.5 | – |
| 44 | Padilla 2021 | ✅ | padilla2021 | 2.5 | – |
| 45 | Everingham 2010 (VOC) | ✅ | everingham2010 | – | 2.5 |
| 46 | Google ML Crash Course | ✅ ⏸ | google2026 | – (09.12.2026 gestrichen, durch [44] ersetzt) | – |
| 47 | Du 2013 | ✅ | du2013 | – | 3.1 |
| 48 | Laroca 2018 | ✅ | laroca2018 | – | 3.1, 3.2 |
| 49 | Anagnostopoulos 2008 | ✅ | anagnostopoulos2008 | – | 3.1 |
| 50 | Shi 2017 (CRNN) | ✅ | shi2015 | – | 3.2 |
| 51 | Li 2019 | ✅ | – | – | 3.1, 3.2 |
| 52 | Nascimento 2025 | ✅ | nascimento2025 | 3.3 | 3.4 |
| 53 | Wojcik 2025 (LPLC) | ✅ | – | – | 3.4 |
| 54 | Arth 2007 (Embedded DSP) | ✅ | – | – | 3.1 oder 3.3, 8.1 |
| 55 | Silva & Jung 2017 (SIBGRAPI) | ✅ | silva2017 | 3.3 | 3.1, 3.3 |
| 56 | Xie 2018 (MD-YOLO) | ✅ | xie2018 | 3.3 | 3.1 |
| 57 | Ismail 2025 (ALPR In-the-Wild) | ✅ | ismail2025 | 3.1 | 3.1 |
| 58 | Fakhrurroja 2023 (Tello-Drohne) | ✅ | fakhrurroja2023 | 3.2, 3.3 | 3.3 |
| 59 | Tan 2026 (Drohne, Radweg) | ✅ | tan2026 | 3.2, 3.3 | 3.3 |
| 60 | ZainEldin 2026 (Drohne, 10 m) | ✅ | zaineldin2026 | 3.2 | – |
| 61 | Ai 2026 (Erkennbarkeitsraum, Drohnenplanung) | ✅ | ai2026uav | – | 3.2, 8.1 |
| 62 | Barer 2021 (Drohne, Parkraum) | ✅ | barer2021parking | – | 3.2, 8.1 |
| 63 | Gong 2024 (LPBlur) | ✅ | gong2024 | – | 3.4, 4.5 |
| 64 | Chabok 2013 (UAV-Bewegung) | ✅ | chabok2013 | – | 3.4, 4.5 |
| 65 | Zhao 2018 (Bewertungsmethodik LPR) | ✅ | zhao2018 | 3.3 | 3.3 |

## Offene Punkte
- [36] wird seit 09.12.2026 für Abb. 2.4 zitiert („nach [36]“), aber Autor:in, Datum und PDF fehlen. Seite war für Claude nicht abrufbar → Simon speichert sie als PDF.
- [45] steht in literatur.bib, wird derzeit aber nicht zitiert (prüfen, ob in 2.5 gewollt).
- [11], [13], [14], [15], [19], [30] fehlen als Datei. Vor dem Zitieren beschaffen oder ersetzen.
- [30] hat keine Platzhalter-Datei im Ordner.
- Doppelte/lose Dateien im Ordner: `1506.02640v5.pdf` (= [16]), `Expose_Literatur/[1].pdf` (= [2], arXiv-Fassung Laroca 2021), `QuellenListe.docx` (alte Liste).

## Einträge

### [1] Shashirangana 2021 – ALPR-Survey
- Datei: ✅ 01_Shashirangana_2021_ALPR_Survey.pdf (Verlagsfassung, Open Access)
- bib: shashirangana2021 · zitiert: 02_grundlagen_metriken.tex (2.5 IoU, S. 11215)
- Literatur: J. Shashirangana, H. Padmasiri, D. Meedeniya, C. Perera, „Automated License Plate Recognition: A Survey on Methods and Techniques“, IEEE Access, vol. 9, pp. 11203–11225, 2021, doi:10.1109/ACCESS.2020.3047929.
- Nutzung: 3.1 (S. 11203 Anwendungen, 11205 f. Fehlerfortpflanzung, 11207 f. Kanten, 11207–11213 klassische Verfahren, 11210 YOLO, 11216 frontale Datensätze, 11220 Entfernung, 11221 > 95 % mehrstufig, 11222 > 80 % Deep Learning). 3.2: Segmentierung nicht immer nötig S. 11205, implizite Segmentierung S. 11212. Draghici: Zeichenhöhe ≥ 15 px, S. 11209 (für TF1/Diskussion). Drohnen kommen im Survey nicht vor.

### [2] Laroca 2021 – Layout-unabhängiges ALPR mit YOLO
- Datei: ✅ 02_Laroca_2021_Layout-Independent_ALPR_YOLO.pdf (arXiv-Preprint, zitiert wird die IET-Fassung)
- bib: laroca2021 · zitiert: 02_grundlagen_metriken.tex
- Literatur: R. Laroca, L. A. Zanlorensi, G. R. Gonçalves, E. Todt, W. R. Schwartz, D. Menotti, „An Efficient and Layout-Independent Automatic License Plate Recognition System Based on the YOLO Detector“, IET Intelligent Transport Systems, vol. 15, no. 4, pp. 483–503, 2021, doi:10.1049/itr2.12030.
- Nutzung: 3.1 Abschn. 1 (Layout-Klassifikation + layoutabhängige Regeln). 3.2 Abschn. 1 (Zeichensegmentierung ist fehleranfällig).

### [3] Zhu 2022 – VisDrone
- Datei: ✅ 03_Zhu_2022_Detection_and_Tracking_Meet_Drones_VisDrone.pdf (arXiv-Preprint, zitiert wird die TPAMI-Fassung)
- bib: zhu2022 · zitiert: 03_stand_der_forschung.tex (3.2)
- Literatur: P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu, H. Ling, „Detection and Tracking Meet Drones Challenge“, IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 44, no. 11, pp. 7380–7399, 2022, doi:10.1109/TPAMI.2021.3119563.
- Nutzung: 3.3 kleine Objekte in Luftbildern. 4.2 Datensatz für Stufe 1.

### [4] FZV 2023
- Datei: ✅ 04_FZV_2023_Fahrzeug-Zulassungsverordnung.pdf
- bib: fzv2023 · zitiert: 02_grundlagen.tex, 02_grundlagen_abbildungsgeometrie.tex
- Literatur: Verordnung über die Zulassung von Fahrzeugen zum Straßenverkehr (Fahrzeug-Zulassungsverordnung – FZV) vom 20. Juli 2023, BGBl. 2023 I Nr. 199, zuletzt geändert durch Art. 5 des Gesetzes vom 12. Mai 2026 (BGBl. 2026 I Nr. 142), https://www.gesetze-im-internet.de/fzv_2023/ (Zugriff 10.11.2026).
- Nutzung: § 9 Abs. 1 (Unterscheidungszeichen 1–3 Buchstaben), Anlage 1 (Erkennungsnummer 1–2 Buchstaben + 1–4 Ziffern, keine Umlaute), Anlage 4 (max. 8 Stellen, einzeilig 520 × 110 mm, FE-Schrift 75 mm hoch). In 2.1 zitiert: Anl. 4 Abschn. 1 Nr. 1 (Höhe 110 mm), § 12 Abs. 8 (vorderes Kennzeichen bis 30° geneigt, unterer Rand ≥ 200 mm).

### [5] DJI Dock 3 / Matrice 4TD – Datenblatt
- Datei: ✅ 05_DJI_Dock3_Matrice4TD_Specs_Stand_2026-11-12.txt (Textabzug der Webseite)
- bib: dji2026dock3 · zitiert: nein
- Literatur: DJI, „DJI Dock 3 – Specs: DJI Matrice 4D/4TD“, https://enterprise.dji.com/de/dock-3/specs (Zugriff 12.11.2026).
- Nutzung: nur Versuchskapitel / Kap. 7 (Drohne nicht in den Grundlagen nennen, Drohnenmodell ist noch offen).

### [6] Dodge & Karam 2016 – Bildqualität und DNNs
- Datei: ✅ 06_Dodge_Karam_2016_Image_Quality_DNN.pdf (arXiv:1604.04004v2)
- bib: dodge2016 · zitiert: 3.3
- Literatur: S. Dodge, L. Karam, „Understanding How Image Quality Affects Deep Neural Networks“, Proc. 8th Int. Conf. on Quality of Multimedia Experience (QoMEX), Lisbon, 2016, pp. 1–6, doi:10.1109/QoMEX.2016.7498955.
- Nutzung: 3.4 Unschärfe, Rauschen, JPEG.

### [7] Hendrycks & Dietterich 2019 – Robustheit gegen Bildstörungen
- Datei: ✅ 07_Hendrycks_2019_Benchmarking_Robustness_Corruptions.pdf (ICLR-Fassung)
- bib: – · zitiert: nein
- Literatur: D. Hendrycks, T. Dietterich, „Benchmarking Neural Network Robustness to Common Corruptions and Perturbations“, Proc. Int. Conf. on Learning Representations (ICLR), 2019, https://arxiv.org/abs/1903.12261.
- Nutzung: 3.4, 4.5 Störungsarten der Simulation.

### [8] Mokayed 2021 – Kennzeichen in Drohnenbildern
- Datei: ✅ 08_Mokayed_2021_DCT-PCM_Drone_LP.pdf (Verlagsfassung)
- bib: mokayed2021 · zitiert: 03_stand_der_forschung.tex (3.2)
- Literatur: H. Mokayed, P. Shivakumara, H. H. Woon, M. Kankanhalli, T. Lu, U. Pal, „A New DCT-PCM Method for License Plate Number Detection in Drone Images“, Pattern Recognition Letters, vol. 148, pp. 45–53, 2021, doi:10.1016/j.patrec.2021.05.002.
- Nutzung: 3.3 (Flughöhen und Winkel prüfen).

### [9] Maisuria 2024 – D-ALPR
- Datei: ✅ 09_Maisuria_2024_D-ALPR.pdf (nur das Kapitel, S. 139–151)
- bib: maisuria2024 · zitiert: 03_stand_der_forschung.tex (3.2)
- Literatur: H. Maisuria, K. Mepani, M. Shah, J. Verma, Z. Narmawala, „D-ALPR: Drone-Based Automatic License Plate Recognition Within Restricted Parking Environment“, in Innovations in Computational Intelligence and Computer Vision, LNNS, Springer, Singapore, 2024, pp. 139–151, doi:10.1007/978-981-97-6995-7_11.
- Nutzung: 3.3.

### [10] Kaimkhani 2022 – UAV liest Kennzeichen
- Datei: ✅ 10_Kaimkhani_2022_UAV_Vision_Vehicle_Number_Plates.pdf (Verlagsfassung, Open Access)
- bib: kaimkhani2022 · zitiert: 03_stand_der_forschung.tex (3.2)
- Literatur: N. A. K. Kaimkhani, M. Noman, S. Rahim, H. B. Liaqat, „UAV with Vision to Recognise Vehicle Number Plates“, Mobile Information Systems, vol. 2022, Art. 7655833, 2022, doi:10.1155/2022/7655833.
- Nutzung: 3.3. Inhalt: Flughöhen 0–8 m, 300 Bilder, MATLAB, beste Genauigkeit 95,5 % bei paralleler Ansicht, keine Statistik. Keine Retraction (Crossref, 10.11.2026).

### [11] Hartley & Zisserman 2004 – Multiple View Geometry
- Datei: ❌ nur Platzhalter 11_…_FEHLT_Buch.txt. Beschaffung: gedruckt in der h_da-Zentralbibliothek ausleihbar.
- bib: – · zitiert: nein
- Literatur: R. Hartley, A. Zisserman, Multiple View Geometry in Computer Vision, 2. Aufl., Cambridge University Press, Cambridge, 2004.
- Nutzung: war für 2.1.1 (Lochkamera, Projektion, cos θ) gedacht, derzeit durch [32] und [33] ersetzt.

### [12] Colomina & Molina 2014 – UAS-Photogrammetrie
- Datei: ✅ 12_Colomina_Molina_2014_UAS_Photogrammetry.pdf (Open Access)
- bib: colomina2014 · zitiert: nein
- Literatur: I. Colomina, P. Molina, „Unmanned Aerial Systems for Photogrammetry and Remote Sensing: A Review“, ISPRS Journal of Photogrammetry and Remote Sensing, vol. 92, pp. 79–97, 2014, doi:10.1016/j.isprsjprs.2014.02.013.
- Nutzung: GSD im UAS-Kontext (2.1.1, Kap. 7).

### [13] Johnson 1958 – Johnson-Kriterium
- Datei: ❌ nur Platzhalter 13_…_FEHLT_Fernleihe.txt. Beschaffung: nicht in der h_da-Bibliothek, Fernleihe oder DTIC (AD 220160).
- bib: – · zitiert: nein
- Literatur: J. Johnson, „Analysis of Image Forming Systems“, Proc. Image Intensifier Symposium, Fort Belvoir, VA, 1958, pp. 244–273 (Titel und Ort vor dem Zitieren am Original prüfen).
- Nutzung: Vergleichswert Identifikation 6,4 Linienpaare → ca. 19 px Kennzeichenhöhe (75-mm-Schrift, 2 px je Linienpaar).

### [14] IEC 62676-4:2014 – DORI
- Datei: ❌ nur Platzhalter 14_…_FEHLT_Norm.txt. Beschaffung: VDE NormenBibliothek online, Login „Hochschule Darmstadt“.
- bib: – · zitiert: nein
- Literatur: IEC 62676-4:2014, Video surveillance systems for use in security applications – Part 4: Application guidelines, International Electrotechnical Commission, Genf, 2014.
- Nutzung: „Identifizieren“ 250 px/m → 110-mm-Kennzeichen ≈ 27,5 px. Achtung: durch Ausgabe 2 (Oktober 2025) mit neuer Stufung abgelöst.

### [15] Gonzalez & Woods 2018 – Digital Image Processing
- Datei: ❌ nur Platzhalter 15_…_FEHLT_Buch.txt. Beschaffung: 4. Aufl. gedruckt in der h_da-Zentralbibliothek ausleihbar.
- bib: – · zitiert: nein
- Literatur: R. C. Gonzalez, R. E. Woods, Digital Image Processing, 4. Aufl., Pearson, New York, 2018.
- Nutzung: Unschärfe, Rauschen, Kompression in der Simulation (4.5).

### [16] Redmon 2016 – YOLO
- Datei: ✅ 16_Redmon_2016_YOLO_You_Only_Look_Once.pdf (arXiv 1506.02640v5, Doppel: 1506.02640v5.pdf)
- bib: redmon2016 · zitiert: 02_grundlagen_detektoren.tex, 02_grundlagen_metriken.tex, 02_grundlagen_yolo.tex
- Literatur: J. Redmon, S. Divvala, R. Girshick, A. Farhadi, „You Only Look Once: Unified, Real-Time Object Detection“, Proc. IEEE CVPR, Las Vegas, 2016, pp. 779–788, doi:10.1109/CVPR.2016.91.
- Nutzung: 3.3 (aus 2.3.2 verschoben): PASCAL VOC 2007, YOLO 45 Bilder/s bei 63,4 % mAP, Faster R-CNN (VGG-16) 7 Bilder/s bei 73,2 % [Tab. 1]. Mehr Lokalisierungs-, weniger Hintergrundfehler als Fast R-CNN [Abschn. 4.2]. Schwäche bei kleinen Objekten in Gruppen [Abschn. 2.4 und 4.4].

### [17] Jocher 2026 – YOLO26
- Datei: ✅ 17_Jocher_2026_Ultralytics_YOLO26.pdf (arXiv)
- bib: jocher2026 · zitiert: 02_grundlagen_yolo.tex
- Literatur: G. Jocher, J. Qiu, M. Liu, S. Lyu, F. C. Akyon, M. E. Kalfaoglu, „Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models“, arXiv:2606.03748, 2026.
- Nutzung: 2.3.3. Fakten: ohne DFL, NMS-frei, ProgLoss, STAL (kleine Objekte), MuSGD. YOLO26n 2,4 Mio. Parameter, 5,5 GFLOPs, COCO mAP50-95 40,9.

### [18] LeCun 1998 – Gradient-Based Learning
- Datei: ✅ 18_LeCun_1998_Gradient-Based_Learning.pdf (IEEE-Fassung)
- bib: lecun1998 · zitiert: 02_grundlagen_faltungsnetze.tex
- Literatur: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, „Gradient-Based Learning Applied to Document Recognition“, Proceedings of the IEEE, vol. 86, no. 11, pp. 2278–2324, 1998, doi:10.1109/5.726791.
- Nutzung: 2.3.1 Faltungsnetze.

### [19] Wilson 1927 – Wilson-Intervall
- Datei: ❌ nur Platzhalter 19_…_FEHLT_Bibliothek.txt. Beschaffung: JASA als eJournal (Taylor & Francis), Login „Hochschule Darmstadt“.
- bib: – · zitiert: nein
- Literatur: E. B. Wilson, „Probable Inference, the Law of Succession, and Statistical Inference“, Journal of the American Statistical Association, vol. 22, no. 158, pp. 209–212, 1927, doi:10.1080/01621459.1927.10502953.
- Nutzung: 95-%-Wilson-Intervalle (4.6, Kap. 6). Beispiele: 5/13 → 18–64 %, 90/100 → 82,6–94,5 %.

### [20] McNemar 1947 – McNemar-Test
- Datei: ✅ 20_McNemar_1947_Correlated_Proportions.pdf
- bib: – · zitiert: nein
- Literatur: Q. McNemar, „Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages“, Psychometrika, vol. 12, no. 2, pp. 153–157, 1947, doi:10.1007/BF02295996.
- Nutzung: Vergleich ALT/NEU bzw. gepaarter Bedingungen (4.6, Kap. 6).

### [21] Levenshtein 1966 – Edit-Distanz
- Datei: ❌ ⏸ nur Platzhalter. Wird nicht mehr beschafft, seit 08.12.2026 durch [43] ersetzt.
- Literatur: V. I. Levenshtein, „Binary Codes Capable of Correcting Deletions, Insertions, and Reversals“, Soviet Physics Doklady, vol. 10, no. 8, pp. 707–710, 1966.

### [22] Safran 2024 – Mehrstufige LPR mit YOLOv8 und CNN
- Datei: ✅ 22_Safran_2024_Multistage_LPR_YOLOv8_CNN.pdf (Verlagsfassung, Open Access)
- bib: – · zitiert: nein
- Literatur: M. Safran, A. Alajmi, S. Alfarhood, „Efficient Multistage License Plate Detection and Recognition Using YOLOv8 and CNN for Smart Parking Systems“, Journal of Sensors, vol. 2024, Art. 4917097, 2024, doi:10.1155/2024/4917097.
- Nutzung: 3.2 Detektion + separate Zeichenerkennung, Vergleich mit eigener Pipeline.

### [23] Silva & Jung 2018 – WPOD-NET
- Datei: ✅ 23_Silva_Jung_2018_LP_Detection_Unconstrained_Scenarios.pdf (CVF Open Access, dort S. 580–596, zitiert wird die Springer-Fassung)
- bib: silva2018 · zitiert: nein (Text in 3.1 am 09.12.2026 wieder gelöscht)
- Literatur: S. M. Silva, C. R. Jung, „License Plate Detection and Recognition in Unconstrained Scenarios“, in Computer Vision – ECCV 2018, LNCS, Springer, Cham, 2018, pp. 593–609, doi:10.1007/978-3-030-01258-8_36.
- Nutzung: 3.1 Abschn. 1 (meist frontale Ansicht vorausgesetzt), Abschn. 3 (WPOD-NET findet und entzerrt Kennzeichen vor der OCR).

### [24] Xu 2018 – CCPD
- Datei: ✅ 24_Xu_2018_CCPD_End-to-End_LP_Detection_Recognition.pdf (CVF Open Access)
- bib: xu2018 · zitiert: nein (Text in 3.1 am 09.12.2026 wieder gelöscht)
- Literatur: Z. Xu, W. Yang, A. Meng, N. Lu, H. Huang, C. Ying, L. Huang, „Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline“, in Computer Vision – ECCV 2018, LNCS 11217, Springer, Cham, 2018, pp. 261–277, doi:10.1007/978-3-030-01261-8_16.
- Nutzung: 3.1 Abschn. 1 (Fehlerfortpflanzung, RPnet > 60 Bilder/s, Drehung ab ca. 20° offen). 3.2 Zeichenerkennung, Abschn. 2.3.

### [25] Arvidsson 2024 – Drohne liest Kennzeichen in Innenräumen
- Datei: ✅ 25_Arvidsson_2024_Drone_Navigation_License_Plate_Indoor.pdf (arXiv-Preprint)
- bib: arvidsson2024 · zitiert: 03_stand_der_forschung.tex (3.2)
- Literatur: M. Arvidsson, S. Sawirot, C. Englund, F. Alonso-Fernandez, M. Torstensson, B. Duran, „Drone Navigation and License Place Detection for Vehicle Location in Indoor Spaces“, in Progress in Artificial Intelligence and Pattern Recognition, LNCS, Springer, Cham, 2024, pp. 362–374, doi:10.1007/978-3-031-49552-6_31. („Place“ ist der Originaltitel.)
- Nutzung: 3.3.

### [26] Bugeja 2025 – MRTMD
- Datei: ✅ 26_Bugeja_2025_MRTMD_Multi-Resolution_Dataset.pdf (Verlagsfassung, Repositorium Uni Malta)
- bib: bugeja2025 · zitiert: 3.3
- Literatur: M. Bugeja, M. Bartolo, M. Montebello, D. Seychell, „MRTMD: A Multi-Resolution Dataset for Evaluating Object Detection in Traffic Monitoring Systems“, IEEE Access, vol. 13, pp. 134460–134483, 2025, doi:10.1109/ACCESS.2025.3585986.
- Nutzung: 3.3, 3.4. Laut Datensatz-README: Tesseract 8,9 % bei 2160p, > 80 % erst ab 76 × 22 px (README ist keine zitierfähige Stelle im Paper, vor Nutzung im PDF suchen).

### [27] Laroca 2023 – Beinahe-Duplikate
- Datei: ✅ 27_Laroca_2023_Near-Duplicates_LPR.pdf (arXiv-Preprint, zitiert wird die IJCNN-Fassung)
- bib: – · zitiert: nein
- Literatur: R. Laroca, V. Estevam, A. S. Britto Jr., R. Minetto, D. Menotti, „Do We Train on Test Data? The Impact of Near-Duplicates on License Plate Recognition“, Proc. Int. Joint Conf. on Neural Networks (IJCNN), 2023, doi:10.1109/IJCNN54540.2023.10191584.
- Nutzung: 3.4 Evaluationsfallen, 4.2 Duplikatprüfung Train/Test.

### [28] Laroca 2022 – Cross-Dataset-Generalisierung
- Datei: ✅ 28_Laroca_2022_Cross-Dataset_Generalization_LPR.pdf (arXiv:2201.00267v4, zitiert wird die VISAPP-Fassung)
- bib: – · zitiert: nein
- Literatur: R. Laroca, E. V. Cardoso, D. R. Lucio, V. Estevam, D. Menotti, „On the Cross-Dataset Generalization in License Plate Recognition“, Proc. 17th Int. Conf. on Computer Vision Theory and Applications (VISAPP), 2022, pp. 166–178, doi:10.5220/0010846800003124.
- Nutzung: 3.4.

### [29] EU 2019/947 – Betrieb unbemannter Luftfahrzeuge
- Datei: ✅ 29_EU_2019-947_Betrieb_unbemannter_Luftfahrzeuge.pdf (Amtsblatt, deutsch)
- bib: – · zitiert: nein
- Literatur: Durchführungsverordnung (EU) 2019/947 der Kommission vom 24. Mai 2019 über die Vorschriften und Verfahren für den Betrieb unbemannter Luftfahrzeuge, ABl. L 152 vom 11.6.2019, S. 45.
- Nutzung: 8.3. UAS.OPEN.010: offene Kategorie max. 120 m.

### [30] Luhmann 2019 – Close-Range Photogrammetry
- Datei: ❌ keine Datei, auch kein Platzhalter. Englische Ausgabe nicht in der h_da-Bibliothek. Alternative: T. Luhmann, Nahbereichsphotogrammetrie, 4. Aufl., Wichmann, 2018 (ausleihbar).
- bib: – · zitiert: nein
- Literatur: T. Luhmann, S. Robson, S. Kyle, J. Boehm, Close-Range Photogrammetry and 3D Imaging, 3. Aufl., De Gruyter, Berlin, 2019.
- Nutzung: Bildmaßstab/GSD-Formel (2.1.1). Derzeit nicht nötig, [31]–[33] decken 2.1.1 ab.

### [31] Maset & Fusiello 2024 – Maßstab schräger Aufnahmen
- Datei: ✅ 31_Maset_Fusiello_2024_Scales_Oblique_Photographs.pdf (Postprint der Autoren mit Errata, zitiert wird die Verlagsfassung)
- bib: maset2024 · zitiert: 02_grundlagen_abbildungsgeometrie.tex
- Literatur: E. Maset, A. Fusiello, „Scales of Oblique Photographs Updated“, ISPRS Journal of Photogrammetry and Remote Sensing, vol. 207, pp. 198–202, 2024, doi:10.1016/j.isprsjprs.2023.12.003.
- Nutzung (Fundstellen in 2.1, geprüft 09.12.2026): Abschn. 2 GSD-Definition, Gl. (2) GSD = Pixelgröße × Maßstabszahl, Abschn. 3 Gl. (28) Nadir m = H/f und konstanter Maßstab, Gl. (17)/(18) Faktoren 1/cos²φ und 1/cosφ im Bildhauptpunkt, Abschn. 2 und 3.1 Winkel φ (Nadir φ = π, Abb. 2) und γ = π − φ (Gl. 41), Abschn. 3.1 und 4 bekannte Formeln nur für eine Neigungsachse (Höhle-Formel Gl. 30).

### [32] Szeliski 2022 – Computer Vision
- Datei: ✅ 32_Szeliski_2022_Computer_Vision_Buch.pdf (Verlagsfassung über SpringerLink/h_da). Die früher erwähnte Teildatei 32_…_Kap02_Image_Formation.pdf liegt nicht mehr im Ordner.
- bib: szeliski2022 · zitiert: 02_grundlagen_abbildungsgeometrie.tex, 02_grundlagen_detektoren.tex, 02_grundlagen_faltungsnetze.tex, 02_grundlagen_yolo.tex
- Literatur: R. Szeliski, Computer Vision: Algorithms and Applications, 2. Aufl., Springer (Texts in Computer Science), Cham, 2022, doi:10.1007/978-3-030-34372-9.
- Nutzung: Kap. 2 „Image Formation“ (Lochkamera, Projektion), außerdem 2.3.1–2.3.3. Fundstellen in 2.1 (geprüft 09.12.2026): S. 43 Abschn. 2.1.4 Perspektive und Entfernung nicht rekonstruierbar (Gl. 2.50), S. 46 f. Gl. (2.57)–(2.59) K mit a = 1, s = 0 sowie Brennweite in Pixeln, S. 47 Gl. (2.60), Abschn. 2.1.5 S. 51 Verzeichnung, Abschn. 2.3 ab S. 63 Abtastung, Rauschen, Kompression (2.3.3 S. 78). Buchseiten laut Kopfzeile, PDF-Seite = Buchseite + 21 in Kap. 2.

### [33] Torralba 2024 – Foundations of Computer Vision
- Datei: ✅ 33_Torralba_2024_FoundationsCV_Kap05_Imaging.pdf, 33_Torralba_2024_FoundationsCV_Kap39_Camera_Modeling.pdf (Webseiten-Druck), dazu 33_…_LINK.url
- bib: torralba2024 · zitiert: 02_grundlagen_abbildungsgeometrie.tex
- Literatur: A. Torralba, P. Isola, W. T. Freeman, Foundations of Computer Vision, MIT Press, Cambridge, MA, 2024, https://visionbook.mit.edu/ (Zugriff 30.11.2026).
- Nutzung (Fundstellen in 2.1, geprüft 09.12.2026): Abschn. 5.3 Lochkamera, Abschn. 5.3.1 virtuelle Bildebene, ähnliche Dreiecke x/f = X/Z, Abbildung schrumpft mit 1/Z (Abb. 5.9 = Vorlage für Abb. 2.1), Abschn. 39.3.1 Brennweite in Pixeln a = fN/w.

### [34] del Pino – Vorlesungsfolien Computer Vision
- Datei: ⏸ keine. Abbildungen in 2.3.1 wurden selbst nachgezeichnet, derzeit nicht zitiert.
- bib: delpino (Jahr fehlt)
- Literatur: A. del Pino, „Einführung in die künstliche Intelligenz – Computer Vision“, Vorlesungsfolien 6.14–6.16, Hochschule Darmstadt.

### [35] Towards Data Science – MNIST
- Datei: ⏸ keine, derzeit nicht zitiert.
- bib: tds2019mnist (Autor:in und Datum fehlen)
- Literatur: „Image Classification in 10 Minutes with MNIST Dataset“, Towards Data Science, https://towardsdatascience.com/image-classification-in-10-minutes-with-mnist-dataset-54c35b77a38d.

### [36] Towards Data Science – Transfer Learning
- Datei: ⏸ keine, derzeit nicht zitiert.
- bib: tds2019transfer (Autor:in und Datum fehlen)
- Literatur: „Keras Transfer Learning for Beginners“, Towards Data Science, https://towardsdatascience.com/keras-transfer-learning-for-beginners-6c9b8b7143e.

### [37] Ren 2017 – Faster R-CNN
- Datei: ✅ 37_Ren_2017_Faster_R-CNN_Region_Proposal_Networks.pdf (arXiv v3 vom 06.01.2016, inhaltlich gleich der TPAMI-Fassung)
- bib: ren2017 (DOI fehlt dort) · zitiert: 02_grundlagen_detektoren.tex
- Literatur: S. Ren, K. He, R. Girshick, J. Sun, „Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks“, IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 39, no. 6, pp. 1137–1149, 2017, doi:10.1109/TPAMI.2016.2577031.
- Nutzung: 2.3.2 zweistufige Detektoren.

### [38] Yurdakul 2026 – YOLO-Review
- Datei: ✅ ⏸ 38_Yurdakul_2026_Review_YOLO_v1_bis_YOLO26.pdf (41 S.). Seit Kürzung von 2.3.3 nicht zitiert.
- bib: yurdakul2026
- Literatur: M. Yurdakul, H. Sazak, M. Kotan, Ş. Taşdemir, „A Review of YOLO Family from YOLOv1 to YOLO26“, Preprints.org, 27.02.2026, doi:10.20944/preprints202602.1844.v1.
- Hinweis: nicht begutachtet, nur für Überblick der Entwicklungslinie, Meilensteine mit Originalarbeiten belegen.

### [39] Redmon 2017 – YOLO9000
- Datei: ✅ ⏸ 39_Redmon_2017_YOLO9000.pdf (CVF Open Access, dort S. 7263–7271). Seit Kürzung von 2.3.3 nicht zitiert.
- bib: redmon2017
- Literatur: J. Redmon, A. Farhadi, „YOLO9000: Better, Faster, Stronger“, Proc. IEEE CVPR, Honolulu, 2017, pp. 6517–6525, doi:10.1109/CVPR.2017.690.
- Nutzung (falls wieder nötig): Abschn. 2 „Better“ (Ankerboxen, Batch-Normalisierung, keine vollverbundenen Schichten).

### [40] Bochkovskiy 2020 – YOLOv4
- Datei: ✅ ⏸ 40_Bochkovskiy_2020_YOLOv4.pdf (arXiv v1, es gibt keine begutachtete Fassung). Nicht zitiert.
- bib: bochkovskiy2020
- Literatur: A. Bochkovskiy, C.-Y. Wang, H.-Y. M. Liao, „YOLOv4: Optimal Speed and Accuracy of Object Detection“, arXiv:2004.10934, 2020.
- Nutzung (falls wieder nötig): Abschn. 3.3 Mosaic (vier Trainingsbilder gemischt).

### [41] Wang 2024 – YOLOv10
- Datei: ✅ ⏸ 41_Wang_2024_YOLOv10.pdf (arXiv v2 = Camera-ready). Nicht zitiert.
- bib: wang2024
- Literatur: A. Wang, H. Chen, L. Liu, K. Chen, Z. Lin, J. Han, G. Ding, „YOLOv10: Real-Time End-to-End Object Detection“, Advances in Neural Information Processing Systems 37 (NeurIPS 2024), arXiv:2405.14458.
- Nutzung (falls wieder nötig): Abschn. 3.1 Consistent Dual Assignments, NMS-frei.

### [42] Lin 2014 – COCO
- Datei: ✅ ⏸ 42_Lin_2014_Microsoft_COCO.pdf (arXiv:1405.0312v3, zitiert wird die ECCV-Fassung). Nicht zitiert.
- bib: lin2014
- Literatur: T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, C. L. Zitnick, „Microsoft COCO: Common Objects in Context“, in Computer Vision – ECCV 2014, LNCS 8693, Springer, Cham, 2014, pp. 740–755, doi:10.1007/978-3-319-10602-1_48.
- Nutzung (falls wieder nötig): nur als Name des Datensatzes.

### [43] Navarro 2001 – Approximate String Matching
- Datei: ✅ 43_Navarro_2001_Guided_Tour_Approximate_String_Matching.pdf (Autorenfassung, 68 S., andere Seitenzählung → nach Abschnitt zitieren)
- bib: navarro2001 · zitiert: 02_grundlagen_metriken.tex
- Literatur: G. Navarro, „A Guided Tour to Approximate String Matching“, ACM Computing Surveys, vol. 33, no. 1, pp. 31–88, 2001, doi:10.1145/375360.375365.
- Nutzung: 2.5, Abschn. 3.1: Edit-Distanz = minimale Anzahl von Einfügungen, Löschungen und Ersetzungen, je Kosten 1 (Beleg für CER, ersetzt [21]).

### [44] Padilla 2021 – Detektionsmetriken
- Datei: ✅ 44_Padilla_2021_Object_Detection_Metrics.pdf (Verlagsfassung MDPI, CC BY, 28 S.)
- bib: padilla2021 · zitiert: 02_grundlagen_metriken.tex
- Literatur: R. Padilla, W. L. Passos, T. L. B. Dias, S. L. Netto, E. A. B. da Silva, „A Comparative Analysis of Object Detection Metrics with a Companion Open-Source Toolkit“, Electronics, vol. 10, no. 3, Art. 279, 2021, doi:10.3390/electronics10030279.
- Nutzung: Hauptquelle 2.5 Detektion. IoU S. 8, Precision/Recall S. 8 f., AP S. 9–11, mAP S. 11, AP@.5 und AP@[.5:.05:.95] Abschn. 6.1–6.4, S. 17.

### [45] Everingham 2010 – PASCAL VOC
- Datei: ✅ 45_Everingham_2010_PASCAL_VOC_Challenge.pdf (Autorenmanuskript, andere Seitenzählung → nach Abschnitt zitieren)
- bib: everingham2010 · zitiert: nein (derzeit kein \cite)
- Literatur: M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman, „The PASCAL Visual Object Classes (VOC) Challenge“, International Journal of Computer Vision, vol. 88, no. 2, pp. 303–338, 2010, doi:10.1007/s11263-009-0275-4.
- Nutzung: 2.5, Abschn. 4.2: Detektion richtig bei Überlappung > 0,5, Average Precision.

### [46] Google 2026 – Precision und Recall
- Datei: ✅ 46_Google_2026_Klassifizierung_Precision_Recall.pdf (Webseite am 09.12.2026 gesichert)
- bib: google2026 · zitiert: 02_grundlagen_metriken.tex
- Literatur: Google for Developers, „Klassifizierung: Genauigkeit, Trefferquote, Präzision und zugehörige Messwerte“, Machine Learning Crash Course, zuletzt aktualisiert 05.02.2026, https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall?hl=de (Zugriff 09.12.2026).
- Nutzung: 2.5 Formeln und Deutung von Precision/Recall, höherer Schwellwert → mehr FN, weniger Recall. Keine wissenschaftliche Quelle, nur zusätzlich zu [44]. Bezieht sich auf Klassifikation, daher nicht für die detektionsspezifische FP-Definition verwenden.

### [47] Du 2013 – ALPR-Review (klassische Verfahren)
- Datei: ✅ 47_Du_2013_ALPR_State-of-the-Art_Review.pdf (Verlagsfassung, S. 311–325, von der Autorenseite)
- bib: du2013 · zitiert: nein (Text in 3.1 am 09.12.2026 wieder gelöscht)
- Literatur: S. Du, M. Ibrahim, M. Shehata, W. Badawy, „Automatic License Plate Recognition (ALPR): A State-of-the-Art Review“, IEEE Transactions on Circuits and Systems for Video Technology, vol. 23, no. 2, pp. 311–325, 2013, doi:10.1109/TCSVT.2012.2203741.
- Nutzung: 3.1. S. 311 Definition ALPR, S. 312 vier Stufen inkl. Bildaufnahme (Auflösung, Verschlusszeit), Abschn. II–IV Verfahren je Stufe.

### [48] Laroca 2018 – Echtzeit-ALPR mit YOLO
- Datei: ✅ 48_Laroca_2018_Robust_Real-Time_ALPR_YOLO.pdf (arXiv:1802.09567v6, zitiert wird die IJCNN-Fassung)
- bib: laroca2018 · zitiert: nein (Text in 3.1 am 09.12.2026 wieder gelöscht)
- Literatur: R. Laroca, E. Severo, L. A. Zanlorensi, L. S. Oliveira, G. R. Gonçalves, W. R. Schwartz, D. Menotti, „A Robust Real-Time Automatic License Plate Recognition Based on the YOLO Detector“, Proc. Int. Joint Conf. on Neural Networks (IJCNN), 2018, pp. 1–10, doi:10.1109/IJCNN.2018.8489629.
- Nutzung: 3.1 Dreischritt Detektion, Segmentierung, Erkennung. 3.2 erst Fahrzeug, dann Kennzeichen (weniger Rechenzeit und Fehldetektionen), UFPR-ALPR-Datensatz.

### [49] Anagnostopoulos 2008 – LPR-Survey
- Datei: ✅ 49_Anagnostopoulos_2008_LPR_Still_Images_Video_Survey.pdf (Verlagsfassung über IEEE Xplore/h_da, 15 S.)
- bib: anagnostopoulos2008 · zitiert: nein (Text in 3.1 am 09.12.2026 wieder gelöscht)
- Literatur: C.-N. E. Anagnostopoulos, I. E. Anagnostopoulos, I. D. Psoroulas, V. Loumos, E. Kayafas, „License Plate Recognition From Still Images and Video Sequences: A Survey“, IEEE Transactions on Intelligent Transportation Systems, vol. 9, no. 3, pp. 377–391, 2008, doi:10.1109/TITS.2008.922938.
- Nutzung: 3.1 klassischer Dreischritt (Kennzeichenregion, Segmentierung, Zeichenerkennung). Klassische Systeme nur unter eingeschränkten Bedingungen (feste Beleuchtung, begrenzte Geschwindigkeit, feste Wege, ruhiger Hintergrund).

### [50] Shi 2017 – CRNN
- Datei: ✅ 50_Shi_2017_CRNN_Image-Based_Sequence_Recognition.pdf (arXiv:1507.05717v1). Zitiert wird die arXiv-Fassung (nur diese liegt vor), nach Abschnitt.
- bib: shi2015 (@online, arXiv, Jahr 2015) · zitiert: 3.1 (Abschn. 1)
- Literatur: B. Shi, X. Bai, C. Yao, „An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition“, IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 39, no. 11, pp. 2298–2304, 2017, doi:10.1109/TPAMI.2016.2646371.
- Nutzung: 3.2 segmentierungsfreie Erkennung, Folgen beliebiger Länge ohne Zeichensegmentierung.

### [51] Li 2019 – End-to-End-Detektion und -Erkennung
- Datei: ✅ 51_Li_2019_End-to-End_LP_Detection_Recognition.pdf (arXiv:1709.08828, eingereichte Fassung, zitiert wird die T-ITS-Fassung)
- bib: – · zitiert: nein
- Literatur: H. Li, P. Wang, C. Shen, „Toward End-to-End Car License Plate Detection and Recognition With Deep Neural Networks“, IEEE Transactions on Intelligent Transportation Systems, vol. 20, no. 3, pp. 1126–1136, 2019, doi:10.1109/TITS.2018.2847291.
- Nutzung: 3.1/3.2 ein Netz für Detektion und Erkennung (Gegenentwurf zur mehrstufigen Pipeline). Optional, da [24] die End-to-End-Linie abdeckt.

### [52] Nascimento 2025 – Super-Resolution, UFPR-SR-Plates
- Datei: ✅ 52_Nascimento_2025_LP_Super-Resolution_UFPR-SR-Plates.pdf (Verlagsfassung, CC BY 4.0, 14 S.)
- bib: nascimento2025 · zitiert: 3.3
- Literatur: V. Nascimento, G. E. Lima, R. O. Ribeiro, W. R. Schwartz, R. Laroca, D. Menotti, „Toward Advancing License Plate Super-Resolution in Real-World Scenarios: A Dataset and Benchmark“, Journal of the Brazilian Computer Society, vol. 31, no. 1, 2025, doi:10.5753/jbcs.2025.5159.
- Nutzung: 3.4 Auflösung. Erkennungsrate 1,7 % bei niedriger Auflösung, 31,1 % im besten Fall mit Super-Resolution (LCDNet + MVCP).

### [53] Wojcik 2025 – LPLC (Lesbarkeit)
- Datei: ✅ 53_Wojcik_2025_LPLC_Legibility_Classification.pdf (arXiv:2508.18425v2, zitiert wird die SIBGRAPI-Fassung)
- bib: – · zitiert: nein
- Literatur: L. Wojcik, G. E. Lima, V. Nascimento, E. Nascimento Jr., R. Laroca, D. Menotti, „LPLC: A Dataset for License Plate Legibility Classification“, Proc. SIBGRAPI 2025, doi:10.1109/SIBGRAPI67909.2025.11223367.
- Nutzung: 3.4. Erkennung unlesbarer bzw. qualitativ schlechter Kennzeichen bleibt trotz Super-Resolution ungelöst.

### [54] Arth 2007 – Echtzeit-ALPR auf eingebetteter DSP-Plattform
- Datei: ✅ 54_Arth_2007_Real-Time_LPR_Embedded_DSP.pdf (Autorenfassung, 8 S., gefunden auf einer Kursseite der University of Western Ontario, zitiert wird die IEEE-Fassung)
- bib: – · zitiert: nein
- Literatur: C. Arth, F. Limberger, H. Bischof, „Real-Time License Plate Recognition on an Embedded DSP-Platform“, Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR), Minneapolis, 2007, pp. 1–8, doi:10.1109/CVPR.2007.383412.
- Gefunden über: Shashirangana [1], Ref. [106], S. 11221 (bewegte Fahrzeuge).
- Inhalt: Viola-Jones-Detektor (AdaBoost), regionsbasierte Segmentierung, SVM je Zeichen, Kalman-Tracker, Mehrheitsentscheid über Folgebilder. Abschn. 1: Bewegungsunschärfe mit Standard-Videokamera macht Zeichenerkennung bei hoher Geschwindigkeit fast unmöglich (deshalb nur Wohngebietstempo). Abschn. 4.2: Video von einer Fußgängerbrücke (erhöhte Perspektive), Kennzeichen ca. 90 × 30 px, wechselndes Wetter. Abschn. 4.3: Detektor auf 60 × 20 px trainiert, das reicht kaum für robuste Zeichenerkennung. Abschn. 4.4: Zeichen-Patches 6 × 9 px, größere Patches bringen < 1 %, begrenzend ist die Segmentierung bei niedriger Auflösung. Abschn. 5: niedrige Auflösung lässt sich teilweise durch Kombination mehrerer Folgebilder ausgleichen.
- Nutzung: Pixelgrößen als Vergleichswert zu TF1 (8.1), Bewegungsunschärfe (TF3), Mehrheitsentscheid über Folgebilder (eigene Pipeline/Tracking).

### [55] Silva & Jung 2017 – Echtzeit-ALPR für brasilianische Kennzeichen
- Datei: ✅ 55_Silva_Jung_2017_Real-Time_Brazilian_LPR_CNN.pdf (Verlagsfassung IEEE Xplore über h_da, 8 S.)
- bib: silva2017 · zitiert: 3.3
- Literatur: S. Montazzolli Silva, C. R. Jung, „Real-Time Brazilian License Plate Detection and Recognition Using Deep Convolutional Neural Networks“, Proc. 30th SIBGRAPI Conference on Graphics, Patterns and Images, Niterói, 2017, pp. 55–62, doi:10.1109/SIBGRAPI.2017.14.
- Gefunden über: Laroca 2021 [2], Ref. [6].
- Inhalt: S. 57 (Abschn. III-A): Deep-Learning-Detektoren tun sich mit kleinen Objekten schwer. Fast-YOLO nur auf Kennzeichen trainiert → Recall nur 82 %. Ursache: Bilder 1920 × 1080 werden auf 416 × 416 verkleinert, bei entfernten Autos wird das Kennzeichen dadurch undetektierbar. Lösung: größere Region um das Kennzeichen (Fahrzeugfront). S. 58 (Abschn. III-B): ein Fast-YOLO (2 Klassen) kaskadiert, erst Fahrzeugfront im Gesamtbild, dann Kennzeichen im Front-Ausschnitt, je Fahrzeug nur ein Kennzeichen. S. 60: Kaskade 99,51 % Recall. S. 55 (Abstract): alle 7 Zeichen richtig in 63,18 %, mind. 5 Zeichen in 97,39 %.
- Nutzung: 3.1 (Fahrzeug zuerst, Primärbeleg statt [2]), 3.3/8.1 (Verkleinerung macht entfernte Kennzeichen undetektierbar → Bezug zu TF1).

### [56] Xie 2018 – MD-YOLO, Kennzeichen mit Rotationswinkel
- Datei: ✅ 56_Xie_2018_CNN_Multi-Directional_LP_Detection.pdf (Verlagsfassung IEEE Xplore über h_da, 11 S.)
- bib: xie2018 · zitiert: 3.3
- Literatur: L. Xie, T. Ahmad, L. Jin, Y. Liu, S. Zhang, „A New CNN-Based Method for Multi-Directional Car License Plate Detection“, IEEE Transactions on Intelligent Transportation Systems, vol. 19, no. 2, pp. 507–517, 2018, doi:10.1109/TITS.2017.2784093.
- Gefunden über: Laroca 2021 [2], Ref. [36].
- Inhalt: S. 507 (Abstract): viele Verfahren funktionieren nur unter bestimmten Bedingungen oder starken Annahmen, versagen bei gedrehten Kennzeichen (Aufnahme per Hand durch Polizei, verschobene Kamera). S. 508 (Abschn. III-A): YOLO-basiertes MD-YOLO sagt zusätzlich den Rotationswinkel voraus. S. 511 (Abschn. III-C): vorgeschaltetes CNN bestimmt Aufmerksamkeitsbereich (2 × Breite × 3 × Höhe des Kennzeichens). S. 512: Vorwissen, dass zwischen zwei Kennzeichen immer Abstand besteht → Aufmerksamkeitsbereich enthält genau ein Kennzeichen. Abschn. IV: Datensätze AOLP, PKU, UCSD. S. 515 (Abschn. V): Stand der Technik bei der Genauigkeit, echtzeitfähig.
- Nutzung: 3.1 (gedrehte Kennzeichen / unkontrollierte Aufnahme). Kritik an Xie (nur eine Box pro Bild, Motorräder) ist Larocas eigene Aussage → [2, Abschn. 2.1].

### [57] Ismail 2025 – ALPR in In-the-Wild-Szenarien (Review)
- Datei: ✅ 57_Ismail_2025_ALPR_In-the-Wild_Review.pdf (Verlagsfassung IEEE Access, Open Access, CC BY)
- bib: ismail2025 · zitiert: 3.1
- Literatur: A. Ismail, M. Mehri, A. Sahbani, N. Essoukri Ben Amara, „Automatic License Plate Recognition in In-the-Wild Scenarios: A Comprehensive Review, Open Issues, and Future Directions“, IEEE Access, vol. 13, pp. 145387–145415, 2025, doi:10.1109/ACCESS.2025.3598971.
- Inhalt: S. 145387 (Abstract) und S. 145388 (Abschn. II): In-the-Wild = nicht spezialisierte Kameras, ausdrücklich auch an Drohnen; schräge Blickwinkel, ungeeignete Distanz, Unschärfe, geringe Auflösung. S. 145388 (Einleitung): CNN/RNN weiterhin Hauptstrom, Transformer zunehmend. S. 145410 (Abschn. VI-A, eigene Beobachtungen): zwei Stufen oder einheitliche Architektur; Erkennung häufig als Sequenztranskription mit CTC- oder Attention-Decoder, teils Rektifizierung (STN); Kennzeichen ohne Semantik, Szenentext-Modelle schneiden schlechter ab; Benchmarks nahe 99 %, datensatzübergreifend 63 % (Zahl übernommen aus Laroca 2022 = [28]); uneinheitliche Train/Test-Aufteilungen erschweren faire Vergleiche, keine standardisierte Evaluation. S. 145409 f. (Abschn. V-B/C): Datensatz-Bias und Near-Duplicates, nur nacherzählt aus Laroca (→ für 3.4 lieber [27]/[28] direkt).
- Nutzung: 3.1 (Methodenstand, Vergleichbarkeit, Generalisierung). Drohnen-/In-the-Wild-Definition für den Drohnen-Abschnitt.

### [58] Fakhrurroja 2023 – YOLOv8 und OCR mit Tello-Drohne
- Datei: ✅ 58_Fakhrurroja_2023_YOLOv8_OCR_Tello_Drone.pdf (Verlagsfassung IEEE Xplore über h_da, 6 S.)
- bib: fakhrurroja2023 · zitiert: 03_stand_der_forschung.tex (3.2)
- Literatur: H. Fakhrurroja, D. Pramesti, A. R. Hidayatullah, A. A. Fashihullisan, H. Bangkit, N. Ismail, „Automated License Plate Detection and Recognition using YOLOv8 and OCR With Tello Drone Camera“, Proc. International Conference on Computer, Control, Informatics and its Applications (IC3INA), 2023, pp. 206–211, doi:10.1109/IC3INA60834.2023.10285750.
- Gefunden über: Ismail 2025 [57], Ref. [29].
- Inhalt: S. 206 (Abstract): YOLOv8m (Roboflow-Daten) + OpenCV + Tesseract, DJI-Tello-Drohne, 50 Testfotos (Autos und Motorräder), Detektion 100 %, Zeichenerkennung 66 %. S. 210: Detektion klappt auch bei entfernten Fahrzeugen, Lesen nur bis 2–4 m Abstand. 17 Fehlschläge bei wenig Licht, Rest unscharf durch Flugbewegung. Keine Statistik, kleine Stichprobe.
- Nutzung: 3.2 (Drohnenstudie), 3.3 (Finden robuster als Lesen, Unschärfe durch Flugbewegung → TF1/TF3).

### [59] Tan 2026 – Drohne, Fahrzeuge auf Radwegen, Kennzeichen mit Entzerrung
- Datei: ✅ 59_Tan_2026_UAV_Non-Motorized_Lane_Encroachment_LPR.pdf (Verlagsfassung MDPI, Open Access, 32 S.)
- bib: tan2026 · zitiert: 03_stand_der_forschung.tex (3.2)
- Literatur: Z. Tan, Y. Tan, P. Lin, W. Su, T. He, W. Wu, „An Automated Detection Method for Motor Vehicles Encroaching on Non-Motorized Lanes Based on Unmanned Aerial Vehicle Imagery and Civilized Behavior Monitoring“, Sensors, vol. 26, no. 7, Art. 2027, 2026, doi:10.3390/s26072027.
- Gefunden über: Gemini-Liste von Simon (11.12.2026), geprüft.
- Inhalt: S. 1 (Abstract): YOLOv5n-OBB für gedrehte Kennzeichen, perspektivische Entzerrung, PP-OCRv4. S. 4 und 17: ca. 800 Bilder, davon ca. 500 aus Drohnensicht, mehrere Flughöhen und Neigungswinkel (keine Zahlen). S. 18: OCR-Vergleich LPRNet (Kennzeichen komplett richtig nur 40 %), EasyOCR, PaddleOCR. S. 26: Ablation, komplett richtig gelesene Kennzeichen 28,3 % → 43,3 % durch OBB → 69,17 % Gesamtsystem.
- Nutzung: 3.2. Ggf. 3.3 (Entzerrung bei Schrägansicht, TF2).

### [60] ZainEldin 2026 – Drohne zur Überwachung von Behindertenparkplätzen
- Datei: ✅ 60_ZainEldin_2026_Drone_LPR_Disability_Parking.pdf (Verlagsfassung MDPI, Open Access, 33 S.)
- bib: zaineldin2026 · zitiert: 03_stand_der_forschung.tex (3.2)
- Literatur: H. ZainEldin, T. A. Farrag, S. G. Eladl, M. Almaliki, M. Badawy, M. A. Elhosseini, „Smart Enforcement of Disability Parking: A Drone-Based License Plate Recognition and Staged Optimization Framework“, Urban Science, vol. 10, no. 4, Art. 212, 2026, doi:10.3390/urbansci10040212.
- Inhalt: Schwerpunkt Energie-/Einsatzoptimierung (Metaheuristiken, Simulation). S. 12 (Abschn. 3): Drohne für gute Kennzeichenbilder in 10 m Höhe positioniert. Eigene Erkennungsraten nicht gefunden (Zahlen im Related-Work-Teil stammen aus anderen Arbeiten!).
- Nutzung: 3.2 nur als Randnotiz (10 m).

### [vorgemerkt] Shen 2026 – Echtzeit-Kennzeichenerkennung von Drohnen mit Entschärfung und Entzerrung
- Datei: ❌ fehlt, SPIE Digital Library (h_da-Zugang).
- Literatur: Z. Shen, Y. Fang, C.-T. Wei, P. Zhou, Z. Hong, W. Lin, „Structure-aware motion deblurring and perspective rectification for real-time lightweight UAV license plate recognition“, Proc. SPIE 14176 (CVCI 2026), doi:10.1117/12.3109333.
- Laut Abstract (APIT-2026-Programm): DeblurGANv2, keypoint-basierte Perspektivkorrektur, CRNN/CTC, 3000 UAV-Bilder, 85,0 % Genauigkeit, 74,6 % Recall, 21 FPS auf Jetson Xavier NX, keine Flughöhen. Geminis „86,2 % mit RT-DETR + Restormer + SATRN“ nicht belegt.

### [61] Ai 2026 – Erkennbarkeitsraum und Flugbahnplanung für Drohnen
- Datei: ✅ 61_Ai_2026_Recognition-Feasible-Space_UAV_Planning.pdf (Verlagsfassung Frontiers, Open Access, 24 S.)
- bib: ai2026uav · zitiert: nein
- Literatur: Y. Ai, L. Zhang, X. Liao, S. Cheng, H. Ding, Y. Li, X. Shi, L. Shen, „Recognition-feasible-space-driven adaptive potential-field planning for UAVs under imaging and visibility constraints“, Frontiers in Physics, vol. 14, Art. 1960371, 2026, doi:10.3389/fphy.2026.1960371.
- Gefunden über: Prüfbericht 14.12.2026 (Abgrenzung der Neuheit, Abschn. 2.3.5).
- Inhalt: NOCH NICHT GEPRÜFT. Laut Prüfbericht: reale Aufnahmen, Geometrie, Detektionskonfidenz, Pixelfläche und Winkel für die Flugwegplanung (Abschn. 2.3.5). Vor dem Zitieren Seiten/Abschnitte gegen das PDF prüfen.
- Nutzung: 3.2/8.1 (Abgrenzung: Flugbahnplanung statt Grenzwertermittlung).

### [62] Barer 2021 – Drohnenbasierte Parkraumüberwachung
- Datei: ✅ 62_Barer_2021_Drone-Based_Parking_Enforcement.pdf (Konferenzpapier, 6 S., Studierendenprojekt SUNY Binghamton)
- bib: barer2021parking · zitiert: nein
- Literatur: S. Barer, L. Benack, J. Congdon, A. Rizopoulos, I. Yuan, Y. Wang, „Drone-Based Parking Enforcement“, Proc. Annual General Donald R. Keith Memorial Conference, West Point, NY, 29.04.2021.
- Inhalt: Abstract: LPR auf dem Kamerabild einer Quadrokopter-Drohne (DJI Mavic 2 Pro), Datenbank registrierter Fahrzeuge. Testmatrix Flughöhe 5–9 ft und Abstand zur Stellplatzkante 3–10 ft. Beste Kombination 7 ft Höhe und 4 ft Abstand: 85,71 % korrekt erkannte Zeichen, 100 % richtige Zeichenanzahl. Höhere Flughöhen führen zu mehr Nicht-Erkennungen, Erklärung: Verzerrung des Kennzeichens durch den Blickwinkel. Kleine Studierendenarbeit, keine Statistik, nur sehr geringe Höhen.
- Nutzung: 3.2 (Drohnenstudie mit variierter Flughöhe), 8.1 (nur als Hinweis, kein belastbarer Grenzwert). Seitenzahlen genau gegen PDF prüfen.

### [63] Gong 2024 – LPBlur, Deblurring echter Kennzeichen
- Datei: ✅ 63_Gong_2024_LPBlur_Realistic_LP_Deblurring_IJCAI.pdf (IJCAI-Verlagsfassung, 9 S., zitiert, Seiten 776–784). Zusätzlich 63_Gong_2024_LPBlur_Realistic_LP_Deblurring.pdf (arXiv v2, Seitenzählung kann abweichen → nach Abschnitt zitieren)
- bib: gong2024 · zitiert: nein
- Literatur: H. Gong, Y. Feng, Z. Zhang, X. Hou, J. Liu, S. Huang, H. Liu, „A Dataset and Model for Realistic License Plate Deblurring“, Proc. 33rd IJCAI, 2024, pp. 776–784, doi:10.24963/ijcai.2024/86.
- Inhalt: Abstract: Bewegungsunschärfe schneller Fahrzeuge macht Kennzeichen unlesbar. Synthetische Unschärfe in bisherigen Datensätzen, deren Wirksamkeit in der Realität unbewiesen ist. LPBlur: 10.288 gepaarte scharfe/unscharfe Bilder (Zwei-Kamera-System, reale Straßenszenen). Modell LPDGAN. Feste Kamera, keine Drohnen.
- Nutzung: 3.4 (Grenze synthetischer Unschärfe, Bezug zu TF3), 4.5 (Störungsmodelle), 8.2 (Grenzen der Simulation).

### [64] Chabok 2013 – Bewegungsbedingte Verzerrung bei UAV-Aufnahmen
- Datei: ✅ 64_Chabok_2013_UAV_Motion_Distortions.pdf (Verlagsfassung ISPRS Archives, Open Access, 7 S.)
- bib: chabok2013 · zitiert: nein
- Literatur: M. Chabok, „Eliminating and Modelling Non-metric Camera Sensor Distortions Caused by Sidewise and Forward Motion of the UAV“, Int. Arch. Photogramm. Remote Sens. Spatial Inf. Sci., vol. XL-1/W2, pp. 73–79, 2013, doi:10.5194/isprsarchives-XL-1-W2-73-2013.
- Inhalt: Abstract: Bewegung der UAV durch Turbulenz wirkt auf Sensor und Bildgeometrie, Rolling-Shutter-Verzerrung bei SLR-Kameras. Schwerpunkt Photogrammetrie/Kalibrierung, nicht Unschärfe als Erkennungsproblem. Für Bewegungsunschärfe in Pixeln besser ergänzen: Sieberth, Wackrow, Chandler, ISPRS Archives XL-1/W2:361–366, 2013, doi:10.5194/isprsarchives-XL-1-W2-361-2013.
- Nutzung: 3.4 (Flugbewegung verursacht Bildfehler, TF3), nur als Randbeleg.

### [65] Zhao 2018 – Bewertungsmethodik für Kennzeichenerkennungssysteme
- Datei: ✅ 65_Zhao_2018_Evaluation_Methodology_LPR_Systems.pdf (Verlagsfassung IET/Wiley über h_da, 11 S.). Die Link-Datei 65_…url ist überflüssig und kann gelöscht werden.
- bib: zhao2018 · zitiert: 03_stand_der_forschung.tex (3.x)
- Literatur: Y. Zhao, Z. Yu, X. Li, „Evaluation methodology for license plate recognition systems and experimental results“, IET Intelligent Transport Systems, vol. 12, no. 5, pp. 375–385, 2018, doi:10.1049/iet-its.2017.0138.
- Inhalt (geprüft 14.12.2026): Abstract: Bilddatenbank für chinesische Kennzeichen und Testprotokoll (LPRST), erste offene Bewertung kommerzieller Systeme. Tab. 1 (Abschn. 2): Datensätze mit je einem veränderten Attribut, u. a. Zeichenhöhe 9–36 px (2.800 Bilder), Perspektivwinkel, Out-of-Focus-Radius 1–10 px (1.000), lineare Bewegungsunschärfe 1–20 px (2.000). Abschn. 3: Testdesign (Ort/Finden und Erkennung getrennt ausgewertet, Abschn. 3.1 Testprinzipien). Abschn. 4: fünf kommerzielle Systeme, Ergebnisse. Nur chinesische Kennzeichen, Bilder synthetisch aus Datenbank erzeugt.
- Nutzung: 3.3 (TF1 bis TF3, Auswertung nach einzelnen Faktoren), Abgrenzung: andere Kennzeichenformate. Die Zitatstelle „Tab. 1 und Abschn. 3“ in Kapitel 3 passt zu den Inhalten.
