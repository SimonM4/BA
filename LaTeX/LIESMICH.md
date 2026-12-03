# Bachelorarbeit in LaTeX (h_da-FBI-Template)

Grundlage: offizielles LaTeX-Template des Fachbereichs Informatik der h_da
(https://github.com/mbredel/thesis-template, GPL, siehe `LICENSE`).

## Übersetzen

    latexmk -pdf thesis.tex

Das läuft pdfLaTeX und Biber so oft wie nötig. In TeXstudio: Standard-Compiler
„LatexMk“ bzw. Literaturverzeichnis-Programm „Biber“ einstellen. In Overleaf
den ganzen Ordner hochladen; Biber erkennt Overleaf selbst.

Benötigt eine vollständige TeX-Distribution (MiKTeX installiert fehlende
Pakete automatisch nach), u. a. biblatex-ieee, siunitx, tikz, beramono.

## Wo steht was?

| Datei / Ordner             | Inhalt |
|----------------------------|--------|
| `thesis.tex`               | Hauptdatei: Reihenfolge von Titelblatt, Verzeichnissen, Kapiteln, Anhang, Literatur |
| `hdathesis-config.tex`     | Titel, Name, Matrikelnummer, Referent, Korreferent, Abgabedatum (Platzhalter in [ ] ausfüllen) |
| `ba-einstellungen.tex`     | Eigene Ergänzungen: siunitx, TikZ, graue Arbeitshinweise, feste Quellennummern |
| `kapitel/`                 | Ein Datei pro Kapitel; Abschnitt 2.1.2 in `02_grundlagen_abbildungsgeometrie.tex` |
| `abbildungen/`             | Eigene Abbildungen (TikZ) |
| `literatur.bib`            | Alle Quellen, jeweils mit fester Nummer im Feld `shorthand` |
| `frontbackmatter/`         | Erklärung, Zusammenfassung, Abstract, Verzeichnisse, Abkürzungen |
| `gfx/`                     | Logos für das Titelblatt |

## Feste Quellennummern

Jede Quelle trägt in `literatur.bib` die Nummer aus `C:\BA\Quellen`
(z. B. `shorthand = {12}` für Colomina & Molina). Zitiert wird mit dem
Schlüssel, z. B. `\cite{colomina2014}` → [12], mit Fundstelle
`\cite[Gl.~(2.60)]{szeliski2022}` → [32, Gl. (2.60)]. Das Literaturverzeichnis
ist nach diesen Nummern sortiert; nicht zitierte Nummern fehlen dort.

## Arbeitshinweise

Die grauen Kästen enthalten die Hinweise aus der Word-Gliederung. Text einfach
darunter schreiben und den `\hinweis{...}` löschen, wenn der Abschnitt fertig
ist. Alle auf einmal ausblenden: in `ba-einstellungen.tex` `\hinweisetrue`
durch `\hinweisefalse` ersetzen.

## Abkürzungen

In `frontbackmatter/Acronyms.tex` eintragen; im Text `\ac{CNN}` (erste
Verwendung ausgeschrieben), `\acs{CNN}` (nur Kurzform). Im Verzeichnis
erscheinen nur verwendete Abkürzungen.
