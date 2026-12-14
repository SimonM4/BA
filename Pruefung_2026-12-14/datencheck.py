"""Rechnet den Pilotversuch vom 28.10.2026 nach. Python 3, nur Standardbibliothek.
Aufruf: python Pruefung_2026-12-14/datencheck.py
Schreibt nur aggregierte Werte und interne Datei-IDs in diesen Ordner.
Keine Inferenz, keine Bildinhalte oder Kennzeichen im Bericht.
"""
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict, Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
RUN = ROOT / 'Tests/pipeline_test_20261028_191444'
DS = ROOT / 'Daten/kennzeichen_detection_dataset'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=';'))


def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter=';')
        w.writeheader()
        w.writerows(rows)


def normalize(x):
    return x.upper().translate(str.maketrans('', '', '- _'))


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(row[j]+1, nxt[-1]+1, row[j-1]+(x != y)))
        row = nxt
    return row[-1]


def wilson(k, n):
    z = statistics.NormalDist().inv_cdf(.975)
    m = (k + z*z/2)/(n+z*z)
    r = z*math.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return max(0, m-r), min(1, m+r)


def rate(k, n):
    lo, hi = wilson(k, n)
    return (f'{k}/{n} = {100*k/n:.2f} % [{100*lo:.2f}, {100*hi:.2f}]').replace('.', ',')


def compare(values, reference):
    for key, value in values.items():
        if not math.isclose(value, reference[key], abs_tol=1e-10):
            raise ValueError((key, value, reference[key]))


def splits():
    by_hash = defaultdict(list)
    for split in ('test', 'train', 'val'):
        imgs = [p for p in (DS/'images'/split).iterdir()
                if p.suffix.lower() in {'.jpg', '.png', '.jpeg', '.bmp', '.webp'}]
        print(split, len(imgs), Counter(p.suffix for p in imgs))
        for p in imgs:
            by_hash[hashlib.sha256(p.read_bytes()).digest()].append(p)
    duplicates = []
    for group in by_hash.values():
        for p in group:
            if p.parent.name != 'test':
                continue
            for other in group:
                if other.parent.name != 'test':
                    duplicates.append(dict(Test=p.name, Split=other.parent.name, Kopie=other.name))
    if duplicates:
        write('identische_bilder.csv', sorted(duplicates, key=lambda x: x['Test']))
    return {r['Test'] for r in duplicates}


def main():
    report = json.loads((RUN/'ergebnisse.json').read_text(encoding='utf-8-sig'))
    sim = read(RUN/'simulation_details.csv')
    gt = {r['datei']:normalize(r['text']) for r in read(ROOT/'Daten/kennzeichen_text_gt.csv')}
    original = {r['bild']:r for r in sim if r['gruppe']=='aufloesung' and r['stufe']=='original'}
    duplicates = splits()
    print('Testbilder mit identischer Kopie, davon Simulation, davon OCR:',
          len(duplicates), len(duplicates & original.keys()), len(duplicates & gt.keys()))
    print('Referenztexte, verschiedene Texte, haeufigstes Praefix (3 Zeichen):',
          len(gt), len(set(gt.values())), Counter(x[:3] for x in gt.values()).most_common(1)[0][1])
    labels = [(p, p.read_text().strip().splitlines()) for p in (DS/'labels/test').glob('*.txt')]
    print('Testlabels pro Datei:', Counter(len(v) for p,v in labels), 'Boxen:', sum(len(v) for p,v in labels))
    print('Testdateien ohne Simulationszeile:', [(p.name,len(v)) for p,v in labels if p.stem+'.jpg' not in original])
    print('Originalhoehen OCR:',sorted(float(original[k]['kz_hoehe_px']) for k in gt))
    groups = defaultdict(list)
    for row in sim:
        g, b, s = row['gruppe'], row['basis'], row['stufe']
        groups[g,b,s].append(row)
        if g=='aufloesung' and float(original[row['bild']]['kz_hoehe_px'])>=20 and (s=='original' or float(s)<=20):
            groups['aufloesung_fest',b,s].append(row)
        if row['bild'] in gt:
            y = gt[row['bild']]
            assert y == normalize(row['wahr']) and len(y)==int(row['zeichen'])
            for t in ('ocr','e2e'):
                pred = normalize(row[t+'_gelesen'])
                assert (pred==y)==int(row[t+'_exakt']) and distance(y,pred)==int(row[t+'_fehler'])
        else:
            assert not row['wahr']
    rows = []
    for target in report['simulation']['zeilen']:
        g,b,s = (str(target[k]) for k in ('gruppe','basis','stufe'))
        data = groups[g,b,s]
        n = len(data)
        assert len({r['bild'] for r in data})==n
        texts = [r for r in data if r['wahr']]
        chars = sum(int(r['zeichen']) for r in texts)
        hits = sum(int(r['gefunden']) for r in data)
        fp = sum(int(r['fehlalarme']) for r in data)
        values = dict(n_detektion=n, recall_stufe2=hits/n, fehlalarme_pro_bild=fp/n,
                      kz_hoehe_median_px=statistics.median(float(r['kz_hoehe_px']) for r in data),
                      n_ocr=len(texts))
        unique = [r for r in data if r['bild'] not in duplicates]
        result = dict(Reihe=g, Basis=b, Stufe=s, Detektion=rate(hits,n),
                      Ohne_exakte_Train_Val_Kopien=rate(sum(int(r['gefunden']) for r in unique), len(unique)),
                      Fehlalarme=fp, Zeichen=chars)
        for t in ('ocr','e2e'):
            k = sum(int(r[t+'_exakt']) for r in texts)
            errors = sum(int(r[t+'_fehler']) for r in texts)
            values[t+'_exakt'],values[t+'_cer'] = k/len(texts),errors/chars
            result[t+'_exakt'] = rate(k,len(texts))
            result[t+'_Zeichenfehler'] = errors
            result[t+'_CER'] = f'{errors/chars:.2%}'.replace('.',',')
        compare(values,target)
        rows.append(result)
    assert len(rows)==len(groups)
    write('pilotwerte.csv', rows)
    print('Gepruefte Zeilen, davon mit Text, Gruppen:',len(sim),sum(bool(r['wahr']) for r in sim),len(rows))
    for r in rows:
        if r['Reihe']=='aufloesung_fest' or (r['Reihe']=='aufloesung' and r['Stufe']=='original'):
            print(*r.values())
    mrt = read(RUN/'mrtmd_details.csv')
    valid = [r for r in mrt if r['wahr'].strip().upper()!='NRNP' and float(r['kz_breite_px'])>=2.5*float(r['kz_hoehe_px'])]
    for ref in report['mrtmd']['pro_aufloesung']:
        d = [r for r in valid if r['aufloesung']==ref['aufloesung']]
        compare(dict(n=len(d), exakt=sum(int(r['exakt']) for r in d)/len(d),
                     cer=sum(int(r['fehler']) for r in d)/sum(int(r['zeichen']) for r in d)),ref)
    print('MRTMD:',len(mrt),len(valid))
    for n in (13,35,73,100,129):
        print(n,rate(n,n),[next((k for k in range(n+1) if wilson(k,n)[0]>=p),None) for p in (.90,.95)])


if __name__ == '__main__':
    main()
