# DE Power Forecast

Prognosen für die deutsche Solar-, Wind-an-Land- und Wind-auf-See-Erzeugung
(Intraday und Day-Ahead, mit Unsicherheitsband), gegen die Prognosen der
Übertragungsnetzbetreiber ausgewertet.

**Stand: Datenbasis.** Dieses Repo sammelt zuerst die Daten, vollautomatisch in
GitHub Actions. Modell und Website bauen darauf auf.

## Backtest-Regel

Jeder Wert trägt den Zeitpunkt, ab dem er verfügbar war. Eine Prognose, die um
T erstellt wird, darf nur Werte mit `seen_at` bzw. `available_at` ≤ T benutzen.
Ohne diese Regel sieht jeder Backtest besser aus, als das Modell live je sein wird.
`dpf/vintage.py` setzt das um (`as_of`, `asof_join`) und ist getestet.
Der Intraday-Backtest `backtest-id` rechnet noch auf archivierten Endständen. Was das ausmacht,
misst `backtest-pit` (unten, Point-in-Time-Check).

## Was läuft wo

```mermaid
flowchart LR
  E[ENTSO-E<br/>A75 Ist, A69 ÜNB-Prognosen] --> R
  O[Open-Meteo<br/>ECMWF IFS, ICON-D2, ICON-EU] --> R
  O --> W
  E --> D
  C[Energy-Charts<br/>installierte Leistung] --> D
  R[Record<br/>alle 15 min] --> H[(Hugging Face Dataset<br/>öffentlich, Parquet)]
  D[Daily<br/>03:41 UTC] --> H
  W[Weather backfill<br/>stündlich bis komplett] --> H
```

| Workflow | Zeitplan | Aufgabe |
|---|---|---|
| `record.yml` | alle 15 min | ENTSO-E-Ist (letzte 6 h) und ÜNB-Prognosen (Day-Ahead, Intraday, aktuell) für DE und die vier Regelzonen; nur neue oder geänderte Werte landen mit Zeitstempel im Vintage-Log. Jeder neue Wettermodelllauf wird einmal gespeichert. |
| `daily.yml` | täglich | ENTSO-E-Monatsdateien: letzte 35 Tage neu (Messwerte ersetzen vorläufige), Historie ab 2024-01 wird aufgefüllt. Installierte Leistung als datierter Snapshot. Health-Check. Alle 30 Tage wird die Versionsgeschichte des Datasets zusammengefasst; vorher bekommt der aktuelle Stand den Tag `snapshot-JJJJ-MM-TT`. |
| `weather-backfill.yml` | stündlich | Wetterhistorie: erst Previous-Runs-Vintages ab 2024-01, dann jeder archivierte Modelllauf. Eigenes Tageslimit (8.000 von 10.000 Open-Meteo-Calls), macht nach Abbruch dort weiter, wo er aufgehört hat. |
| `model.yml` | wöchentlich | Backtests der Day-Ahead- und Intraday-Modelle gegen die ÜNB-Prognosen. |
| `keepalive.yml` | wöchentlich | Verhindert, dass GitHub die Workflows nach 60 Tagen ohne Commit abschaltet: schaltet sie per API wieder ein und macht einen leeren Commit, wenn 45 Tage lang keiner kam. Die Jobs schreiben nur nach Hugging Face, das zählt für GitHub nicht als Aktivität. |

Nach dem Daily-Job rechnet `python -m dpf report` den Vergleichsbericht (`reports/baseline.json` im Dataset):
die Messlatte, die das Modell schlagen muss.

| Produkt | Vergleich | Hinweis |
|---|---|---|
| Day-Ahead | ÜNB-Day-Ahead (A01), gleiche Viertelstunde vorgestern, Mittel der letzten 14 Tage | ÜNB-Prognose erscheint erst 18:00 am Vortag, also nach unserem Abgabezeitpunkt |
| Intraday, 15 min bis 8 h | neueste veröffentlichte ÜNB-Prognose (Intraday A40 ab 08:00, sonst Day-Ahead), dieselbe plus ihr letzter bekannter Fehler, Persistenz | Istwert gilt 1 h nach Ende der Viertelstunde als bekannt |

Alle Vergleiche eines Produkts laufen auf denselben Viertelstunden. Grenzen stehen im Bericht selbst:
Die Historie nutzt die heutigen, gemessenen Istwerte, und Solar-„Ist“ ist in Deutschland eine Hochrechnung der ÜNB.

## Modell v1: Day-Ahead

Prognose für jede Viertelstunde des Liefertags, ausgegeben um 11:00 am Vortag (vor der
Day-Ahead-Auktion um 12:00), als P10 / P50 / P90. Eingaben: ICON-EU-Vorhersagen, die mindestens
48 h vor ihrer Gültigkeit gemacht wurden, an 16 Punkten, dazu Sonnenstand und Kalender.
Gradient Boosting (LightGBM) je Technologie auf den Kapazitätsfaktor, feste Einstellungen.
`features.build` bricht ab, sobald ein Wetterwert nach der Ausgabezeit veröffentlicht wäre.

Walk-forward-Backtest 09/2025 bis 08/2026 (jeder Monat mit einem Modell, das nur ältere Daten
kannte), mittlerer absoluter Fehler in % der installierten Leistung:

| | Solar | Wind an Land | Wind auf See |
|---|---|---|---|
| Modell v1 (Wetter ≥ 48 h alt) | 1,03 % | 3,40 % | 8,80 % |
| ÜNB Day-Ahead (erscheint 18:00, 7 h später) | 0,61 % | 1,86 % | 5,40 % |
| gleiche Viertelstunde vorgestern | 2,19 % | 12,59 % | 22,07 % |

Das P10–P90-Band enthält 77–82 % der Istwerte (Ziel 80 %). v1 schlägt einfache Regeln deutlich,
verliert aber gegen die ÜNB. Der Hauptgrund ist das Alter der Wetterdaten: v1 nutzt Läufe von
vor ≥ 48 h, die ÜNB rechnen um 18:00 mit den neuesten. v1b nimmt die neuesten Läufe, die um
11:00 verfügbar sind (ECMWF 00 UTC), sobald deren Archiv komplett ist.
`python -m dpf backtest-da` (wöchentlich, `model.yml`) schreibt `reports/model_da.json`.

## Modell v2: Intraday

Ausgabe jede Viertelstunde, Ziel 15 min bis 8 h voraus. v2 sagt den Fehler der neuesten
veröffentlichten ÜNB-Prognose voraus (Intraday ab 08:00, sonst Day-Ahead) und korrigiert sie.
Eingaben: letzte bekannte Istwerte (Viertelstunde, die ≥ 1 h vor Ausgabe endete), die Fehler der
ÜNB-Prognose in den Stunden davor, Sonnenstand, Kalender. Noch kein Wetter.

Walk-forward 09/2025 bis 08/2026 auf archivierten Endständen, Fehler in % der installierten Leistung,
alle Spalten auf denselben (Ausgabezeit, Ziel)-Paaren:

| Vorlauf | Solar v2 | Solar ÜNB | Solar ÜNB + letzter Fehler | Wind an Land v2 | ÜNB | ÜNB + Fehler | Wind auf See v2 | ÜNB | ÜNB + Fehler |
|---|---|---|---|---|---|---|---|---|---|
| 15 min | 0,29 % | 0,54 % | 0,38 % | 0,91 % | 1,59 % | 0,93 % | 3,20 % | 4,91 % | 3,20 % |
| 1 h | 0,37 % | 0,55 % | 0,52 % | 1,09 % | 1,62 % | 1,21 % | 3,71 % | 4,95 % | 3,94 % |
| 4 h | 0,52 % | 0,58 % | 0,86 % | 1,49 % | 1,68 % | 1,83 % | 4,67 % | 5,07 % | 5,56 % |
| 8 h | 0,61 % | 0,66 % | 1,06 % | 1,65 % | 1,71 % | 2,13 % | 5,02 % | 5,22 % | 6,36 % |

v2 ist bei jedem Vorlauf mindestens so gut wie die beste einfache Regel und schlägt die
veröffentlichten starren ÜNB-Prognosen bei 15 min um 35–46 %. Das P10–P90-Band trifft 78–80 %.

**Strengerer Gegner: die laufend aktualisierte ÜNB-Prognose (A18).** Im Archiv (ENTSO-E, identisch
bei Energy-Charts als „current“) liegt nur ihre Endfassung, die noch bis nach Lieferbeginn überarbeitet
wird. Gegen sie, ebenfalls auf Endständen:

| Vorlauf | Solar v2 / A18-Endfassung | Wind an Land | Wind auf See |
|---|---|---|---|
| 15 min | **0,29 %** / 0,40 % | 0,91 % / **0,84 %** | **3,20 %** / 3,70 % |
| 30 min | **0,32 %** / 0,40 % | 0,98 % / **0,84 %** | **3,37 %** / 3,70 % |
| 1 h | **0,37 %** / 0,40 % | 1,09 % / **0,84 %** | 3,71 % / 3,70 % |

Beide Seiten nutzen hier Wissen, das es zur Ausgabezeit noch nicht gab. Fair ist erst der
Point-in-Time-Check.
`python -m dpf backtest-id` (wöchentlich, `model.yml`) schreibt `reports/model_id.json`.

### Point-in-Time-Check

Seit 30.09.2026 speichert `record.yml` jede Version mit `seen_at`. `python -m dpf backtest-pit`
(wöchentlich) gibt v2 genau das, was zur Ausgabezeit öffentlich war: Istwerte, A01/A40 und
installierte Leistung im damaligen Stand, Trainingslabels älter als jede Testausgabe. Gegner ist
die A18 im Stand zur Ausgabezeit. 01.10.–02.12.2026 (63 Tage), nur Viertelstunden, für die es
zur Ausgabezeit eine A18 gab:

| Vorlauf | Solar v2 / A18 | Wind an Land | Wind auf See |
|---|---|---|---|
| 15 min | **0,26 %** / 0,32 % | 0,83 % / 0,92 % | **3,31 %** / 4,73 % |
| 30 min | **0,27 %** / 0,32 % | 0,88 % / 0,95 % | **3,48 %** / 4,81 % |
| 1 h | 0,27 % / 0,31 % | 0,99 % / 0,99 % | **3,84 %** / 4,97 % |
| 4 h | 0,14 % / 0,15 % | 1,29 % / **1,12 %** | **5,06 %** / 5,89 % |

Fett: Unterschied belegt (|t| > 2). Woher der Vorsprung kommt: Die öffentliche A18 ist oft alt
oder fehlt, und die Fehler der ÜNB halten an. Bei Wind auf See liegen alle ÜNB-Prognosen im
Winterhalbjahr systematisch rund 300 MW zu niedrig. Gegen eine A18, die um ihren Fehler der
letzten vier Wochen bereinigt ist, bleiben bei 15 min −20 % statt −30 %. Bei Wind an Land ist
die A18 frisch, dort ist kein Vorsprung belegt.

Der Recorder sieht die A18 nur alle 15 min. Schlägt man sie 15 min später nach (zugunsten der
ÜNB), bleiben bei 15 min: Solar −15 %, Wind auf See −29 %, Wind an Land −7 % (nicht belegt).

Was die Endstände im normalen Backtest wert sind, gleiche Zeilen, 15 min: Solar 0,19 → 0,21 %,
Wind an Land 0,71 → 0,79 %, Wind auf See 3,20 → 3,31 %. Größter Posten sind die Istwerte
(vorläufig oder noch gar nicht da), bei Wind an Land kommt die A40 dazu, die gegen 09:45 noch
einmal überarbeitet wird. Trainingsgrenze und Kapazitäts-Snapshots ändern nichts. Der Backtest
oben ist bei 15 min also 3–12 % zu optimistisch, bei längeren Vorläufen weniger.

Grenzen: zwei Monate Herbst. Fehlt zur Ausgabezeit der letzte Istwert (1–10 % der Ausgaben),
ist v2 schlechter als die A18; einen Rückfall darauf gibt es noch nicht.
`reports/model_id_pit.json`.

Kein Rechner muss dafür laufen. Secrets: `ENTSOE_API_KEY`, `HF_TOKEN` (Repository → Settings → Secrets and variables → Actions).

## Daten

Öffentlich auf Hugging Face: [akderekaan/de-power-forecast-data](https://huggingface.co/datasets/akderekaan/de-power-forecast-data).
Layout, Spalten und Lizenzen stehen in der Dataset-Card (`dpf/dataset_card.md`).
Stand der Jobs: `status.json` und `state/*.json` im Dataset.

**Versionen.** Jeder Job-Lauf ist ein Commit im Dataset; wer Daten liest, kann sich den Commit-Hash merken und genau diesen Stand später wieder laden (`revision=`). Damit die Historie nicht ins Unendliche wächst, fasst der Daily-Job sie alle 30 Tage zusammen. Vorher setzt er den Tag `snapshot-JJJJ-MM-TT` auf den letzten Stand. Der Tag hält diesen Commit und alle davor fest, daher bleibt jeder Hash seit der vorigen Zusammenfassung ladbar. Ohne Tag wird nicht zusammengefasst. Liste der Tags: `state/daily.json`, Feld `snapshots`. Hashes von vor dem 30.10.2026 sind verloren.

| Quelle | Inhalt | Verfügbar ab |
|---|---|---|
| ENTSO-E A75 | Ist-Erzeugung Solar, Wind an Land, Wind auf See, 15 min | ca. 20–50 min nach Viertelstunde, später durch Messwerte korrigiert |
| ENTSO-E A69 | ÜNB-Prognosen Day-Ahead (A01), Intraday (A40), aktuell (A18) | 18:00 D-1, 08:00 D, laufend |
| Open-Meteo | 16 Punkte (13 Regionen an Land, 3 Offshore-Standorte), 10 Variablen je Modell | Lauf + 1,5 h (ICON-D2) bis + 7,5 h (ECMWF) |
| Energy-Charts | installierte Leistung je Monat | monatlich, rückwirkend revidiert |

## Lokal

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest -q
```

Ein Job gegen einen lokalen Ordner statt Hugging Face:

```powershell
$env:DPF_STORE = "local:./local-store"; $env:ENTSOE_API_KEY = "..."
python -m dpf record
```

## Lizenz

Code: MIT. Daten: CC BY 4.0 mit Quellenangabe (ENTSO-E Transparency Platform, Open-Meteo, Energy-Charts).
