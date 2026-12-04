# DE Power Forecast

Prognosen für die deutsche Solar-, Wind-an-Land- und Wind-auf-See-Erzeugung
(Day-Ahead und Intraday, mit Unsicherheitsband), ausgewertet gegen die Prognosen der
Übertragungsnetzbetreiber. Daten, Backtests und Reports laufen vollautomatisch in GitHub Actions.

## Backtest-Regel

Jeder Wert trägt den Zeitpunkt, ab dem er verfügbar war. Eine Prognose, die um T erstellt
wird, darf nur Werte mit `seen_at` bzw. `available_at` ≤ T benutzen. `dpf/vintage.py` setzt
das um (`as_of`, `asof_join`). Für Intraday geht das lückenlos ab 01.10.2026, seit der
Recorder jede Version mitschreibt; davor gibt es nur archivierte Endstände.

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
| `daily.yml` | täglich | ENTSO-E-Monatsdateien: letzte 35 Tage neu (Messwerte ersetzen vorläufige), Historie ab 2024-01. Installierte Leistung als datierter Snapshot. Health-Check. Alle 30 Tage wird die Versionsgeschichte des Datasets zusammengefasst. |
| `weather-backfill.yml` | stündlich | Wetterhistorie: erst Previous-Runs-Vintages ab 2024-01, dann jeder archivierte Modelllauf. Eigenes Tageslimit (8.000 von 10.000 Open-Meteo-Calls), macht nach Abbruch dort weiter, wo er aufgehört hat. |
| `model.yml` | wöchentlich | Backtests Day-Ahead und Intraday, Intraday zusätzlich point-in-time. |
| `keepalive.yml` | wöchentlich | GitHub schaltet Workflows nach 60 Tagen ohne Commit ab. Die Jobs schreiben nur nach Hugging Face, deshalb schaltet dieser Job sie per API wieder ein und macht nach 45 Tagen ohne Commit einen leeren. |

Secrets: `ENTSOE_API_KEY`, `HF_TOKEN` (Repository → Settings → Secrets and variables → Actions).

Nach dem Daily-Job rechnet `python -m dpf report` die Vergleichswerte (`reports/baseline.json`):

| Produkt | Vergleich | Hinweis |
|---|---|---|
| Day-Ahead | ÜNB-Day-Ahead (A01), gleiche Viertelstunde vorgestern, Mittel der letzten 14 Tage | A01 erscheint erst 18:00 am Vortag, nach unserem Abgabezeitpunkt |
| Intraday, 15 min bis 8 h | neueste veröffentlichte ÜNB-Prognose (A40 ab 08:00, sonst A01), dieselbe plus ihr letzter bekannter Fehler, Persistenz | Istwert gilt 1 h nach Ende der Viertelstunde als bekannt |

Alle Vergleiche eines Produkts laufen auf denselben Viertelstunden. Solar-„Ist“ ist in
Deutschland eine Hochrechnung der ÜNB.

## Modell v1: Day-Ahead

Prognose für jede Viertelstunde des Liefertags, ausgegeben um 11:00 am Vortag (vor der
Day-Ahead-Auktion um 12:00), als P10 / P50 / P90. Eingaben: ICON-EU-Vorhersagen, die mindestens
48 h vor ihrer Gültigkeit gemacht wurden, an 16 Punkten, dazu Sonnenstand und Kalender.
LightGBM je Technologie auf den Kapazitätsfaktor. `features.build` bricht ab, sobald ein
Wetterwert nach der Ausgabezeit veröffentlicht wäre.

Walk-forward 09/2025 bis 08/2026, mittlerer absoluter Fehler in % der installierten Leistung:

| | Solar | Wind an Land | Wind auf See |
|---|---|---|---|
| v1 (Wetter ≥ 48 h alt) | 1,03 % | 3,40 % | 8,80 % |
| ÜNB Day-Ahead (erscheint 7 h später) | 0,61 % | 1,86 % | 5,40 % |
| gleiche Viertelstunde vorgestern | 2,19 % | 12,59 % | 22,07 % |

Das P10–P90-Band enthält 77–82 % der Istwerte (Ziel 80 %). v1 ist deutlich besser als einfache
Regeln, aber schlechter als die ÜNB, vor allem weil die Wetterdaten ≥ 48 h alt sind. v1b nimmt
die neuesten Läufe, die um 11:00 verfügbar sind (ECMWF 00 UTC), sobald deren Archiv komplett ist.
`python -m dpf backtest-da` schreibt `reports/model_da.json`.

## Modell v2: Intraday

Ausgabe jede Viertelstunde, 15 min bis 8 h voraus. v2 sagt den Fehler der neuesten
veröffentlichten ÜNB-Prognose voraus (A40 ab 08:00, sonst A01) und korrigiert sie. Eingaben:
letzte bekannte Istwerte (Viertelstunde, die ≥ 1 h vor Ausgabe endete), Fehler der
ÜNB-Prognose in den Stunden davor, Sonnenstand, Kalender. Noch kein Wetter.

`python -m dpf backtest-pit` gibt v2 nur, was zur Ausgabezeit veröffentlicht war: Istwerte,
A01/A40 und installierte Leistung im damaligen Stand aus dem Vintage-Log. Trainiert wird nur
auf Daten vor der ersten Testausgabe. Verglichen wird mit der laufend aktualisierten
ÜNB-Prognose (A18), wie sie zur Ausgabezeit vorlag.

01.10.–02.12.2026, mittlerer absoluter Fehler in % der installierten Leistung, v2 / A18, nur
Viertelstunden, für die zur Ausgabezeit eine A18 veröffentlicht war:

| Vorlauf | Solar | Wind an Land | Wind auf See |
|---|---|---|---|
| 15 min | **0,26** / 0,32 | 0,83 / 0,92 | **3,31** / 4,73 |
| 30 min | **0,27** / 0,32 | 0,88 / 0,95 | **3,48** / 4,81 |
| 1 h | 0,27 / 0,31 | 0,99 / 0,99 | **3,84** / 4,97 |
| 2 h | 0,26 / 0,28 | 1,17 / 1,06 | **4,41** / 5,35 |
| 4 h | 0,14 / 0,15 | 1,29 / **1,12** | **5,06** / 5,89 |

Fett: Unterschied signifikant (Test auf Tagesbasis, |t| > 2).

- Wind auf See: Die ÜNB-Prognosen liegen im Winterhalbjahr im Mittel rund 300 MW zu niedrig.
  Zieht man von der A18 ihren mittleren Fehler der letzten vier Wochen ab, ist v2 bei 15 min
  noch 20 % besser statt 30 %. Gegen „ÜNB-Prognose plus letzter bekannter Fehler“ ist v2 bis
  4 h nicht besser.
- Wind an Land: bis 1 h gleichauf, ab 2 h ist die A18 besser.
- Der Recorder fragt alle 15 min ab, eine neue A18 steht also bis zu 15 min später im Log, als
  sie veröffentlicht wurde. Mit 15 min Puffer für die A18 bleiben bei 15 min Vorlauf: Solar
  −15 %, Wind auf See −29 %, Wind an Land −7 % (nicht signifikant).
- Fehlt zur Ausgabezeit der letzte Istwert (1–10 % der Ausgaben), ist v2 schlechter als die A18.
  Dafür gibt es noch keinen Rückfall.
- Zwei Monate Herbst. Für Solar und für das ganze Jahr ist das noch wenig.

`python -m dpf backtest-id` rechnet dasselbe Modell über die letzten zwölf Monate, aber auf
archivierten Endständen (heutige Messwerte, letzte Fassung der A40). Damit sieht v2 bei 15 min
um 3–12 % besser aus als point-in-time. Gut zum Vergleich von Modellversionen, nicht als Ergebnis.
Reports: `reports/model_id_pit.json`, `reports/model_id.json`.

## Daten

Öffentlich auf Hugging Face: [akderekaan/de-power-forecast-data](https://huggingface.co/datasets/akderekaan/de-power-forecast-data).
Layout, Spalten und Lizenzen stehen in der Dataset-Card (`dpf/dataset_card.md`).
Stand der Jobs: `status.json` und `state/*.json` im Dataset.

**Versionen.** Jeder Job-Lauf ist ein Commit im Dataset; mit dem Commit-Hash (`revision=`) lässt
sich ein Stand später wieder laden. Alle 30 Tage fasst der Daily-Job die Historie zusammen und
setzt vorher den Tag `snapshot-JJJJ-MM-TT`, damit jeder Hash seit der vorigen Zusammenfassung
ladbar bleibt. Ohne Tag wird nicht zusammengefasst. Liste der Tags: `state/daily.json`, Feld `snapshots`.

| Quelle | Inhalt | Verfügbar ab |
|---|---|---|
| ENTSO-E A75 | Ist-Erzeugung Solar, Wind an Land, Wind auf See, 15 min | ca. 30 min nach Viertelstunde, später durch Messwerte korrigiert |
| ENTSO-E A69 | ÜNB-Prognosen Day-Ahead (A01), Intraday (A40), aktuell (A18) | A01 18:00 D-1, A40 08:00 D (überarbeitet gegen 09:45), A18 laufend |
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
