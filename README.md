# FailSense – Predictive Maintenance für Lkw-Komponenten

[![CI](https://github.com/daneeshwalika-hash/failsense/actions/workflows/ci.yml/badge.svg)](https://github.com/daneeshwalika-hash/failsense/actions/workflows/ci.yml)
[![Lizenz: PolyForm Strict 1.0.0](https://img.shields.io/badge/Lizenz-PolyForm%20Strict%201.0.0-blue.svg)](LICENSE)

## Kurzbeschreibung

FailSense ist ein durchgängiges Predictive-Maintenance-System. Es schätzt, ob eine Komponente („Component X“) eines
Scania-Lkw innerhalb der nächsten 48 Zeitschritte repariert werden muss, und ordnet die Dringlichkeit in fünf Klassen
ein (reale Flottendaten, SCANIA Component X). Außerdem sagt es die Restlebensdauer (RUL) von Triebwerken voraus
(NASA C-MAPSS FD001, simulierte Daten), sucht Anomalien und erklärt jede Vorhersage mit SHAP und einem geprüften
deutschen Wartungsbericht aus einem lokalen LLM. Das Vorgehen: eine leckagefreie Pipeline (Kreuzvalidierung nach Lkw
gruppiert, jede Vorverarbeitung innerhalb des Folds), ein Schwellenwert nach Kosten statt 0,5 und ein einziger
eingefrorener Testlauf am 16.11.2026; bereitgestellt als FastAPI-Dienst mit MLflow-Registry, Streamlit-Dashboard und
Docker. Das Ergebnis: Das Ausfallmodell sortiert die Lkw nur schwach besser als der Zufall (PR-AUC 0,071 bei einer
Basisrate von 0,028), und seine Kostenersparnis von 13 % gegenüber „jeden Lkw warnen“ ist statistisch nicht gesichert.
Das 5-Klassen-Kostenmodell schlägt die beste konstante Vorhersage deutlich; das RUL-Modell liegt vor Ridge, aber knapp.
Der Wert des Projekts liegt in einer reproduzierbaren, leckagefreien Pipeline und einer ehrlichen Auswertung, nicht in
einem hohen Score.

## Ergebnisse

**Einmaliger Testlauf (16.11.2026)** mit eingefrorenen Modellen, eingefrorenem Kalibrator und eingefrorenem
Schwellenwert; 95-%-Bootstrap-Intervalle (1.000 Wiederholungen). Quelle: `reports/test_evaluation_final.json`,
Details in [docs/results.md](docs/results.md), Abschnitt 15.

| Aufgabe | Kennzahl | Ergebnis (Test) | Vergleich |
|---|---|---|---|
| Q1: Reparatur innerhalb von 48 Zeitschritten | PR-AUC (95-%-KI) | **0,071** (0,052–0,104) | Basisrate 0,028 |
| Q1 | ROC-AUC (95-%-KI) | 0,714 (0,672–0,751) | 0,5 = Zufall |
| Q1 | Warnungen / Recall / Precision | 2.080 von 5.045 Lkw (41 %) / 71,1 % / 4,9 % | |
| Q1 | Gesamtkosten (SCANIA-Kostenmatrix) | **29.853** | 34.321 „alle warnen“ / 56.100 „nie warnen“ |
| Q2: Dringlichkeitsklassen 0–4 | Gesamtkosten (5×5-Kostenmatrix) | **40.960** | 49.671 beste Konstante („immer Klasse 4“) |
| Q3: Restlebensdauer (C-MAPSS FD001) | RMSE in Zyklen, RUL gekappt bei 125 (95-%-KI) | **17,96** (14,9–21,1) | 20,83 Ridge / 41,94 Mittelwert |

Einordnung:

- **Q1:** Die Ersparnis gegenüber „alle warnen“ beträgt 4.468 (13 %); das Intervall der Kostendifferenz reicht von
  −9.373 bis +455 und enthält damit 0. Unter der wörtlichen Zuordnung („Warnung = vorhergesagte Klasse 1“) kostet das
  Modell 58.253 und damit mehr als „nie warnen“ (56.100). Der Recall fiel von 85 % (Validierung, auf der die Schwelle
  gewählt wurde) auf 71 %.
- **Q2:** Die Kosten liegen um 8.711 unter „immer Klasse 4“ (Intervall −10.917 bis −6.199). Die Dringlichkeit wird
  aber nicht aufgelöst: 3.814 von 5.045 Lkw landen in Klasse 4, die Klassen 1–3 werden nie vorhergesagt
  (Macro-F1 0,085).
- **Q3:** LightGBM mit rollenden Merkmalen liegt 2,87 Zyklen unter Ridge; das Intervall der Differenz
  (−5,71 bis +0,01) berührt 0, der Vorsprung ist also knapp. Gegenüber dem Mittelwert ist der Gewinn deutlich.

**Auf dem Weg dorthin (nur Trainings- und Validierungsdaten, vor dem Testlauf):**

- Kreuzvalidierung auf zufälligen Schnittpunkten je Lkw (5 Folds, nach Lkw gruppiert, PR-AUC):
  logistische Regression 0,110 ± 0,005, XGBoost 0,133 ± 0,008 (`reports/compare_models_q1.csv`). Diese Werte waren
  zu optimistisch: Auf einem validierungsähnlichen Evaluationsset erreicht das registrierte XGBoost-Modell nur 0,057
  (`reports/evaluate_q1.csv`). Ursache war eine Verteilungsverschiebung bei `time_step`, keine Leckage.
- Offizielle Validierung (5.046 Lkw, 136 positiv): PR-AUC 0,065 (0,048–0,102), ROC-AUC 0,70. Schwelle nach Kosten:
  0,0353; Kosten mit Cross-Fitting (Schwelle jeweils auf den anderen Folds gewählt) 28.220 gegenüber 34.370 für
  „alle warnen“, besser in 5 von 5 Folds
  (`reports/calibration_q1_summary.json`, `reports/threshold_q1.csv`).
- Optuna fand kein deutlich besseres Modell; registriert wurde deshalb das einfachere, nicht getunte XGBoost mit
  konstruierten Merkmalen (`reports/registry_q1.json`).
- Q4, Anomalieerkennung (IsolationForest, LOF) auf gesunden Lkw: PR-AUC 0,030–0,032 bei einer Prävalenz von 0,027,
  also nahe am Zufall (`reports/anomaly_q4_detectors.csv`).

## Abbildungen

![Gesamtkosten über dem Schwellenwert auf der offiziellen Validierung](reports/figures/threshold_q1_cost_curve.png)

*Q1: Gesamtkosten in Abhängigkeit vom Schwellenwert auf der offiziellen Validierung (vor dem Testlauf). Die Schwelle
wird nach Kosten gewählt; „alle warnen“ ist die ehrliche Vergleichsgröße.*

![Mittlere SHAP-Werte des Q1-Modells](reports/figures/explain_q1_shap_bar.png)

*Q1: mittlere |SHAP|-Werte auf der Validierung. Die Variablen sind im Datensatz anonymisiert; SHAP zeigt, was das
Modell nutzt, nicht, warum ein Bauteil ausfällt.*

![RMSE der RUL-Modelle](reports/figures/results_q3_rmse.png)

*Q3: RMSE auf C-MAPSS FD001, Kreuzvalidierung nach Triebwerk gruppiert (nur Trainingstriebwerke). Das Testergebnis
steht in der Tabelle oben.*

## Methode

- **Daten und Labels:** SCANIA-Auslesungen (Zähler und Histogramme, anonymisiert) plus Fahrzeugspezifikationen;
  Klassen 0–4 nach Abstand zur Reparatur, nicht reparierte Lkw mit Zensierung am Ende der Beobachtung.
- **Merkmale:** nur aus Auslesungen ≤ t desselben Lkw (Deltas, Raten, Histogrammanteile); ein einziger
  Feature-Builder für Training, Validierung und API.
- **Validierung:** `StratifiedGroupKFold(5)` nach `vehicle_id`; Imputer, Scaler und Encoder in der
  scikit-learn-/imblearn-Pipeline, pro Fold angepasst; gepaarte Vergleiche auf denselben Folds, Tracking mit MLflow.
- **Modelle:** von logistischer Regression bis XGBoost und LightGBM, Hyperparametersuche mit Optuna; Kalibrierung
  (Sigmoid) und Schwellenwert nach der SCANIA-Kostenmatrix; Q2 mit Prior-Shift-Korrektur und 5×5-Kostenmatrix.
- **RUL:** `GroupKFold` nach Triebwerk, RUL gekappt bei 125 Zyklen, rollende Mittelwerte und Standardabweichungen,
  LightGBM gegen Ridge und Mittelwert.
- **Erklärung:** SHAP und Permutation Importance; ein lokales LLM (Ollama, `qwen2.5:7b`) formuliert nur den Bericht,
  Code prüft Schema, Faktoren, Zahlen und Sprache, sonst greift ein Vorlagenbericht.
- **Test:** ein einziger Lauf mit eingefrorenen Artefakten (SHA-256-Manifest, Sperrdatei gegen einen zweiten Lauf),
  Plan in [docs/test_evaluation_plan.md](docs/test_evaluation_plan.md).

Entscheidungen und Begründungen: [docs/problem_framing.md](docs/problem_framing.md) und die ADRs in
[docs/adr/](docs/adr/); Einsatzzweck und Grenzen des Modells: [docs/model_card.md](docs/model_card.md).

## Installation und Ausführung

**Voraussetzungen:** Linux oder WSL2 (Ubuntu), [uv](https://docs.astral.sh/uv/) (installiert Python 3.12 aus
`.python-version`) und das Systempaket `libgomp1` für LightGBM (`sudo apt install libgomp1`; ohne es schlägt
`import lightgbm` fehl).

**API ohne Rohdaten** (mit dem mitgelieferten Modell, zu dem der gespeicherte Kalibrator gehört). Am 21.12.2026 auf
einem frischen Klon geprüft: `uv sync --locked`, Registrierung, Start der API und `GET /health` → `"status":"ok"`.

```bash
git clone https://github.com/daneeshwalika-hash/failsense.git
cd failsense
uv sync --locked                                   # Umgebung exakt nach uv.lock
uv run python -m failsense.models.seed_registry    # registriert models/failsense-q1 (SHA-256 geprüft) in MLflow
make serve                                         # API auf http://127.0.0.1:8000, Doku unter /docs
curl http://127.0.0.1:8000/health                  # zweites Terminal
```

**Tests und Linter** (keine Rohdaten nötig; 1.162 Tests, etwa 2 Minuten):

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

**Kompletter Weg mit Daten** (trainiert das bereitgestellte Modell neu; braucht die Rohdaten und wurde in der Prüfung
oben nicht ausgeführt). SCANIA Component X (~1,5 GB) einmalig von der
[SND-Katalogseite](https://researchdata.se/en/catalogue/dataset/2024-34) als ZIP herunterladen und nach
`data/raw/scania/` kopieren; C-MAPSS lädt `make data` selbst.

```bash
make setup       # uv sync + pre-commit-Hooks
make data        # C-MAPSS herunterladen, SCANIA-ZIP entpacken und prüfen
make parquet     # CSV -> Parquet
make validate    # Datenvertrag (pandera) für alle SCANIA-Dateien
make register    # gewähltes XGBoost-Rezept trainieren und als failsense-q1@candidate registrieren
make calibrate   # Kalibrator und Kostenschwelle für GENAU dieses Modell (immer nach make register)
make serve       # API
make dashboard   # zweites Terminal: Streamlit auf http://127.0.0.1:8501 (braucht die Validierungs-Parquet-Dateien)
```

`make register` und `make calibrate` überschreiben Dateien in `reports/`; danach ist `git status` nicht mehr sauber.
`make help` listet alle Ziele.

**Docker:** `docker compose up --build` startet MLflow-Server, Registrierung, API und Dashboard. Die CI baut beide
Images und prüft die Compose-Datei; der komplette Stack wurde zuletzt am 09.11.2026 gestartet. Die Images enthalten
keine Entwicklungswerkzeuge (`uv sync --locked --no-default-groups`), laufen als Nicht-Root-Benutzer und enthalten
keine Daten.

**Wartungsbericht per LLM (optional):** Ollama installieren, `ollama pull qwen2.5:7b`, `ollama serve`. Ohne Ollama
liefert `POST /explain` mit `"with_report": true` einen Vorlagenbericht.

## Projektstruktur

```
src/failsense/
  data/         CSV -> Parquet, Datenvertrag (pandera), Labels (Klassen 0-4, Zensierung), Schnittpunkte, Gruppen-Splits
  features/     der eine Feature-Builder für Training, Validierung und API
  models/       Pipelines, CV-Vergleiche, Tuning (Optuna), Registry, Kalibrierung, Kostenschwelle, Q2, Anomalien
  rul/          C-MAPSS FD001: Daten, RUL-Labels, Baselines, Zeitreihenmerkmale
  explain/      SHAP und Permutation Importance
  api/          FastAPI-Dienst (Merkmale -> Score -> kalibriertes Risiko -> Warnung), Vorhersage-Log (DuckDB)
  dashboard/    Streamlit-Seite (spricht nur mit der API)
  llm/          deutscher Wartungsbericht über Ollama, mit Prüfungen und Vorlage als Rückfallebene
  monitoring/   Drift-Check (PSI + KS)
  simulation/   Wiedergabe von Validierungsdaten an die API
  freeze.py, evaluate_test.py   Einfrieren und einmaliger Testlauf
tests/          spiegelt src/ (nur kleine Fixture-Daten)
configs/        config.yaml (Pfade, Kostenmatrix, Parameter)
docs/           Ergebnisse, Model Card, Problemdefinition, Testplan, ADRs
reports/        gespeicherte Ergebnistabellen, Abbildungen und das Testergebnis
models/         kleines mitgeliefertes Modell (1,2 MB) zum Befüllen einer leeren Registry
scripts/        Shell- und Hilfsskripte    notebooks/   explorative Analysen
```

## Grenzen und Annahmen

- **Q1 ist ein schwacher Ranker** (PR-AUC 2,5 × Basisrate). Die Ersparnis entsteht durch die Kostenmatrix, ist auf dem
  Test nicht gesichert und hängt von der Kostenzuordnung ab (siehe Ergebnisse).
- **Die Validierung ist leicht optimistisch:** Auf ihr wurde die Schwelle gewählt; auf dem Test fiel der Recall von
  85 % auf 71 %.
- **Q2 löst die Dringlichkeitsklassen nicht auf**, weil ein Fehlalarm in der Kostenmatrix nur 7–10 kostet.
- **Q4 (Anomalieerkennung) ist nahe am Zufall.**
- **C-MAPSS sind simulierte Daten**, keine realen Triebwerke; der RUL-Vorsprung vor Ridge ist knapp.
- **Anonymisierte Variablen:** SHAP und der Bericht sagen nur, welche Größe das Risiko hebt oder senkt, nie, warum
  ein Bauteil ausfällt.
- **Das LLM braucht seine Prüfungen:** Eine Antwort bestand Schema-, Faktor- und Sprachprüfung und enthielt trotzdem
  erfundene Zahlen; seither rechnet Code die Vergleiche, das LLM formuliert nur.
- **Der Drift-Check** beobachtet nur die ausgegebenen Risiken; mit 200 Zeilen erkennt er eine Verschiebung der Zähler
  um Faktor 10, aber nicht um Faktor 3.
- **Lokaler Betrieb:** Die API lädt das Modell aus einer lokalen MLflow-Registry; nach `make register` auf einem neuen
  Rechner ist `make calibrate` Pflicht, sonst verweigert die API den Start.
- Bekannte Probleme und geplante Verbesserungen:
  [offene Issues](https://github.com/daneeshwalika-hash/failsense/issues?q=is%3Aissue+is%3Aopen+milestone%3A%22after+v1.0%22).

## Lizenz

Lizenz: PolyForm Strict 1.0.0 - Quellcode einsehbar; nur nicht-kommerzielle Nutzung, keine Weitergabe und keine Veränderung. Recruiter und Arbeitgeber dürfen das Projekt ansehen, ausführen und bewerten (zusätzliche Erlaubnis in der Datei LICENSE).

Die Lizenz gilt für den Code und die eigenen Inhalte dieses Repositorys. Die Datensätze behalten ihre eigenen
Lizenzen; Rohdaten sind nicht im Repository enthalten.

### Daten und Zitate

| Datensatz | Verwendung | Quelle | Lizenz / Bedingungen |
|---|---|---|---|
| SCANIA Component X (reale Lkw-Flotte) | Q1, Q2, Q4 | Swedish National Data Service (SND), Herausgeber Scania CV AB, Version 3 (2025-04-09), [doi:10.5878/bnh5-ka77](https://doi.org/10.5878/bnh5-ka77) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NASA C-MAPSS FD001 (simuliert) | Q3 | NASA Prognostics Data Repository, [PCoE-Seite](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) | keine Lizenz angegeben; Nennung des Repositorys erbeten, Nutzung auf eigenes Risiko |

Das mitgelieferte Modell `models/failsense-q1/model.skops`, die Ergebnisdateien in `reports/` und die Abbildungen
wurden aus diesen Daten erzeugt (bearbeitetes Material im Sinne von CC BY 4.0: Ein Modell wurde trainiert und
Ergebnisse wurden berechnet). Sie enthalten gelernte Parameter und aggregierte Ergebnisse, keine Datenzeilen. Das
Projekt ist weder von den Autoren des Datensatzes noch von Scania CV AB gebilligt. Die Kostenmatrix stammt aus Tabelle 1 von
Kharazian et al. (2025) und steht in `configs/config.yaml`.

- Kharazian, Z., Lindgren, T., Magnússon, S., Steinert, O., & Andersson Reyna, O. (2025). SCANIA Component X
  dataset: a real-world multivariate time series dataset for predictive maintenance. *Scientific Data*, 12, 493.
  https://doi.org/10.1038/s41597-025-04802-6
- Lindgren, T., Steinert, O., Andersson Reyna, O., Kharazian, Z., & Magnússon, S. (2025). SCANIA Component X
  Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance (Version 3) [Data set].
  Scania CV AB. https://doi.org/10.5878/bnh5-ka77 (Vorgängerversion 2: https://doi.org/10.5878/jvb5-d390, die das
  Paper zitiert; die CSV-Dateien sind laut Katalog identisch.)
- Saxena, A., & Goebel, K. (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Prognostics Data
  Repository, NASA Ames Research Center, Moffett Field, CA.
- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine
  run-to-failure simulation. *International Conference on Prognostics and Health Management (PHM 2008)*.

Dank an das NASA Ames Prognostics Center of Excellence (PCoE) und die Datengeber für die C-MAPSS-Daten.
