# IK-Teacher: automatische Greif-Daten für SmolVLA (Pfad A)

Stand: 5.12.2026, abends. Ziel: Das SmolVLA der Variante A (gelerntes Greifen, IK fährt, gelerntes Ablegen) soll
auch dann greifen, wenn es nicht genau über dem Stein übernimmt. Am echten Arm gelangen 2 von 8 Griffen, und zwar nur
die direkt über dem Stein. In den 103 Operator-Aufnahmen gibt es keine seitlichen Korrekturen.

## Plan (mit dem Advisor abgestimmt)

1. **Kalibrierung ohne Armbewegung** (`scripts/ik_teacher_calib.py`, schon gelaufen):
   - Aus den Operator-Griffen wird gefittet: Stein im ersten Top-Bild der Episode ↔ Greifer-FK beim Schließen.
   - Ergebnis: eine Homographie Top-Pixel → Tisch in FK-Koordinaten, robust gefittet.
   - 78 von 90 erkannten Griffen passen. Restfehler im Median 6,3 mm (Streuung der Operatoren), Unsicherheit der
     Karte ca. 2 mm.
   - Dazu: die Ebene der tiefsten Greifpunkte (der Teacher geht nie tiefer), Neigung, Öffnungs- und Schließwerte der
     Operatoren (offen 26,5, auf 2×2 geschlossen 17,5, auf 1×2 9,5) und die Handkamera-Referenz.
2. **Kamera-Drift wird ausgeglichen.** Die Top-Kamera hat sich schon während der Aufnahmen um 2–3 px bewegt, bis
   17:47 um 5,4 px (≈ 4 mm). Jede Erkennung bildet das Live-Bild deshalb über statische Merkmale (ArUco-Blatt, Tape,
   Tischkanten) auf das Referenzbild ab. Bei mehr als 25 px Verschiebung oder zu wenigen Merkmalen bricht sie ab.
3. **Erkennung** per Farbe (HSV), Teller als große Farbflächen. Steine in oder an einem Teller werden ignoriert.
   Name und Prompt kommen aus Farbe und Größe und sind byte-gleich mit dem Training, z. B. `pick up the red 2x2 brick`.
4. **IK** ist der DLS-Löser des Sim-Teachers, portiert auf das Menagerie-Modell. Konvention wie im Runner:
   Tick 2047 = 0 rad, Site `gripperframe`.
   - Gelenkgrenzen sind die echten kalibrierten Bereiche; die Operatoren gingen über die Modellgrenzen hinaus.
   - Weit draußen kann der gestreckte Arm nicht hoch gehen. Start- und Transferhöhe richten sich deshalb nach der
     Erreichbarkeit; nötigenfalls fährt der Arm über einem weiter innen liegenden Punkt.
   - Ein- und Ausfahrt laufen über die LOAD-Pose der Aufnahmen. Der Weg Ruhe → LOAD steigt bei x ≈ 18 cm fast
     senkrecht auf, außerhalb des Greifbereichs.
5. **Ein aufgezeichnetes Stück = ein Griff**, 30 Hz, 2,9–3,6 s:
   - Start still über dem Stein auf 3,2–5,5 cm, seitlich versetzt um 0–3 cm (25 % unter 0,5 cm, 50 % 0,5–2 cm,
     25 % 2–3 cm) und um ±20° verdreht, Greifer offen wie bei den Operatoren.
   - Ablauf: 3 Standbilder → seitliche und Dreh-Korrektur, solange die Backen mindestens 3,2 cm hoch sind (8 mm über
     der Steinoberkante) → senkrecht hinunter auf die Operator-Höhe + 5 mm → schließen (Kommando 1 wie der Leader) →
     5,5 cm anheben → Ende.
   - Die Operator-Ebene streut um −6/+4 mm, daher die 5 mm Reserve. Dazu kommt ein **Kontakt-Stopp**: Bleibt der Arm
     beim Absenken mehr als 3 mm über dem Plan hängen, schließt er dort.
   - Greifer offen 26,5–30. Das sind etwa 50–57 mm zwischen den Backen, also 9–12 mm Luft pro Seite bei einem 2×2.
   - Die Startposen liegen im Median 6° (höchstens 10°) von einer echten Operator-Startpose entfernt, also in der
     Verteilung der Aufnahmen.
   - `action` ist das gesendete Gelenkziel inklusive Durchhang-Ausgleich, `observation.state` die gemessenen Gelenke.
     Bilder: Top 1280×720 und Hand 640×480 wie in Studio.
6. **Erfolg** heißt: Der gemessene Greifer steht nach dem Anheben über dem Leer-Wert, der beim Start gemessen wird.
   Danach setzt der Arm den Stein an einer zufälligen freien Stelle ab: im Operator-Bereich, ≥ 7 cm von anderen
   Steinen, ≥ 4 cm von den Tellern, ±60° gedreht. Die Operatoren griffen in sehr unterschiedlichen Gierwinkeln
   (Streuung ca. 50°), deshalb ist der gefittete Backen-Versatz auch bei gedrehten Steinen gültig.
   - Beim Tragen steht das Greifer-Ziel knapp unter dem Messwert, damit der Servo nicht dauernd gegen den Stein
     drückt.
   - Über 55 °C am Greifer-Servo pausiert die Schleife. Dann zurück in die Ruhepose. Der Stein mit den wenigsten Aufnahmen
   ist als Nächstes dran.
7. **Daten:** Nur erfolgreiche, saubere Stücke kommen in den Datensatz. Ausgeschlossen werden Stücke mit Schritt-Clamp,
   mit Takt-Aussetzern über 60 ms und Stücke in halber Geschwindigkeit. Format: LeRobot v3 mit exakt den Features des
   Pfad-A-Exports. Danach werden sie mit den 199 alten Stücken zusammengeführt, die neuen 2×. Die
   Normalisierungs-Statistik bleibt die alte, damit der Checkpoint nicht verschoben wird. Getestet: LeRobot 0.4.4 (die
   Trainingsversion) lädt den zusammengeführten Satz.
8. **Training** (nach Rückfrage wegen Kosten): 2000 Schritte ab `real_pathA_1705f_h100/step_4000`, Checkpoints bei
   1000/1500/2000. Morgen früh jeden mit 8 versetzten Starts am Arm testen.
9. **Heute weggelassen:** DART-Störungen, Handkamera-Servo als Teacher, Ablege-Daten über den Tellern,
   Top-Kamera-Erfolgscheck.
10. **Fallback für die Demo:** Greift der Teacher sicher, liefert dieselbe Kalibrierung dem Sortierer einen
    zentrierten Pre-Grasp. Nur aus dieser Lage hat step4000 bisher gegriffen.

Ziel heute Abend: 60–80 erfolgreiche Griffe, mindestens 40. Rechnung: ca. 30 min Trockenlauf und Check, 15 min
Einzelgriffe, 60–75 min Schleife bei etwa 15–30 s pro Zyklus.

## Stand am Arm (5.12., 22:30–22:47)

- **Check** (ein Stein, rot 2×2):
  - 1 mm Versatz verschiebt den Stein im Handbild um etwa 3 px in x und 5 px in y.
  - Der zentrierte Schwebepunkt lag 5 mm neben der Operator-Referenz. Ein Teil davon ist wohl Neigung: dort senkrecht,
    bei den Operatoren 11°.
- **Erster unbeaufsichtigter Griff: gehalten.** Start 2,8 cm daneben und −16° verdreht, Greifer danach 17,8 (die
  Operatoren 17,5), danach frei abgelegt.
- **Befund:**
  - Beim seitlichen Fahren hängt der Ellbogen etwa 30 Ticks (2,7°) hinter dem Befehl her, auch bei halber
    Geschwindigkeit. Das sind Last und Reibung bei 60 % Drehmoment; im Stillstand holt er auf.
  - Die Backenspitzen fielen dadurch bis 11 mm unter den Plan, auf 2,2 cm, also unter die Steinoberkante.
- **Konsequenzen im Skript:**
  - Seitenkorrektur erst ab 4,0 cm, Ende 5 mm unter der Starthöhe, höchstens 3,5 cm/s.
  - Stopp, wenn die Spitzen dabei unter 2,9 cm fallen.
  - Die Neigung der Operatoren wird übernommen.
  - Abgelegt wird nur dort, wo der nächste Start erreichbar ist.
  - `--body-torque-pct` steht bereit, falls das Absacken bei voller Geschwindigkeit zu groß bleibt.
- Die Handkamera liefert bei Abendlicht deutlich unter 30 Bilder pro Sekunde (25 % alte Bilder; in den
  Operator-Aufnahmen wiederholen sich etwa 13 %). Der Build lässt bis 40 % zu.
- **Unbeaufsichtigt:** `--auto` stellt keine Rückfragen. Alles, was einen Menschen bräuchte, beendet den Lauf
  geparkt. `touch ~/ik_teacher/STOP` beendet ihn nach dem laufenden Zyklus, Strg+C oder ein Verbindungsabbruch
  sofort (geparkt).
  ```bash
  ~/so101-vla-env/bin/python ~/ik_teacher/ik_teacher_collect.py --loop 20 --auto --go
  ```

## Dateien

| Datei | Zweck |
|---|---|
| `scripts/ik_teacher_lib.py` | Treiber und Sicherheits-FK (aus dem Runner kopiert), IK, Farberkennung, Top-Karte, Drift-Ausgleich |
| `scripts/ik_teacher_calib.py` | Fit aus den Operator-Griffen (Mac, mit `datasets/NoDepth_1705`) |
| `scripts/ik_teacher_calib.json` | Ergebnis des Fits. Das Referenzbild der Top-Kamera ist ein echtes Foto und liegt deshalb nicht in git: auf dem Mac `datasets/ik_teacher/ref_top.jpg`, auf dem Laptop `~/ik_teacher/ref_top.jpg`; neu erzeugen mit `ik_teacher_calib.py` |
| `scripts/ik_teacher_collect.py` | Aufnahme: Trockenlauf, Check, Einzelgriff, Schleife, Offline-Simulation |
| `scripts/ik_teacher_dataset.py` | `build` (Roh-Episoden → LeRobot v3), `merge` (mit den alten Stücken), `check` |
| `scripts/ik_teacher_template/` | Features und Daten-Schema des Pfad-A-Exports (Vorlage für `build`) |

Auf dem Roboter-Laptop liegt alles in `~/ik_teacher/`. Roh-Episoden landen in `~/so101-data/ik_teacher/<datum_zeit>/`.

## Anleitung (Roboter-Laptop)

**Vorher:**
- Studio, `~/grasp` und alle anderen Programme an Arm und Kameras beenden. Es darf immer nur ein Programm laufen.
- Der Arm steht in der Ruhepose. `~/grasp` endet dort.
- Die Halterung der Top-Kamera festziehen und dann nicht mehr anfassen. Kleine Verschiebungen gleicht das Skript
  aus, große nicht.
- Die 5 Duplo-Steine aufrecht zwischen die Teller legen, im Bereich der Operator-Griffe (x 21–36 cm, y ±9 cm, in
  `dryrun_top.png` türkis umrandet), mit ≥ 7 cm Abstand. Die Teller bleiben wie bei den Aufnahmen. Gutes Licht.

```bash
PY=~/so101-vla-env/bin/python; T=~/ik_teacher
```

1. **Trockenlauf** (öffnet die Kameras, bewegt nichts): Erkennung, Drift, Plan mit FK-Höhen. Bild:
   `~/so101-data/ik_teacher/dryrun_top.png`. Grün heißt nutzbar, rot zeigt den Grund.
   ```bash
   $PY $T/ik_teacher_collect.py
   ```
2. **Check** (bewegt den Arm): schwebt zentriert über bis zu 5 Steinen und vergleicht das Handbild mit den
   Operatoren. Beim ersten Stein misst er zusätzlich die Bildrichtungen (±1 cm) und prüft die Sichtbarkeit bei 3 cm
   Versatz. Außerdem dreht er das Handgelenk um 45°: Der Stein muss dabei im Bild an derselben Stelle bleiben, sonst
   stimmt der Backen-Versatz nicht. Gemessen wird mit der Neigung, die die Operatoren an dieser Stelle hatten.
   - Am Ende schlägt er `--xy-offset dx,dy` vor, aber nur, wenn die Korrektur über mindestens 3 Steine konsistent ist
     (Streuung < 3 mm).
   - Beim ersten Check die Hand am Not-Aus bzw. am Netzteil halten. Die Wege Ruhe → LOAD → Transfer und das Parken
     sind am echten Arm noch nie gelaufen.
   ```bash
   $PY $T/ik_teacher_collect.py --check --go
   ```
3. **Ein langsamer Einzelgriff** in halber Geschwindigkeit, vor jeder Phase Enter. Er wird aufgezeichnet, aber nicht
   trainiert.
   - Etwa 5 mm über der Steinoberkante hält er an. Von der Seite prüfen, ob die offenen Backen den Stein umschließen;
     `a` + Enter bricht ab.
   - Danach zeigt er gemessene gegen geplante Höhe nach der Korrektur und am tiefsten Punkt. So sieht man, ob der
     Durchhang-Ausgleich passt.
   ```bash
   $PY $T/ik_teacher_collect.py --single --go
   ```
4. **Schleife.** `q` + Enter stoppt nach dem laufenden Zyklus, Strg+C fährt sofort hoch, in die Ruhepose und schaltet
   das Drehmoment ab. Nach drei Fehlgriffen in Folge oder wenn kein Stein greifbar ist, wartet sie auf Enter.
   ```bash
   $PY $T/ik_teacher_collect.py --loop 80 --until 23:30 --go
   ```
   Mit einem Wert aus dem Check: `--xy-offset 0.002,-0.001` anhängen.
   - Die ersten 5 Zyklen beobachten. Zwei Episoden ansehen: Bilder in `ep_NNNN/top`, `ep_NNNN/hand`, Gelenke in
     `steps.npz`.
   - Am Ende zeigt die Schleife, wie viele Griffe je Versatz-Klasse geklappt haben. Fallen die großen Versätze oft aus,
     sind sie im Datensatz unterrepräsentiert.
5. **Datensatz bauen und prüfen** (CPU, ca. 3 s pro Episode):
   ```bash
   $PY $T/ik_teacher_dataset.py build ~/so101-data/ik_teacher/2026-12-05_* --template $T/ik_teacher_template --out ~/so101-data/ik_teacher_v1
   ```
   ```bash
   $PY $T/ik_teacher_dataset.py check ~/so101-data/ik_teacher_v1
   ```
6. **Übertragen:** vom Laptop über Julians Volume `so101-recordings` (Modal-Token dort, nur der User), dann auf dem
   Mac zusammenführen und auf `so101-vision` legen:
   ```bash
   ~/so101-modal-env/bin/modal volume put so101-recordings ~/so101-data/ik_teacher_v1 /ik_teacher_v1
   ```
   Auf dem Mac in `so101-lab`:
   ```bash
   MODAL_PROFILE=<workspace> uv run --no-project --with modal modal volume get so101-recordings /ik_teacher_v1 datasets/
   ```
   ```bash
   uv run --no-project --with av --with numpy --with pyarrow --with pandas --with opencv-python-headless python scripts/ik_teacher_dataset.py merge --base datasets/export_1705f/NoDepth_1705_pathA --add datasets/ik_teacher_v1 --repeat 2 --out datasets/pathA_teacher_v1
   ```
   Danach `check` auf `datasets/pathA_teacher_v1` und hochladen nach `so101-vision:/recordings/pathA_teacher_v1`.
7. **Training** auf Modal, H100. Vorher die Kosten bestätigen lassen.
   - `--repeat 2` bei 60–80 sauberen Stücken, 3 bei weniger als 45.
   - Das Training startet mit frischem Optimierer: 500 Schritte Warmup auf LR 1e-4, dann Cosinus über 2000
     Schritte. Der Advisor hält das für vertretbar, weil die alten Daten im Mix sind und ihre Statistik bleibt.
   - Checkpoints alle 500 Schritte. Ausgewählt wird morgen am Arm.
   ```bash
   MODAL_PROFILE=peter-schaefer-robotics uv run --no-project --with modal modal run --detach src/sorter/modal_policies.py::train_dataset_h100 --run real_pathA_teacher_v1 --root /vol/recordings/pathA_teacher_v1 --init real_pathA_1705f_h100/step_4000 --steps 2000 --save-every 500
   ```

**Ohne Hardware testen** (Mac oder Laptop): eine Top-Aufnahme statt der Kamera und ein simulierter Arm.
```bash
python scripts/ik_teacher_collect.py --offline datasets/top_2026-12-05/0001 --loop 3 --go --min-gap 0.03 --calib <latest_follower_arm.json> --xml assets/so101/menagerie/so101.xml --out /tmp/ikt
```

## Sicherheit

- Gleicher Treiber, gleiche Kalibrierung (`latest_follower_arm.json`) und gleicher Sicherheitsfilter wie Runner und
  Greiftest.
- Drehmoment 60 %. Jeder Schritt ist auf 4°/Takt und den kalibrierten Bereich begrenzt. FK-Bodenschutz bei −1 cm:
  Er stoppt die Bewegung, dann fährt der Arm hoch in die Ruhepose.
- Geplante Stücke werden vorher geprüft:
  - kein Punkt unter der Operator-Ebene −2 mm;
  - Gelenkschritte unter 75 % der Grenze;
  - IK-Fehler < 3 mm;
  - Anfahrt ohne Absinken unter die Starthöhe.
  Sonst wird neu gewürfelt oder der Stein übersprungen.
- Start nur aus der Ruhepose der Aufnahmen. Greif- und Ablegepunkte nur im Operator-Bereich.
- Ohne `--go` bewegt sich nichts. Während der Schleife nicht in den Arbeitsraum greifen.

## Wenn etwas nicht passt

- **„top view does not match the reference“:** Eine Hand oder etwas anderes ist im Bild, oder die Kamera wurde stark
  bewegt. Bild freimachen, Enter. Wurde die Kamera bewegt, `ik_teacher_calib.py` mit neuen Operator-Aufnahmen neu
  fitten.
- **Viele „neighbour … cm away“ oder „outside the operators' grasp area“:** Steine weiter auseinander und in den
  türkis umrandeten Bereich legen.
- **Griffe systematisch daneben:** Den Check wiederholen und `--xy-offset` setzen.
- **Stein bleibt beim Schließen nicht drin:** Mit `--grasp-above-mm` die Greifhöhe anpassen (Standard 1 mm über der
  Operator-Ebene).
- **Fehlgriff:** Der Stein liegt eventuell verschoben oder gekippt. Die Schleife erkennt neu. Liegt er auf der Seite,
  wird er übersprungen; dann von Hand aufstellen.
