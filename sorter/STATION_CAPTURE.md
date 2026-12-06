# Stationsbilder für PatchCore und YOLO-cls, vom Arm aufgenommen

Stand: 5.12.2026, abends. Skript: `scripts/station_capture.py`, auf dem Roboter-Laptop `~/station_capture`.

**Stand 6.12., 00:15 (am Arm erprobt):**
- **Griff:** Gegriffen wird mit dem s4-SmolVLA der Sortier-Demo (`~/sort-fallback`, `--grasp s4`, Standard). Der Griff
  des IK-Teachers blieb am Arm ~1 cm zu hoch.
- **Ergebnis:** 5 gute Steine aufgenommen, 4×2×2 und 1×1×2, jeweils beim ersten oder zweiten Versuch, je ~70 s bei
  voller Geschwindigkeit.
- **Wiederholungen:** Bis zu 3 Versuche pro Stein (`--tries`). Nach zwei s4-Fehlgriffen an derselben Stelle folgen
  zwei Versuche mit dem IK-Griff (`--grasp ik`). Den Rückfallweg gibt es seit 00:15; er ist nur offline getestet.
- **Grenze:** Am Rand (|y| > 7 cm) und bei liegenden 1×2 scheitert s4. Diese Steine in die Mitte legen.
- **Bilder:** Zu jeder Aufnahme wird jetzt auch die Top-Kamera gespeichert (`<stem>_top.png`). Die Ausschnitte sind
  variabel (Rand 1,8, mindestens 400 px) und schneiden den Stein nie ab.
- **Prüfungen:** Die zusätzlichen Prüfungen sind auf Wunsch entfernt. Es bleiben Bodenschutz, Drehmoment 60 % und
  die Schrittbegrenzung des Treibers.

Du legst mehrere Steine **einer** Klasse auf den Tisch und startest einmal. Der Arm arbeitet sie dann allein ab:
- Er greift jeden Stein mit dem s4-SmolVLA der Sortier-Demo (früher: IK-Teacher-Griff).
- Er zeigt ihn der Seitenkamera an der Station: 9 Drehwinkel × 2 Neigungen, also 18 Bilder pro Stein.
- Danach wirft er ihn in einen Teller. Steine in Tellern übersieht die Suche.

Pro Lauf gibt es genau eine Bestätigung (Enter) zu Beginn. Ctrl+C parkt den Arm jederzeit.

## Vorbereitung (einmal)

1. **Hintergrund hinter der Station:** Einen schlichten, matten Karton (grau oder weiß) hinter den gehaltenen Stein
   stellen, also gegenüber der Seitenkamera. Bei der Demo muss **derselbe** Hintergrund stehen.
   - Grund: Im Bildausschnitt liegen sonst Karton, Teller, andere Steine und der Roboterfuß. PatchCore lernt dieses
     Durcheinander als „normal“ und meldet morgen jede Änderung daran als Anomalie.
2. **Teller:** Mindestens ein Teller muss in Reichweite stehen, neben dem Greiffeld, höchstens 34 cm von der
   Roboterbasis (etwa x 20–32 cm).
   - Der Arm nimmt den nächsten erreichbaren Teller; `--plate pink` erzwingt eine Farbe.
   - Er wirft nur mit höchstens 35° geneigtem Werkzeug ab; ganz gestreckt (Teller zu weit weg) verweigert er.
   - Nach etwa 8 Steinen den Teller leeren, sonst springen Steine heraus.
3. **Arm in die Ruhepose** der Aufnahmen. Studio, `~/grasp`, IK-Teacher und alle anderen Skripte müssen beendet sein.
   Das Skript prüft das mit `fuser` und startet sonst nicht.
   - Achtung: Der Wächter des IK-Teachers startet unbeaufsichtigte Läufe, sobald Arm und Kameras 60 s frei sind.
     Er könnte also zwischen zwei Aufnahme-Läufen anspringen, während du Steine umlegst.
   - Für eine Aufnahme-Session pausieren:
     ```bash
     touch ~/ik_teacher/PAUSE     # vor dem ersten Lauf
     rm ~/ik_teacher/PAUSE        # nach dem letzten Lauf, damit der IK-Teacher wieder darf
     ```
     Ohne die Datei warnt `station_capture` beim Start.

## Steine hinlegen

- **Greiffeld:** Steine aufrecht (Noppen oben) in das Feld der Operator-Griffe legen: x 21–36 cm vor der Basis,
  y etwa −6 bis +9 cm.
  - Das ist das Feld zwischen den Tellern. Im Übersichtsbild des Trockenlaufs ist es cyan umrandet.
  - Nur dort ist die Kamera-Karte genau (6 mm). Seit 6.12., 01:12 ist `--area-margin-cm 5` Standard (vorher 3):
    Steine bis 5 cm außerhalb werden versucht, greifen dort aber unsicherer. s4 greift nur bis x 31 cm.
- **Erkennung (seit 6.12., 01:12):** `--detector seg` (Standard) = unser YOLO11n-seg `IntelHack/so101-brick-seg-real`
  (OpenVINO CPU, `~/.cache/so101-yoloe/brick-seg-real/`). Er trennt auch sich berührende Steine. Farbflecken nur für
  das, was er nicht kennt (z. B. Gelb). `--detector colour` = das alte Verfahren. Vor „kein Stein mehr“ schaut das
  Skript bis zu 3-mal (`--looks`).
- **Abstand:** am besten etwa 5 cm. Seit 01:12 werden auch sich berührende Steine versucht (`--min-gap-cm -1`), freie
  Steine zuerst. Mit `--min-gap-cm 1` wartet das Skript wie früher, bis der Nachbar weg ist. Bei der Farberkennung
  verschmolzene Steine meldet es als „touching bricks“.
- **Anzahl:** Ins Feld passen etwa 5–7 Steine. Für mehr Steine: Lauf fertig, Teller leeren, neu legen, nochmal starten.
- **Nichts anderes Buntes** ins Feld legen.
- **Markierungen (Defekte)** nur auf Flächen, die die Backen nicht bedecken:
  - 2×4 und 1×2: die kurzen Stirnseiten. Die Backen greifen die langen Seiten.
  - 2×2: die Fläche, die zur Roboterbasis zeigt oder von ihr weg. Die Backen greifen meist die beiden seitlichen
    Flächen.
  - Die **Unterseite** sieht die Seitenkamera fast immer, die **Noppenseite nie**.
  - Am besten zwei gegenüberliegende freie Flächen markieren. Im alten Satz war das Kreuz nur in 2 von 7 Winkeln
    zu sehen.
- **Pro Klasse möglichst verschiedene Farben/Formen.** Der Datensatz-Split läuft über Farbe + Form
  (`brick_key`), also nicht zweimal einen roten 2×2 in derselben Klasse.

## Befehle (auf dem Roboter-Laptop)

```bash
~/station_capture --label good                    # Trockenlauf: Kameras, erkannte Steine, Pläne; der Arm bewegt sich nicht
~/station_capture --label good --go               # Aufnahme: einmal Enter, dann alles allein
~/station_capture --label cross --go
~/station_capture --label circle --go
~/station_capture --review cross                  # Sichtung im Browser (siehe unten)
```

**Sanft anhalten:** `touch ~/so101-data/station_capture/STOP` beendet den Lauf nach dem Stein, den der Arm
gerade hat, und parkt; die Datei wird dabei gelöscht. Liegt sie schon beim Start da, startet kein Lauf: So kann eine
andere Session die Aufnahmen sperren. Zum Starten die Datei löschen (`rm ~/so101-data/station_capture/STOP`).

**Erster Lauf überhaupt:** nur ein Stein, halbe Geschwindigkeit, mit der Hand am Not-Aus bzw. an Ctrl+C:

```bash
~/station_capture --label good --go --max-bricks 1 --speed 0.5
```

Dabei prüfen:
- Greift er mittig?
- Hält er den Stein an der Station, ohne dass er sich dreht?
- Ist der Stein im Seitenbild ganz drin? Dazu das Kontaktblatt in `sheets/` ansehen.

## Dauer

- Etwa 55 s pro Stein bei voller Geschwindigkeit: Greifen ~10 s, 18 Bilder ~27 s, Ablegen und Zurück ~15 s.
- Ein Feld mit 6 Steinen: etwa 6 min.

**Vorschlag für heute Abend (mit dem Advisor abgestimmt), zusammen etwa 35–45 min Armzeit:**

| Klasse | Steine | Durchgänge | Bilder (Seite) | Ziel |
|---|---|---|---|---|
| good | 10–12, verschiedene Farben/Formen | 2 × 5–6 | ~200 | PatchCore-Fit und -Schwelle |
| cross | 4–5 | 2 (beim zweiten Mal anders gedreht hinlegen) | ~150, davon ~40–60 mit sichtbarer Markierung | Klassifikator, Schwelle |
| circle | 4–5 | 2 | wie cross | wie cross |

Reicht die Zeit nicht, nur die Defektklassen aufnehmen, die bei der Demo vorkommen.

## Sichtung der Defekt-Bilder (wichtig)

Ein Defekt-Stein zeigt seine Markierung nur in einem Teil der Winkel. Bilder ohne sichtbare Markierung wären für den
Klassifikator falsch beschriftet.

1. `~/station_capture --review cross` starten.
2. Im Browser `http://localhost:8791` öffnen, vom Mac aus nach
   `ssh -N -L 8791:localhost:8791 intel@<robot-laptop-ip>`.
3. Pro Stein die Bilder anklicken, in denen die Markierung **sichtbar** ist (grün = behalten), dann „Speichern“.
   - Nicht angeklickte Crops wandern nach `crops_hidden/cross/` und gehen nicht ins Training.
   - Erneutes Speichern holt Bilder auch wieder zurück.
4. Etwa 10 s pro Stein. Für `good` ist keine Sichtung nötig, dort ist alles vorausgewählt.

## Was gespeichert wird

Alles liegt unter `~/so101-data/station_capture/`. Das sind echte Fotos: Sie bleiben auf dem Laptop und kommen
**nicht** nach git.

| Pfad | Inhalt |
|---|---|
| `raw/<klasse>/<stem>_side.png` | Seitenkamera 1280×720, verlustfrei |
| `raw/<klasse>/<stem>_hand.png` | Handkamera 640×480, frischer Frame nach dem Stillstand |
| `raw/<klasse>/<stem>.json` | Metadaten: Klasse, Lauf, Stein, Farbe, Form, Lage auf dem Tisch, Greiferwert, Neigung, Drehwinkel, gemessene Gelenke, Zeit, Crop-Box, ok |
| `crops/<klasse>/<stem>.jpg` | 256×256-Ausschnitt um den Stein aus dem Seitenbild: Eingabe für YOLO-cls (Ordner = Klasse) und PatchCore (`good`) |
| `crops_hidden/<klasse>/` | bei der Sichtung aussortiert |
| `sheets/<klasse>/<lauf>_bNN.jpg` | alle Crops eines Steins auf einem Blatt, zum schnellen Prüfen |
| `runs/<lauf>.log`, `.json`, `_top.jpg` | Protokoll, Zusammenfassung und Übersichtsbild mit den erkannten Steinen |
| `runs/<lauf>_top.mp4` | Top-Kamera als Video (seit 6.12., 00:45): 1280×720, 30 fps, mp4v, vom Enter bis zum Parken; ~37 MB/min |
| `runs/<lauf>_top.csv` | eine Zeile pro Videoframe: `video_frame, cam_frame, unix_time, monotonic`. Jede `<stem>.json` nennt `top_video` und `top_cam_frame` ihres Top-Bilds |
| `index.csv` | eine Zeile pro Bild |

- `<stem>` = `<MMDD_HHMMSS>_b<NN>-<farbe><form>_t<neigung>_r<drehwinkel>`, z. B.
  `1205_231502_b03-red2x2_t-15_r+070`.
- **Keine Crops** (`ok: false`, die Rohbilder bleiben) in zwei Fällen:
  - **Der Stein hat sich in den Backen bewegt.** Dann hat sich der Greiferwert um mehr als 2 geändert. Oder der
    Fleck des Steins im Seitenbild sieht nach den Drehungen anders aus als vorher an derselben Pose
    (Überlappung < 0,6). Der Greiferwert allein sieht nur eine Änderung der Breite; ein 2×2, der sich dreht, behält
    sie.
  - **Im Bild fand sich kein Fleck in der Farbe des Steins.**

**Ausschnitt:**
- `side_crop` im Skript sucht den größten Fleck in der Farbe des Steins in dem Bereich, in dem der gehaltene Stein
  liegt.
- Daraus wird ein Quadrat mit Rand 1,3 wie `Inspector.crop`, verkleinert auf 256 px.
- Die Inspektion bei der Demo muss **denselben** Ausschnitt verwenden: `from station_capture import side_crop`.
  PatchCore reagiert empfindlich auf andere Ausschnitte.
- Die Rohbilder erlauben später jeden anderen Ausschnitt.

**Split:** nach physischem Stein, nicht nach Bild. Pro Klasse 2–3 `good`-Steine und je 1 Defekt-Stein zurückhalten
(`brick_key` in den Metadaten). Die PatchCore-Schwelle kommt aus zurückgehaltenen guten Bildern gegen sichtbare
Defekt-Bilder.

**Zum Mac oder zu Modal** nur über Julians Volume `so101-recordings`, z. B.:

```bash
~/so101-modal-env/bin/modal volume put so101-recordings ~/so101-data/station_capture station_capture
```

## Wie der Arm fährt (Sicherheit)

- **Übersichtspose** `[60, −60, 40, 0, −2.1]`: hin und zurück nur über LOAD `[−7.8, −26.5, 14.2, 98.8, −3.7]`.
- **Steinerkennung:** `ik_start.find_bricks` auf der gefitteten Karte des IK-Teachers (`FittedTopView`, 6 mm, Drift
  der Top-Kamera herausgerechnet).
  - Scheitert die Drift-Messung, wird höchstens dreimal hintereinander die letzte gute Korrektur verwendet.
  - Die alte Homographie von 09:46 (5 cm daneben) wird nicht benutzt.
- **Griff:** `ik_teacher_collect.Teacher.plan`, zentriert.
  - Start 4,5 cm, senkrecht hinunter auf die Operator-Höhe + 5 mm.
  - Kontakt-Stopp, falls er vorher aufsitzt.
  - Unten: stillhalten, Greifer ganz zu, warten bis die Backen stehen, dann +0,25 s, erst dann heben.
  - Gehalten heißt: Greifer nach dem Heben bei 6–25 (2×2 ~17, 1×2 ~9,5, offen 30–40, leer ~2).
  - An der Station muss der Wert höchstens 2 unter dem Wert nach dem Heben liegen. Das Ziel steht dort 3 unter dem
    Messwert; ein verlorener Stein ließe die Backen also nur um 3 zugehen, und der Wert läge immer noch bei 6–25.
- **Tragen:** Danach steht das Greifer-Ziel 3 Einheiten unter dem Messwert, damit der Servo nicht 30 s mit voller
  Kraft drückt.
  - Über 55 °C am Greifer-Servo wartet das Skript mit offenem Greifer.
- **Station:** Pose aus `station_shots.py` (Episode 65), das Durchhängen wird korrigiert.
  - Drehwinkel −140 … +140° in 35°-Schritten, 10° vor den Anschlägen geklippt, höchstens 90°/s.
  - Vor jedem Bild 0,5 s stillstehen.
  - Zweite Neigung −15° (Werkzeug flacher):
    - Per IK über Schulter, Ellbogen und Handgelenk. Die Backenspitzen und damit der Stein bleiben an derselben Stelle
      im Seitenbild.
    - Nur das Handgelenk zu kippen hätte den Stein um ~4 cm (~300 px) aus dem Bild geschoben.
    - Positive Neigungen gehen Richtung Tisch: +25° allein am Handgelenk brächte die Spitzen auf 5,5 cm.
- **Fahrten prüfen:** Gelenk-Fahrten zwischen festen Posen prüfen vorher per FK ihren tiefsten Punkt.
  - Mit Stein gelten ≥ 5,8 cm für die Backenspitzen. Der Stein hängt ~1,2 cm tiefer, der Ellbogen sackt beim Fahren
    bis ~1,1 cm ab; damit bleibt ~1 cm Luft über einem stehenden Stein.
  - Während der Fahrt liest das Skript die Gelenke. Liegen die gemessenen Spitzen 1,5 cm unter dem geplanten
    tiefsten Punkt, stoppt es und parkt.
- **Ablegen:** Nach den Bildern fährt der Arm immer über den Teller und öffnet. Ein in den Backen verrutschter
  Stein kann noch drin sein.
- **Grenzen:** Bodenschutz −1 cm, Drehmoment 60 %, Schritte über `filter_safe_ticks`.
  - Der IK-Teacher hat am Arm gesehen, dass der Ellbogen beim Fahren ~2,7° hinterherhängt. Der Griff hier ist
    zentriert, es gibt also kein seitliches Korrigieren knapp über dem Stein.
  - Falls das Absacken trotzdem stört: `--body-torque-pct 80` (nur die fünf Armgelenke, der Greifer bleibt bei 60 %).
- **Fehler:**
  - Fehlgriff: neu erkennen, höchstens 2 Versuche pro Stelle.
  - Nach 3 Fehlern in Folge parkt der Arm und das Skript endet.
  - Ctrl+C, abgerissenes SSH (SIGHUP) oder SIGTERM: hoch, über LOAD in die Ruhepose, erst dort Drehmoment aus.
    Weitere Ctrl+C während des Parkens werden ignoriert.
  - Hält der Arm beim Abbruch einen Stein, parkt er mit dem Stein; beim Abschalten des Drehmoments fällt er ~2 cm.

## Offline-Test (ohne Hardware)

```bash
~/so101-vla-env/bin/python ~/station_capture.py --offline ~/so101-data/stills/top_2026-12-05/0034_color.png \
    --offline-side ~/so101-data/stills/station_2026-12-05/good --label testgood --go --out /tmp/sc_test
```

Simulierter Arm (`FakeBus` des IK-Teachers), Top-Standbild, alte Stationsbilder. Getestet am 5.12.:
- Erkennung auf den gespeicherten Top-Bildern;
- IK-Pläne mit FK-Höhen;
- Stationswege;
- drei Steine hintereinander (zwei davon synthetisch verschoben);
- Fehlgriffe mit Abbruch nach 3;
- ein in den Backen verrutschter Stein und ein nach dem Lockern verlorener Stein;
- ein absackender Arm (Fahrt stoppt, Arm parkt);
- Ctrl+C mitten in der Station;
- ein zu weit entfernter Teller (wird verweigert);
- die Sichtungs-Seite.

## Bekannte Grenzen

- Der Bereich, in dem der gehaltene Stein im Seitenbild liegt (`--side-roi`, Standard x 300–1020, ganze Höhe), ist
  aus den alten Bildern geschätzt. Nach dem ersten echten Lauf das Kontaktblatt prüfen.
- Die IK-Neigung ist nur offline geprüft (Spitzen bleiben auf wenige mm). Am Arm hängt sie vom Durchhang ab; der
  Ausschnitt folgt ohnehin dem Farbfleck.
- Die alten 42 Dateien unter `stills/station_2026-12-05/good/g2x2a*` sind der orange 2×2 **mit Kreuz**.
  - Vorschlag: nur nach Rückfrage nach `cross/` verschieben, die alten Handbilder verwerfen (zum Teil veraltete
    Frames) und die Seitenbilder nur als Testsatz ohne Hintergrund-Karton nutzen.
