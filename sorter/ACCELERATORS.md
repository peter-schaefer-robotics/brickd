# Was läuft wo auf dem Intel-Laptop: CPU, Arc-iGPU, NPU

Stand: 6.12.2026, Vormittag. Roboter-Laptop: HP OmniBook Ultra 14, Core Ultra X9 388H (Panther Lake). Er hat 16 Kerne
(4 P, 8 E, 4 LP-E), eine Arc-B390-iGPU (Xe3) und eine NPU 5 (50 TOPS). Laufzeit ist überall OpenVINO 2026.5, außer
beim Planer: Gemma läuft über llama.cpp Vulkan.

## Kurzfassung

| Modell im Demo-Loop | Gerät | Laufzeit, Präzision | Latenz (p50) | statt CPU | Warum dieses Gerät |
|---|---|---|---|---|---|
| SmolVLA s4, Greifen und Ablegen | **iGPU** | OpenVINO FP16 | 51 ms pro Chunk (50 Aktionen) | 951 ms | Nur die iGPU ist schnell genug für 20 Aktionen pro 667 ms. Auf der NPU kompiliert das Modell nicht (Bucketize si64) |
| SmolVLA GRAB+, Greifen und Ablegen | **iGPU** | heute PyTorch XPU bf16, 143 ms; OpenVINO-IR: GPU f32 richtig, **GPU f16 falsch** (4,46) | in der Chain gemessen: 200–400 ms pro Chunk | – | wie s4 |
| YOLO11n-seg Stein-Detektor (Top-Kamera) | **NPU** | OpenVINO FP16 | 2,1 ms | 20,8 ms | Bleibt schnell (4,6 ms), während die Policy die iGPU hält. Auf der iGPU wären es 62 ms, auf der CPU 36 ms |
| YOLO11n-cls Markierungs-Klassifikator | **NPU** | OpenVINO FP16 | (Messung folgt) | | klein, statisch, läuft neben der Policy |
| PatchCore v2_masked (Station) | **iGPU** | OpenVINO FP16 | 3,1 ms | 48,5 ms | Während der Inspektion steht die Policy still; auf der NPU 33 ms |
| Gemma 4 E4B, Planer (Q4_0) | **iGPU** | llama.cpp Vulkan | 19,6–21,7 Token/s, ~140 Token pro Tool-Call in 7–10 s | | Läuft nur, solange der Arm wartet. Gegen OpenVINO GenAI (INT4) misst das Team gerade, Ergebnis: OpenVINO langsamer (Zahlen folgen). Das Vision-Build läuft nicht auf der NPU |
| Parakeet TDT 0.6B v3, Sprache | CPU | ONNX | | | kurze Einzelaufgaben |

Die Zahlen sind Netzzeit auf festem Input, gemessen am 6.12. um 00:57 (`docs/bench/2026-12-06_0057`). Ausnahmen:
GRAB+ und Gemma sind live aus der laufenden Chain (Journal, 6.12. 10:30–10:58).

## Neu heute

1. **GRAB+ als OpenVINO-IR**, auf dem Laptop selbst exportiert (`scripts/smolvla_ov_export.py`):
   - Der Graph ist derselbe wie bei s4: Flow-Rauschen als Eingang, 10 Schritte ausgerollt, statische Formen, FP16-Gewichte.
   - Er liegt in einem **eigenen** Checkpoint-Ordner `~/so101-models/grabplus10k_ov`, mit Links auf die Checkpoint-Dateien
     und dem Unterordner `openvino/`.
   - `grabplus_latest` ist unverändert. Die Chain setzt `SO101_POLICY_BACKEND=openvino` und würde eine IR direkt neben
     dem Checkpoint beim nächsten Start einfach nehmen.
   - Abweichung zu PyTorch f32: max. 0,0018 auf 12 Eingaben, davon 8 echte Handbilder von heute. s4 liegt auf
     denselben Eingaben 2,3 daneben, die IR ist also wirklich GRAB+.
   - Ein Durchlauf durchs Sortier-Skript (`policy_backend_check.py`, CPU) liefert mittlere Aktionen wie PyTorch,
     innerhalb der Sampling-Streuung (2,4 bzw. 0,9 Einheiten).
2. **Sortier-Skript auf `peter-dev`:** Es hat jetzt das OpenVINO-Backend, das seit 01:04 auf dem Laptop läuft, plus
   `--backend openvino --ov-device GPU --ov-precision f16|f32`. Ohne diese Flags läuft es wie bisher mit PyTorch.
   f16 nur für IRs, die auf der GPU geprüft sind: s4 ja, GRAB+ nein.
3. **Live-Seite** `http://<laptop>:18805/` (Dienst `so101-accel`, `scripts/accel_monitor.py`). Sie zeigt:
   - Auslastung von CPU (P/E/LP-E), iGPU-Compute und NPU, dazu SoC-Leistung und Temperatur;
   - welcher Prozess die iGPU belegt;
   - welche Modelle die Chain wirklich geladen hat (aus ihrem Journal);
   - SmolVLA-Zeit pro Chunk im Loop und Gemma-Token/s.
4. **Benchmark** `scripts/accel_bench.py`: jedes Loop-Modell auf CPU, iGPU und NPU, mit p50/p95, Durchsatz und
   mJ pro Inferenz. Er verweigert den Start, solange die Chain den Arm-Port hält.
5. **Charts** `scripts/accel_charts.py`: Latenz pro Gerät, NPU-Auslagerung und Auslastung über einen Demo-Zyklus.
   Sie entstehen aus dem Benchmark-JSON und dem Log der Live-Seite.

## Live-Seite

- Läuft als User-Dienst auf den LP-E-Kernen 12–15, mit nice 10 und höchstens 512 MB.
  - Kosten: etwa 5 % eines Kerns.
  - Sie liest nur `/proc`, sysfs, das Journal der Chain und zwei Lese-Endpunkte (`/api/state` der Chain,
    `/slots` von llama-server).
  - Sie öffnet kein Gerät und lädt kein Modell.
- Neu starten (z. B. nach einem neuen Benchmark):

  ```bash
  systemctl --user restart so101-accel
  ```

- Erstmals starten:

  ```bash
  systemd-run --user --unit=so101-accel -p MemoryMax=512M -p Nice=10 -p CPUAffinity=12-15 \
    ~/so101-vla-env/bin/python ~/so101-accel/accel_monitor.py --port 18805 --bench ~/so101-accel/bench/latest/bench.json
  ```

- Vom Mac aus:

  ```bash
  ssh -N -L 18805:127.0.0.1:18805 intel@<laptop>
  ```

  Dann `http://localhost:18805/` öffnen.
- JSON für andere Seiten: `/api/now` (aktueller Stand) und `/api/history?since=<unix s>` (Zeitreihe). Die Antworten
  haben CORS `*`.
- Log jeder Messung: `~/so101-accel/telemetry/<datum>.jsonl`. Daraus entsteht der Auslastungs-Chart.

**Messquellen:**
- **iGPU:** Busy-Anteil der Compute-Engine (ccs) pro Prozess aus DRM-fdinfo (xe-Treiber), wie nvtop.
- **NPU:** `npu_busy_time_us` aus sysfs.
- **Leistung:** RAPL `package-0` (das ganze SoC).
- **SmolVLA:** die eigene Zeitmessung des Sortier-Skripts pro Versuch („N predictions (X s each)“) und die
  Pausen zwischen den Chunks aus `steps.csv`.

## Benchmark (braucht freie Beschleuniger)

```bash
# Chain gestoppt (fuser /dev/ttyACM* leer), dann:
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 ~/so101-vla-env/bin/python ~/so101-accel/accel_bench.py \
  --out ~/so101-accel/bench/$(date +%m%d_%H%M) --torch-xpu --throughput --gemma http://<robot-laptop-ip>:18790
ln -sfn ~/so101-accel/bench/<ordner> ~/so101-accel/bench/latest && systemctl --user restart so101-accel
```

- Dauer: etwa 6–8 min.
- `--devices CPU` misst nur CPU-Zeilen und darf neben dem laufenden Loop laufen (mit nice).
- GPU-Paritätscheck der GRAB+-IR:

  ```bash
  # (IR-Ordner vorher von openvino_gpu_f16_wrong/ nach openvino/ umbenennen, danach zurück)
  ~/so101-vla-env/bin/python smolvla_ov_export.py ~/so101-models/grabplus_latest --out ~/so101-models/grabplus10k_ov \
    --skip-convert --devices GPU:f16,GPU:f32 --noise-spread --frames '~/so101-data/grasp_tests/2026-12-06/1033*/p00_hand.jpg'
  ```

## GRAB+ mit OpenVINO fahren: nur f32 (f16 ist auf der GPU falsch)

- Die IR liegt **absichtlich** in `~/so101-models/grabplus10k_ov/openvino_gpu_f16_wrong/` und nicht in `openvino/`.
  - So findet weder das Sortier-Skript noch die Chain sie von selbst.
  - Die Chain gibt f16 vor; mit dieser IR wären die Aktionen 8–12 Einheiten daneben.
- **Nur mit f32 und nur bewusst:** den Ordner zurückbenennen und f32 setzen.

  ```bash
  mv ~/so101-models/grabplus10k_ov/openvino_gpu_f16_wrong ~/so101-models/grabplus10k_ov/openvino
  ```

  ```bash
  SO101_OV_PRECISION=f32 ~/smolvla_grasp_test.py -c ~/so101-models/grabplus10k_ov --backend openvino ...
  ```

  - In der Chain setzt dieselbe Env-Variable vor dem Start f32: Die Chain setzt ihre Werte mit `setdefault`, ein
    vorhandener Wert gewinnt.
  - Danach den Ordner wieder umbenennen.
- `grabplus` selbst bleibt PyTorch XPU, solange es keine geprüfte f16-Variante gibt. `grabplus_latest` nicht anfassen,
  sonst ändert sich Julians Chain beim nächsten Start.

## Vorschlag für Julians Chain-Seite (nicht umgesetzt)

Die Chain-Seite (`src/chain/chain.html`) ist Julians Code. Zwei Varianten, beide ohne Eingriff in seine Logik:
1. **Link oder iframe:** ein Reiter „Accelerators“, der `http://<host>:18805/` zeigt. Eine Zeile HTML.
2. **Kleine Karte:** Die Seite fragt `http://<host>:18805/api/now` jede Sekunde ab (CORS ist offen) und zeigt drei
   Zahlen: CPU %, iGPU %, NPU %. Dazu die ms pro Chunk der Policy. Etwa 30 Zeilen JS.

## HIL-Vergleich mit Telemetrie (`scripts/hil_report.py`)

- **Quelle:** Der Vergleich am echten Arm (`policy_compare.py`, ein anderes Session-Projekt) schreibt pro Lauf
  Start, Ende und das Urteil des Operators nach `~/so101-data/grasp_tests/policy_compare_<datum>.csv`.
- **Was `hil_report.py` daraus macht:**
  - Es verknüpft jeden Lauf über die Zeit mit dem Log des Grasp-Skripts (sein automatisches Urteil, s pro
    Vorhersage), mit `steps.csv` (Pausen zwischen Chunks) und mit der Telemetrie (iGPU, CPU, NPU, SoC-Leistung,
    Energie, RAM, welcher Prozess die iGPU nutzt).
  - Pro Policy: Erfolg mit 95-%-Intervall, innen/außen, Eingriffe, Kosten.
  - Precision, Recall und F1 des Skript-Urteils gegen den Operator.
  - P/R/F1 der Inspektionsmodelle mit Quelle:
    - PatchCore v2_masked: P 1,0, R 0,79, F1 0,88 (11 von 14 markierten Steinen, 0 von 11 Fehlalarmen);
    - YOLO-cls v2_masked: 6/6 der zurückgehaltenen Steine.
- **Aufruf auf dem Laptop:**

  ```bash
  ~/so101-vla-env/bin/python ~/so101-accel/hil_report.py
  ```

  Das schreibt nach `~/so101-accel/hil/<datum>/`. Danach die Charts:

  ```bash
  ~/so101-vla-env/bin/python ~/so101-accel/accel_charts.py --hil ~/so101-accel/hil/<datum>/hil_report.json --out <ordner>
  ```

  Ergebnis: `hil_success` und `hil_cost`.
- **Live:** Die Seite `:18805` zeigt während des Vergleichs eine Karte mit Erfolg pro Policy (innen/außen, ms pro
  Vorhersage), dem laufenden Prozess und dem RAM.

## Folientext (Entwurf, Englisch; Zahlen nach dem Benchmark-Fenster aktualisieren)

**The right model on the right engine, all on one Intel Core Ultra laptop**
- **Arc B390 iGPU:** the SmolVLA grasp/release policy, as an OpenVINO FP16 IR.
  - 51 ms per 50-action chunk, against 143 ms with PyTorch XPU and 951 ms on the CPU.
  - Also on the iGPU: the Gemma 4 E4B planner through llama.cpp Vulkan (~20 tokens/s generation, measured live in the
    loop) and PatchCore inspection (3 ms).
  - Gemma: llama.cpp Vulkan vs OpenVINO GenAI INT4 measured by the team; OpenVINO was slower (numbers follow).
    Until they are in, cite only: llama.cpp Vulkan on the same Arc B390, 625 tok/s prompt and 33 tok/s generation
    for a 3B-active model [cited: grigio.org]; OpenVINO INT8 E4B ~8 tok/s on unnamed hardware [cited: NoLlama]
    (sources: `docs/experiments/2026-12-05-openvino-speedups.md`).
- **NPU:** the YOLO11n-seg brick detector (2.1 ms) and the mark classifier.
  - Placing the detector there keeps the iGPU free for the policy: 4.6 ms on the NPU next to the running policy,
    62 ms when it shares the iGPU.
- **CPU:** the 30 Hz control loop, IK, cameras and speech (Parakeet).
- **Checked:** every model in the loop is an OpenVINO IR and was checked numerically against PyTorch.
  - GRAB+: max error 0.0018, against a run-to-run sampling spread of 1.5.
- **Shown live during the demo:** per-device utilisation, iGPU share per process, SoC power and model latency,
  on our accelerator page.

Charts: `docs/bench/accel_charts/` (`latency_per_device`, `npu_offload`, `utilization_cycle`; PNG and SVG).

## Fenster 11:13–11:24: Ergebnisse (`docs/bench/2026-12-06_1113_window/`)

- **Korrektheit der GRAB+-IR (belastbar):**

  | Gerät, Präzision | max. Fehler zu PyTorch f32 |
  |---|---|
  | CPU f32 | 0,0018 |
  | CPU f16 | 0,013 |
  | GPU f32 | 0,0018 |
  | **GPU f16** | **4,46 (falsch)** |
  | GPU f16, INT8-Gewichte | 0,096 |

  - Maßstab: Die Rausch-Streuung der Policy selbst liegt bei 1,51.
  - Im Sortier-Skript weichen die mittleren Aktionen mit OpenVINO GPU f16 um 8–12 Einheiten von PyTorch ab;
    die Sampling-Streuung liegt bei ~2.
  - Die s4-IR (auf Modal mit OpenVINO 2026.3 exportiert, bf16-Konstanten) ist in GPU f16 korrekt (0,007).
  - Der Fehler entsteht also nur im GPU-Plugin (openvino#40374, Panther Lake) und hängt an der Graph-Struktur.
  - **Folge:** GRAB+ mit OpenVINO nur in **GPU f32**, bis eine f16-Variante geprüft ist (`scripts/ov_f16_probe.py`).
    Auf keinen Fall `grabplus10k_ov` mit f16 fahren. Die Chain setzt f16 als Standard.
- **Latenzen dieses Fensters sind nicht verwendbar:** Alle Werte liegen 2–5× über denen von 00:57. Ursache, soweit
  belegbar:
  - Die CPU lief schon **ab 11:05, vor dem Fenster**, bei 95–99 % (Log der Live-Seite) und fiel erst um 11:24:35 auf
    4 %. Die Jobs des Fensters selbst nutzten im Schnitt 2,7 von 16 Kernen (systemd: 30,7 CPU-Minuten in 11 Minuten).
  - Auf derselben iGPU lief ab 11:17 der Gemma-Vergleich eines Teammitglieds (`gemma-compare`).
  - Um 11:26 hat der Kernel den Pi0.5-Server des HIL-Vergleichs beendet (OOM, 41,7 GB). In dieser Zeit liefen auch
    Studio-Modellimporte (`studio_import_smolvla.py`; um 11:25 wurden vier Modelle in Studio gelöscht). Welcher
    Prozess die CPU belegte, ist nachträglich nicht mehr festzustellen.
  - Die Live-Seite schreibt seit 11:37 CPU und RAM pro Prozess ins Log, damit so ein Fall künftig zuzuordnen ist.
  - Für Folien gelten die Zahlen von 00:57. Ein sauberes Fenster für die Latenzen steht noch aus.

## Offen

- GRAB+ in GPU f16 reparieren. Die Varianten liegen in `~/so101-accel/f16probe/`:
  - VLM-Präfix in f32 (rt_info);
  - Attention in f32;
  - Export mit bf16-Gewichten wie s4;
  - Laufzeit-Option `GPU_ENABLE_SDPA_OPTIMIZATION=NO`.
  - Test mit `ov_f16_probe.py run`, etwa 2 min GPU.
- GRAB+ mit OpenVINO **GPU f32** am Arm: numerisch richtig. Die Latenz ohne Last fehlt noch; s4 lag um 00:57 in f32
  bei 119 ms, PyTorch XPU bei 143 ms.
- Benchmark über alle Modelle in einem Fenster mit gestoppter Chain, inklusive Klassifikator.
- Gemma llama.cpp gegen OpenVINO GenAI: kommt vom Team (`git fetch`, dann `handin/` und `findings/`). Hier nicht nachmessen.
- **INT8-Gewichte für GRAB+** (`scripts/ov_compress_weights.py`, NNCF ohne Kalibrierdaten), Ordner
  `~/so101-models/grabplus10k_ov_int8w`:
  - Das IR schrumpft von 751 auf 377 MB und ist auf der CPU doppelt so schnell (839 statt 1647 ms).
  - Der Fehler gegenüber PyTorch steigt von 0,0018 auf 0,13.
  - Maßstab: Zwei Rausch-Ziehungen derselben PyTorch-Policy liegen im Median 1,51 auseinander, mindestens 0,89.
    FP16 liegt also bei 0,1 % der Sampling-Streuung, INT8 bei etwa 9 %.
  - Auf der iGPU noch nicht gemessen. Für die Demo bleibt es bei FP16.
- SmolVLA auf der NPU scheitert am Bucketize-Ausgang (si64). Das ließe sich im Graphen auf i32 umbauen; nicht vor der Demo.
