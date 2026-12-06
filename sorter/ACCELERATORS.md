# Was läuft wo auf dem Intel-Laptop: CPU, Arc-iGPU, NPU

Stand: 6.12.2026, Vormittag. Roboter-Laptop: HP OmniBook Ultra 14, Core Ultra X9 388H (Panther Lake). Er hat 16 Kerne
(4 P, 8 E, 4 LP-E), eine Arc-B390-iGPU (Xe3) und eine NPU 5 (50 TOPS). Laufzeit ist überall OpenVINO 2026.5, außer
beim Planer: Gemma läuft über llama.cpp Vulkan.

## Kurzfassung

| Modell im Demo-Loop | Gerät | Laufzeit, Präzision | p50 / p95 | auf der CPU | Warum dieses Gerät |
|---|---|---|---|---|---|
| SmolVLA GRAB+, Greifen und Ablegen | **iGPU** | heute PyTorch XPU bf16: 191 / 233 ms, im Loop 200–400 ms. Bereit: OpenVINO FP16 mit bf16-IR, **89 ms**, Fehler 0,012; nicht am Arm | 89 ms | 1070 ms | Nur die iGPU ist schnell genug. Die NPU kompiliert das Modell nicht (Bucketize si64) |
| SmolVLA s4, Greifen und Ablegen | **iGPU** | OpenVINO FP16, deployt | 77 / 80 ms (nachts 51 ms) | ~1000 ms | wie GRAB+ |
| YOLO11n-seg Stein-Detektor (Top-Kamera) | **NPU** | OpenVINO FP16 | 2,4 / 2,7 ms | 24,8 ms | Bleibt schnell, während die Policy die iGPU hält: 4,6 ms auf der NPU, 62 ms auf der iGPU |
| YOLO11n-cls Markierungs-Klassifikator | **NPU** | OpenVINO FP16 | 0,24 / 0,44 ms | 2,2 ms | klein, statisch, läuft neben der Policy |
| PatchCore v2_masked (Station) | **iGPU** | OpenVINO FP16 | 3,6 / 10,7 ms | 60,8 ms | Während der Inspektion steht die Policy still. Auf der NPU 24 ms |
| Gemma 4 E4B, Planer (Q4_0) | **iGPU** | llama.cpp Vulkan | 19,6–21,7 Token/s im Loop, 7–10 s pro Tool-Call | | Läuft nur, solange der Arm wartet. Gegen OpenVINO GenAI misst das Team (OpenVINO langsamer, Zahlen folgen) |
| Parakeet TDT 0.6B v3, Sprache | CPU | ONNX | | | kurze Einzelaufgaben |

- **Quelle:** sauberes Messfenster am 6.12. um 11:45 (`docs/bench/2026-12-06_1143_window2/`), Netzzeit auf festem
  Input. Auf der iGPU lief nur der Benchmark, die CPU lag im Median bei 12 %.
- **s4 schwankt:** In der Nacht (00:57) brauchte es 51 ms pro Chunk. Mittags war der Laptop wärmer (78 °C Median),
  OVMS hielt Gemma im Speicher, und kswapd lief.
- **Live gemessen:** Die Werte für GRAB+ in der Chain und für Gemma stammen aus dem Chain-Journal (6.12., 10:30–10:58).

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

## GRAB+ mit OpenVINO fahren: die bf16-IR (f16 richtig, 89 ms)

Messfenster 11:45. Fehler gegen PyTorch f32, zum Vergleich liegt die Rausch-Streuung der Policy bei 1,51:

| IR auf der iGPU | Fehler | ms pro Chunk |
|---|---|---|
| f32-Export in GPU f16 | 4,46 (falsch) | 90 |
| derselbe mit `GPU_ENABLE_SDPA_OPTIMIZATION=NO` | 4,46 (falsch) | 85 |
| derselbe mit VLM bzw. Attention in f32 (rt_info) | 4,46 (falsch) | 85–93 |
| **Export mit bf16-Gewichten wie s4 (`--keep-dtype`), GPU f16** | **0,012** | **89** |
| INT8-Gewichte, GPU f16 | 0,096 | 84 |
| f32-Export, GPU f32 | 0,0018 | 192 |
| PyTorch XPU bf16 (heute in der Chain) | – | 191 |

**Ordner:**
- `~/so101-models/grabplus10k_ov_bf16/openvino_untested/`: die richtige f16-Variante.
- `~/so101-models/grabplus10k_ov/openvino_gpu_f16_wrong/`: die falsche f16-Variante, nur für f32 brauchbar.

**Vor dem Einsatz am Arm:**
1. Eine Minute GPU für den Check im Sortier-Skript (PyTorch XPU gegen OpenVINO GPU f16, echtes Handbild):

   ```bash
   ~/so101-vla-env/bin/python ~/so101-accel/policy_backend_check.py ~/so101-models/grabplus10k_ov_bf16 <hand.jpg> \
     --script ~/so101-accel/smolvla_grasp_test_peterdev.py --ov GPU:f16
   ```

   Vorher den Ordner `openvino_untested` in `openvino` umbenennen.
2. Danach entweder das Sortier-Skript direkt:

   ```bash
   ~/smolvla_grasp_test.py -c ~/so101-models/grabplus10k_ov_bf16 --backend openvino --ov-precision f16
   ```

   Oder die Chain mit `--sort-policy ~/so101-models/grabplus10k_ov_bf16`. Ihr f16-Standard ist für diese IR
   richtig.
3. `grabplus_latest` nicht anfassen. Ob GRAB+ in der Demo mit OpenVINO fährt, entscheiden der User und Julian.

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

## Folientext (Englisch; Zahlen aus dem sauberen Fenster 11:45)

**The right model on the right engine, all on one Intel Core Ultra laptop**
- **Arc B390 iGPU:** the SmolVLA grasp/release policy as an OpenVINO FP16 IR.
  - GRAB+: 89 ms per 50-action chunk, against 191 ms with PyTorch XPU and 1070 ms on the CPU.
  - Checked against PyTorch: max error 0.012, against a sampling spread of 1.5.
  - The same iGPU runs PatchCore inspection (3.6 ms) and the Gemma 4 E4B planner through llama.cpp Vulkan
    (~20 tokens/s, measured live in the loop).
- **NPU:** the YOLO11n-seg brick detector (2.4 ms, CPU 24.8 ms) and the mark classifier (0.24 ms).
  - On the NPU the detector stays at 4.6 ms while the policy runs on the iGPU; on the iGPU it would take 62 ms.
- **CPU:** the 30 Hz control loop, IK, cameras and speech (Parakeet).
- **Verified, not assumed:** every IR is checked numerically against PyTorch.
  - One export was wrong in GPU f16 (a known Panther Lake GPU issue).
  - Re-exporting it with the checkpoint's bf16 weights fixed it, at the same speed.
- **Shown live:** per-device utilisation, iGPU share per process, SoC power and model latency on our accelerator
  page, joined with every hardware-in-the-loop grasp.
- **Gemma:** llama.cpp Vulkan vs OpenVINO GenAI was measured by the team; OpenVINO was slower (numbers follow).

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

- **GRAB+ mit der bf16-IR am Arm:**
  - Entscheidung des Users (11:50): **erst nach dem HIL-Vergleich**. Bis dahin wird nichts umgestellt und nichts geprüft.
  - Danach eine Minute GPU für `policy_backend_check.py`, dann den Ordner umbenennen (Abschnitt „GRAB+ mit
    OpenVINO fahren“).
  - Die Entscheidung liegt beim User und Julian.
- **HIL-Auswertung:** `hil_report.py` laufen lassen, sobald der Vergleich Läufe hat; danach die Charts
  `hil_success` und `hil_cost`.
- **Gemma llama.cpp gegen OpenVINO GenAI:** kommt vom Team (`git fetch`, dann `handin/` und `findings/`). Hier nicht
  nachmessen.
- **INT8-Gewichte für GRAB+** (`scripts/ov_compress_weights.py`, NNCF ohne Kalibrierdaten), Ordner
  `~/so101-models/grabplus10k_ov_int8w/openvino_untested`:
  - Das IR schrumpft von 751 auf 377 MB.
  - Auf der iGPU in f16: 84 ms, Fehler 0,096. Das ist kaum schneller als die bf16-IR (89 ms, Fehler 0,012).
  - Nicht für die Demo.
- SmolVLA auf der NPU scheitert am Bucketize-Ausgang (si64). Das ließe sich im Graphen auf i32 umbauen; nicht vor der Demo.
