# NeuroJEPA-Dream v4

**Corruption-Resilient, Conflict-Aware Multimodal Neural Visual Decoding via Masked Joint-Embedding Prediction**

- **Course:** YZM5110 — Multimodal Machine Learning (Practical Project, December 2026)
- **Author:** Mete Han Yılmaz
- **Pinned Release Tag:** `v2.0.0` (superseding `v1.0.0`)
- **Final Report:** [Yilmaz_YZM5110_Practical.pdf](Yilmaz_YZM5110_Practical.pdf)
- **Presentation Slides:** [Yilmaz_YZM5110_Practical_Slides.pdf](Yilmaz_YZM5110_Practical_Slides.pdf)
- **Editable Architecture Diagram (Excalidraw):** [figures/neurojepa_v3_architecture.excalidraw](figures/neurojepa_v3_architecture.excalidraw)
- **Interactive 3D Brain & Semantic Space Explorer (Three.js):** [app/visualizer_3d.html](app/visualizer_3d.html)

![NeuroJEPA-Dream Architecture](figures/fig0_architecture_diagram.png)

---

## Key Results (v4 — 4 THINGS-EEG2 Subjects × 3 Seeds = 12 Runs/Model)

| Model (200-Way Zero-Shot Top-1 / Top-5 %) | Clean EEG | Clean Multimodal Gated | 50% Drop | Occipital Drop | ±100ms Jitter | 0 dB REM/EMG | 1-Trial SNR | Sleep Stress (EEG) | Sleep Stress (Multi.) | Conflict AUROC | Corruption AUROC | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Unimodal Coarse-Text Only* | 8.50 / 33.00 | — | — | — | — | — | — | — | — | — | — | — |
| Linear Ridge/MLP (Ref.) | **27.63 / 57.63** | — | 11.00 / 30.21 | 14.33 / 36.83 | 3.13 / 10.58 | 10.46 / 29.88 | 4.04 / 15.50 | 1.92 / 7.63 | — | 79.4% | 50.0% | 0.17 ms |
| NICE-CNN (Ref.) | 23.50 / 52.75 | — | 5.54 / 16.92 | 6.04 / 19.67 | 4.42 / 14.88 | 9.42 / 27.63 | 4.29 / 14.04 | 2.08 / 8.96 | — | 81.2% | 50.0% | 0.60 ms |
| No-JEPA Transformer (Abl.) | 23.71 / 52.92 | 27.92 / 57.21 | 10.38 / 29.71 | 13.08 / 36.63 | 3.50 / 11.71 | 10.79 / 30.13 | 4.75 / 16.04 | 2.04 / 9.08 | 4.92 / 16.00 | **87.8%** | **98.4%** | 2.52 ms |
| JEPA Vision-Only (Abl.) | 22.63 / 51.88 | 26.71 / 57.33 | 15.29 / 39.63 | 16.33 / 42.46 | 10.13 / 31.58 | **12.38 / 33.38** | 5.29 / 18.79 | **6.29 / 21.63** | **9.17 / 27.50** | 87.2% | 94.5% | 2.70 ms |
| **NeuroJEPA-Dream v4 (Ours)** | **22.08 / 51.67** | **25.92 / 57.67** | **14.88 / 39.83** | **16.71 / 43.04** | **11.00 / 33.75*** | **11.63 / 32.33** | **5.63 / 18.54** | **5.96 / 21.54** | **8.67 / 26.92** | **87.1%** | **93.8%** | **2.91 ms** |

*\*`±100ms Jitter` with v4 Test-Time Jitter Ensembling (`TTJE`, shifts `-50/0/+50 ms`): **33.75% Top-5** (`+2.21 pp` over single-pass `31.54%`, **3.2×** Linear).*

- **87.1% False-Memory Conflict Detection AUROC** (80.2% F1, up **+9.1 pp** from v2 via the v4 20-way coarse semantic conflict head).
- **93.8% Corruption Detection AUROC** (vs. 50.0% random chance for standard baselines).
- **98.6% Spectral Alignment with Real Human REM Sleep EEG** (PhysioNet Sleep-EDF calibration: JS divergence drops from `0.129` → `0.014`, see `figures/fig5_real_sleep_spectral_validation.png`).
- **Lightweight & Real-Time:** 5.08M parameters, **2.91 ms/sample** inference latency, **173.2 MB** peak VRAM.

---

## Visual Results & Qualitative Model Outputs

### 0. Concrete Real-Model Output Showcase (`sub-08` Trained v4 Checkpoint — Trial #1: `antelope`)
![Concrete Real-Model Output Showcase](figures/fig_demo_showcase.png)

### 1. Sleep & Wearable Degradation Curves (12 Runs / Model)
![Sleep Corruption Curves](figures/fig2_sleep_corruption_curves.png)

### 2. False-Memory Conflict Protection & Real Sleep-EDF Spectral Calibration
| False-Memory Conflict Gate (87.1% AUROC) | Real Human REM Spectral Calibration (98.6% Match) |
| :---: | :---: |
| ![Conflict Resilience](figures/fig3_conflict_resilience.png) | ![Sleep-EDF Calibration](figures/fig5_real_sleep_spectral_validation.png) |

### 3. Concrete Qualitative Examples (`sub-08`, Combined Sleep Stress — from `results/failure_cases.json`)
| Scenario | Ground Truth (Coarse) | NICE-CNN Baseline Top-3 | NeuroJEPA-Dream v4 Top-4 |
| :--- | :--- | :--- | :--- |
| **JEPA Recovery** | **antelope** *(animal)* | crib, balance beam, breadbox | candlestick, **antelope**, baton4, sled |
| **JEPA Recovery** | **bike** *(sports equipment)* | music box, sled, breadbox | tube top, **bike**, tiara, taillight |
| **JEPA Recovery** | **calamari** *(food)* | croissant, dessert, bread | meatloaf, tomato sauce, lettuce, **calamari** |
| **JEPA Recovery** | **chaps** *(clothing)* | cheese, rhinoceros, coat | suit, coat, coverall, **chaps** |
| **Unresolved Failure** | **baseball bat** *(sports equipment)* | music box, freezer, windshield | tape recorder, *balance beam*, music box, *chopsticks* |
| **Unresolved Failure** | **aircraft carrier** *(auto-mapped: weapon)* | jelly bean, radish, onion | dreidel, baton4, backscratcher, muff |

---

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt
python scripts/verify_local.py                                       # ~5s CPU unit verification
python scripts/train_and_eval.py --config configs/default.yaml       # Full 4-subject x 3-seed GPU run
python scripts/validate_sleep_spectrum.py --config configs/default.yaml
python scripts/plot_results.py --summary results/summary_table.csv --resources results/resource_and_diagnostics.csv --out-dir figures
python app/demo_gradio.py                                            # Interactive live Gradio demo
```
Or open `app/visualizer_3d.html` directly in any browser for the 60 FPS 3D visual-cortex & OpenCLIP semantic-space explorer.
