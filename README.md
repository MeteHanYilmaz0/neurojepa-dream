# NeuroJEPA-Dream v3

**Corruption-Resilient, Conflict-Aware Multimodal Neural Visual Decoding via Masked Joint-Embedding Prediction**

- **Course:** YZM5110 — Multimodal Machine Learning (Practical Project, December 2026)
- **Author:** Mete Han Yılmaz
- **Pinned Release Tag:** `v1.0.0`
- **Final Report:** [Yilmaz_YZM5110_Practical.pdf](Yilmaz_YZM5110_Practical.pdf)
- **Presentation Slides:** [Yilmaz_YZM5110_Practical_Slides.pdf](Yilmaz_YZM5110_Practical_Slides.pdf)
- **Editable Architecture Diagram (Excalidraw):** [figures/neurojepa_v3_architecture.excalidraw](figures/neurojepa_v3_architecture.excalidraw)

![NeuroJEPA-Dream v3 Architecture](figures/fig0_architecture_diagram.png)

---

## Key Results (v3 — 4 THINGS-EEG2 Subjects × 3 Seeds = 12 Runs/Model)

| Model (200-Way Zero-Shot Top-1 / Top-5 %) | Clean EEG | Clean Multimodal Gated | 50% Drop | Occipital Drop | ±100ms Jitter | 0 dB REM/EMG | 1-Trial SNR | Sleep Stress (EEG) | Sleep Stress (Multimodal) | Corruption AUROC | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Unimodal Coarse-Text Only* | 8.50 / 33.00 | — | — | — | — | — | — | — | — | — | — |
| Linear Ridge/MLP (Ref.) | **28.12 / 57.42** | — | 11.00 / 30.46 | 14.29 / 36.25 | 3.33 / 10.37 | 9.87 / 29.87 | 3.87 / 15.04 | 1.79 / 7.54 | — | 50.0% | 0.16 ms |
| NICE-CNN (Ref.) | 23.42 / 53.08 | — | 5.46 / 16.75 | 6.08 / 19.58 | 4.37 / 14.87 | 9.29 / 27.58 | 4.21 / 14.00 | 2.04 / 8.92 | — | 50.0% | 0.53 ms |
| No-JEPA Transformer (Abl.) | 24.58 / 53.67 | 30.00 / 60.42 | 10.08 / 27.92 | 13.21 / 36.42 | 3.42 / 12.04 | 11.33 / 29.79 | 5.04 / 15.96 | 1.96 / 7.54 | 4.96 / 16.75 | 98.3% | 2.45 ms |
| JEPA Vision-Only (Abl.) | 23.08 / 52.17 | 28.17 / 60.21 | **15.08 / 39.46** | **16.87 / 43.21** | 10.46 / 31.00 | **12.37 / 33.46** | 5.96 / 18.67 | **5.83 / 21.46** | 10.21 / 30.37 | 93.3% | 2.63 ms |
| **NeuroJEPA-Dream v3 (Ours)** | **22.17 / 51.58** | **27.92 / 58.96** | **14.46 / 38.79** | **16.58 / 41.58** | **10.75 / 31.71** | **12.33 / 32.54** | **6.17 / 18.71** | **5.96 / 21.25** | **10.42 / 30.42** | **95.1%** | **2.81 ms** |

- **3.4×–4.0× higher Top-5 accuracy** under combined sleep/wearable stress vs. Linear/NICE-CNN/No-JEPA.
- **95.1% Corruption Detection AUROC** (vs. 50.0% random baselines) and **78.3% False-Memory Conflict Detection AUROC** (validation-calibrated, zero test leakage).
- **Lightweight:** 5.07M parameters, **2.81 ms/sample** inference latency, **172.2 MB** peak VRAM.

---

## Quick Start & Reproducibility

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Local Unit Verification (~5 seconds, CPU, zero downloads)
Verifies all sleep/wearable corruption simulators, `SIGReg`, spatial block masking, shallow ERP residual skip, conflict/abstention gate, and figure generation:
```bash
python scripts/verify_local.py
```

### 3. Full 4-Subject × 3-Seed GPU Evaluation (~10–15 min on NVIDIA L4 / H100)
Automatically downloads public HuggingFace datasets (`shakkak13/things-eeg2-preprocessed` & `LidongYang/EEG_Image_decode`) and reproduces all tables in `results/` and figures in `figures/`:
```bash
python scripts/train_and_eval.py --config configs/default.yaml
python scripts/plot_results.py --results-dir results --out-dir figures
```
Or run one-click on Google Colab using [notebooks/Colab_NeuroJEPA_Dream.ipynb](notebooks/Colab_NeuroJEPA_Dream.ipynb).

### 4. Interactive Live Demo (Gradio)
After training `sub-08` checkpoints (or placing `checkpoints/neurojepa_dream_sub-08_best.pt` and `checkpoints/nice_cnn_baseline_sub-08_best.pt`):
```bash
python app/demo_gradio.py
```

---

## Repository Structure
- `configs/default.yaml` — Exact hyperparameters, subjects (`sub-08, sub-01, sub-02, sub-03`), seeds (`42, 123, 456`), and loss weights (`sigreg_loss_weight: 0.05`).
- `src/models.py` — `LinearEEGBaseline`, `ContrastiveCNNBaseline`, `ChannelTransformerEncoder` (with STST-JEPA shallow ERP skip), `NeuroJEPADream` (EMA target + predictor + `sigreg_loss` + Multi-Mode Reliability Head + Conflict/Abstention Gate).
- `src/corruptions.py` — Spatial block masking, random electrode dropout, targeted occipital dropout, single-trial SNR subsampling, temporal onset jitter, and REM EOG+EMG physiological artifacts.
- `src/dataset.py` — THINGS-EEG2 loader & cross-modal OpenCLIP ViT-H/14 coarse category builder.
- `scripts/train_and_eval.py` — Full multi-subject, multi-seed training, evaluation, and resource profiling harness.
- `scripts/plot_results.py` — Reproduces `figures/fig1..fig4.{png,pdf}` directly from `results/summary_table.csv` and `results/resource_and_diagnostics.csv`.
- `app/demo_gradio.py` — Interactive Gradio web demo comparing NICE-CNN vs. NeuroJEPA-Dream v3 under live corruptions and false-memory conflicts.
- `results/` — Saved CSV/JSON benchmark outputs (`summary_table.csv`, `resource_and_diagnostics.csv`, `all_runs.csv`, `failure_cases.json`).
