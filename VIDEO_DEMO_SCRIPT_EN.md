# NeuroJEPA-Dream v4 — 4.5-Minute English Video Demo Script (YZM5110)

> **Recording Setup (Before Pressing Record):**
> 1. Open 3 clean tabs/windows:
>    - Tab 1: `Yilmaz_YZM5110_Practical_Slides.pdf` (Fullscreen)
>    - Tab 2: Live Gradio App (`python app/demo_gradio.py` at `http://127.0.0.1:7860`)
>    - Tab 3: `NeuroJEPA_3D_Visualizer.html` (Fullscreen 3D Three.js viewer)
> 2. Record at 1080p with OBS Studio or Windows Clipchamp (`Win + Alt + R`). Speak clearly and calmly (~130 words/min).

---

## Segment 1 (0:00 – 0:50) — Problem, Novelty & Architecture [Slides 1–4]

**[Show Slide 1 — Cover]**
> "Hello everyone, I am Mete Han Yılmaz, and this is my YZM5110 Practical Project: **NeuroJEPA-Dream v4**, a corruption-resilient, conflict-aware multimodal neural visual decoding system."

**[Switch to Slide 2 — Problem]**
> "Existing EEG-to-image decoders like NICE-EEG and ATM-S work well in shielded labs with 80 averaged trials and intact electrode caps. However, in real wearable or overnight sleep settings, brain signals face four simultaneous degradations: pillow-contact electrode dropout, low single-trial SNR, temporal onset jitter without a stimulus trigger, and strong REM ocular and muscle artifacts. On top of that, when a user wakes up and gives a brief verbal note like 'I saw an animal,' morning recall is often vague—or even a false memory that contradicts the brain signal."

**[Switch to Slide 3 — Novelty & Slide 4 — Architecture]**
> "Recent 2025–2026 EEG-JEPA foundation models like Laya, STST-JEPA, and MIND-EEG build artifact-resilient encoders, but they are strictly unimodal and do not perform OpenCLIP visual decoding or cross-modal conflict gating. NeuroJEPA-Dream v4 bridges both worlds: it combines spatial block electrode masking, an active-fraction-gated shallow ERP skip connection, LeJEPA isotropic Gaussian regularization (`SIGReg`), a 20-way semantic conflict head, a multi-mode reliability estimator, and Test-Time Jitter Ensembling—all in a 5-million-parameter model running in under 3 milliseconds."

---

## Segment 2 (0:50 – 1:40) — Live Gradio Demo: Typical Clean Example [Tab 2: Gradio]

**[Switch to Gradio App: Trial #1 (`antelope`), Reps = `80`, Drop = `0%`, Jitter = `0 ms`, SNR = `Clean`, Recall = `True Coarse Category`, TTJE = `Checked`]**
> "Let's see the system running live on unseen zero-shot test trials from THINGS-EEG2. First, a typical clean laboratory trial—Trial 1, ground truth **antelope**, with a consistent coarse verbal hint, **animal**. When I click Decode Brain Signal..."

**[Click "Decode Brain Signal" and point to the 17-channel EEG plot & green badge]**
> "All 17 visual-cortex electrodes are active in blue. The system reports **RELIABLE & CONSISTENT** with reliability 0.99, fuses both modalities adaptively, and both NeuroJEPA-Dream and the NICE-CNN baseline successfully decode the visual concept."

---

## Segment 3 (1:40 – 3:05) — Live Gradio Demo: Sleep Stress, False-Memory Conflict & Failure/Abstention [Tab 2: Gradio]

**[Move sliders: Reps = `5`, Drop = `35%`, Jitter = `50 ms`, SNR = `5 dB (Moderate REM/EMG)`, click Decode]**
> "Now let's simulate realistic wearable sleep stress: only 5 repetitions, 35% detached electrodes shown in dashed red, 50 milliseconds of onset jitter, and 5 dB REM ocular and muscle artifacts. Watch what happens: the standard NICE-CNN baseline completely collapses to unrelated objects, whereas **NeuroJEPA-Dream v4 with Test-Time Jitter Ensembling** imputes the missing cortex activity in latent space and recovers the target."

**[Change Recall dropdown to `Custom / Conflict: furniture`, set Drop = `0%`, SNR = `Clean`, click Decode]**
> "Next, what if the user's morning recall is a **false memory**? Here the brain saw an antelope, but the user mistakenly reports **furniture**. Notice the purple alert: **CROSS-MODAL CONFLICT DETECTED**. Our validation-calibrated 20-way conflict head spots the contradiction and automatically sets the text weight to zero, protecting neural decoding instead of letting false text corrupt it."

**[Move sliders to extreme corruption: Drop = `50%`, SNR = `0 dB (Severe REM/EMG)`, click Decode]**
> "Finally, what happens when the EEG signal itself is too severely corrupted? Instead of hallucinating a confident wrong answer, the reliability head drops below 0.35 and triggers **ABSTAINED**, explicitly warning the user that signal quality is insufficient. And we also document genuine failure cases in our report—for instance, narrow elongated objects like *baseball bat* are still confused with visually similar cylinders like *balance beam* or *chopsticks* due to the physical SNR ceiling of 17-channel scalp EEG."

---

## Segment 4 (3:05 – 3:40) — 3D Visual Cortex & Semantic Space [Tab 3: Three.js Visualizer]

**[Switch to `NeuroJEPA_3D_Visualizer.html`, click `Occipital Drop (Pillow)` then `False-Memory Conflict`, orbit slightly]**
> "To make these internal mechanisms transparent, I also built this interactive 3D Three.js explorer. On the left, when occipital electrodes detach against a pillow, golden JEPA arcs impute the missing region from intact parietal channels. On the right, in 3D OpenCLIP space, NICE-CNN's blue vector drifts off-target, while NeuroJEPA-Dream's green vector stays locked onto the gold target—and under false-memory recall, the red conflict shield blocks the false purple pull."

---

## Segment 5 (3:40 – 4:30) — Quantitative Results, Limitations & Wrap-Up [Slides 5–8]

**[Switch back to Slides 5, 6, 7, 8 briefly]**
> "Everything you just saw in the live demo aligns directly with our 60-run benchmark across 4 subjects and 3 random seeds:
> - Under **combined sleep stress**, NeuroJEPA-Dream achieves **3.0× to 3.5× higher Top-5 retrieval** than Linear and NICE-CNN baselines, and **43.04% Top-5** under targeted occipital loss (2.2× NICE-CNN).
> - Our v4 upgrades boosted **False-Memory Conflict AUROC to 87.1%**, **Corruption Detection AUROC to 93.8%** versus 50% random baselines, and **±100 ms Jitter Top-5 to 33.75%** via TTJE—all in **2.91 milliseconds** and **173 MB VRAM**.
> - We also verified our sleep-artifact simulator against canonical PhysioNet Sleep-EDF human REM spectra, achieving **98.6% cosine spectral alignment**.
>
> Honestly, our main limitations are that we evaluate simulated sleep domain shift on waking perception EEG and train subject-specific models—direct transfer to real pre-awakening dream corpora like Dream2Image and cross-subject scaling are our next steps. All code, configs, saved CSVs, report, and this demo are publicly reproducible on GitHub under tag `v2.0.0`. Thank you!"
