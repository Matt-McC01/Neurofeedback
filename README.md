# fNIRS Continuous Motor Imagery Neurofeedback

A cap-agnostic, continuous graded fNIRS neurofeedback framework designed initially for healthy participants to establish intentional Motor Imagery (MI) control, serving as a translational foundation for post-stroke upper-extremity rehabilitation (both visual-only and paired with proportional exoskeleton glove feedback).

## Key Findings (Validated Across 79 Participants, 5 UE-MI Datasets & All 67 Datasets in `sposso22/fnirs-datasets`)

- **Winning Signal Pipeline:** `0.01–0.12 Hz` bandpass + Common Average Reference (CAR) + local baseline → optional **24-ROI 3D Cortical Grid** (cap-agnostic across 24–90+ channels) → **CAR Hemodynamic Stats** (`mean`, `slope`, `peak`, `std`, `HbO − HbR`) → per-participant **Shrinkage LDA** 1D axis → **1D Logistic Sigmoid** $P(\text{MI} \mid x)$.
- **Ranked by Sigmoid Certainty (33 participants, held-out runs):** `CAR Hemo → Shrinkage LDA` achieved **`42.3%` Sigmoid Probability Gap** (`45.6%` on 18 healthy `finemi` participants), **`0.172` Brier Score**, and **`62.5%` Plateau Certainty** (only `17.1%` stuck in the uncertain middle) — outperforming unrotated raw spaces, NCA, and 15,721-window unsupervised `NIR2Vec`.
- **Generalization Across 5 Upper-Extremity Datasets (79 participants, 24–90 ch caps):** **`0.836` AUC** on healthy `finemi` (100% of 18 participants > `0.67`), **`0.824`** on `fresh_motor`, and **`0.785`** Best-Side unilateral AUC on all 15 `stroke_bci` patients (Left/Right hand selection improved separation for 5–6/6 participants).
- **Pure Geometry vs. Classifier Metrics:** Stripping away ML revealed that pairwise Functional Connectivity worsens raw geometric overlap (`59.1%`), whereas simple `CAR Hemodynamic Stats` (`45.3%` raw overlap; `18.6%` on best healthy `subject16`) and `Motor-Cortex 10-ROI` (highest native Silhouette `+0.058`) cleanly separate MI from Rest before lightweight LDA rotation drops held-out overlap to `8.7–10.5%`.

## Quick Start — Interactive Neurofeedback Explorer

Open [`virtual_space_explorer.html`](virtual_space_explorer.html) directly in Chrome or Edge (self-contained HTML5/Canvas, no server required). Features:
- **5 Switchable Continuous Feedback UIs** driven by live Sigmoid $P(\text{MI} \mid x)$:
  1. **Hulk: Smash Walls** (punches brick walls on cue; persistent wall HP across cues; `Walls Smashed` counter)
  2. **Archer: Draw & Shoot (PB)** (draws bow during MI accumulating `Power × Time`, releases on Rest, tracks Personal Best distance)
  3. **Hosepipe: Burning Building** (3-story building extinguished top-to-bottom via `Pressure × Time` water flow + win screen)
  4. **Hosepipe: Grow Sunflower** (waters terracotta pot to grow a 16-petal golden sunflower + win screen)
  5. **Crosshair & Target** (continuous radial drift toward bullseye)
- **Live 2D Virtual Cluster Space** + **Live 1D Sigmoid Curve** side-by-side with **Target Side (Left/Right Hand)**, **Target Difficulty**, **Sigmoid Steepness ($k$)**, and **Sigmoid Shift ($x_0$)** operant-shaping sliders.

## Key Files

- [`DESIGN_RATIONALE_AND_NOVELTY.md`](DESIGN_RATIONALE_AND_NOVELTY.md) — Full scientific train of thought & novelty assessment
- [`virtual_space_explorer.html`](virtual_space_explorer.html) / [`build_explorer.py`](build_explorer.py) — Interactive 5-scene neurofeedback explorer
- [`benchmark_uemi_suite.py`](benchmark_uemi_suite.py) — 5-dataset Upper-Extremity MI generalization benchmark (79 participants)
- [`pure_geometric_separation.py`](pure_geometric_separation.py) — Zero-ML pure geometric overlap & silhouette benchmark
- [`rank_spaces_by_sigmoid.py`](rank_spaces_by_sigmoid.py) — Sigmoid certainty ranking (Probability Gap, Brier Score, Plateau Certainty)
- [`build_67dataset_pool.py`](build_67dataset_pool.py) & [`train_universal_67ds_spaces.py`](train_universal_67ds_spaces.py) — 67-dataset universal 3D ROI-Grid & Spatial-Coordinate Transformer
- [`build_motor_mi_superpool.py`](build_motor_mi_superpool.py) & [`train_supercharged_nir2vec.py`](train_supercharged_nir2vec.py) — 15,721-window Motor-MI superpool & Supercharged `NIR2Vec`
- `figures/` — 12 diagnostic & publication-ready figures (`01` through `12`)
- `results/` — All benchmark CSVs and exported trajectories
