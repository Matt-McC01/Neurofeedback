# fNIRS Continuous Motor Imagery Neurofeedback — Virtual Space & Crosshair Interface

A real-time fNIRS neurofeedback framework that maps ongoing brain activity into a continuous **Rest vs. Motor Imagery (MI) virtual cluster space** and drives a graded **Target & Crosshair** display:

- As the participant's fNIRS signal moves **closer to MI and further from Rest**, the crosshair smoothly drifts **toward the target**.
- As the signal moves **closer to Rest and further from MI**, the crosshair smoothly drifts **away from the target**.

Built and benchmarked on Hugging Face [`sposso22/fnirs-datasets`](https://huggingface.co/datasets/sposso22/fnirs-datasets) (`mind` healthy MI cohort & `stroke_bci` bilateral Left/Right MI cohort).

## Quick Start — Interactive Explorer

Open [`virtual_space_explorer.html`](virtual_space_explorer.html) directly in Chrome or Edge (no server required). Features:
- Real held-out healthy participant trajectories (`sub-01`, `sub-06`, `sub-09`, `sub-04`) spanning distinct to overlapping clusters.
- Switch between 5 similarity formulations (`Shrinkage LDA`, `Centroid Distance Ratio (Mahalanobis)`, `1D-CNN 2D Bottleneck`, `RBF-SVM`, `Canonical ROI`).
- Live **Drift Gain** and **Target Difficulty** sliders (dynamically resizing the target zone and updating Time-in-Target-Zone %).

## Repository Structure

```text
.
├── preprocessing.py               # Hugging Face `mind` loader, bandpass, windowing
├── virtual_space_benchmark.py     # 4-method benchmark (CAR + local baseline + connectivity)
├── test_nir2vec_space.py          # Self-supervised 16-D NIR2Vec latent space evaluation
├── test_left_right_mi.py          # Unilateral Left vs. Right vs. Pooled MI (`stroke_bci`)
├── generate_figures.py            # Diagnostic plots (cluster spaces, drift trajectories)
├── build_explorer.py              # Builds self-contained `virtual_space_explorer.html`
├── virtual_space_explorer.html    # Interactive 2D Virtual Space + Crosshair Neurofeedback UI
├── figures/                       # Publication-ready diagnostic figures
└── results/                       # Benchmark CSVs & exported trajectory JSON
```
