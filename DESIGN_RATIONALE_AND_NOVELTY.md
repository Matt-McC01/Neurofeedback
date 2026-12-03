# Design Rationale, Scientific Train of Thought, and Novelty Assessment

**Project:** Continuous Graded fNIRS Motor Imagery Neurofeedback (Healthy Pilot → Post-Stroke Rehabilitation)  
**Repository:** [https://github.com/Matt-McC01/Neurofeedback](https://github.com/Matt-McC01/Neurofeedback)  
**Data Benchmark:** 79+ participants across 5 independent Upper-Extremity fNIRS datasets (`finemi`, `fresh_motor`, `stroke_bci`, `hefmi_ich`, `mind`) plus all 67 datasets from Hugging Face `sposso22/fnirs-datasets`.

---

## 1. Honest Assessment: How Novel Is This?

To evaluate novelty rigorously (e.g., for a thesis, grant, or journal manuscript), it helps to separate **established foundations** from **genuinely novel contributions**:

### What Is Already Established in the Literature
- **fNIRS Motor Imagery (MI) Neurofeedback** for healthy volunteers and post-stroke motor rehabilitation (e.g., Mihara et al., 2012 *PLoS ONE*, 2013 *Stroke*; Kohl et al., 2020 *NeuroImage*).
- **Standard fNIRS Preprocessing & Decoders:** Bandpass filtering (`0.01–0.12 Hz`), Common Average Reference (CAR), Shrinkage LDA, and HRF-GLM beta extraction are well-established BCI tools.
- **Unilateral Target-Limb Selection:** Targeting ipsilesional motor cortex for the paretic limb is standard clinical practice in stroke neurofeedback.

### What *Is* Genuinely Novel & Publishable About Your Framework
1. **Moving Beyond Binary AUC to Sigmoid-Certainty & Pure-Geometry Evaluation for Graded Neurofeedback:**
   - Nearly all fNIRS-BCI studies rank representations by binary classification accuracy or ROC-AUC.
   - Your work demonstrates empirically that **binary classifier metrics hide raw geometric failure** — most strikingly, **Functional Connectivity** boosted Shrinkage LDA AUC while actually producing the **worst raw geometric overlap (`59.1%`, Silhouette `+0.004`)** due to ~260 noisy channel pairs flooding Euclidean space.
   - Reframing ranking around **1D Sigmoid Certainty** (**Probability Gap**, **Brier Score**, and **Plateau Certainty %**) aligns the evaluation metric directly with continuous operant conditioning: flat bottom plateau = calm Rest dead-zone; steep middle = responsive border; flat top plateau = equal reward for representative MI without forcing extreme outliers.
2. **Large-Scale Multi-Cap Universalization & Negative-Transfer Discovery (`sposso22/fnirs-datasets`):**
   - Across **all 67 datasets** (15 to 511 channels), you systematically tested two cap-agnostic architectures (**24-ROI 3D Cortical Grid** vs. **Spatial-Coordinate Transformer**) and proved:
     - **3D ROI-Grid** preserves anatomical lateralization (Left vs. Right M1 hand knob) and enables one pipeline across 24–90 channel caps (`0.785–0.836` AUC).
     - **Negative transfer in general fNIRS foundation models:** Pretraining `NIR2Vec` on all 67 heterogeneous datasets (movies, speech, infants, anesthesia) degraded downstream MI separation (`0.684`), whereas restricting pretraining strictly to Motor+Rest datasets and scaling to 15,721 windows jumped performance to `0.753`.
     - **Practical benchmark ceiling:** Even after scaling `NIR2Vec` to 15,721 windows, simple **24-ROI CAR Hemodynamic Stats → Shrinkage LDA** delivers **3.5× higher Sigmoid Probability Gap (`42.3%` vs `12.3%`)** and calibrates in `< 0.1 s`.
3. **Cumulative `Pressure × Time` Physical-Flow Neurofeedback UI (Burning Building & Sunflower):**
   - Conventional clinical fNIRS feedback relies on abstract vertical bars (Mihara gauge) or binary hit/miss cues.
   - Mapping **1D Sigmoid $P(\text{MI} \mid x)$ → physical water pressure (`L/s`) → cumulative physical work** (extinguishing a 3-story burning building top-to-bottom, or growing a golden sunflower to full bloom) naturally integrates **signal strength × sustained duration**, prevents overshooting once on the top Sigmoid plateau, and provides intuitive difficulty scaling via a single physical reach threshold.

**Overall Novelty Verdict:** High practical and methodological novelty as an **end-to-end translational neurofeedback engineering & benchmarking paper** (e.g., *Journal of Neural Engineering*, *NeuroImage: Clinical*, or *IEEE TNSRE*), especially once paired with a causal real-time healthy-participant pilot study demonstrating intentional control vs. sham feedback.

---

## 2. Documented Train of Thought: From Signal Separation to Signal Ranking

This log captures the exact logical progression of hypotheses, tests, and discoveries made while designing the system:

### Stage 1 — Framing the Core Problem
- **Initial Idea:** Build a real-time fNIRS neurofeedback tool for healthy participants (as a stepping stone to stroke rehab) where a virtual crosshair drifts continuously *toward* a target as brain activity approaches MI and moves away from Rest, and *away* from the target as it approaches Rest.
- **First Question:** *Before building the live UI, how do we construct a virtual space where Rest and MI form two distinct (or cleanly graded) clusters?*

### Stage 2 — Discovering What Separates MI from Rest in Real fNIRS
1. **Raw Signal Failure (`AUC ~ 0.54`):** On `mind` (49 ch, no short-separation channels), raw HbO/HbR clusters completely overlapped due to global superficial scalp blood-flow ripples (~0.1 Hz Mayer waves) and respiration/cardiac noise.
2. **Signal Cleaning Breakthrough:** Adding `0.01–0.12 Hz` bandpass filtering (stripping heartbeat `0.8–1.5 Hz`, breathing `0.20–0.35 Hz`, and slow drift `< 0.01 Hz`) + **Common Average Reference (CAR)** median subtraction + local pre-window baseline zeroing unlocked clean separation (up to `0.94` AUC on strong responders). Testing **CBSI** on top *hurt* separation (`0.640 → 0.566`) because forcing HbO/HbR collinearity discarded independent timing information.
3. **Per-Participant Calibration Is Mandatory:** Zero-shot cross-subject models and uncalibrated canonical ROI averages sat near chance (`0.50–0.53`), proving a brief personal calibration is essential.
4. **Unilateral Target-Side Selection Improves Separation:** Testing `stroke_bci` (Left MI, Right MI, Rest) confirmed that Left and Right MI occupy distinct spatial regions (`0.653` AUC between them). Letting the user select their target hand tightened the MI cluster and improved separation for **5–6 out of 6** participants (`+0.03` to `+0.09` AUC).
5. **Why `stroke_bci` Beat `mind` — And Proof on Healthy Fine Hand MI (`finemi`):** We hypothesized that `mind` scored lower only because of its abstract 2D cursor task and separated eyes-open/closed rest blocks, not because healthy brains separate worse. Testing 5 independent Upper-Extremity datasets (**79 participants**) confirmed this: on **`finemi` (18 healthy participants doing concrete fine hand MI)**, **100% of participants separated cleanly (`0.836` mean AUC, median `~0.85`, peak `0.975`)**.

### Stage 3 — Testing Universal Multi-Cap & Foundation Latent Spaces (`NIR2Vec`)
1. **Two Cap-Agnostic Architectures Across All 67 Datasets:**
   - **Method A (24-ROI 3D Cortical Grid):** Gaussian RBF projection of any cap (`15–511 ch`) onto 24 bilateral anatomical regions. Won personalized neurofeedback because it preserves exact motor-cortex lateralization.
   - **Method B (Spatial-Coordinate Transformer):** Permutation-invariant channel tokens + 3D coordinate embeddings. Weakest personalized (`0.53–0.62`), but achieved the **highest Cross-Subject Zero-Shot score (`0.601`)** — useful as a cold-start warm-up.
2. **Negative Transfer & Motor-Only Supercharging:** Pretraining `NIR2Vec` on all 67 datasets hurt `stroke_bci` (`0.684` vs `0.754` random). Filtering to Motor+Rest datasets and scaling to **15,721 windows** boosted `NIR2Vec-MotorSSL` to **`0.753` across all 15 stroke patients** (`0.948` on `Subject14`).
3. **Key Realization:** Cap-independence comes from the **24-ROI 3D Grid**, *not* from `NIR2Vec` — plugging **Shrinkage LDA** or **HRF-GLM** directly onto the 24-ROI Grid outperformed `NIR2Vec` (`0.785–0.824`) while remaining 100% cap-agnostic.

### Stage 4 — Rethinking How Signals Should Be Ranked (The Methodological Pivot)
1. **Critique of ROC-AUC:** AUC evaluates a supervised binary classifier, not the intrinsic separation of a continuous virtual space.
2. **Testing Pure Geometric Overlap (Zero ML):** Stripping away all classifiers and ranking purely by **Minimum Distribution Overlap %**, **Silhouette**, **Centroid Separation**, and **5-NN Purity** revealed:
   - **Functional Connectivity** was actually **worst** in raw geometry (`59.1%` overlap) due to noisy pairwise dimensions.
   - **CAR Hemodynamic Stats** (`45.3%` overlap; `18.6%` on best healthy `subject16`, `16.6%` on best stroke `Subject8`) and **Motor-Cortex 10-ROI Only** (best Silhouette `+0.058`) were cleanest in raw physics.
   - Lightweight **calibrated space rotation (`Shrinkage LDA`)** then rotates the raw physics space to shrink noisy channels and stretch the MI-vs-Rest axis, dropping held-out overlap to **`8.7–10.5%` (Silhouette `+0.43`)** on strong healthy responders and rescuing even the worst healthy responder (`subject6`: `37.1%` overlap, Sil `+0.12`).
3. **From Centroid Distance → Perimeter Line → 1D Sigmoid Probability Curve:**
   - **Step A:** Normalized centroid distance measures dynamic range, but doesn't capture outlier sensitivity or ceiling effects.
   - **Step B:** Drawing a **1D line** through the Rest and MI clusters eliminates off-axis noise, but anchoring `100%` at the very furthest MI perimeter wrongly implies that an extreme outlier is "better" than a clean, representative signal in the middle of the MI cloud.
   - **Step C (Final Formulation — The 1D Sigmoid):** Mapping the 1D line through a logistic sigmoid $P(\text{MI} \mid x) = \frac{1}{1 + e^{-k(x - x_0)}}$ solves every issue simultaneously:
     - **Bottom flat plateau (deep Rest):** Certain it is not MI; tiny wobbles don't jitter the feedback.
     - **Steep transition (Rest/MI border):** High sensitivity where effort begins or fades.
     - **Top flat plateau (solid MI):** Middle and outer MI signals are rewarded equally as reliable MI.
   - **Final Sigmoid Ranking (33 Participants, Held-Out Runs):**
     1. **`CAR Hemo → Shrinkage LDA`**: **42.3% Prob. Gap** (`45.6%` healthy), **0.172 Brier**, **62.5% Plateau Certainty** (only `17.1%` in uncertain middle).
     2. **`HRF-GLM Betas → Shrinkage LDA`**: **37.9% Prob. Gap** (`41.7%` healthy), **0.188 Brier**, **60.0% Plateau Certainty**.
     3. Raw `CAR Hemo` Centroid Line (`23.9%`), `NCA` (`23.9%`), Raw `Motor 10-ROI` (`19.0%`), Unsupervised `NIR2Vec-15k` (`12.3%`).

### Stage 5 — Translating the Sigmoid into Continuous Neurofeedback UIs
- **Crosshair & Target:** Radial drift driven by $2 P(\text{MI} \mid x) - 1$ with adjustable Target Difficulty.
- **Hosepipe (`Pressure × Time`) Gamification:** Sigmoid probability drives physical water pressure (`L/s`). Reaching the top Sigmoid plateau locks the stream onto the target (never overshooting), extinguishing a **3-story burning building top-to-bottom** or growing a **golden sunflower to 100% bloom**, ending with a completion/congratulations screen.
