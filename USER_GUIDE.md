# Neuron ASD — User Guide (v1.0.0)

Step-by-step guide to run the **Neuron ASD Explorer** via either the **Streamlit Python Web App** (pure graphical browser dashboard without code cells) or the **1-Click Google Colab Notebook** (zero local installation), and to reproduce all manuscript tables and figures.

---

## 0. Validated Operating Requirements for Real EEG Datasets
Before evaluating custom empirical recordings, verify the operational bounds established in the manuscript:
1. **Same-cohort, age-matched TD reference (≥ 20 recordings):** Supply a lower bound of at least 20 typically-developing recordings acquired in the same study, paradigm, and age range in native reference. Synthetic model references (`−0.280`) and external cross-cohort TD pools are not interchangeable.
2. **Minimum recording duration:** Supply **≥ 120 s (2 min) of eyes-closed resting EEG** in adults (`ICC = 0.82`, `89%` putative E/I class agreement) and **≥ 180 s (3 min)** for eyes-open pediatric recordings (`ICC = 0.75`).
3. **Shortlist interpretation & non-prescriptive boundary:** Interpret the **top-5 shortlist** and **per-band feasibility** rather than treating rank-1 in isolation as a fixed personal trait (`61–72%` cross-window top-5 retention vs `38–50%` exact rank-1 agreement). All outputs are narrow *in silico* spectral hypotheses, never clinical diagnoses or prescriptions.

---

## 1. Option A — Streamlit Python Web App (Graphical Dashboard Without Code Cells)
1. **Zero-install live web app (any browser):** Open **`https://neuron-asd-tool.streamlit.app/`**.
2. **Windows local 1-click launch:** Double-click **`Launch_Neuron_ASD_Streamlit.bat`** (automatically installs missing packages from `requirements.txt` and opens `http://localhost:8501`).
3. **macOS / Linux / terminal launch:**
   ```bash
   pip install -r requirements.txt
   python -m streamlit run streamlit_app.py
   ```
4. **Interactive tabs (same 401-point response grid `< 0.05 s` + pure-NumPy `ComboNet` AI):**
   - **Sidebar:** Choose **Sheffield/ORDA Adults (28+28)**, **SFARI `ds006780` Children (61+40)**, **1-Click Real Raw-EEG MNE Demo** (live MNE + FOOOF on bundled untouched `ASD1–3.set/.fdt` & healthy `.edf` files in `examples/real_eeg_samples/`), or **Upload Custom Raw EEG Files** (companion-safe `.set+.fdt`, `.edf`, `.bdf`, `.vhdr`, `.fif`, `.zip`). In Adult modes, toggle the **Adult TD Reference Pool** (`Same-Cohort ORDA TD` vs `Dortmund Vital TD` vs `Oslo SRM TD` vs `Pooled TD`) to inspect Figure 3 cross-cohort sensitivity live.
   - **Tab 1 — Ranked Hypotheses & Per-Band Feasibility:** Displays Margin A uncertainty, TD-centred putative E/I position, top-5 single modulations, optimal multi-target combination (`ComboNet` AI gated at `3.0 dB`), 5-band comparison plots, and per-band reachability (`typical`, `reachable`, `unreachable`).
   - **Tab 2 — Full Cohort Summary:** Computes Tables 1 & 2 across the entire active cohort with one-click CSV export.
   - **Tab 3 — Manual Receptor + `ComboNet` AI Lab:** Assemble custom 1–4 target perturbations and inspect both the exact additive cache response and the `ComboNet` non-linear residual.

---

## 2. Option B — 1-Click Google Colaboratory Notebook (Zero Local Install)
Open `Neuron_ASD_Explorer.ipynb` directly in Google Colab (`https://colab.research.google.com/github/arianadelg/neuron-asd-tool/blob/main/Neuron_ASD_Explorer.ipynb`) and run **Runtime → Run all**:
1. **Step 1 (Setup):** Automatically clones `https://github.com/arianadelg/neuron-asd-tool`, installs lightweight dependencies (`mne`, `fooof`, `numba`, `h5py` — no TensorFlow needed), and loads pure-NumPy `ComboNet`.
2. **Step 2 (Cohort / Raw EEG):** Pre-loads the **Sheffield/ORDA cohort (28 ASD + 28 TD)** in `0.01 s`, with dropdown options for the **1-Click Real Raw-EEG MNE Demo** (`examples/real_eeg_samples/`), **Dortmund/SRM TD cross-reference checks**, **SFARI pediatric (`ds006780`, 61+40)**, synthetic 120-s demo, or custom `.set+.fdt`/`.edf`/`.zip` upload.
3. **Steps 3–5 (TD Reference, Spectral Atypicality & Interactive Dashboard):** Loads the precomputed 401-point response grid (`models/response_grid_v1.npz`) in `< 0.05 s`, computes Ledoit–Wolf Mahalanobis atypicality, and displays interactive Recommendations & Manual tabs.

---

## 3. Headless Python API & Reproducing Manuscript Tables/Figures
```python
from neuron_asd import app

asd_demo, td_demo = app.load_example_data(n_asd=5, n_td=20, duration_sec=120.0)
ref = app.build_reference(td_demo)
app.reference_summary(ref)
df = app.analyze_folder(asd_demo, ref)
print(df)
```
Pre-computed manuscript CSV tables are included in `results/`, and all reproduction scripts for Tables 1–4, Tables S1–S10, and Figures 1–3 & S1 are provided in `reproduction_scripts/`.
