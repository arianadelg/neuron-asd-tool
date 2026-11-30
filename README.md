# 🧠 Neuron ASD (v1.0.0)

[![Open In Colab](https://img.shields.io/badge/%E2%98%81%EF%B8%8F_Launch_1--Click_Explorer-Google_Colab-F9AB00?style=for-the-badge)](https://colab.research.google.com/github/arianadelg/neuron-asd-tool/blob/main/Neuron_ASD_Explorer.ipynb)
[![Streamlit App](https://img.shields.io/badge/%E2%9A%A1_Launch_Live_Web_App-Streamlit_Cloud-FF4B4B?style=for-the-badge)](https://neuron-asd-tool.streamlit.app/)
[![Zenodo](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24666957-1F4E79?style=for-the-badge)](https://doi.org/10.5281/zenodo.24666957)

**Open-source platform for hypothesis-generating, *in silico* exploration of receptor agonist/inhibitor and neuromodulator modulations relative to an empirical typically-developing (TD) resting-state EEG reference in autism.**

> ⚠️ **Non-Prescriptive Research Boundary:** Neuron ASD scores a narrow five-band resting-EEG Euclidean distance relative to a cohort TD reference. Outputs are recording-specific mechanistic hypotheses for *in silico* and 3R-aligned pre-screening — **never** clinical diagnoses or therapeutic prescriptions.

---

## 🚀 Two Official One-Click Python Editions (Same Exact Cache + `ComboNet` AI Engine)

Neuron ASD v1.0 ships in **two complementary Python interfaces** backed by the **exact same precomputed 401-point simulator response cache (`models/response_grid_v1.npz`, `< 0.05 s` load)** and **4-layer pure-NumPy `ComboNet` residual neural network (`models/combo_ai_general.keras`, no TensorFlow required)**:

| Edition | How to Launch | Best For |
| :--- | :--- | :--- |
| **1. Streamlit Python Web App** *(pure graphical GUI, live in browser or local PC)* | **[Open Live Web App (`neuron-asd-tool.streamlit.app`)](https://neuron-asd-tool.streamlit.app/)**, or locally double-click **`Launch_Neuron_ASD_Streamlit.bat`** (Windows) / `python -m streamlit run streamlit_app.py` | Clean 3-tab browser dashboard without viewing code cells: instant exploration of all **213 harmonized spectra**, **Figure 3 cross-cohort TD switching**, **1-click live MNE+FOOOF demo** on bundled real ORDA/TD EEGs, drag-and-drop raw EEG upload, CSV export, and **Manual Receptor + `ComboNet` AI Lab**. |
| **2. Google Colaboratory Notebook** *(zero local installation)* | **[Open `Neuron_ASD_Explorer.ipynb` in Colab](https://colab.research.google.com/github/arianadelg/neuron-asd-tool/blob/main/Neuron_ASD_Explorer.ipynb)** | One-click cloud execution (`Runtime → Run all`) with zero local setup: pre-loads all 4 harmonized cohorts, runs live MNE+FOOOF on the 8 bundled real continuous EEGs, or uploads custom `.set+.fdt`/`.edf`/`.bdf`/`.zip` cohorts. |

### 1. Streamlit Python Web App (Graphical Interface Without Code Cells)
- **Instant 1-click live web app (zero installation):** **[https://neuron-asd-tool.streamlit.app/](https://neuron-asd-tool.streamlit.app/)**
- **Windows local one-click:** Double-click `Launch_Neuron_ASD_Streamlit.bat` (auto-installs dependencies if missing and opens `http://localhost:8501`).
- **macOS / Linux / PowerShell:**
  ```bash
  pip install -r requirements.txt
  python -m streamlit run streamlit_app.py
  ```

---

## 🧪 Bundled Real EEG Test Recordings & Full Empirical Datasets (`N = 213` Analyzed Subjects)

- **Instant 11-channel harmonized spectra (`data/*.json`, `data/*.csv`):** Pre-extracted 120-s spectra + 6-window Margin A SDs for **all 213 analyzed recordings**:
  - **Sheffield / ORDA Adult Cohort** (`28 ASD + 28 TD`; Milne, 2021; Dickinson et al., 2022; DOI: `10.15131/shef.data.16840351`)
  - **Dortmund Vital Healthy Adult TD Reference** (`28 TD`; Getzmann et al., 2024; OpenNeuro `ds005385`)
  - **Oslo SRM Healthy Adult TD Reference** (`28 TD`; Rygvold et al., 2021; OpenNeuro `ds003775`)
  - **SFARI Multi-Paradigm Pediatric Cohort** (`61 ASD + 40 TD`, ages 8–14 y; Molholm, Vanneau & Foxe, 2025; OpenNeuro `ds006780`)
- **Bundled untouched continuous raw EEG test pack (`examples/real_eeg_samples/`):** Includes 6 real Sheffield/ORDA EEGLAB recordings (`ASD1–ASD3.set/.fdt`, `TD1–TD3.set/.fdt`), `Dortmund_TD_sub001.edf`, and `SRM_TD_sub001.edf` (each file `≤ 30 MB`) for immediate 1-click MNE signal-processing verification.
- **Complete raw continuous EEG evaluation archives (`ASD.zip`, `TD_ORDA.zip`, `TD_DORTMUND.zip`, `TD_SRM.zip`):** Archived in full on **Zenodo (`https://doi.org/10.5281/zenodo.24666957`)** and **GitHub Releases (`v1.0.0`)**.

---

## 📋 Validated Empirical Protocol Requirements

1. **Minimum recording duration:** **≥ 120 s (2 min) of eyes-closed resting EEG** in adults (`ICC = 0.82`, `89%` putative E/I class agreement); **≥ 180 s (3 min)** for eyes-open pediatric EEG (`ICC = 0.75`).
2. **Same-cohort, age-matched TD reference:** Practical lower bound of **≥ 20 TD recordings** from the **same cohort, acquisition setup, and equivalent age range** in native reference. Model-generated (`−0.280`) and external cross-cohort TD pools are **not** interchangeable.
3. **Shortlist interpretation:** Interpret the **top-5 candidate shortlist** rather than treating rank-1 as a fixed personal trait (`61–72%` cross-window shortlist retention vs `38–50%` exact rank-1 agreement).

---

## 📂 Repository Structure

```text
neuron-asd-tool/
├── Launch_Neuron_ASD_Streamlit.bat  One-click Windows launcher for the Streamlit Web App
├── streamlit_app.py                 Graphical 3-tab Python web app (cohorts + live MNE + ComboNet AI)
├── Neuron_ASD_Explorer.ipynb        Accelerated 1-click Google Colaboratory notebook
├── neuron_asd/                      Core Python package (engine.py, explorer_core.py, app.py)
├── models/                          combo_ai_general.keras (ComboNet MLP) + response_grid_v1.npz (401-pt cache)
├── data/                            Harmonized 11-ch spectra: ORDA (28+28), Dortmund (28), SRM (28) & SFARI (61+40)
├── examples/
│   ├── real_eeg_samples/            8 real untouched continuous EEGs: ORDA ASD1-3/TD1-3 (.set/.fdt), Dortmund & SRM (.edf)
│   └── sample_raw_eeg/              2 lightweight synthetic 120-s 11-ch .edf smoke-test files
├── results/                         Exact CSV tables matching Manuscript Tables 1, 2, S3, S8, S9 & S10
├── reproduction_scripts/            Scripts reproducing all Manuscript & Supplement tables and figures
├── requirements.txt                 Lightweight dependencies (no TensorFlow required at runtime)
└── setup.py                         Installable package (`pip install -e .`)
```

## 📖 Citation & License

MIT License (software); empirical EEG samples carry their respective open-data licenses (CC-BY-4.0 ORDA; CC0 OpenNeuro). Archived openly on Zenodo (`https://doi.org/10.5281/zenodo.24666957`).
