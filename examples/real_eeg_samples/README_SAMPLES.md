# Real De-Identified Continuous Resting-State EEG Test Samples

This folder provides **8 real, untouched continuous resting-state EEG recordings** so reviewers and users can test end-to-end MNE-Python + Welch PSD + FOOOF (`2–40 Hz`) + `ComboNet` AI ingestion in **1 click** (in Google Colab, Streamlit, or Python CLI) with every individual file `< 25 MB` (compatible with both GitHub browser upload and Git CLI):

- **`ASD1.set/.fdt`, `ASD2.set/.fdt`, `ASD3.set/.fdt`** (`512 Hz`, `160 s`, eyes-closed EEGLAB format): 3 autistic adults from the **University of Sheffield ORDA** open dataset (Milne, 2021; Dickinson, Jeste & Milne, 2022, *Cortex*, 148, 139–151; DOI: `https://doi.org/10.15131/shef.data.16840351`, CC-BY-4.0).
- **`TD1.set/.fdt`, `TD2.set/.fdt`, `TD3.set/.fdt`** (`512 Hz`, `160 s`, eyes-closed EEGLAB format): 3 typically-developing adults from the same **University of Sheffield ORDA** dataset (`10.15131/shef.data.16840351`).
- **`Dortmund_TD_sub001.edf`** (`150 s`, eyes-closed EDF format): 1 healthy adult control (`sub-001`) from the **Dortmund Vital Study** (Getzmann et al., 2024; OpenNeuro `ds005385`, CC0).
- **`SRM_TD_sub001.edf`** (`150 s`, eyes-closed EDF format): 1 healthy adult control (`sub-001`) from the **Oslo Stimulus-Selective Response Modulation (SRM)** dataset (Rygvold et al., 2021; OpenNeuro `ds003775`, CC0).

### Full Raw Cohorts & Pre-Harmonized Spectra
- **All 213 harmonized 11-channel spectra** (`28 ORDA ASD + 28 ORDA TD + 28 Dortmund TD + 28 SRM TD + 61 SFARI ASD + 40 SFARI TD`) are already included in `../../data/*.json` and `../../data/*.csv` (`< 100 KB`) and pre-loaded in both the **Streamlit Python Web App** and **Google Colab Notebook**.
- **Complete raw EEG archives** (`ASD.zip`, `TD_ORDA.zip`, `TD_DORTMUND.zip`, `TD_SRM.zip`) are archived on **Zenodo** (`https://doi.org/10.5281/zenodo.22900134`), **GitHub Releases (`v1.0.0`)**, and their primary repositories (`10.15131/shef.data.16840351`, `ds005385`, `ds003775`, `ds006780`).
