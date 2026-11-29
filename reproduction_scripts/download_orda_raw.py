"""Helper note for downloading the complete raw Sheffield/ORDA & healthy-control EEG archives.
- Official Sheffield ORDA DOI: https://doi.org/10.15131/shef.data.16840351 (Milne, 2021; Dickinson et al., 2022)
- Dortmund Vital Study (OpenNeuro ds005385): https://doi.org/10.1038/s41597-024-03797-w
- Oslo SRM Dataset (OpenNeuro ds003775): https://doi.org/10.18112/openneuro.ds003775.v1.2.1
- SFARI Pediatric Cohort (OpenNeuro ds006780): https://doi.org/10.18112/openneuro.ds006780.v1.0.0
- Complete pre-packaged evaluation zips (`ASD.zip`, `TD_ORDA.zip`, `TD_DORTMUND.zip`, `TD_SRM.zip`): https://doi.org/10.5281/zenodo.22900134

Note: 8 real continuous EEG files (`ASD1-3.set/.fdt`, `TD1-3.set/.fdt`, `Dortmund_TD_sub001.edf`, `SRM_TD_sub001.edf`)
are ALREADY bundled in `examples/real_eeg_samples/` for instant 1-click MNE testing, and all 213 harmonized 11-channel
spectra are bundled in `data/`.
"""
import webbrowser
URL = "https://doi.org/10.15131/shef.data.16840351"
print("Opening University of Sheffield ORDA repository:", URL)
webbrowser.open(URL)
