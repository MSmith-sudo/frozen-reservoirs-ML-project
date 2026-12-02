# Frozen Reservoirs

End-of-day, seven-day mean streamflow forecasting for six known snow-influenced CAMELS-US basins. Stable Python 3.12 was used. This is a retrospective research experiment, not a water-quality or real-time forecasting service.

## Run

Use a released Python 3.12 interpreter (the system's Python 3.13.0a6 prerelease cannot load these numerical libraries). Open a terminal in this folder:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python acquire.py
.venv/Scripts/python acquire_swe.py
.venv/Scripts/python make_notebook.py --execute
.venv/Scripts/python report.py
.venv/Scripts/python verify.py
```

The notebook executes the full pipeline. Alternatively run `python pipeline.py` for results without Jupyter. Raw files already supplied can be reused offline. Acquisition requires internet access. The downloader uses HTTP byte ranges against the official NCAR Zenodo archive, verifies ZIP-member CRC during extraction, and records each downloaded member's SHA-256. It does not download the full 3.4 GB ZIP. If byte ranges are unsupported, download `basin_timeseries_v1p2_metForcing_obsFlow.zip` from https://zenodo.org/records/15529996 and extract the desired files manually. The full archive's official MD5 is `8e9a466710e8270b58f01d332a87184f`; the subset download cannot validate that full-archive hash.

## Design

- Six western basins: longitude below -105, mean elevation at least 1500 m, training-only cold-precipitation fraction at least 0.25, at least 6000 valid training flow days. Ascending gauge-ID order. No ranking by validation or test performance.
- Shared splits: pre-2000 train, 2000-2004 validation, 2005 onward test; target windows purged at boundaries.
- Current discharge, lags, trailing weather/flow summaries, seasonal features, and known-basin one-hot indicators form the base feature set.
- Snow storage and seven-day storage change are the only ablation additions. All six CAMELS Daymet and Maurer SWE series are zero-filled. Official ORNL Daymet V4 R1 SWE from the nearest grid cell to each gauge is used instead. It is modeled point SWE, not basin-average storage or an independent field observation. Daymet's omitted leap-year December 31 values are left missing, never shifted or interpolated. Complete-case filtering removes affected origins identically for both ablations.
- Linear regression, random forest, histogram gradient boosting, and current-flow persistence. Two fixed tree settings evaluated on validation RMSE. The no-snow winner supplies shared hyperparameters for BOTH feature sets. No refitting on validation and no test-driven tuning.
- RMSE, MAE, NSE, bias, per-basin results, fixed April-July diagnostic, and training-defined low-flow diagnostic.
- All inputs through day t assume end-of-day availability. Seven-day targets overlap and are dependent. Pooled NSE is not mean basin NSE.

## Files

`acquire.py`: official data acquisition. `pipeline.py`: preprocessing, fitting, scoring, figures. `01_exploration_and_forecasting.ipynb`: reusable exploration and experiment notebook. `report.py`: builds the report from actual saved results. `data/raw/manifest.json`: provenance and checksums. `results/`: audits, metrics, predictions, model table, figures, and run metadata. `REFERENCES.md`: MLA-style citations and AI acknowledgement.

## Submission actions

Evaluation audit: an initial invalid run treated the forcing header's square-meter area as square kilometers; its scores were inspected and discarded. The final run corrects units, checks area against official attributes, and holds model settings identical in each ablation pair. There was no test-driven performance tuning, but the test cannot be described as never viewed. A fresh future period is needed for that stronger claim. `verify.py` independently checks source hashes, 300 calendar/lag/target examples, split boundaries, and saved test metrics.

Add your name using `python report.py --author "Your Name"`. Review the report and notebook, especially the personal-learning reflection. `example2.pdf` was not accessible in this environment; the instructor's report outline in the referenced conversation was used. No public GitHub repository exists for this deliverable. Create your own repository, upload code/notebook/references and suitable results, and insert its real public URL before submission. Do not commit `.venv/` or oversized generated tables. Preserve source attribution for CAMELS data.
