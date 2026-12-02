from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parent
md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
cells=[md('''# Frozen Reservoirs
## Data exploration and chronological seven-day streamflow forecasting
Research question: do explicit snow storage features improve a forecast of mean streamflow over days t+1 through t+7 in six known snow-influenced basins?

Run from this project folder. Raw data are official CAMELS-US archive members; see `acquire.py` and the SHA-256 manifest. No future meteorology is used. Observations through the end of issue day t are assumed available: this is a retrospective experiment, not a tested real-time service.'''),
code('''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
import pipeline
ROOT = Path(pipeline.__file__).resolve().parent
raw = pipeline.load()
display(pd.read_csv(ROOT / 'results/raw_audit.csv'))
display(raw.head())'''),
md('''## Verify snow data before modeling
A SWE header alone is insufficient. All six CAMELS Daymet and Maurer SWE columns were zero-filled. The replacement is official ORNL Daymet V4 R1 modeled SWE from the nearest 1-km grid cell to each gauge. This is point SWE, not basin-average storage or an independent snow observation. Gauge elevations can poorly represent snowy headwaters. Daymet omits December 31 in leap years; those dates remain missing and affect both ablations identically.'''),
code('''data, base_features, snow_features, real_swe = pipeline.engineer(raw)
print('Usable official point SWE:', real_swe)
display(pd.read_csv(ROOT / 'results/alternative_swe_audit.csv'))
print('Base features:', base_features)
print('Snow additions:', snow_features)
display(data.groupby(['basin', 'split']).size().unstack())
display(data.loc[data.split == 'train', base_features[:18]+snow_features+['target']].describe().T)'''),
md('''## Preprocessing and leakage controls
Negative discharge and missing sentinels become missing values; no target imputation. Calendar days are reindexed before rolling windows, lags, or future labels. Complete-case filtering is identical across ablations. Area conversion uses the forcing-file drainage area: cfs × 0.028316846592 × 86400 / area(km²) / 1000 = mm/day.

Training: labels end before 2000. Validation: issue dates 2000-2004 with labels ending before 2005. Test: issue dates from 2005 onward. Seven origins before each boundary are purged. Linear scaling is fitted on training only. Tree early stopping is disabled to avoid hidden random validation. Previously observed test-period flow may be used for later rolling forecasts, consistent with daily operational updates.

The six basins are selected by geography, elevation, training-only snow precipitation fraction, and training flow coverage. Full-record CAMELS climate and hydrological signatures are not model inputs. Basin identity is included; this does not test transfer to new basins.'''),
code('''for previous, following in [('train','validation'),('validation','test')]:
    assert data.loc[data.split == previous,'target_end'].max() < data.loc[data.split == following,'date'].min()
assert len(data) >= 10000 and len(base_features) >= 5
print('Sample and temporal boundary checks passed.')'''),
md('''## Models and matched ablation
Linear regression tests additive relationships. Random forest captures interactions and nonlinear thresholds by averaging bootstrap trees. Histogram gradient boosting fits sequential residual corrections using binned features. Persistence predicts the next-week mean equals today's discharge.

The two feature sets differ only by snow storage and its seven-day change. All models minimize squared error; forecasts are clipped at zero. No-snow validation selects leaf settings (RF: 5 or 20 samples per leaf; HGB: 15 or 31 leaves), and the same selected settings are applied to the snow model. Both grids are saved, but the separately best snow setting is not used. Fixed seeds, common rows, and shared hyperparameters permit paired comparisons. Final test results are calculated after validation choices are saved. An initial invalid unit run was inspected and discarded: the forcing header is square meters. The final run fixes that conversion and strengthens the pairing without test-driven performance tuning. This test is held out from fitting/selection but is not a never-viewed test.'''),
code('''# Expensive cell: reruns the complete experiment. No data download occurs here.
raw, data, metrics = pipeline.run()
display(metrics)
display(pd.read_json(ROOT / 'results/validation_search.json'))'''),
md('''## Training-only data exploration'''),
code("display(Image(filename=str(ROOT/'results/seasonality.png')))\ndisplay(Image(filename=str(ROOT/'results/correlations.png')))"),
md('''## Test results and diagnostic slices
RMSE and MAE are in mm/day. NSE = 1 - SSE/SST (equivalent here to sklearn R²). The pooled score can obscure weak basins; inspect per-basin values. April-July is a fixed calendar diagnostic, not a basin-specific observed melt classification. Low flow uses each basin's training-target tenth percentile. Overlapping seven-day targets create dependent samples, so row counts are not counts of independent events. No statistical significance claim follows from small score differences.'''),
code("display(pd.read_csv(ROOT/'results/basin_metrics.csv'))\ndisplay(pd.read_csv(ROOT/'results/stratified_metrics.csv'))\ndisplay(Image(filename=str(ROOT/'results/comparison.png')))\ndisplay(Image(filename=str(ROOT/'results/hydrograph.png')))"),
md('''## Interpretation and limits
Read the generated report for the observed numerical findings. Snow ablation measures incremental predictive information conditional on the base features; it does not establish causality. Temperature, precipitation, season, and recent discharge already encode snow effects. Any modeled SWE is an estimate, not an in situ observation. Retrospective forcing products may not have been available at issue time. Evaluate future work with rolling-origin validation, broader basin coverage, independent snow observations, forecast uncertainty, and block-bootstrap intervals.

Streamflow indicates water quantity, not potability, reservoir operation, or actual household access. No drinking-water quality claim is supported.

## References and acknowledgement
See `REFERENCES.md` for MLA-style works cited. OpenAI Codex assisted with data acquisition code, experiment implementation, diagnostics, and report drafting. Results come from executed code and downloaded data; the student must review the scientific interpretation, follow course AI policy, and describe their own learning. No public repository has been created.''')]
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
nbf.write(nb,ROOT/'01_exploration_and_forecasting.ipynb')
if __name__=='__main__':
    import sys
    if '--execute' in sys.argv:
        from nbclient import NotebookClient
        # Explicit interpreter avoids reliance on a globally installed kernel.
        from jupyter_client.manager import KernelManager
        km=KernelManager(kernel_name='python3')
        km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        client=NotebookClient(nb,timeout=1800,km=km,resources={'metadata':{'path':str(ROOT)}})
        client.execute();nbf.write(nb,ROOT/'01_exploration_and_forecasting.ipynb')
