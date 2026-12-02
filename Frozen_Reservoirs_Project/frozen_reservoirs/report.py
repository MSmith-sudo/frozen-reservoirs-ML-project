"""Build a reviewable report exclusively from executed experiment artifacts."""
from pathlib import Path
import argparse,json,re
import pandas as pd
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Image,Table,TableStyle,KeepTogether
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parent;R=ROOT/'results'
def main(author):
    meta=json.loads((R/'run_metadata.json').read_text());metrics=pd.read_csv(R/'metrics.csv');audit=pd.read_csv(R/'raw_audit.csv');counts=pd.read_csv(R/'sample_counts.csv',dtype={'basin':str});strata=pd.read_csv(R/'stratified_metrics.csv');basin=pd.read_csv(R/'basin_metrics.csv')
    styles=getSampleStyleSheet();styles['BodyText'].fontSize=10;styles['BodyText'].leading=14;styles['BodyText'].spaceAfter=9
    styles.add(ParagraphStyle(name='Caption',fontSize=8,leading=11,textColor=colors.HexColor('#475569'),spaceAfter=10))
    styles.add(ParagraphStyle(name='Cover',fontSize=32,leading=38,textColor=colors.HexColor('#12344a'),alignment=TA_CENTER,spaceAfter=20))
    styles.add(ParagraphStyle(name='Reference',parent=styles['BodyText'],leftIndent=18,firstLineIndent=-18,fontSize=9,leading=13))
    story=[]
    def p(t,style='BodyText'):story.append(Paragraph(t,styles[style]))
    def h(t):p(t,'Heading1')
    def fig(name,caption,width=470,height=None):
        from PIL import Image as PILImage
        w,hh=PILImage.open(R/name).size
        story.append(Image(str(R/name),width=width,height=height or width*hh/w));p(caption,'Caption')
    def table(df,widths=None):
        data=[[Paragraph(escape(str(c)).replace('_',' '),styles['Caption']) for c in df.columns]]
        for row in df.itertuples(index=False,name=None):
            data.append([Paragraph(escape(f'{v:.4f}' if isinstance(v,float) else str(v)).replace('_',' '),styles['Caption']) for v in row])
        t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e2edf3')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#4b7184')),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.append(t);story.append(Spacer(1,8))
    story.append(Spacer(1,120));p('Frozen Reservoirs','Cover');p('Seven-Day Streamflow Forecasts in Snow-Influenced CAMELS-US Basins','Title');p(escape(author),'Title');p('Machine Learning Final Project | 2 December 2026','Title');story.append(Spacer(1,30));p('An executed comparison of linear regression, random forest, histogram gradient boosting, and persistence, with a matched snow-feature ablation.','BodyText');p('Review draft: add the student name, review the personal learning reflection, and supply a real public repository URL before submission.','Caption');story.append(PageBreak())
    h('1. Introduction')
    p('Seasonal snow stores water that can later support streamflow. This project asks whether explicit snow information improves forecasts of mean discharge over the next seven days in known mountain catchments. The water-security connection concerns quantity and timing; streamflow alone does not establish drinking-water safety or household access. CAMELS supplies basin-scale forcing and USGS discharge for a reproducible comparison (Newman et al., "Development").')
    p('The hypothesis is that snow storage and recent storage change add predictive information beyond recent flow, weather, and season. A matched ablation tests that incremental value. Positive predictive differences would not prove that snow causes the modeled changes, and a null result would not imply that snow is physically unimportant.')
    h('2. Data, selection, and quality')
    p(f'The official NCAR CAMELS-US version 1.2 archive was accessed through its Zenodo record. Six basins were selected in ascending gauge-ID order using longitude below -105, elevation of at least 1500 m, at least 25% of pre-2000 precipitation occurring at mean daily temperature below 0 C, and at least 6000 nonnegative pre-2000 discharge days. The cold-precipitation threshold is an operational selection rule, not an observed snowfall fraction. Full-record climate signatures were not predictors (Addor et al.).')
    names=pd.read_csv(ROOT/'data/raw/camels_name.txt',sep=';',dtype={'gauge_id':str});audit['basin']=audit.basin.astype(str).str.zfill(8)
    display=audit.merge(names,left_on='basin',right_on='gauge_id',how='left')
    table(display[['basin','gauge_name','area_km2','q_missing','swe_max']],widths=[55,235,65,55,60])
    p(f'The prepared table contains {meta["n"]:,} usable basin-day samples including boundary-purged rows. The base design has {len(meta["base_features"])} columns, including six basin indicators; the snow version adds two. Raw missingness, SWE unique counts, streamflow quality flags, descriptive statistics, file hashes, and exact source member paths are preserved in the accompanying results and manifest.')
    if meta['real_swe']:
        p('CRITICAL DATA FINDING: all six CAMELS Daymet SWE columns are zero-filled; the six official Maurer alternatives are also zero-filled. These values were rejected as unavailable snow information, not interpreted as physical absence of snow. The alternative is official ORNL Daymet V4 R1 SWE from the 1-km grid cell nearest each stream gauge, retrieved through the Single Pixel Extraction Tool (Thornton et al.). It is modeled point SWE, not basin-average storage or an independent snow measurement. A gauge may lie in a lower-elevation valley, so this is a limited indicator of catchment snow conditions. Mixing this newer point product with older basin forcing also introduces version and spatial-support mismatch.')
        p('Point SWE was checked for nonnegative values, training-period variation, unique dates, missing dates, and positive snow counts. Daymet includes leap day but omits December 31 in leap years: year plus day-of-year was mapped to the calendar, leaving those dates missing. No interpolation was used. Both ablations drop affected origins. SWE in kg/m2 is numerically equal to mm water depth. These checks establish availability, not accuracy; the audit also records January 1 changes for inspection. The product is a retrospective snow estimate, and its calendar-year processing and revisions further limit an operational interpretation.')
        snowaudit=pd.read_csv(R/'alternative_swe_audit.csv',dtype={'basin':str})
        table(snowaudit[['basin','missing','minimum','maximum','nonzero','unique']],widths=[80,70,70,70,70,70])
    else:
        p('CRITICAL DATA FINDING: the downloaded Daymet SWE column does not support a valid snow-storage experiment. It is not interpreted as observed zero snow. The explicit fallback is a causal, uncalibrated temperature-index snow-storage proxy: S(t) = max(0, S(t-1) + P(t)I[T(t) &lt;= 0] - 3 max[T(t),0]), initialized at zero on the first day. The 3 mm/C/day melt factor is fixed without target calibration. Its 30-day warm-up does not guarantee physical initialization. This proxy is derived entirely from past weather and tests added memory/representation, not the value of independent SWE observations. The official alternative-forcing audit is supplied separately.')
    p('Daily dates are reindexed before all lags, trailing means, or targets. Negative discharge and documented numeric sentinels are treated as missing. Negative precipitation, radiation, vapor pressure, day length, and SWE are invalid. No missing discharge or target is filled. Valid nonnegative flow records are retained, including estimated/provisional flags; this is a limitation. Flow is converted from cfs to mm/day using each forcing file\'s basin area. Both ablations use exactly the same complete cases. No outlier removal, future interpolation, or target transformation is applied.')
    h('Training-set descriptive analysis')
    train=pd.read_csv(R/'model_table.csv.gz',dtype={'basin':str});train=train[train.split=='train']
    ds=train.groupby('basin').agg(flow_mean=('q','mean'),flow_95th=('q',lambda x:x.quantile(.95)),precip_mean=('prcp','mean'),temp_mean=('temp','mean'),point_SWE_mean=('snow_storage','mean')).reset_index()
    table(ds,widths=[75,75,75,75,75,95])
    p('Discharge and precipitation are in mm/day, temperature in C, and point SWE in mm. These summaries use prepared training rows only. The range across basins motivates retaining basin identity and reporting basin-level metrics. They do not characterize the full national CAMELS population.','Caption')
    story.append(PageBreak());h('3. Exploration')
    fig('seasonality.png','Figure 1. Monthly averages from training rows only. Snow storage and discharge seasonality are descriptive associations, not causal evidence.')
    fig('correlations.png','Figure 2. Training-only Pearson correlations. Redundant seasonal and lagged signals can reduce the marginal benefit of explicit snow features.',width=430)
    story.append(PageBreak());h('4. Methods and experimental setup')
    p('Forecast issue time is after the end of day t. The response is the arithmetic mean of Q(t+1) through Q(t+7), requiring all seven daily values. Current-day Q and forcing are assumed available at issue time. Features include current weather, current flow, flow lags of 1 and 7 days, trailing 7- and 30-day means of precipitation, temperature and flow, seasonal sine/cosine, and known-basin indicators. The snow treatment adds storage and its 7-day change. No future meteorology or discharge enters the predictors.')
    p('Training target windows end before 1 January 2000. Validation origins begin 1 January 2000 and their target windows end before 1 January 2005. Test origins begin 1 January 2005. Seven origins before each split boundary are purged. Histories across boundaries are allowed when already observed by issue time. The same basins occur in every split; this tests future dates, not unseen catchments.')
    table(counts.pivot(index='basin',columns='split',values='samples').fillna(0).astype(int).reset_index(),widths=[90]+[95]*(len(counts.split.unique())))
    p('Linear regression minimizes squared error after standardization fitted on training only. It provides an additive reference but cannot directly express melt thresholds. Random forest averages 150 bootstrap regression trees, using 80% of features at each split, seed 42, and minimum leaf sizes of 5 or 20 (Breiman). Histogram gradient boosting fits 200 sequential binned regression trees with learning rate 0.05, L2 penalty 1, and 15 or 31 leaves (Friedman; Scikit-learn Developers). Early stopping is disabled. Every ablation gets the same search budget, training rows, validation objective, and seed. Negative model predictions are clipped to zero.')
    p('For each algorithm, the no-snow configuration with the smallest validation RMSE supplies shared settings for both feature sets. Snow configurations are evaluated on the same candidate grid for transparency, but their separate best scores do not determine the paired model. This holds hyperparameters, rows, and seed fixed in the ablation. No refit on validation is performed. Persistence predicts Q(t). All six final configurations are scored after the validation decisions are saved. RMSE emphasizes large errors; MAE emphasizes typical absolute error; NSE = 1 - SSE/SST and bias is mean(predicted - observed). Pooled NSE is equivalent to R-squared here but is not average basin NSE.')
    p('Audit disclosure: an inspected initial run had invalid drainage-area units and was discarded. The final run corrects m2-to-km2 conversion and shares no-snow validation-selected settings across ablations. Neither correction optimized test performance. The test was excluded from fitting and selection, but was previously viewed; it is not a pristine never-viewed test. A fresh future period is needed for that claim.')
    shared=json.loads((R/'frozen_parameters.json').read_text());table(pd.DataFrame([{'algorithm':k,'shared settings for both feature sets':v} for k,v in shared.items()]),widths=[180,285])
    p('Full candidate-level validation results are in validation_search.json and the executed notebook.','Caption')
    story.append(PageBreak());h('5. Results and observations')
    test=metrics[metrics.split=='test'];table(test[['model','ablation','RMSE','MAE','NSE','bias']],widths=[125,80,65,65,65,65])
    w=meta['winner'];name=w['model'];abl=w['ablation'];win=test[(test.model==name)&(test.ablation==abl)].iloc[0];baseline=test[test.model=='persistence'].iloc[0]
    p(f'The model selected by validation is {name.replace("_"," ")} with {abl.replace("_"," ")}. Its held-out-test RMSE is {win.RMSE:.4f} mm/day, MAE {win.MAE:.4f} mm/day, and NSE {win.NSE:.4f}. Persistence RMSE is {baseline.RMSE:.4f} mm/day. The selected model\'s relative RMSE reduction from persistence is {100*(baseline.RMSE-win.RMSE)/baseline.RMSE:.2f}%. A negative reduction means persistence performed better.')
    for name in ['linear','random_forest','hist_gradient_boosting']:
        a=test[(test.model==name)&(test.ablation=='without_snow')].iloc[0];b=test[(test.model==name)&(test.ablation=='with_snow')].iloc[0]
        p(f'For {name.replace("_"," ")}, adding snow changes test RMSE from {a.RMSE:.4f} to {b.RMSE:.4f} mm/day ({100*(a.RMSE-b.RMSE)/a.RMSE:.2f}% reduction). This is an observed paired score difference, without a significance or causal claim.')
    pairs=test[test.model!='persistence'].pivot(index='model',columns='ablation',values='RMSE');improved=int((pairs.with_snow<pairs.without_snow).sum())
    p(f'Snow improves pooled test RMSE in {improved} of the three algorithm pairs. '+('The hypothesis receives consistent descriptive support across these algorithms, but significance and independent snow-measurement value remain untested.' if improved==3 else 'The hypothesis is not consistently supported across algorithms. Existing weather, season, and flow predictors may already capture much of the useful snow signal; point-to-basin mismatch may also limit the additional information.'))
    fig('comparison.png','Figure 3. All frozen configurations and persistence evaluated on the same test rows.')
    story.append(PageBreak());h('6. Diagnostics and limitations')
    key=abl+'__'+w['model'];b=basin[basin.model==key]
    p(f'For the validation-selected configuration, basin test NSE ranges from {b.NSE.min():.4f} to {b.NSE.max():.4f}; pooling can hide this variation. The table below shows fixed seasonal and low-flow diagnostics. April-July is a calendar proxy for melt season and may not match every basin. Low-flow thresholds are each basin\'s training-target tenth percentile; the test period is not used to set them.')
    bt=b[['basin','RMSE','MAE','NSE']].copy();bt['basin']=bt.basin.astype(str).str.zfill(8);table(bt,widths=[110,100,100,100])
    table(strata[strata.model.isin(['q',key])][['stratum','model','n','RMSE','MAE','NSE']],widths=[125,125,45,60,60,55])
    for label in ['Apr-Jul','below_training_basin_10th_percentile']:
        c=strata[(strata.stratum==label)&(strata.model==key)].iloc[0];persist=strata[(strata.stratum==label)&(strata.model=='q')].iloc[0]
        p(f'In {label.replace("_"," ")}, selected-model MAE is {c.MAE:.4f} versus persistence {persist.MAE:.4f} mm/day. '+('The model reduces typical absolute error in this slice.' if c.MAE<persist.MAE else 'Persistence has lower typical absolute error in this slice, so the pooled result does not establish improvement for this condition.'))
    fig('hydrograph.png','Figure 4. A fixed illustrative basin and year, chosen by ID order and calendar year rather than best performance.')
    p('Recent flow is a strong control because river discharge is autocorrelated. Seasonal predictors and precipitation/temperature histories already encode part of the snow signal, so explicit snow features may contribute little or can introduce error. Tree ensembles can represent thresholds and interactions, but that flexibility does not guarantee superiority on future climate conditions. Linear extrapolation, tree inability to extrapolate extremes, and basin differences remain important limitations.')
    p('Adjacent seven-day targets overlap: these are dependent samples, not independent trials. This report provides descriptive point estimates, not confidence intervals. Geography and training coverage restrict representativeness. Retrospective forcing products may include revisions or processing unavailable at forecast issue time. Flow quality flags were audited but estimated/provisional nonnegative values were retained. SWE availability checks do not establish physical accuracy, and point SWE cannot establish the benefit of basin-average snow observations. The test period should remain fixed; repeated changes informed by these results would convert it into another validation set.')
    h('7. Conclusions and learning')
    p('The executed pipeline demonstrates a complete supervised-regression workflow: official-data acquisition, quality auditing, chronological preprocessing, model selection, baseline comparison, matched ablation, and diagnostic evaluation. The numerical comparisons above determine whether the hypothesis is supported for these basins and this period; they do not establish a general snowpack benefit across the United States.')
    p('Methodological learning demonstrated by this project: a variable name does not guarantee usable data; a seven-day target requires boundary purging; common rows and controls are necessary for an ablation; and a strong persistence baseline changes how model skill should be judged. This is a methodological reflection drafted with AI, not a claim about the student\'s personal learning. The student should replace or supplement it with their own experience.')
    p('Next steps are independent snow observations or a validated basin-scale SWE product, training-only calibration if a snow model is used, rolling-origin validation, held-out-basin evaluation, block-bootstrap uncertainty, sensitivity to streamflow flags, and operationally available forcing. Water allocation and water-quality decisions require additional data and validation.')
    story.append(PageBreak());h('Works Cited')
    refs=(ROOT/'REFERENCES.md').read_text(encoding='utf-8').split('# AI Acknowledgement')[0]
    for line in sorted([x.strip() for x in refs.split('\n\n')[1:] if x.strip()]):
        p(re.sub(r'\*([^*]+)\*',r'<i>\1</i>',escape(line)),'Reference')
    h('Acknowledgement')
    p('OpenAI Codex assisted with research, acquisition and analysis code, execution, figures, and report drafting. Numerical results were generated by running the supplied code on downloaded data; no metrics were invented. The student must review the analysis and comply with the instructor\'s AI policy. The referenced example2.pdf was not accessible in this environment; this report follows the assignment outline preserved in the earlier conversation, without claiming to reproduce that PDF.')
    h('Source code and reproducibility')
    p('The local project includes acquisition instructions, pinned requirements, an executable Jupyter notebook, source scripts, raw-data provenance, prediction tables, and metrics. No public GitHub URL has been created or invented. The required public repository link must be added after the student publishes the reviewed project. To regenerate this report with an author name: python report.py --author "Your Name".')
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#64748b'));canvas.drawString(48,28,'Frozen Reservoirs | Reproducible CAMELS-US experiment');canvas.drawRightString(564,28,str(doc.page))
    SimpleDocTemplate(str(ROOT/'Frozen_Reservoirs_Report.pdf'),pagesize=(612,792),rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=46).build(story,onFirstPage=footer,onLaterPages=footer)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--author',default='Student name to be added');main(parser.parse_args().author)
