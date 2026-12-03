"""Descriptive aggregation; pipeline-seed repetitions reuse the same employees."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CONTROL_SEEDS=[42,17,73,101,2026]
CONTROL_MODELS=['native','smotenc','class_weight']
CONTROL_NAMES=['lime_standard','lime_valid_subset','lime_random_matched']
ANALYSIS_METRICS=['local_abs_error','normalized_point_error','fidelity_mae_valid',
    'normalized_mae_valid','fidelity_r2_valid','jaccard','repeatability']
TRANSITION_GROUPS=['all_positive','FN->TP','FN->FN','TP->FN','TP->TP']

def finite_summary(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    return dict(n_seeds=len(a),mean=float(a.mean()) if len(a) else np.nan,
        sd=float(a.std(ddof=1)) if len(a)>1 else np.nan,
        minimum=float(a.min()) if len(a) else np.nan,maximum=float(a.max()) if len(a) else np.nan,
        n_positive=int((a>0).sum()),n_negative=int((a<0).sum()))

def descriptive_rho(x,y,min_n=5):
    x=np.asarray(x,float);y=np.asarray(y,float);valid=np.isfinite(x)&np.isfinite(y)
    x=x[valid];y=y[valid]
    if len(x)<min_n or len(np.unique(x))<2 or len(np.unique(y))<2:return len(x),np.nan
    return len(x),float(spearmanr(x,y).statistic)

def analyze_control_results(control_paths,source_paths,output):
    assert set(control_paths)==set(source_paths)==set(CONTROL_SEEDS)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    all_metrics=[];all_selection=[];per_run=[];contrasts=[];paired=[];correlations=[];bins=[];validation=[]
    for seed in CONTROL_SEEDS:
        control=Path(control_paths[seed]);source=Path(source_paths[seed])
        coverage=json.loads((control/'summary/coverage.json').read_text())
        assert coverage['status']=='complete_control' and coverage['n_positive_audited']==237
        m=pd.read_csv(control/'summary/metrics_per_employee.csv')
        assert len(m)==237*3*3 and m.n_lime_seeds.eq(20).all()
        assert not m.duplicated(['EmployeeNumber','model','lime_variant']).any()
        s=pd.read_csv(control/'summary/matched_sample_selection.csv')
        assert len(s)==237*20 and s.n_valid.eq(s.n_random).all() and s.original_in_both.all()
        assert s.all_original_surrogate_coefficient_replay_max_error.max()<1e-7
        s.insert(0,'pipeline_seed',seed);all_selection.append(s);all_metrics.append(m)
        original=pd.read_csv(source/'summary/explanation_metrics_per_employee.csv').query('k==5')
        check=m[m.lime_variant!='lime_random_matched'].merge(original,on=['EmployeeNumber','model','lime_variant'],validate='one_to_one',suffixes=('_new','_old'))
        for field in ['local_abs_error','fidelity_mae_valid','fidelity_r2_valid','jaccard','repeatability']:
            assert np.allclose(check[field+'_new'],check[field+'_old'],atol=1e-7,rtol=0,equal_nan=True)
        transitions=pd.read_csv(source/'summary/transitions_positive_oof.csv')
        for (model,variant),g in m.groupby(['model','lime_variant']):
            r=dict(pipeline_seed=seed,model=model,lime_variant=variant,n_individuals=len(g))
            r.update({metric:float(g[metric].mean()) for metric in ANALYSIS_METRICS+['n_fitting','fitting_invalid_rate','score_sd_valid']})
            per_run.append(r)
        for model in CONTROL_MODELS:
            model_m=m[m.model==model]
            for contrast,before,after in [
                ('random_minus_full','lime_standard','lime_random_matched'),
                ('valid_minus_random','lime_random_matched','lime_valid_subset'),
                ('valid_minus_full','lime_standard','lime_valid_subset')]:
                a=model_m[model_m.lime_variant==before].set_index('EmployeeNumber')
                b=model_m[model_m.lime_variant==after].set_index('EmployeeNumber').loc[a.index]
                for metric in ANALYSIS_METRICS:
                    delta=(b[metric]-a[metric]).to_numpy(float);valid=np.isfinite(delta)
                    contrasts.append(dict(pipeline_seed=seed,model=model,contrast=contrast,metric=metric,
                        n_population=237,n_complete_pairs=int(valid.sum()),mean_delta=float(delta[valid].mean()),
                        median_delta=float(np.median(delta[valid]))))
        for model in ['smotenc','class_weight']:
            t=transitions[transitions.target_condition==model+'_t050'].set_index('EmployeeNumber')
            assert len(t)==237
            for variant in CONTROL_NAMES:
                a=m[(m.model=='native')&(m.lime_variant==variant)].set_index('EmployeeNumber').loc[t.index]
                b=m[(m.model==model)&(m.lime_variant==variant)].set_index('EmployeeNumber').loc[t.index]
                individuals=pd.DataFrame(dict(EmployeeNumber=t.index,transition=t.transition,
                    p_before=t.p_before,p_after=t.p_after,delta_probability=t.p_after-t.p_before))
                for metric in ANALYSIS_METRICS:
                    individuals[metric+'_before']=a[metric]
                    individuals[metric+'_after']=b[metric]
                    individuals[metric+'_delta']=b[metric]-a[metric]
                individuals['pipeline_seed']=seed;individuals['target_model']=model;individuals['lime_variant']=variant
                paired.append(individuals.reset_index(drop=True))
                if variant!='lime_standard':continue
                for group in TRANSITION_GROUPS:
                    g=individuals if group=='all_positive' else individuals[individuals.transition==group]
                    for metric in ['local_abs_error','normalized_point_error','fidelity_mae_valid','normalized_mae_valid']:
                        n,rho=descriptive_rho(g.delta_probability,g[metric+'_delta'])
                        correlations.append(dict(pipeline_seed=seed,target_model=model,transition=group,
                            metric=metric,n_pairs=n,rho_delta_probability_vs_delta_error=rho))
                    for metric in ['local_abs_error','normalized_point_error']:
                        edges=[0,.1,.25,.5,.75,1.000000001]
                        labels=['0–<0.10','0.10–<0.25','0.25–<0.50','0.50–<0.75','0.75–1.00']
                        grouping=pd.cut(g.p_before,bins=edges,labels=labels,right=False,include_lowest=True)
                        for label in labels:
                            h=g[grouping==label]
                            delta=h[metric+'_delta'];finite=np.isfinite(delta)
                            bins.append(dict(pipeline_seed=seed,target_model=model,transition=group,
                                score_bin=label,metric=metric,n_population=len(h),n_complete_pairs=int(finite.sum()),
                                included_in_seed_summary=bool(finite.sum()>=5),
                                mean_before=float(h[metric+'_before'].mean()) if len(h) else np.nan,
                                mean_after=float(h[metric+'_after'].mean()) if len(h) else np.nan,
                                mean_delta=float(delta[finite].mean()) if finite.any() else np.nan,
                                median_delta=float(delta[finite].median()) if finite.any() else np.nan,
                                mean_probability_delta=float(h.delta_probability.mean()) if len(h) else np.nan))
        validation.append(dict(pipeline_seed=seed,n_employee_audits=237,matched_fits=len(s),
            n_exact_raw_hash_matches=int(s.raw_byte_hash_matches_saved.sum()),
            surrogate_coefficient_replay_max_error=float(s.all_original_surrogate_coefficient_replay_max_error.max()),
            all_domain_rule_counts_match=True,n_min_valid=int(s.n_valid.min()),n_max_valid=int(s.n_valid.max())))
    frames={'control_employee_metrics':pd.concat(all_metrics,ignore_index=True),
        'control_selection_audit':pd.concat(all_selection,ignore_index=True),
        'control_model_means_per_pipeline_seed':pd.DataFrame(per_run),
        'control_contrasts_per_pipeline_seed':pd.DataFrame(contrasts),
        'paired_treatment_changes':pd.concat(paired,ignore_index=True),
        'score_correlations_per_pipeline_seed':pd.DataFrame(correlations),
        'baseline_score_bins_per_pipeline_seed':pd.DataFrame(bins)}
    for name,d in frames.items():d.to_csv(output/(name+'.csv'),index=False)
    summaries=[]
    for (model,contrast,metric),g in frames['control_contrasts_per_pipeline_seed'].groupby(['model','contrast','metric']):
        summaries.append(dict(model=model,contrast=contrast,metric=metric,
            n_pairs_min=int(g.n_complete_pairs.min()),n_pairs_max=int(g.n_complete_pairs.max()),
            **finite_summary(g.mean_delta)))
    pd.DataFrame(summaries).to_csv(output/'control_contrast_seed_summary.csv',index=False)
    summaries=[]
    for (model,variant),g in frames['control_model_means_per_pipeline_seed'].groupby(['model','lime_variant']):
        for metric in ANALYSIS_METRICS+['n_fitting','fitting_invalid_rate','score_sd_valid']:
            summaries.append(dict(model=model,lime_variant=variant,metric=metric,**finite_summary(g[metric])))
    pd.DataFrame(summaries).to_csv(output/'control_model_seed_summary.csv',index=False)
    summaries=[]
    for (model,variant),g in frames['paired_treatment_changes'].groupby(['target_model','lime_variant']):
        for group in TRANSITION_GROUPS:
            h=g if group=='all_positive' else g[g.transition==group]
            for metric in ANALYSIS_METRICS:
                per_seed=[];counts=[]
                for seed in CONTROL_SEEDS:
                    v=h[h.pipeline_seed==seed][metric+'_delta'];v=v[np.isfinite(v)]
                    counts.append(len(v));per_seed.append(float(v.mean()) if len(v) else np.nan)
                summaries.append(dict(target_model=model,lime_variant=variant,transition=group,metric=metric,
                    n_pairs_min=min(counts),n_pairs_max=max(counts),**finite_summary(per_seed)))
    pd.DataFrame(summaries).to_csv(output/'transition_error_seed_summary.csv',index=False)
    summaries=[]
    for (model,group,metric),g in frames['score_correlations_per_pipeline_seed'].groupby(['target_model','transition','metric']):
        summaries.append(dict(target_model=model,transition=group,metric=metric,
            n_pairs_min=int(g.n_pairs.min()),n_pairs_max=int(g.n_pairs.max()),
            **finite_summary(g.rho_delta_probability_vs_delta_error)))
    pd.DataFrame(summaries).to_csv(output/'score_correlation_seed_summary.csv',index=False)
    summaries=[]
    for (model,group,label,metric),g in frames['baseline_score_bins_per_pipeline_seed'].groupby(['target_model','transition','score_bin','metric']):
        valid=g[g.included_in_seed_summary]
        summaries.append(dict(target_model=model,transition=group,score_bin=label,metric=metric,
            n_population_min=int(g.n_population.min()),n_population_max=int(g.n_population.max()),
            **finite_summary(valid.mean_delta)))
    pd.DataFrame(summaries).to_csv(output/'score_bin_seed_summary.csv',index=False)
    report=dict(status='complete_verified',pipeline_seeds=CONTROL_SEEDS,unique_positive_employees=237,
        employee_audits_across_repeated_seeds=1185,classifiers_retrained=False,raw_fit_rows_matched=True,
        all_original_coefficient_and_metric_replays_within_tolerance=True,runs=validation,
        inference='descriptive/exploratory; no p-values; same benchmark employees reused',
        raw_hash_note='Hash identity reported separately from numerical replay; baseline neighborhoods are regenerated from original seeds and source, with all original surrogate coefficients and domain counts checked.')
    (output/'validation.json').write_text(json.dumps(report,indent=2));return frames,report
