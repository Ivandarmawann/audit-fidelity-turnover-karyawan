"""Paired transition controls on frozen classifier cohorts; no model refitting.

Input rows already average 20 LIME fits per employee. First average employees
within each pipeline seed, then summarize the five seed means with sample SD.
Empty cohorts are NaN and never count as a zero effect. Relative changes divide
each seed's mean paired change by that seed's mean reference error, not by a
population-wide baseline and not by each person's possibly tiny point error.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

SEEDS = [42, 17, 73, 101, 2026]
VARIANTS = ['lime_standard', 'lime_random_matched', 'lime_valid_subset']
METRICS = ['local_abs_error', 'normalized_point_error', 'fidelity_mae_valid',
           'normalized_mae_valid', 'fidelity_r2_valid', 'jaccard', 'repeatability']
GROUPS = ['all_positive', 'FN->TP', 'FN->FN', 'TP->FN', 'TP->TP']

def _seed_summary(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return dict(n_seeds=len(v), mean=float(v.mean()) if len(v) else np.nan,
        sd=float(v.std(ddof=1)) if len(v)>1 else np.nan,
        minimum=float(v.min()) if len(v) else np.nan,
        maximum=float(v.max()) if len(v) else np.nan,
        n_positive=int((v>0).sum()), n_negative=int((v<0).sum()))

def analyze_transition_controls(metrics, paired, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    keys = ['pipeline_seed', 'EmployeeNumber', 'model', 'lime_variant']
    assert not metrics.duplicated(keys).any()
    assert set(metrics.pipeline_seed) == set(paired.pipeline_seed) == set(SEEDS)
    assert metrics.n_lime_seeds.eq(20).all()
    cross, within, gaps = [], [], []
    for seed in SEEDS:
        for target in ['smotenc', 'class_weight']:
            base = paired[(paired.pipeline_seed==seed) &
                (paired.target_model==target) & (paired.lime_variant=='lime_standard')]
            assert len(base)==237 and base.EmployeeNumber.nunique()==237
            for group in GROUPS:
                cohort = base if group=='all_positive' else base[base.transition==group]
                ids = sorted(cohort.EmployeeNumber.tolist())
                for variant in VARIANTS:
                    h = paired[(paired.pipeline_seed==seed) & (paired.target_model==target) &
                        (paired.lime_variant==variant)].set_index('EmployeeNumber').loc[ids]
                    assert h.transition.to_dict() == cohort.set_index('EmployeeNumber').transition.to_dict()
                    for metric in METRICS:
                        a=h[metric+'_before'].to_numpy(float); b=h[metric+'_after'].to_numpy(float)
                        ok=np.isfinite(a)&np.isfinite(b); a=a[ok]; b=b[ok]
                        ref=float(a.mean()) if len(a) else np.nan
                        delta=float((b-a).mean()) if len(a) else np.nan
                        cross.append(dict(pipeline_seed=seed,target_model=target,transition=group,
                            lime_variant=variant,metric=metric,n_population=len(ids),n_pairs=len(a),
                            mean_before=ref,mean_after=float(b.mean()) if len(b) else np.nan,
                            mean_delta=delta,relative_change_percent=100*delta/ref
                            if metric in ['local_abs_error','fidelity_mae_valid'] and ref>0 else np.nan))
                for model in ['native',target]:
                    for contrast,before,after in [
                        ('valid_minus_random','lime_random_matched','lime_valid_subset'),
                        ('random_minus_full','lime_standard','lime_random_matched'),
                        ('valid_minus_full','lime_standard','lime_valid_subset')]:
                        a=metrics[(metrics.pipeline_seed==seed)&(metrics.model==model)&
                            (metrics.lime_variant==before)].set_index('EmployeeNumber').loc[ids]
                        b=metrics[(metrics.pipeline_seed==seed)&(metrics.model==model)&
                            (metrics.lime_variant==after)].set_index('EmployeeNumber').loc[ids]
                        assert np.array_equal(a.p_model.to_numpy(), b.p_model.to_numpy())
                        for metric in METRICS:
                            av=a[metric].to_numpy(float); bv=b[metric].to_numpy(float)
                            ok=np.isfinite(av)&np.isfinite(bv); av=av[ok]; bv=bv[ok]
                            ref=float(av.mean()) if len(av) else np.nan
                            delta=float((bv-av).mean()) if len(av) else np.nan
                            within.append(dict(pipeline_seed=seed,target_model=target,transition=group,
                                model=model,contrast=contrast,metric=metric,n_population=len(ids),n_pairs=len(av),
                                mean_before=ref,mean_after=float(bv.mean()) if len(bv) else np.nan,
                                mean_delta=delta,relative_change_percent=100*delta/ref
                                if metric in ['local_abs_error','fidelity_mae_valid'] and ref>0 else np.nan))
    cross=pd.DataFrame(cross); within=pd.DataFrame(within)
    for (seed,target,group,metric),h in cross.groupby(['pipeline_seed','target_model','transition','metric']):
        h=h.set_index('lime_variant')
        w=within[(within.pipeline_seed==seed)&(within.target_model==target)&
            (within.transition==group)&(within.metric==metric)&(within.contrast=='valid_minus_random')]
        left=h.loc['lime_valid_subset','mean_delta']-h.loc['lime_random_matched','mean_delta']
        right=w.set_index('model').loc[target,'mean_delta']-w.set_index('model').loc['native','mean_delta']
        assert np.isclose(left,right,atol=1e-12,rtol=0,equal_nan=True)
        gaps.append(dict(pipeline_seed=seed,target_model=target,transition=group,metric=metric,
            n_pairs=int(h.n_pairs.min()),difference_of_paired_deltas=left))
    frames={'transition_controls_cross_model_per_seed':cross,
        'transition_controls_within_model_per_seed':within,
        'transition_controls_difference_per_seed':pd.DataFrame(gaps)}
    for name,frame in list(frames.items())[:2]:
        dims=['target_model','transition','lime_variant','metric'] if 'cross' in name else [
            'target_model','transition','model','contrast','metric']
        rows=[]
        for group,h in frame.groupby(dims):
            for statistic in ['mean_before','mean_after','mean_delta','relative_change_percent']:
                rows.append(dict(zip(dims,group),statistic=statistic,
                    n_pairs_min=int(h.n_pairs.min()),n_pairs_max=int(h.n_pairs.max()),
                    **_seed_summary(h[statistic])))
        frames[name.replace('per_seed','summary')]=pd.DataFrame(rows)
    for name,frame in frames.items(): frame.to_csv(output/(name+'.csv'),index=False)
    report=dict(status='verified',pipeline_seeds=SEEDS,classifiers_retrained=False,
        cohorts='Frozen native(0.5) to target(0.5) OOF transitions, identical across surrogate variants',
        aggregation='Mean within each seed, then unweighted mean and sample SD across available seed means',
        empty_cohort='Missing, never zero',relative_denominator='Same seed, same cohort, paired reference mean',
        difference_of_deltas_identity_verified=True,
        scope='Descriptive post hoc aggregation of completed controls; not a new preregistered experiment')
    (output/'transition_controls_validation.json').write_text(json.dumps(report,indent=2))
    return frames,report

def operating_point_deltas(source_paths, output):
    """Describe native minus target at each model's training-selected F2 threshold."""
    rows=[]
    assert set(source_paths)==set(SEEDS)
    for seed in SEEDS:
        p=pd.read_csv(Path(source_paths[seed])/'summary/performance_pooled_oof.csv')
        assert not p.condition.duplicated().any()
        p=p.set_index('condition')
        a=p.loc['native_tF2']
        for target in ['smotenc','class_weight']:
            b=p.loc[target+'_tF2']
            assert int(a.n)==int(b.n)==1470 and int(a.n_positive)==int(b.n_positive)==237
            assert int(a.alerts)==int(a.tp+a.fp) and int(b.alerts)==int(b.tp+b.fp)
            rows.append(dict(target_model=target,pipeline_seed=seed,
                delta_f2_native_minus_target=float(a.f2-b.f2),
                delta_tp_native_minus_target=int(a.tp-b.tp),
                delta_fp_native_minus_target=int(a.fp-b.fp),
                delta_alerts_native_minus_target=int(a.alerts-b.alerts)))
    frame=pd.DataFrame(rows)
    frame.to_csv(Path(output)/'operating_point_paired_deltas.csv',index=False)
    return frame
