"""Aggregate complete pipeline-seed runs; repeated employees are not independent."""
from pathlib import Path
import argparse, copy, json
import numpy as np
import pandas as pd

SEEDS = [42, 17, 73, 101, 2026]
METRICS = ['jaccard', 'repeatability', 'fidelity_r2_valid', 'fidelity_mae_valid',
           'local_abs_error', 'shap_excess_valid', 'lime_excess_valid']
GROUPS = ['all_positive', 'FN->TP', 'FN->FN', 'TP->FN', 'TP->TP']
MODELS = ['native', 'smotenc', 'class_weight']

def aggregate_runs(run_paths, output):
    assert set(run_paths) == set(SEEDS)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    signatures = []; all_performance = []; all_counts = []; all_means = []
    all_pairs = []; all_donors = []; evidence = []
    reference_ids = None
    for seed in SEEDS:
        root = Path(run_paths[seed]); summary = root/'summary'
        manifest = json.loads((root/'run_manifest.json').read_text())
        coverage = json.loads((summary/'coverage.json').read_text())
        assert coverage['main_result_complete'] and coverage['status'] == 'complete_main'
        assert coverage['prediction_folds_complete'] == coverage['explanation_folds_complete'] == 10
        assert coverage['n_unique_predicted'] == 1470 and coverage['n_positive_audited'] == 237
        sig = copy.deepcopy(manifest['signature'])
        assert sig['config']['seed'] == seed
        sig['config'].pop('seed'); signatures.append(sig)
        predictions = pd.read_csv(summary/'predictions_oof.csv')
        assert len(predictions) == 1470*8 and not predictions.duplicated(['EmployeeNumber','condition']).any()
        for condition, g in predictions.groupby('condition'):
            assert len(g)==1470 and int(g.y_true.sum())==237 and g.outer_fold.nunique()==10
            assert np.array_equal((g.p_attrition >= g.threshold).astype(int), g.y_pred)
        positive_ids = set(predictions.query("condition=='native_t050' and y_true==1").EmployeeNumber)
        if reference_ids is None: reference_ids = positive_ids
        assert positive_ids == reference_ids
        p = pd.read_csv(summary/'performance_pooled_oof.csv'); p.insert(0,'pipeline_seed',seed)
        all_performance.append(p)
        t = pd.read_csv(summary/'transition_counts.csv'); t.insert(0,'pipeline_seed',seed)
        assert t[['FN->TP','FN->FN','TP->FN','TP->TP']].sum(axis=1).eq(237).all()
        all_counts.append(t)
        m = pd.read_csv(summary/'explanation_metrics_per_employee.csv')
        assert len(m)==237*3*2*3 and m.seeds_available.eq(20).all()
        assert not m.duplicated(['EmployeeNumber','model','lime_variant','k']).any()
        main = m.query("lime_variant=='lime_standard' and k==5")
        means = main.groupby('model')[METRICS].mean().reset_index(); means.insert(0,'pipeline_seed',seed)
        all_means.append(means)
        for model,g in main.groupby('model'):
            all_donors.append(dict(pipeline_seed=seed, model=model, n_individuals=len(g),
                n_finite_shap_excess=int(np.isfinite(g.shap_excess_valid).sum()),
                shap_valid_donor_min=int(g.shap_donor_valid_n.min()),
                shap_valid_donor_median=float(g.shap_donor_valid_n.median()),
                shap_near_valid_min=int(g.shap_near_valid_n.min()),
                n_finite_lime_excess=int(np.isfinite(g.lime_excess_valid).sum())))
        paired = pd.read_csv(summary/'paired_explanation_changes.csv')
        paired = paired.query("lime_variant=='lime_standard' and k==5")
        for model in ['smotenc','class_weight']:
            comparison = 'native_t050__to__'+model+'_t050'
            g = paired[paired.comparison==comparison]
            assert len(g)==237
            for group in GROUPS:
                h = g if group=='all_positive' else g[g.transition==group]
                for metric in METRICS:
                    v = h[metric+'_delta'].to_numpy(float); finite=v[np.isfinite(v)]
                    all_pairs.append(dict(pipeline_seed=seed, target_model=model, transition=group,
                        metric=metric, n_population=len(h), n_complete_pairs=len(finite),
                        mean_delta=float(finite.mean()) if len(finite) else np.nan,
                        median_delta=float(np.median(finite)) if len(finite) else np.nan))
        native_control=paired[paired.comparison=='native_t050__to__native_tF2']
        for metric in METRICS:
            assert np.allclose(native_control[metric+'_delta'],0,equal_nan=False)
        evidence.append(dict(pipeline_seed=seed,run_hash=manifest['run_hash'],
            coverage_status=coverage['status'],n_positive_audited=237,n_models=3,n_lime_seeds=20))
    assert all(s==signatures[0] for s in signatures[1:]), 'Non-seed design/runtime changes detected'
    frames = {'performance_per_pipeline_seed':pd.concat(all_performance,ignore_index=True),
              'transitions_per_pipeline_seed':pd.concat(all_counts,ignore_index=True),
              'explanation_means_per_pipeline_seed':pd.concat(all_means,ignore_index=True),
              'paired_deltas_per_pipeline_seed':pd.DataFrame(all_pairs),
              'donor_support_per_pipeline_seed':pd.DataFrame(all_donors)}
    for name,frame in frames.items():frame.to_csv(output/(name+'.csv'),index=False)
    rows=[]
    for condition,g in frames['performance_per_pipeline_seed'].query("analysis_role=='primary'").groupby('condition'):
        for metric in ['recall','precision','f1','f2','average_precision','roc_auc','tp','fn','fp']:
            v=g[metric].to_numpy(float)
            rows.append(dict(condition=condition,metric=metric,n_seeds=len(v),mean=v.mean(),
                             sd=v.std(ddof=1),minimum=v.min(),maximum=v.max()))
    pd.DataFrame(rows).to_csv(output/'performance_seed_summary.csv',index=False)
    rows=[]
    for (model,transition,metric),g in frames['paired_deltas_per_pipeline_seed'].groupby(['target_model','transition','metric'],sort=False):
        v=g.mean_delta.dropna().to_numpy(float)
        rows.append(dict(target_model=model,transition=transition,metric=metric,n_seeds=len(v),
            n_population_min=int(g.n_population.min()),n_population_max=int(g.n_population.max()),
            n_complete_pairs_min=int(g.n_complete_pairs.min()),n_complete_pairs_max=int(g.n_complete_pairs.max()),
            mean_of_seed_means=v.mean() if len(v) else np.nan,
            sd_of_seed_means=v.std(ddof=1) if len(v)>1 else np.nan,
            minimum=v.min() if len(v) else np.nan,maximum=v.max() if len(v) else np.nan,
            n_positive_seeds=int(np.sum(v>0)),n_negative_seeds=int(np.sum(v<0))))
    pd.DataFrame(rows).to_csv(output/'paired_seed_summary.csv',index=False)
    validation=dict(status='verified_complete',pipeline_seeds=SEEDS,
        same_design_except_pipeline_seed=True,unique_employees=1470,unique_positive_employees=237,
        employee_audits_across_seeds=237*5,independent_extra_employees=0,
        seed_summary_scope='descriptive; repeated OOF on the same benchmark',runs=evidence)
    (output/'validation.json').write_text(json.dumps(validation,indent=2))
    return frames,validation

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--private',type=Path,required=True)
    args=parser.parse_args(); paths={42:args.private/'baseline_seed42'}
    for seed in SEEDS[1:]:
        d=json.loads((args.private/'registry'/f'seed_{seed}.json').read_text())
        assert d['status']=='complete';paths[seed]=d['run_dir']
    _,result=aggregate_runs(paths,args.private/'aggregate');print(json.dumps(result))
