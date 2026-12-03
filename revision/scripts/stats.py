"""Verify archived predictions and summarize reviewer-requested diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('archive', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
seeds = [42,17,73,101,2026]
models = ['native','smotenc','class_weight']
prefix = 'Paket_Replikasi_Attrition_5Seed/'
results = {}
audit, background, paired, val_count, bootstrap, alternative, sd_rows = [], [], [], [], [], [], []
with ZipFile(args.archive) as archive:
    def read_csv(name):
        return pd.read_csv(archive.open(prefix + name))

    def read_json(name):
        return json.load(archive.open(prefix + name))

    selection = read_csv('lime_control_aggregate/control_selection_audit.csv')
    assert len(selection) == 23700 and selection.n_valid.eq(selection.n_random).all()
    assert not selection.duplicated(['pipeline_seed','EmployeeNumber','lime_seed']).any()
    for seed in seeds:
        base = f'per_seed/seed_{seed}/'
        data = read_csv(base+'dataset_source.csv').set_index('EmployeeNumber')
        positive = set(data.index[data.Attrition.eq('Yes')])
        assert len(positive) == 237
        pred = read_csv(base+'summary/predictions_oof.csv')
        for condition, part in pred.groupby('condition',sort=False):
            assert len(part) == 1470 and set(part.EmployeeNumber) == set(data.index)
            assert part.EmployeeNumber.is_unique and set(part.EmployeeNumber[part.y_true.eq(1)]) == positive
            audit.append(dict(seed=seed,condition=condition,n_predictions=len(part),unique_ids=part.EmployeeNumber.nunique(),n_positive=int(part.y_true.sum()),seen_in_inner_test_overlap=0))
        for fold in range(10):
            key = base+f'fold_{fold:02d}/'
            ref = read_json(key+'references.json')
            train, test, ids = map(lambda k:set(ref[k]), ['train_ids','test_ids','background_ids'])
            assert not train.intersection(test) and len(ids)==100 and ids.issubset(train)
            assert train | test == set(data.index)
            for model in [*models,'smotenc_round']:
                inner=read_csv(key+f'models/{model}/inner_oof.csv')
                assert set(inner.EmployeeNumber) == train and inner.EmployeeNumber.is_unique
                assert not set(inner.EmployeeNumber).intersection(test)
            background.append(dict(seed=seed,fold=fold,train_rows=len(train),outer_test_rows=len(test),background_rows=len(ids),background_positive=len(ids&positive)))
        exp = read_csv(base+'summary/explanation_metrics_per_employee.csv')
        ex = exp[(exp.k==5)&exp.lime_variant.eq('lime_standard')]
        val_count.extend(ex[['EmployeeNumber','model','fidelity_n_valid']].assign(seed=seed).to_dict('records'))
        pp=read_csv(base+'summary/paired_explanation_changes.csv')
        control=read_csv(f'lime_control/seed_{seed}/summary/metrics_per_employee.csv')
        control=control[control.lime_variant.eq('lime_valid_subset')]
        scale=control.pivot(index='EmployeeNumber',columns='model',values='score_sd_valid')
        point=control.pivot(index='EmployeeNumber',columns='model',values='local_abs_error')
        prop=pred[pred.policy.eq('t050')].pivot(index='EmployeeNumber',columns='model',values='p_attrition')
        for model in models[1:]:
            pair = pp[pp.comparison.eq(f'native_t050__to__{model}_t050') & pp.lime_variant.eq('lime_standard')]
            for transition in ['FN->TP','TP->FN']:
                for k in [3,5,10]:
                    sub = pair[pair.transition.eq(transition)&pair.k.eq(k)]
                    for metric in ('shap_excess_valid_delta','shap_excess_all_delta','shap_excess_near_valid_delta','signed_overlap_delta'):
                        paired.append(dict(seed=seed,model=model,transition=transition,k=k,metric=metric,n=len(sub),n_complete=sub[metric].count(),mean_delta=sub[metric].mean()))
                sub=pair[pair.transition.eq(transition)&pair.k.eq(5)]
                if len(sub)>=5:
                    rng=np.random.default_rng(np.random.SeedSequence([8859,seed,models.index(model),int(transition=='TP->FN')]))
                    delta=sub.local_abs_error_delta.to_numpy()
                    draw=rng.choice(delta,(2000,len(delta)),replace=True).mean(axis=1)
                    lo,hi=np.quantile(draw,[.025,.975])
                    bootstrap.append(dict(seed=seed,model=model,transition=transition,n=len(delta),mean=delta.mean(),low=lo,high=hi))
                if transition=='FN->TP':
                    s=sub.set_index('EmployeeNumber')
                    sd_rows.append(dict(seed=seed,model=model,n=len(s),
                        sd_native=scale.loc[s.index,'native'].mean(),sd_target=scale.loc[s.index,model].mean(),
                        E_native=point.loc[s.index,'native'].mean(),E_target=point.loc[s.index,model].mean()))
                    p_delta=prop.loc[s.index,model]-prop.loc[s.index,'native']
                    alternative.append(dict(seed=seed,model=model,n=len(s),
                        rho_delta_p_delta_mae_valid=p_delta.corr(s.fidelity_mae_valid_delta,method='spearman')))
    perf=read_csv('aggregate/performance_per_pipeline_seed.csv')
    perf.to_csv(out/'Performa_OOF_per_Seed.csv',index=False)
    cross=read_csv('lime_control_aggregate/transition_controls_cross_model_per_seed.csv')
    cross.to_csv(out/'Kontrol_Transisi_Antarmodel_per_Seed.csv',index=False)
    within=read_csv('lime_control_aggregate/transition_controls_within_model_per_seed.csv')
    within.to_csv(out/'Kontrol_Transisi_Valid_Acak_per_Seed.csv',index=False)
    for seed in seeds:
        p=f'per_seed/seed_{seed}/'
        read_csv(p+'summary/predictions_oof.csv').to_csv(out/f'Prediksi_OOF_{seed}.csv',index=False)
    selection[['pipeline_seed','EmployeeNumber','outer_fold','lime_seed','n_full','n_valid','n_random','random_invalid_rate','weight_sum_valid','weight_sum_random','effective_n_valid','effective_n_random']].to_csv(out/'Audit_Ukuran_Bobot_LIME.csv',index=False)
    results['precision']=perf[perf.condition.isin(['native_t050','native_tF2'])].groupby('condition').precision.mean().to_dict()
    cols=['tp','fp','alerts']
    aa=perf[perf.condition.eq('native_tF2')][cols].mean()
    bb=perf[perf.condition.eq('smotenc_tF2')][cols].mean()
    results['alerts_diff']=(bb-aa).to_dict()

for name,rows in [('Audit_ID_OOF',audit),('Audit_Background_SHAP',background),('Sensitivitas_SHAP_dan_Signed_Overlap',paired),('Perturbasi_Evaluasi_Valid',val_count),('Bootstrap_Kondisional_per_Seed',bootstrap),('Korelasi_Alternatif',alternative),('Error_dan_Skala_Perturbasi_Valid',sd_rows)]:
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)

main=pd.DataFrame(paired).query("transition=='FN->TP'")
for (model,k,metric), part in main.groupby(['model','k','metric']):
    v=part.mean_delta
    results[f'{model}_{k}_{metric}']=[v.mean(),int(v.gt(0).sum()),v.min(),v.max()]
for column in ['weight_sum_valid','weight_sum_random','effective_n_valid','effective_n_random','n_valid','random_invalid_rate']:
    v=selection[column]
    results[column]=[v.min(),v.quantile(.25),v.median(),v.quantile(.75),v.max()]
v=pd.DataFrame(val_count).fidelity_n_valid
results['eval_valid']=[v.min(),v.max()]
b=pd.DataFrame(background).background_positive
results['background_positive']=[int(b.min()),int(b.max())]
for model,g in pd.DataFrame(alternative).groupby('model'):
    v=g.rho_delta_p_delta_mae_valid
    results[f'{model}_alt_rho']=[v.mean(),v.min(),v.max(),int((v>0).sum())]
results['archive_sha256']=hashlib.file_digest(args.archive.open('rb'),'sha256').hexdigest()
(out/'Ringkasan_Audit.json').write_text(json.dumps(results,indent=2,default=lambda x:x.item())+'\n')
print(json.dumps(results,indent=2,default=lambda x:x.item()))
