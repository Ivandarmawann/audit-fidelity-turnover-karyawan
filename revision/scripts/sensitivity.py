"""Exploratory sensitivity audit on archived classifiers and one pipeline seed."""
import argparse
import base64
import gzip
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import shap
from lime.discretize import QuartileDiscretizer
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

parser = argparse.ArgumentParser()
parser.add_argument('archive', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
archive = ZipFile(args.archive)
prefix = 'Paket_Replikasi_Attrition_5Seed/'
def archive_bytes(path):
    return archive.read(prefix+path)
def frame(path):
    return pd.read_csv(io.BytesIO(archive_bytes(path)))
def compressed(path):
    return np.load(io.BytesIO(archive_bytes(path)),allow_pickle=False)

notebook = json.loads(archive_bytes('code/Notebook_4_Attrition_SHAP_LIME_10Fold.ipynb'))['cells']
display = lambda *args: None
# Load the archived schema and the same fitted-classifier/explanation interfaces.
for index in (4,6,8,10):
    source = ''.join(notebook[index]['source'])
    exec(compile(source,f'Notebook_4_cell_{index}','exec'),globals())

root = 'per_seed/seed_42/'
oof = frame(root+'summary/predictions_oof.csv').query("policy == 't050'")
status=oof.pivot(index='EmployeeNumber',columns='model',values='y_pred')
actual=oof.groupby('EmployeeNumber').y_true.first()
case_pairs=[]
for i,model in enumerate(PRIMARY[1:],1):
    eligible=status.index[(actual.eq(1)) & status.native.eq(0) & status[model].eq(1)].to_numpy()
    ids=np.sort(np.random.default_rng(np.random.SeedSequence([8859,42,i])).choice(eligible,10,replace=False))
    case_pairs.extend((int(case),model) for case in ids)
case_models={}
for employee,model in case_pairs:
    case_models.setdefault(employee,{'native'}).add(model)
case_list=[dict(EmployeeNumber=employee,target=model) for employee,model in case_pairs]
pd.DataFrame(case_list).to_csv(args.output/'Sampel_Sensitivitas_Seed42.csv',index=False)

lime_rows, shap_rows, repeated_rows = [],[],[]
coef_checks, probability_checks, shap_checks, local_checks = [],[],[],[]
for fold in range(10):
    key=root+f'fold_{fold:02d}/'
    refs=json.loads(archive_bytes(key+'references.json'))
    cases=sorted(set(refs['test_ids'])&set(case_models))
    if not cases: continue
    train=X.loc[refs['train_ids']]
    assert set(refs['background_ids']).issubset(train.index)
    context=TabularContext(train)
    models={model: joblib.load(io.BytesIO(archive_bytes(key+f'models/{model}/pipeline.joblib'))) for model in PRIMARY}
    for model in models.values():
        model.model.get_booster().set_param({'nthread':1})

    baseline_ids=np.asarray(refs['background_ids'])
    alt_bg=np.random.default_rng(np.random.SeedSequence([8859,42,fold,101])).choice(train.index,100,replace=False)
    archived_shap=compressed(key+'shap_grouped.npz')
    def tree_values(model, ids, rows):
        encoded=model.encode(train.loc[ids])
        masker=shap.maskers.Independent(encoded,max_samples=len(ids))
        explainer=shap.TreeExplainer(model.model,data=masker,feature_perturbation='interventional',model_output='probability')
        exp=explainer(model.encode(rows),check_additivity=False)
        v=np.asarray(exp.values)
        if v.ndim==3: v=v[:,:,1]
        return model.grouped_shap(v)
    test_x=X.loc[cases]
    for j,name in enumerate(PRIMARY):
        model=models[name]
        reference=tree_values(model,baseline_ids,test_x)
        options={'50_subset':tree_values(model,baseline_ids[:50],test_x),'100_redraw':tree_values(model,alt_bg,test_x)}
        for i,employee in enumerate(cases):
            if name not in case_models[employee]: continue
            ix=int(np.flatnonzero(archived_shap['employee_ids']==employee)[0])
            shap_checks.append(float(np.max(np.abs(reference[i]-archived_shap['values'][j,ix]))))
            for condition,other in options.items():
                shap_rows.append(dict(outer_fold=fold,EmployeeNumber=employee,model=name,background=condition,
                    jaccard_top5=jaccard(top_indices(reference[i],5),top_indices(other[i],5)),
                    rho_abs_attribution=float(spearmanr(np.abs(reference[i]),np.abs(other[i])).statistic)))

    for employee in cases:
        original=X.loc[employee]
        path=key+f'cases/{employee}/'
        coefs=compressed(path+'coefficients.npz')['coefficients']
        logs=frame(path+'lime_seed_audit.csv')
        native=models['native']
        for seed in range(20):
            generated=capture_explanation(context,original,native,seed,5000)
            z,w=generated['z'],generated['weights']
            decoded=context.decode(generated['inverse'])
            valid=~domain_mask(decoded)
            valid_ids=np.flatnonzero(valid)
            rand=[]
            for repeat in range(3):
                rng=np.random.default_rng(np.random.SeedSequence([8859,42,fold,employee,seed,repeat]))
                rand.append(np.r_[0,np.sort(rng.choice(np.arange(1,len(z)),len(valid_ids)-1,replace=False))])
            per_budget={5000:generated}
            per_budget.update({n:capture_explanation(context,original,native,seed,n) for n in (1000,2500)})
            decoded_budgets={n:context.decode(g['inverse']) for n,g in per_budget.items()}
            for name in sorted(case_models[employee]):
                j=PRIMARY.index(name)
                model=models[name]
                p=model.predict_proba(decoded)[:,1] if name!='native' else generated['probability'][:,1]
                archived=logs.query('seed==@seed and model==@name and lime_variant=="lime_standard"').iloc[0]
                probability_checks.append(abs(float(p[0])-float(archived.model_probability)))
                budget_results={}
                for n,g in per_budget.items():
                    p_n=(g['probability'][:,1] if name=='native' else
                         p if n==5000 else model.predict_proba(decoded_budgets[n])[:,1])
                    fit=Ridge(alpha=1).fit(g['z'],p_n,sample_weight=g['weights'])
                    budget_results[n]=(fit.coef_,abs(float(fit.predict(g['z'][:1])[0])-float(p_n[0])))
                coef_checks.append(float(np.max(np.abs(budget_results[5000][0]-coefs[seed,j,0]))))
                local_checks.append(abs(budget_results[5000][1]-float(archived.local_abs_error)))
                for budget,(coef,error) in budget_results.items():
                    ref_coef,ref_error=budget_results[5000]
                    lime_rows.append(dict(outer_fold=fold,EmployeeNumber=employee,model=name,lime_seed=seed,n_samples=budget,
                       point_error=error,abs_change_point_error=abs(error-ref_error),
                       mean_abs_coefficient_change=float(np.mean(np.abs(coef-ref_coef))),
                       top5_jaccard_vs_5000=jaccard(top_indices(coef,5),top_indices(ref_coef,5))))
                def point_error(ids):
                    reg=Ridge(alpha=1).fit(z[ids],p[ids],sample_weight=w[ids])
                    return abs(float(reg.predict(z[:1])[0])-float(p[0]))
                e_valid=point_error(valid_ids)
                for rep,ids in enumerate(rand,1):
                    repeated_rows.append(dict(outer_fold=fold,EmployeeNumber=employee,model=name,lime_seed=seed,
                       repeat=rep,n=len(ids),valid_error=e_valid,random_error=point_error(ids)))
    print('fold',fold,'cases',len(cases),flush=True)

checks=dict(max_abs_probability=max(probability_checks),max_abs_coef=max(coef_checks),
            max_abs_point_error=max(local_checks),max_abs_shap=max(shap_checks))
assert checks['max_abs_probability']<1e-6 and checks['max_abs_coef']<1e-6 and checks['max_abs_point_error']<1e-6 and checks['max_abs_shap']<1e-6,checks
pd.DataFrame(lime_rows).to_csv(args.output/'Sensitivitas_Anggaran_LIME.csv',index=False)
pd.DataFrame(shap_rows).to_csv(args.output/'Sensitivitas_Background_SHAP.csv',index=False)
pd.DataFrame(repeated_rows).to_csv(args.output/'Kontrol_Acak_Berulang_Seed42.csv',index=False)
L=pd.DataFrame(lime_rows)
S=pd.DataFrame(shap_rows)
R=pd.DataFrame(repeated_rows)
R['valid_minus_random']=R.valid_error-R.random_error
summary={'unique_cases':len(case_models),'person_model_pairs':sum(map(len,case_models.values())),
         'checks':checks,'python':__import__('platform').python_version(),
         'packages':{p:version(p) for p in ['xgboost','shap','lime','numpy','pandas','scipy','scikit-learn','joblib']},
         'lime':L.groupby('n_samples')[['point_error','abs_change_point_error','mean_abs_coefficient_change','top5_jaccard_vs_5000']].mean().reset_index().to_dict('records'),
         'shap':S.groupby('background')[['jaccard_top5','rho_abs_attribution']].mean().reset_index().to_dict('records'),
         'control_repeat':R.groupby(['model','repeat']).valid_minus_random.mean().reset_index().to_dict('records')}
(args.output/'Ringkasan_Sensitivitas_Seed42.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
