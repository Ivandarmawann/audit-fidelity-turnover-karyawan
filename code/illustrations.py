from pathlib import Path
import json
import numpy as np
import pandas as pd

def select_illustrative_cases(source,output):
    source=Path(source);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    pairs=pd.read_csv(source/'summary/paired_explanation_changes.csv').query(
        "comparison=='native_t050__to__smotenc_t050' and lime_variant=='lime_standard' and k==5")
    chosen=[]
    for transition in ['FN->TP','TP->FN']:
        group=pairs[pairs.transition==transition].copy();median=float(group.local_abs_error_delta.median())
        group['distance_to_median']=np.abs(group.local_abs_error_delta-median)
        row=group.sort_values(['distance_to_median','EmployeeNumber']).iloc[0]
        chosen.append(dict(pipeline_seed=42,treatment='smotenc',transition=transition,
            EmployeeNumber=int(row.EmployeeNumber),outer_fold=int(row.outer_fold),n_group=len(group),
            group_median_error_delta=median,selected_individual_error_delta=float(row.local_abs_error_delta),
            distance_to_group_median=float(row.distance_to_median),
            rule='Closest original standard-LIME mean error delta to group median; tie by EmployeeNumber'))
    (output/'selected_cases.json').write_text(json.dumps(chosen,indent=2));return chosen

def build_case_examples(source,output):
    source=Path(source);output=Path(output);chosen=select_illustrative_cases(source,output)
    predictions=pd.read_csv(source/'summary/predictions_oof.csv')
    case_rows=[];feature_rows=[]
    for case in chosen:
        employee=case['EmployeeNumber'];fold=case['outer_fold'];directory=source/f'fold_{fold:02d}'/'cases'/str(employee)
        logs=pd.read_csv(directory/'lime_seed_audit.csv').query("lime_variant=='lime_standard'")
        with np.load(directory/'coefficients.npz',allow_pickle=False) as data:
            coefficients=data['coefficients'];shap_values=data['shap_values'];features=data['feature_names'].tolist()
        for model,j in [('native',0),('smotenc',1)]:
            records=logs[logs.model==model].sort_values('seed');assert len(records)==20
            p=float(predictions[(predictions.EmployeeNumber==employee)&(predictions.condition==model+'_t050')].p_attrition.iloc[0])
            mean_coef=coefficients[:,j,0,:].mean(axis=0)
            mean_intercept=float((records.local_pred.to_numpy()-coefficients[:,j,0,:].sum(axis=1)).mean())
            g=float(records.local_pred.mean());assert abs(mean_intercept+mean_coef.sum()-g)<1e-12
            case_rows.append(dict(EmployeeNumber=employee,transition=case['transition'],pipeline_seed=42,
                outer_fold=fold,model=model,p_model=p,predicted_status='TP' if p>=.5 else 'FN',
                mean_surrogate_prediction=g,mean_absolute_point_error=float(records.local_abs_error.mean()),
                absolute_error_of_mean_surrogate=abs(g-p),surrogate_intercept_mean=mean_intercept,
                n_lime_fitting_seeds=20))
            shap_order=np.lexsort((np.arange(30),-np.abs(shap_values[j])))
            lime_order=np.lexsort((np.arange(30),-np.abs(mean_coef)))
            for index,name in enumerate(features):
                feature_rows.append(dict(EmployeeNumber=employee,transition=case['transition'],model=model,
                    feature=name,shap_contribution=float(shap_values[j,index]),
                    lime_mean_coefficient=float(mean_coef[index]),
                    shap_abs_rank=int(np.flatnonzero(shap_order==index)[0]+1),
                    lime_abs_rank_of_mean_coefficient=int(np.flatnonzero(lime_order==index)[0]+1)))
    cases=pd.DataFrame(case_rows);features=pd.DataFrame(feature_rows)
    cases.to_csv(output/'case_prediction_and_surrogate.csv',index=False)
    features.to_csv(output/'case_feature_contributions.csv',index=False)
    return cases,features,chosen

def make_case_figure(source,output):
    import matplotlib.pyplot as plt
    cases,features,chosen=build_case_examples(source,output);output=Path(output)
    fig,axes=plt.subplots(2,2,figsize=(6.0,5.0),layout='constrained')
    colors={'native':'#356995','smotenc':'#b4672a'}
    for row,case in enumerate(chosen):
        employee=case['EmployeeNumber'];data=features[features.EmployeeNumber==employee]
        for col,(value,title) in enumerate([('shap_contribution','SHAP'),('lime_mean_coefficient','LIME: rata-rata 20 seed')]):
            ax=axes[row,col]
            selected=set()
            for model in ['native','smotenc']:
                selected.update(data[data.model==model].assign(magnitude=lambda g:g[value].abs()).nlargest(3,'magnitude').feature)
            ranking=data[data.feature.isin(selected)].groupby('feature')[value].apply(lambda s:s.abs().max()).sort_values()
            names=ranking.index.tolist();y=np.arange(len(names))
            for offset,model in [(-.18,'native'),(.18,'smotenc')]:
                scores=data[data.model==model].set_index('feature').loc[names,value]
                ax.barh(y+offset,scores,height=.34,color=colors[model],label='Native' if model=='native' else 'SMOTENC')
            clean=[name.replace('YearsWithCurrManager','YearsWith\nCurrManager').replace('EnvironmentSatisfaction','Environment\nSatisfaction').replace('YearsInCurrentRole','YearsIn\nCurrentRole').replace('YearsSinceLastPromotion','YearsSinceLast\nPromotion').replace('NumCompaniesWorked','NumCompanies\nWorked').replace('StockOptionLevel','StockOption\nLevel') for name in names]
            ax.set_yticks(y,clean,fontsize=8.5);ax.axvline(0,color='#666',linewidth=.8)
            ax.set_title(f'{case["transition"].replace("->","→")} · ID {employee}\n{title}',fontsize=9.5)
            ax.tick_params(axis='x',labelsize=8);ax.grid(axis='x',alpha=.15)
            if row==1:ax.set_xlabel('Kontribusi / koefisien',fontsize=9)
            if row==0 and col==0:ax.legend(fontsize=8,loc='lower right')
    fig.savefig(output/'case_shap_lime.png',dpi=240);plt.close(fig)
    return cases,features,chosen
