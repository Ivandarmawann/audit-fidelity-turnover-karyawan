CONTROL_VARIANTS=['lime_standard','lime_valid_subset','lime_random_matched']

def weighted_score_sd(values,weights,valid):
    values=np.asarray(values,float);weights=np.asarray(weights,float)
    keep=np.asarray(valid,bool)&np.isfinite(values)&np.isfinite(weights)&(weights>0)
    if keep.sum()<2:return np.nan
    mean=np.average(values[keep],weights=weights[keep])
    return float(np.sqrt(np.average((values[keep]-mean)**2,weights=weights[keep])))

def fit_subset(z,probability,distances,indices,lime_seed):
    assert indices[0]==0 and np.all(z[indices[0]]==1)
    base=LimeBase(lime_kernel,random_state=lime_seed)
    intercept,items,score,local=base.explain_instance_with_data(
        z[indices],probability[indices],distances[indices],label=1,
        num_features=len(FEATURES),feature_selection='none')
    coef=np.zeros(len(FEATURES))
    for feature,value in items:coef[feature]=value
    local=float(np.asarray(local).ravel()[0])
    assert abs(float(intercept)+coef.sum()-local)<1e-7
    return coef,float(intercept),float(score),local

def load_validation_for_control(source_dir,fold,employee_id,context,models):
    path=Path(source_dir)/f'fold_{fold:02d}'/'validation_cache'/f'{employee_id}.npz'
    if path.is_file():
        with np.load(path,allow_pickle=False) as data:return {k:data[k] for k in data.files}
    # RUN_DIR points at the supplemental run, keeping the source audit unchanged.
    return prepare_validation(fold,employee_id,context,models)

def control_one_employee(source_dir,fold,employee_id,context,models):
    source=Path(source_dir)/f'fold_{fold:02d}'/'cases'/str(employee_id)
    folder=RUN_DIR/f'fold_{fold:02d}'/'cases'/str(employee_id);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').is_file():return
    logs=pd.read_csv(source/'lime_seed_audit.csv').set_index(['seed','model','lime_variant'])
    with np.load(source/'coefficients.npz',allow_pickle=False) as saved:
        coefficients=saved['coefficients'].copy();shap_values=saved['shap_values'].copy()
        assert np.array_equal(saved['seeds'],np.arange(20))
    validation=load_validation_for_control(source_dir,fold,employee_id,context,models)
    assert len(validation['z'])==5000 and len(validation['p'])==5000
    all_coef=np.full((20,3,3,30),np.nan);all_intercept=np.full((20,3,3),np.nan)
    rows=[];selection_rows=[];max_replay_error=0.0
    for lime_seed in CFG['lime_seeds']:
        checkpoint=folder/f'fit_seed_{lime_seed:02d}.npz'
        if checkpoint.is_file():
            with np.load(checkpoint,allow_pickle=False) as z:
                all_coef[lime_seed]=z['coefficients'];all_intercept[lime_seed]=z['intercepts']
                rows.extend(json.loads(str(z['records_json'])))
                selection_rows.append(json.loads(str(z['selection_json'])))
                max_replay_error=max(max_replay_error,float(z['native_replay_error']))
            continue
        original=X.loc[employee_id]
        generated=capture_explanation(context,original,models['native'],lime_seed,CFG['lime_samples'])
        inverse=generated['inverse'];z=generated['z'];distances=generated['distances'];weights=generated['weights']
        frame=context.decode(inverse);valid=~domain_mask(frame);valid_indices=np.flatnonzero(valid)
        assert valid[0] and len(valid_indices)>=100
        regenerated_hash=hashlib.sha256(inverse.tobytes()).hexdigest()
        saved_hash=str(logs.loc[(lime_seed,'native','lime_standard'),'training_neighborhood_sha256'])
        assert len(valid_indices)==int(logs.loc[(lime_seed,'native','lime_standard'),'training_valid_n'])
        for rule,mask in domain_rules(frame).items():
            assert int(mask.sum())==int(logs.loc[(lime_seed,'native','lime_standard'),'training_invalid_'+rule])
        replay_error=float(np.max(np.abs(generated['coef']-coefficients[lime_seed,0,0])))
        assert replay_error<1e-7,(fold,employee_id,lime_seed,replay_error)
        max_replay_error=max(max_replay_error,replay_error)
        random_seed=stable_seed(CFG['seed'],fold,employee_id,lime_seed,90001)
        rng=np.random.default_rng(random_seed)
        random_indices=np.r_[0,np.sort(rng.choice(np.arange(1,len(z)),len(valid_indices)-1,replace=False))]
        assert len(random_indices)==len(valid_indices) and len(set(random_indices))==len(random_indices)
        selection=dict(EmployeeNumber=int(employee_id),outer_fold=fold,lime_seed=lime_seed,
            n_full=len(z),n_valid=len(valid_indices),n_random=len(random_indices),random_seed=random_seed,
            original_in_both=True,random_invalid_rate=float((~valid[random_indices]).mean()),
            weight_sum_valid=float(weights[valid_indices].sum()),weight_sum_random=float(weights[random_indices].sum()),
            effective_n_valid=float(weights[valid_indices].sum()**2/np.square(weights[valid_indices]).sum()),
            effective_n_random=float(weights[random_indices].sum()**2/np.square(weights[random_indices]).sum()),
            random_indices_sha256=hashlib.sha256(random_indices.astype('<i8').tobytes()).hexdigest(),
            fitting_neighborhood_sha256=hashlib.sha256(inverse.tobytes()).hexdigest())
        selection['saved_fitting_neighborhood_sha256']=saved_hash
        selection['raw_byte_hash_matches_saved']=regenerated_hash==saved_hash
        replay_errors=[]
        probs={c:(generated['probability'] if c=='native' else models[c].predict_proba(frame)) for c in PRIMARY}
        seed_rows=[];seed_coef=np.full((3,3,30),np.nan);seed_intercept=np.full((3,3),np.nan)
        for j,model_name in enumerate(PRIMARY):
            probability=probs[model_name];p0=float(probability[0,1])
            sd_valid=weighted_score_sd(validation['p'][:,j],validation['weights'],validation['valid'])
            normalization_available=bool(np.isfinite(sd_valid) and sd_valid>=1e-6)
            for v,variant in enumerate(CONTROL_VARIANTS):
                if v<2:
                    rec=logs.loc[(lime_seed,model_name,variant)]
                    coef=coefficients[lime_seed,j,v]
                    local=float(rec.local_pred);intercept=local-float(coef.sum());training_r2=float(rec.training_r2)
                    fit_indices=np.arange(len(z)) if v==0 else valid_indices
                    if v==0 and model_name=='native':
                        replay_coef=generated['coef'];replay_local=generated['local_pred']
                    else:
                        replay_coef,_,_,replay_local=fit_subset(z,probability,distances,fit_indices,lime_seed)
                    replay_difference=float(np.max(np.abs(replay_coef-coef)))
                    assert replay_difference<1e-7 and abs(replay_local-local)<1e-7,(model_name,variant,replay_difference)
                    replay_errors.append(replay_difference)
                else:
                    coef,intercept,training_r2,local=fit_subset(z,probability,distances,random_indices,lime_seed)
                    fit_indices=random_indices
                assert abs(p0-float(logs.loc[(lime_seed,model_name,'lime_standard'),'model_probability']))<1e-7
                estimate=intercept+validation['z']@coef
                fa=weighted_fidelity(validation['p'][:,j],estimate,validation['weights'])
                fv=weighted_fidelity(validation['p'][:,j],estimate,validation['weights'],validation['valid'])
                error=abs(local-p0)
                if v<2:
                    for field,value in [('local_abs_error',error),('fidelity_mae_valid',fv['mae']),('fidelity_r2_valid',fv['r2'])]:
                        assert abs(value-float(rec[field]))<1e-7,(field,value,rec[field])
                agree,signed=agreement(shap_values[j],coef,5)
                row=dict(EmployeeNumber=int(employee_id),outer_fold=fold,pipeline_seed=CFG['seed'],
                    lime_seed=lime_seed,model=model_name,lime_variant=variant,n_fitting=len(fit_indices),
                    fitting_invalid_rate=float((~valid[fit_indices]).mean()),
                    weight_sum=float(weights[fit_indices].sum()),p_model=p0,local_pred=local,
                    local_abs_error=error,fidelity_r2_all=fa['r2'],fidelity_mae_all=fa['mae'],
                    fidelity_r2_valid=fv['r2'],fidelity_mae_valid=fv['mae'],
                    fidelity_rmse_valid=fv['rmse'],fidelity_n_valid=fv['n'],score_sd_valid=sd_valid,
                    normalized_point_error=error/sd_valid if normalization_available else np.nan,
                    normalized_mae_valid=fv['mae']/sd_valid if normalization_available else np.nan,
                    normalization_available=normalization_available,jaccard=agree,signed_overlap=signed)
                seed_rows.append(row);seed_coef[j,v]=coef;seed_intercept[j,v]=intercept
        selection['all_original_surrogate_coefficient_replay_max_error']=max(replay_errors)
        max_replay_error=max(max_replay_error,max(replay_errors))
        atomic_npz(checkpoint,coefficients=seed_coef,intercepts=seed_intercept,
            records_json=np.array(json.dumps(seed_rows,default=json_default)),
            selection_json=np.array(json.dumps(selection,default=json_default)),
            native_replay_error=np.array(replay_error),random_indices=random_indices)
        all_coef[lime_seed]=seed_coef;all_intercept[lime_seed]=seed_intercept
        rows.extend(seed_rows);selection_rows.append(selection)
    per_seed=pd.DataFrame(rows);selection=pd.DataFrame(selection_rows)
    assert len(per_seed)==180 and len(selection)==20
    employee=[]
    numeric=['n_fitting','fitting_invalid_rate','weight_sum','p_model','local_pred','local_abs_error',
             'fidelity_r2_all','fidelity_mae_all','fidelity_r2_valid','fidelity_mae_valid',
             'fidelity_rmse_valid','fidelity_n_valid','score_sd_valid','normalized_point_error',
             'normalized_mae_valid','jaccard','signed_overlap']
    for j,model_name in enumerate(PRIMARY):
        for v,variant in enumerate(CONTROL_VARIANTS):
            g=per_seed[(per_seed.model==model_name)&(per_seed.lime_variant==variant)]
            assert len(g)==20
            row=dict(EmployeeNumber=int(employee_id),outer_fold=fold,pipeline_seed=CFG['seed'],
                     model=model_name,lime_variant=variant,n_lime_seeds=20)
            row.update({field:safe_mean(g[field]) for field in numeric})
            ranking=[top_indices(all_coef[s,j,v],5) for s in range(20)]
            row['repeatability']=safe_mean([jaccard(ranking[a],ranking[b]) for a,b in itertools.combinations(range(20),2)])
            row['absolute_error_of_mean_surrogate']=abs(row['local_pred']-row['p_model'])
            employee.append(row)
    atomic_csv(folder/'lime_control_per_fitting_seed.csv',per_seed)
    atomic_csv(folder/'matched_sample_selection.csv',selection)
    atomic_csv(folder/'metrics_per_employee.csv',pd.DataFrame(employee))
    atomic_npz(folder/'coefficients.npz',coefficients=all_coef,intercepts=all_intercept,
        models=np.array(PRIMARY),variants=np.array(CONTROL_VARIANTS),seeds=np.arange(20),
        feature_names=np.array(FEATURES),shap_values=shap_values,EmployeeNumber=np.array(employee_id))
    atomic_json(folder/'complete.json',dict(EmployeeNumber=int(employee_id),outer_fold=fold,
        pipeline_seed=CFG['seed'],n_lime_seeds=20,models=PRIMARY,variants=CONTROL_VARIANTS,
        matched_n_verified=True,native_coefficient_replay_max_error=max_replay_error))

def run_saved_model_controls(source_dir,output_dir,folds=None,limit_cases=None):
    global RUN_DIR,OUTER_SPLITS
    source_dir=Path(source_dir);RUN_DIR=Path(output_dir);RUN_DIR.mkdir(parents=True,exist_ok=True)
    manifest=read_json(source_dir/'run_manifest.json')
    assert manifest['signature']['config']==CFG
    assert manifest['signature']['data_sha256']==DATA_SHA256
    assert read_json(source_dir/'summary/coverage.json')['main_result_complete']
    versions={p:version(p) for p in manifest['signature']['software']}
    assert versions==manifest['signature']['software'],'Compute controls in the original pinned environment'
    assert platform.python_version()==manifest['signature']['python'],'Use Python 3.13.16 for numerical replay'
    OUTER_SPLITS=list(StratifiedKFold(n_splits=10,shuffle=True,random_state=CFG['seed']).split(X,y))
    atomic_json(RUN_DIR/'control_manifest.json',dict(source_run_hash=manifest['run_hash'],
        pipeline_seed=CFG['seed'],control_revision='matched_lime_v1_20261012',
        classifiers_retrained=False,source_signature=manifest['signature']))
    done=0
    for fold in (list(range(10)) if folds is None else folds):
        tx,ty,vx,vy=outer_data(fold);refs=read_json(source_dir/f'fold_{fold:02d}'/'references.json')
        assert set(tx.index)==set(refs['train_ids']) and not set(tx.index)&set(vx.index)
        models={c:joblib.load(source_dir/f'fold_{fold:02d}'/'models'/c/'pipeline.joblib') for c in PRIMARY}
        context=TabularContext(tx)
        for employee_id in sorted(vx.index[vy==1]):
            control_one_employee(source_dir,fold,int(employee_id),context,models)
            done+=1
            if done%5==0 or done==1:print('CONTROL_PROGRESS',CFG['seed'],done,'/237',flush=True)
            if limit_cases is not None and done>=limit_cases:return
    completed=list(RUN_DIR.glob('fold_*/cases/*/complete.json'))
    ids=[read_json(p)['EmployeeNumber'] for p in completed]
    assert len(ids)==237 and len(set(ids))==237 and set(ids)==set(y.index[y==1])
    summary=RUN_DIR/'summary';summary.mkdir(exist_ok=True)
    for filename in ['metrics_per_employee.csv','lime_control_per_fitting_seed.csv','matched_sample_selection.csv']:
        atomic_csv(summary/filename,pd.concat([pd.read_csv(p.parent/filename) for p in sorted(completed)],ignore_index=True))
    atomic_json(summary/'coverage.json',dict(status='complete_control',pipeline_seed=CFG['seed'],
        n_positive_expected=237,n_positive_audited=237,n_lime_seeds=20,n_models=3,n_variants=3,
        matched_sample_count_complete=True,classifiers_retrained=False))
    print('CONTROL_COMPLETE',CFG['seed'],RUN_DIR,flush=True)
