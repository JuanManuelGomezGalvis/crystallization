"""Recompute the paired 2,000 vs 4,000 Group 3 results and compare PBM reconstructions."""
from pathlib import Path
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from train_mivm_mirror import PARAMS, SERIES, read_bounds, BOUNDS
from study_mivm_dataset_size import read_splits, SPLITS, test_kinetics_digest, REFERENCE
from run_mivm_pilot import get_experiments
from validate_mivm_search import run_case

SEEDS = (2027, 2028, 2029)
SIZES = (2000, 4000)
WIDTH = np.ptp(read_bounds(BOUNDS), axis=1)
METRICS = ['test_range_mae_pct', 'test_group_mean_range_mae_pct',
           'validation_range_mae_pct', 'test_median_range_mae_pct',
           'holdout_joint_mape_pct','refit_d43_mape_pct','refit_span_mape_pct',
           'refit_joint_mape_pct','refit_theta_std_range_pct']


def check(cond, key):
    if not cond:
        raise ValueError(f'Check failed: {key}')


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def mean_metrics(df):
    return {'d43_mape_pct': df.d43_error_pct.abs().mean(),
            'span_mape_pct': df.span_error_pct.abs().mean(),
            'joint_mape_pct': (df.d43_error_pct.abs().mean()+df.span_error_pct.abs().mean())/2}


def verify_test(folder, size, seed, row, split, reference):
    f = read(folder/'holdout/test_predictions.csv').sort_values(['set_id','case'])
    check(len(f)==1800 and not f.duplicated(['set_id','case']).any(), 'test rows')
    check(set(f.case) == set(SERIES), 'test cases')
    check(set(f.set_id) == set(split.index[split.eq('test')]), 'same test IDs')
    check((f.groupby('set_id')[PARAMS].nunique().values==1).all(), 'test groups')
    check(test_kinetics_digest(f,split)==reference['test_kinetics_sha256'],'V6 test targets')
    signed = 100*(f[['pred_'+p for p in PARAMS]].to_numpy()-f[PARAMS].to_numpy())/WIDTH
    means = np.mean(np.abs(signed),axis=0)
    np.testing.assert_allclose(means.mean(),row['test_range_mae_pct'],atol=1e-8)
    np.testing.assert_allclose(means,read(folder/'holdout/test_metrics.csv').range_mae_pct,atol=1e-8)
    arr = signed.reshape(-1,len(SERIES),len(PARAMS))
    pooled = abs(arr.mean(axis=1)).mean(axis=1)
    np.testing.assert_allclose(pooled.mean(),row['test_group_mean_range_mae_pct'],atol=1e-8)
    return (pd.DataFrame({'sets':size,'seed':seed,'set_id':f.set_id.unique(),
                          'mae_pct':abs(arr).mean(axis=(1,2)), 'mae_pooled_pct':pooled}),
            pd.DataFrame({'sets':size,'seed':seed,'param':PARAMS,'mae_pct':means}))


def diagnostic(args):
    size, seed, recipe, case, theta, raw, tol = args
    r = run_case((recipe, dict(zip(PARAMS, theta)), raw, tol))
    check(not r['failure'], (size,seed,recipe,case,r['failure']))
    return dict(sets=size,seed=seed,**r)


def prepare(folder,size,seed,ex):
    f=read(folder/'refit/experimental_predictions.csv').set_index('case').loc[list(SERIES)]
    check(len(f)==6 and f.index.is_unique,'complete experimental series')
    a=f[PARAMS].to_numpy()
    theta = a.mean(axis=0)
    base=read(folder/'refit/pbm_validation.csv').set_index('case').loc[list(SERIES)]
    np.testing.assert_allclose(base[PARAMS].values,np.tile(theta,(6,1)),rtol=1e-13)
    for i,case in enumerate(SERIES):
        for method, v, tol in [('individual',a[i],1e-8),
                               ('omit_one',np.delete(a,i,axis=0).mean(axis=0),1e-8),
                               ('mean_strict',theta,1e-9)]:
            yield size, seed, method, case, v, ex[case], tol


def summarize_cases(pbm, ex):
    """Average absolute errors by run, rather than taking the error of averaged predictions."""
    data = pbm.loc[pbm.candidate.isin(['individual', 'mean', 'omit_one'])].copy()
    check(not data.duplicated(['sets', 'case', 'candidate', 'seed']).any(), 'duplicate PBM cases')
    data['diam_ape_pct'] = data.d43_error_pct.abs()
    data['span_ape_pct'] = data.span_error_pct.abs()
    data['joint_ape_pct'] = (data.diam_ape_pct + data.span_ape_pct) / 2
    groups = data.groupby(['case', 'sets', 'candidate'])
    check((groups.size() == len(SEEDS)).all(), 'incomplete PBM cases')
    fields = ['d43_exp_um', 'd43_um', 'span_exp', 'span_para_2022',
              'diam_ape_pct', 'span_ape_pct', 'joint_ape_pct']
    table = groups[fields].mean()
    table['feed_mol_L'] = table.index.get_level_values('case').map(
        {k: float(v[8]) for k, v in ex.items()})
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    if args.workers < 1:
        p.error('Choose at least one worker')
    args.out.mkdir(exist_ok=False,parents=True)
    out=args.out
    rows,groups,params,physical,extra_tasks=[],[],[],[],[]
    ex=get_experiments()
    ref=json.loads(REFERENCE.read_text())
    split=read_splits(SPLITS)
    configs=[]
    for seed in SEEDS:
        parent=args.runs/f'seed_{seed}'
        if not parent.is_dir():
            parent=args.runs
        config=json.loads((parent/'run_config.json').read_text())
        check(seed in config['seeds'] and config['sizes']==list(SIZES), 'run design')
        check(config['original_archive_hash_match'] and config['archived_test_kinetics_checked'], 'baseline')
        check(config['hyperparameters']==ref['selected_hyperparameters'], 'V6 architecture')
        configs.append({k:v for k,v in config.items() if k!='seeds'})
        for size in SIZES:
            folder=parent/f'sets_{size}_seed_{seed}'
            row=json.loads((folder/'summary.json').read_text())
            check(row['sets']==size and row['seed']==seed and row['train_sets']==size-600 and
                  row['validation_sets']==row['test_sets']==300, 'partition size')
            hist=read(folder/'history.csv')
            check(row['best_epoch']==1+int(np.argmin(hist.val_loss)), 'early stopping')
            check(len(read(folder/'refit/history.csv'))==row['best_epoch'],'refit epochs')
            rows.append(row)
            g, pm=verify_test(folder,size,seed,row,split,ref)
            groups.append(g)
            params.append(pm)
            for stage in ['refit','holdout']:
                pb=read(folder/stage/'pbm_validation.csv')
                check(len(pb)==6 and pb.failure.isna().all(),'PBM')
                for k,v in mean_metrics(pb).items():
                    np.testing.assert_allclose(row[stage+'_'+k],v,atol=1e-9)
                if stage=='refit':
                    physical.append(pb.assign(sets=size,seed=seed,candidate='mean'))
            extra_tasks.extend(prepare(folder,size,seed,ex))
    check(all(c==configs[0] for c in configs),'only the training seed changed')
    scores=pd.DataFrame(rows).sort_values(['sets','seed'])
    scores.to_csv(out/'metrics_by_seed.csv',index=False)
    print(scores[['sets','seed','best_epoch']+METRICS].round(5).to_string(index=False),flush=True)
    grouped=[]
    for name in METRICS:
        tab=scores.pivot(index='seed',columns='sets',values=name)
        delta=tab[4000]-tab[2000]
        grouped.append(dict(metric=name,mean_2000=tab[2000].mean(),sd_2000=tab[2000].std(),
                            mean_4000=tab[4000].mean(),sd_4000=tab[4000].std(),
                            delta_pp=delta.mean(),sd_delta_pp=delta.std(),decreases=(delta<0).sum()))
    result=pd.DataFrame(grouped)
    print(result.round(5).to_string(index=False),flush=True)
    result.to_csv(out/'paired_metrics.csv',index=False)
    par=pd.concat(params,ignore_index=True)
    par.to_csv(out/'parameter_mae_by_seed.csv',index=False)
    p=par.pivot_table(index='param',columns='sets',values='mae_pct').loc[PARAMS].copy()
    p['delta_pp']=p[4000]-p[2000]
    p.to_csv(out/'parameter_mae.csv')
    g=pd.concat(groups,ignore_index=True)
    g.to_csv(out/'group_errors.csv',index=False)
    # Condition on these six fitted networks. Reuse the same 300 test IDs in each pair.
    draws=np.random.default_rng(9071).integers(0,300,size=(10000,300))
    boots=[]
    for key in ['mae_pct','mae_pooled_pct']:
        t=g.pivot_table(index='set_id',columns='sets',values=key)
        d=(t[4000]-t[2000]).to_numpy()
        low,hi=np.percentile(d[draws].mean(axis=1),[2.5,97.5])
        boots.append(dict(metric=key,delta_pp=d.mean(),q025_pp=low,q975_pp=hi,n_decrease=int((d<0).sum())))
    pd.DataFrame(boots).to_csv(out/'bootstrap_test_groups.csv',index=False)
    print(boots,flush=True)
    print(p,flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        replay=pd.DataFrame(pool.map(diagnostic,extra_tasks))
    pbm=pd.concat(physical+[replay],ignore_index=True)
    pbm.to_csv(out/'pbm_diagnostics.csv',index=False)
    pair=pbm.set_index(['sets','seed','case','candidate'])[['d43_um','span_para_2022']]
    drift=100*abs(pair.xs('mean_strict',level='candidate')/pair.xs('mean',level='candidate')-1)
    check(float(drift.to_numpy().max())<.1,'strict replay')
    print('strict replay max change (%)',drift.max(),flush=True)
    drift.to_csv(out/'solver_sensitivity_pct.csv')
    keys=['sets','seed','candidate']
    stats=pd.DataFrame([dict(zip(keys,key),**mean_metrics(f)) for key,f in pbm.groupby(keys)])
    stats.to_csv(out/'pbm_by_seed.csv',index=False)
    methods=stats.groupby(['candidate','sets'])[['d43_mape_pct','span_mape_pct','joint_mape_pct']].agg(['mean','std'])
    methods.to_csv(out/'pbm_by_method.csv')
    print(methods.to_string(),flush=True)
    cases = summarize_cases(pbm, ex)
    cases.to_csv(out/'reconstruction_by_case.csv')
    table = cases.xs('mean', level='candidate')
    table.to_csv(out/'per_concentration.csv')
    print(table.round(3).to_string(),flush=True)


if __name__=='__main__':
    main()
