"""Summarize archived SHAP domain masks, without refitting classifiers."""
import argparse
import csv
from io import BytesIO, TextIOWrapper
from zipfile import ZipFile

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive')
parser.add_argument('output')
args = parser.parse_args()

def reader(archive, name):
    return csv.DictReader(TextIOWrapper(archive.open(name), encoding='utf-8'))

records = []
with ZipFile(args.archive) as archive:
    saved_rankings = (n for n in archive.namelist() if '/per_seed/' in n and '/cases/' in n and n.endswith('/coefficients.npz'))
    for name in saved_rankings:
        parts = name.split('/')
        pipeline_seed, fold, employee = int(parts[-5][5:]), int(parts[-4][5:]), int(parts[-2])
        folder = name.rsplit('/', 1)[0]
        with np.load(BytesIO(archive.read(name))) as saved:
            feature_names = saved['feature_names'].tolist()
        assert len(feature_names) == 30
        ranked = [row for row in reader(archive, folder+'/metrics.csv') if row['lime_variant'] == 'lime_standard']
        rng_rankings = []
        for repeat in range(20):
            seed = int(np.random.SeedSequence([pipeline_seed, fold, employee, repeat, 301]).generate_state(1)[0])
            rng_rankings.append(np.random.default_rng(seed).permutation(len(feature_names)))
        random_masks = {k: [','.join(feature_names[i] for i in sorted(perm[:k])) for perm in rng_rankings]
                        for k in {int(row['shap_non_neutral_n']) for row in ranked}}
        wanted = set().union(*random_masks.values())
        counts = {(row['model'], row['mask']): (int(row['valid_n']), int(row['donor_n']))
                  for row in reader(archive, folder+'/donor_mask_audit.csv') if row['mask'] in wanted}
        for row in ranked:
            model, k = row['model'], int(row['k'])
            eligible = int(row['shap_non_neutral_n'])
            pass_n = int(row['shap_donor_valid_n'])
            assert abs((1 - float(row['shap_donor_invalid_rate'])) * 100 - pass_n) < 1e-8
            random = [counts[model, mask] for mask in random_masks[eligible]]
            assert len(random) == 20 and all(tot == 100 for _, tot in random)
            records.append(dict(seed=pipeline_seed, fold=fold, EmployeeNumber=employee, model=model, k=k,
                                n_ranked=100, ranked_pass=pass_n, n_random=sum(y for x, y in random),
                                random_pass=sum(x for x, y in random)))
audit = pd.DataFrame(records).sort_values(['seed','fold','EmployeeNumber','model','k'])
assert len(audit) == 5 * 237 * 3 * 3
assert not audit.duplicated(['seed','EmployeeNumber','model','k']).any()
audit.to_csv(args.output, index=False)
print(audit.groupby(['model','k'])[['n_ranked','ranked_pass','n_random','random_pass']].sum().to_string())
print(audit[audit.k==5].groupby('model')[['ranked_pass','random_pass']].agg(['min','max']).to_string())
