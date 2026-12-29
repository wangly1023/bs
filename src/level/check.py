"""Verify locked model files and recompute metrics from saved validation outputs."""
from pathlib import Path
import json,hashlib,numpy as np,pandas as pd
from evaluate import make_tables
base=Path(__file__).parent
locked=json.loads((base/'results/protocol_lock.json').read_text(encoding='utf8'))
for item,ref in {**locked['artifacts'],**locked['scripts']}.items():
    assert hashlib.sha256((base/item).read_bytes()).hexdigest()==ref,item
df=pd.read_csv(base/'results/validation.csv',dtype={'location':str},float_precision='round_trip')
assert len(df)==7280 and len(df.target_date.unique())==52 and df.location.nunique()==10
assert (df.groupby(['location','target_date']).actual.nunique()==1).all()
assert df.target_date.min()=='2024-07-06' and df.target_date.max()=='2025-06-28'
tables=make_tables(df)
for key,v in tables.items():
    saved=pd.read_csv(base/'results'/(key+'.csv'),dtype={'location':str},float_precision='round_trip')
    pd.testing.assert_frame_equal(v,saved,check_dtype=False,rtol=1e-8,atol=1e-8)
print(tables['summary'].round(4).to_string(index=False))
print(tables['paired'].round(4).to_string(index=False))
print('Checkpoints and all validation tables verified.')
