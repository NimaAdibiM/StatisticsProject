from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from stage1.validate_input import rebuild, load_data, load_contract, require

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT/'config/frozen.json'
CFG = json.loads(SPEC.read_text(encoding='utf8'))
MASTER = Path('processed/local_20261103T142809_850028Z/nhanes_prepared_all.csv.gz')


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=lambda x: x.item())+'\n', encoding='utf8')


def table(folder, name, rows):
    x = pd.DataFrame(rows)
    x.to_csv(folder/(name+'.csv'), index=False, lineterminator='\n')
    return x


def dataset(master):
    source, _ = load_data(master, load_contract()[0])
    data = pd.DataFrame(rebuild(source))
    for k in ['RIAGENDR','RIDAGEYR','RIDRETH3','DMDHHSIZ','OCD150','DMDBORN4']:
        data[k] = source[k]
    data = data.loc[data.design].reset_index(drop=True)
    data['phq'] = data.adult & data.phq_valid
    data['A'] = data.Y.ge(10).where(data.phq_valid).astype(float)
    data['B'] = data.M >= 1
    data['C'] = data.D >= 1
    data['group'] = data.B.astype(int) + data.C.astype(int)*2
    return data


def ess(w):
    return w.sum()**2 / (w @ w)
