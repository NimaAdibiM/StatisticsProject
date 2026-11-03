"""Optional independent live CDC hash recheck. Never overwrites XPTs or archived evidence.

Network is not required for preparation. A failed live fetch is reported as NOT_RUN,
never as proof of a mismatch. Exit nonzero for mismatches AND unexecuted fetches.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

root=Path(__file__).resolve().parents[1]
files=['DEMO_L','SLQ_L','DPQ_L','OCQ_L','BMX_L']
def check(name):
    url=f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{name}.xpt'
    r=dict(file=name,url=url,utc=datetime.now(timezone.utc).isoformat())
    try:
        local=(root/'data/raw'/f'{name}.xpt').read_bytes()
        with urlopen(url,timeout=60) as response:
            digest=hashlib.sha256();size=0;header=b''
            while True:
                block=response.read(1024*1024)
                if not block:break
                if not header:header=block[:80]
                digest.update(block);size+=len(block)
            r.update(final_url=response.url,http_status=response.status,bytes=size)
        r.update(official_sha256=digest.hexdigest(),local_sha256=hashlib.sha256(local).hexdigest(),
                 header_ok=header.startswith(b'HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!'))
        r['status']='PASS' if r['header_ok'] and r['official_sha256']==r['local_sha256'] else 'FAIL'
    except Exception as exc:r.update(status='NOT_RUN',error=repr(exc))
    return r
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=5) as pool:results=list(pool.map(check,files))
    destination=root/'reports/phase1/source_checks';destination.mkdir(parents=True,exist_ok=True)
    p=destination/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.json')
    p.write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8');print(json.dumps(results,indent=2));print(p)
    sys.exit(0 if all(r['status']=='PASS' for r in results) else 1)
