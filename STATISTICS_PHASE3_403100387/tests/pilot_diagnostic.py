"""Forensic comparison with the historical pilot, never used to estimate effects."""
from phase3.response import features,fit
from phase3.common import ess,save
import numpy as np


def compare(d,out):
    a = d[d.adult]
    model = features(a)
    w = a.w.to_numpy()
    p = fit(model.x1,model.ok,w)[0]
    w1 = (w/p)[model.ok]
    no_unknown = np.delete(model.x2,model.names2.index('job_unknown'),axis=1)
    q = fit(no_unknown,model.sleep,w1)[0]
    save(out/'pilot_forensics.json',dict(
        purpose='diagnostic reconstruction only; omitted job_unknown in p2 for pilot discrepancy investigation. No effect calculations.',
        pilot_p2_range=[.78423,.99556],reconstruction_p2_range=[min(q),max(q)],
        reconstruction_max_factor=max((1/p[model.ok]/q)[model.sleep]),
        reconstruction_kish=ess((w1/q)[model.sleep]),
        model_used_for_analysis='frozen.json with job_unknown in BOTH stages; pilot code unavailable for definitive attribution'))
