import pandas as pd
from .common import ROOT, require

# page references in the matching Persian candidate. Independent evidence is
# keyed by the check column in independent.csv.
MAP = [
 ('survey','estimates unweighted_descriptive','main','1–3','MEC/','Complete-case domain'),
 ('resampling','srs srs_draws','srs','8','SRS/','Teaching population only'),
 ('survey','estimates','main','2','MEC/pA/','KG with design variance and df'),
 ('survey','estimates joint_covariance tests','main','3','full joint covariance','Marginal intervals'),
 ('survey','tests','main','3','tests/','Two tests, Holm, two-sided'),
 ('survey','tests pairwise','groups','3,7','tests/Holm','Interpretation requires report review'),
 ('resampling response','bootstrap bootstrap_covariance psu_draws ipw_sensitivity','bootstrap','4–5,9','Rao-Wu/','15 df; IPW ranges diagnostic only'),
 ('survey','groups omnibus','diagnostics','6–7','classical/','Classical and Welch for teaching'),
 ('survey','estimates tests','effects','3','MEC/std','No clinical threshold'),
 ('survey response','estimates balance ipw_sensitivity sensitivity fixed_sample_bounds','balance','2,9–10','Newton/','Official MEC valid for domain; IPW support REVIEW'),
 ('survey','estimates tests','main','3','tests/','Disjoint groups, dependent estimators'),
 ('survey','omnibus groups group_covariance pairwise','groups','6–7','pairwise/','Secondary Holm family')
]


def matrix(out,reviewed=False):
    df = pd.read_csv(ROOT/'config/ACCEPTANCE_MATRIX.csv')
    audit = pd.read_csv(out/'independent.csv')
    require(len(df)==12 and audit.status.eq('PASS').all(),'Independent checks incomplete')
    for i,(code,tables,figure,pages,prefix,limits) in enumerate(MAP):
        names = [name+'.csv' for name in tables.split()]
        chart = 'figures/'+figure+'.png'
        require(all((out/n).stat().st_size>0 for n in names+[chart]),'Missing evidence')
        require(audit.check.str.startswith(prefix).any(),'Missing independent comparison')
        df.loc[i,'Code'] = ' | '.join('src/phase3/'+k+'.py' for k in code.split())
        df.loc[i,'Tests'] = 'tests/test_methods.py | tests/reference.py | independent.csv: '+prefix
        df.loc[i,'Numeric'] = ' | '.join(names)
        df.loc[i,'Figure'] = chart
        df.loc[i,'Report'] = 'reports/phase3.pdf pp. '+pages
        df.loc[i,'Limit'] = limits
        df.loc[i,'Computation'] = 'PASS'
        df.loc[i,'Current_status'] = 'PASS' if reviewed else 'REPORT_REVIEW_PENDING'
    df.to_csv(out/'acceptance.csv',index=False)
