import os
import unittest
from pathlib import Path
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from phase3.common import dataset
from phase3.survey import Design,mean,spread,corr,holm,wald,t_ci,kg
from phase3.resampling import multiplier,point,interval,srs_values
from phase3.response import fit,features,balance
from tests.reference import kg_f,ridge_predict


class SurveyExamples(unittest.TestCase):
    def setUp(self):
        self.w = np.ones(4)
        self.m = np.array([1,1,1,0],bool)
        self.d = Design([1,1,2,2],[1,2,1,2],self.w)

    def test_domain_zero_psu(self):
        x = mean([1,3,5,np.nan],self.w,self.m)
        self.assertEqual(x.value,3)
        np.testing.assert_allclose(x.u,[-2/3,0,2/3,0])
        self.assertAlmostEqual(self.d.covariance(x.u)[0,0],8/9)
        self.assertEqual(self.d.coverage(self.m)['df'],1)

    def test_covariance_and_contrast(self):
        x = mean([1,3,5,np.nan],self.w,self.m)
        y = mean([2,4,0,np.nan],self.w,self.m)
        # PSU differences are (-2/3,2/3) and (-2/3,-2/3).
        V = self.d.covariance(np.c_[x.u,y.u])
        np.testing.assert_allclose(V,[[8/9,0],[0,8/9]],atol=1e-14)
        z = mean([0,2,7,np.nan],self.w,self.m)
        v = self.d.covariance(np.c_[x.u,z.u])
        self.assertAlmostEqual(v[0,1],4/3)
        self.assertAlmostEqual(self.d.covariance((x-z).u)[0,0],v[0,0]+v[1,1]-2*v[1,0])

    def test_bad_weight(self):
        for v in [-1,np.nan,0]:
            with self.assertRaises(ValueError):
                Design([1,1],[1,2],[1,v])

    def test_singleton(self):
        with self.assertRaises(ValueError):
            Design([1,1,2],[1,2,1],np.ones(3))

    def test_empty_and_zero(self):
        for w,m in [(self.w,~np.ones(4,bool)),(0*self.w,self.m)]:
            with self.assertRaises(ValueError):
                mean(np.arange(4),w,m)

    def test_scale_equal(self):
        a = mean([1,4,7,9],self.w,self.m)
        b = mean([1,4,7,9],27*self.w,self.m)
        self.assertAlmostEqual(a.value,4)
        np.testing.assert_allclose(a.u,b.u)

    def test_singular(self):
        with self.assertRaises(ValueError):
            wald(np.ones(4),np.ones((4,4)),15)
        self.assertAlmostEqual(wald(np.array([1,2,3,4]),np.eye(4),15)[0],5/3)

    def test_t_sign_df(self):
        np.testing.assert_allclose(t_ci(-5,1,2),[-9.30265273,-.69734727])
        for se,df in [(0,2),(1,0)]:
            with self.assertRaises(ValueError):
                t_ci(0,se,df)

    def test_holm_ties(self):
        np.testing.assert_allclose(holm([.03,.01,.01,.8]),[.06,.04,.04,.8])
        np.testing.assert_allclose(holm([.7,.9]),[1,1])
        np.testing.assert_allclose(holm([.02,.03]),[.04,.04])

    def test_kg_reference_cap_after_df(self):
        for p in [.01,.23,.99]:
            for deff in [.4,.95,1.3,5]:
                var = deff*p*(1-p)/500
                r = kg(p,var,500,15,round(p*500))
                np.testing.assert_allclose([r['lo'],r['hi']],kg_f(p,np.sqrt(var),500,15))
                if deff==.4:
                    self.assertEqual(r['n_eff_df'],500)
                if deff==.95:
                    self.assertLess(r['n_eff_df'],500)
                    self.assertEqual(r['n_eff'],500)

    def test_kg_boundaries(self):
        for p,v in [(0,.1),(1,.1),(.4,0),(.3,np.nan)]:
            with self.assertRaises(ValueError):
                kg(p,v,40,15,3)
        self.assertEqual(kg(.3,.002,24,12,8)['nchs'],'SUPPRESS')
        self.assertEqual(kg(.3,.0001,200,7,60)['nchs'],'REVIEW')

    def test_zero_correlation_variance(self):
        m = np.ones(4,bool)
        self.assertAlmostEqual(corr(np.array([-1,1,-1,1]),np.array([2,2,4,4]),self.w,m).value,0)
        with self.assertRaises(ValueError):
            corr(np.ones(4),np.arange(4),self.w,m)

    def test_dependent_correlations_and_R2(self):
        x = np.array([0.,1.,3.,5.])
        y = np.array([2.,5.,4.,8.])
        z = np.array([1.,2.,3.,1.])
        w = np.array([2.,1.,3.,1.])
        m = np.ones(4,bool)
        a,b = corr(x,y,w,m),corr(z,y,w,m)
        def r2(v):
            X = np.c_[self.w,v]
            coef = np.linalg.lstsq(X*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0]
            return 1-sum(w*(y-X@coef)**2)/sum(w*(y-np.average(y,weights=w))**2)
        self.assertAlmostEqual((a.square()-b.square()).value,r2(x)-r2(z))
        eps = 1e-6
        def gap(t):
            v = w*(1+t*np.array([1,-1,0,0]))
            return corr(x,y,v,m).value-corr(z,y,v,m).value
        self.assertAlmostEqual((gap(eps)-gap(-eps))/(2*eps),(a-b).u[0]-(a-b).u[1])

    def test_sd_uncertainty(self):
        x = np.array([1.,3.,7.,9.])
        mask = np.ones(4,bool)
        def score(w):
            return mean(x,w,mask).ratio(spread(x,w,mask))
        v = score(self.w)
        self.assertAlmostEqual(v.value,x.mean()/x.std())
        w = self.w.copy()
        w[0] += 1e-6
        self.assertAlmostEqual((score(w).value-v.value)/1e-6,v.u[0],places=5)


class ResamplingExamples(unittest.TestCase):
    def test_cluster_shared(self):
        idx = np.array([0,0,1,1,2,3,3])
        np.testing.assert_array_equal(multiplier(np.array([1,0]),idx),[0,0,2,2,2,0,0])

    def test_empty_group(self):
        y = np.arange(4.)
        v = srs_values(y,y>2,y<0,y>1)
        self.assertTrue(np.isnan(v[2]))
        self.assertEqual(v[3],2)
        with self.assertRaisesRegex(ValueError,'Empty group'):
            point((y,y>2,y,y,y<0,y>1),np.ones(4))

    def test_variance_zero(self):
        with self.assertRaises(ValueError):
            point((np.ones(4),)*6,np.ones(4))

    def test_insufficient_or_invalid(self):
        for z in [[1],[1,1],[1,2,np.nan]]:
            self.assertEqual(interval(z,1,15)['status'],'WITHHELD')
        self.assertTrue(interval([1,2,np.nan],2,15)['escalate'])
        self.assertEqual(interval([0,1,2],1,15)['boot_se'],1)

    def test_recomputed_sd(self):
        y = np.arange(8.)
        a = (y,y>=6,y%3,y%4,y%3>=1,y%4>=1)
        for w in [np.ones(8),np.array([0,0,2,2,2,2,0,0])]:
            r = point(a,w)
            self.assertAlmostEqual(r['stdM'],r['dM']/np.std(y[w>0]))
            self.assertAlmostEqual(r['dr'],r['rM']-r['rD'])


class ResponseExamples(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(8.)[:,None]/4
        self.y = np.array([0,1,1,0,1,1,0,1])
        self.w = np.ones(8)

    def test_forced_nonconvergence(self):
        with self.assertRaises(ConvergenceWarning):
            fit(self.x,self.y,self.w,max_iter=1)
        with self.assertRaises(ValueError):
            fit(self.x,self.y,self.y)

    def test_refit_zero_weight_and_perturb(self):
        p = fit(self.x,self.y,self.w)[0]
        self.w[2:4] = 0
        q = fit(self.x,self.y,self.w)[0]
        self.assertGreater(max(abs(p-q)),.001)
        np.testing.assert_allclose(q,ridge_predict(np.c_[np.ones(8),self.x],self.y,self.w),atol=1e-6)
        k = self.w>0
        np.testing.assert_allclose(q[k],fit(self.x[k],self.y[k],self.w[k]*15)[0])

    def test_support_balance(self):
        use = self.y>0
        rows = balance(1,dict(lost=~use,constant=self.w),use,self.w,self.w[use])
        self.assertTrue(rows[0]['lost_category'] and rows[1]['constant'])
        self.assertTrue(np.isnan(rows[1]['smd_after']))

    def test_real_missingness(self):
        d = dataset(Path(os.environ['PHASE3_TEST_INPUT']))
        adults = d[d.adult]
        model = features(adults)
        self.assertEqual(len(d),8860)
        self.assertEqual((model.ok.sum(),model.sleep.sum()),(5455,5340))
        self.assertEqual((~adults.phq & adults.clock_valid).sum(),854)
        self.assertEqual((~adults.clock_valid & adults.phq).sum(),115)
        self.assertEqual((adults.main & adults.antipodal).sum(),2)
        self.assertEqual(adults.employed.sum(),2971)
        self.assertNotIn('Y_over5',model.names1)
        self.assertTrue((model.x1[~adults.clock_valid,-3:]==0).all())
        self.assertEqual(model.x2[:,4].sum(),1)
        self.assertEqual(model.x2[model.sleep,4].sum(),0)
