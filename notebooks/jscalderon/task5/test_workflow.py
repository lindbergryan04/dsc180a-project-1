"""Scientific integrity checks: cohort isolation, interval scoring, and saved metrics."""
import unittest
import numpy as np
import pandas as pd
from data_pipeline import load_cohorts,JOEY,GENERATED,TARGETS
from ensemble import conformal_quantile,metrics,x_values

class WorkflowChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=load_cohorts()
    def test_partition_inheritance_and_disjoint_inputs(self):
        a=self.c['task5'].set_index('input_hash');b=self.c['task6'].set_index('input_hash')
        self.assertTrue(a['split'].eq(b.loc[a.index,'split']).all())
        self.assertTrue(b.index.is_unique)
        for cohort in ['varied_test','intermediate_profile','second_profile','second_varied','wide','wide_qs']:
            self.assertFalse(set(b.index)&set(self.c[cohort].input_hash),cohort)
    def test_intermediate_radius_tests_are_external(self):
        self.assertFalse(set(self.c['task6'].RMIN_LOC)&set(self.c['varied_test'].RMIN_LOC))
        self.assertTrue(self.c['varied_test'].groupby('RMIN_LOC').size().ge(20).all())
    def test_conformal_small_sample_and_outside_interval_penalty(self):
        with self.assertRaises(ValueError):conformal_quantile(np.array([[1.],[2.]]))
        # A miss of 2 below [3,5] costs width 2 plus 20*2 = 42 for a 90% interval.
        f=pd.DataFrame({'model':['test'],'target':['Q_i'],'truth':[1.], 'prediction':[4.], 'lower':[3.], 'upper':[5.]})
        m=metrics(f).iloc[0];self.assertEqual(m.interval_score90,42.);self.assertEqual(m.coverage90,0.)
    def test_metrics_recomputed_from_saved_forecasts(self):
        for task in ['task5','task7']:
            path=GENERATED/f'{task}_predictions.csv.gz'
            if not path.exists():continue
            f=pd.read_csv(path);got=metrics(f,('cohort','model','target')).set_index(['cohort','model','target']).sort_index()
            expected=pd.read_csv(JOEY/task/'results/metrics.csv').set_index(['cohort','model','target']).sort_index()
            self.assertTrue(np.allclose(got.to_numpy(),expected[got.columns].to_numpy(),rtol=1e-10,atol=1e-10))
    def test_target_quality_retains_signed_particle_flux(self):
        f=self.c['task6'];self.assertTrue((f[['Q_i','Q_e']]>=0).all().all());self.assertTrue(f.Gamma_e.lt(0).any())
    def test_task6_forecasts_reproduce_all_learning_curve_metrics(self):
        p=GENERATED/'task6_predictions.csv.gz'
        if not p.exists():self.skipTest('Regenerate large forecast table to verify Task 6')
        got=metrics(pd.read_csv(p),('run','cohort','model','target')).set_index(['run','cohort','model','target']).sort_index()
        want=pd.read_csv(JOEY/'task6/results/learning_curves.csv').set_index(['run','cohort','model','target']).sort_index()
        self.assertEqual(len(got),len(want))
        self.assertTrue(np.allclose(got.to_numpy(),want[got.columns].to_numpy(),rtol=1e-10,atol=1e-10))
    def test_scalers_are_fitted_to_training_cases_only(self):
        import joblib
        p=GENERATED/'task5/final/model.joblib'
        if not p.exists():self.skipTest('Regenerate checkpoint to inspect fitted scalers')
        obj=joblib.load(p);train=self.c['task5'].loc[self.c['task5']['split'].eq('train')]
        x=x_values(train,obj['features'])
        for member in obj['members']:
            self.assertTrue(np.allclose(member['xs'].mean_,x.mean(axis=0)))
            self.assertTrue(np.allclose(member['ys'].scaler.mean_,member['ys'].forward(train[TARGETS].to_numpy()).mean(axis=0)))

if __name__=='__main__':unittest.main()
