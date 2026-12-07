"""Numerical and data-boundary checks for the from-scratch model."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from price_model.linear import gradient_descent, loss_and_gradient, normal_equation, regression_metrics
from price_model.preprocessing import CATEGORIES, Preprocessor, clean_data, split_indices
from price_model.predictor import load_predictor

ROOT = Path(__file__).resolve().parents[1]


def sample_frame():
    return pd.DataFrame({
        'name':['A','B','C','D'], 'year':[2010,2012,2014,2016],
        'km_driven':[30000,50000,70000,90000], 'selling_price':[150000,200000,300000,400000],
        'fuel':['Petrol','Diesel','Petrol','Diesel'], 'seller_type':['Individual']*4,
        'transmission':['Manual']*4,'owner':['First Owner']*4,
    })


class NumericalTests(unittest.TestCase):
    def test_analytic_gradient_matches_finite_difference(self):
        rng=np.random.default_rng(14)
        X=np.c_[np.ones(15),rng.normal(size=(15,3))]
        y=rng.normal(size=15);theta=rng.normal(size=4)
        _,gradient=loss_and_gradient(X,y,theta)
        eps=1e-6
        numerical=np.zeros(4)
        for j in range(4):
            plus=theta.copy();minus=theta.copy();plus[j]+=eps;minus[j]-=eps
            numerical[j]=(loss_and_gradient(X,y,plus)[0]-loss_and_gradient(X,y,minus)[0])/(2*eps)
        np.testing.assert_allclose(gradient,numerical,rtol=1e-7,atol=1e-7)

    def test_two_methods_recover_known_line(self):
        X=np.c_[np.ones(101),np.linspace(-2,2,101)]
        y=2+3*X[:,1]
        normal=normal_equation(X,y);gd,info=gradient_descent(X,y)
        np.testing.assert_allclose(normal,[2,3],atol=1e-10)
        np.testing.assert_allclose(gd,[2,3],atol=1e-8)
        self.assertTrue(info['converged'])
        losses=[h['half_mse'] for h in info['history']]
        self.assertTrue(np.all(np.diff(losses)<=1e-12))

    def test_rank_deficient_predictions_match_sklearn(self):
        x=np.arange(30,dtype=float)/30
        X=np.c_[np.ones(30),x,2*x,np.zeros(30)]
        y=1+4*x+np.sin(x)
        ours=X@normal_equation(X,y)
        reference=LinearRegression(fit_intercept=False).fit(X,y).predict(X)
        np.testing.assert_allclose(ours,reference,atol=1e-9)

    def test_metrics_match_known_hand_calculation(self):
        metrics=regression_metrics([1,2,3],[1,1,4])
        self.assertAlmostEqual(metrics['mse'],2/3)
        self.assertAlmostEqual(metrics['mae'],2/3)
        self.assertAlmostEqual(metrics['r2'],0)
        self.assertIsNone(regression_metrics([2,2],[2,2])['r2'])

    def test_unstable_learning_rate_is_rejected(self):
        with self.assertRaises(ValueError):
            gradient_descent(np.ones((4,1)),np.ones(4),learning_rate=2)


class PreprocessingTests(unittest.TestCase):
    def test_heldout_extremes_cannot_change_fitted_statistics(self):
        training=sample_frame();training.loc[1,'km_driven']=np.nan
        pre=Preprocessor().fit(training)
        before=copy.deepcopy(pre.state)
        heldout=sample_frame().iloc[:1].copy()
        heldout.loc[0,'year']=1900;heldout.loc[0,'km_driven']=9999999
        pre.transform(heldout)
        self.assertEqual(before,pre.state)
        self.assertEqual(pre.state['numeric_medians']['km_driven'],70000)
        missing=sample_frame().iloc[:1].copy();missing.loc[0,'km_driven']=np.nan
        raw,_=pre._raw_features(missing)
        self.assertEqual(raw[0,1],7)

    def test_constants_are_finite_and_intercept_unscaled(self):
        pre=Preprocessor().fit(sample_frame())
        X=pre.transform(sample_frame())
        self.assertTrue(np.isfinite(X).all())
        np.testing.assert_array_equal(X[:,0],1)
        self.assertGreater(len(pre.state['constant_features']),0)
        np.testing.assert_allclose(X[:,1:].mean(axis=0),0,atol=1e-12)

    def test_raw_and_standardized_predictions_are_equivalent(self):
        frame=sample_frame();pre=Preprocessor().fit(frame)
        X=pre.transform(frame);theta=np.arange(X.shape[1])/10
        raw,_=pre._raw_features(frame)
        np.testing.assert_allclose(X@theta,np.c_[np.ones(len(frame)),raw]@pre.original_coefficients(theta),atol=1e-12)

    def test_split_is_deterministic_disjoint_and_complete(self):
        train,test=split_indices(53,seed=42)
        train2,test2=split_indices(53,seed=42)
        np.testing.assert_array_equal(train,train2);np.testing.assert_array_equal(test,test2)
        self.assertFalse(set(train)&set(test))
        self.assertEqual(set(train)|set(test),set(range(53)))
        self.assertEqual(len(test),11)

    def test_cleaning_removes_duplicates_and_unsupported_scope(self):
        frame=pd.concat([sample_frame()]*15,ignore_index=True)
        frame['name']=[f'Car{i}' for i in range(len(frame))]
        frame=pd.concat([frame,frame.iloc[[0]]],ignore_index=True)
        frame.loc[1,'fuel']='Electric'
        clean,audit=clean_data(frame)
        self.assertEqual(audit['duplicates_removed'],1)
        self.assertEqual(audit['unsupported_rows_removed'],1)
        self.assertEqual(len(clean),59)


class SavedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor=load_predictor()
        cls.valid={'year':2015,'km_driven':50000,'fuel':'Petrol','seller_type':'Individual','transmission':'Manual','owner':'First Owner'}

    def test_prediction_contributions_reconstruct_raw_price(self):
        inputs=dict(self.valid,fuel='Diesel',transmission='Automatic',owner='Second Owner')
        result=self.predictor.predict(inputs)
        self.assertAlmostEqual(sum(x['contribution_inr'] for x in result['contributions']),result['prediction_inr'],places=6)
        gd=self.predictor.predict(inputs,method='gradient_descent')
        self.assertAlmostEqual(result['prediction_inr'],gd['prediction_inr'],places=2)

    def test_invalid_inputs_rejected_instead_of_silent_encoding(self):
        cases=[dict(self.valid,year=2026),dict(self.valid,year=True),dict(self.valid,year=2015.5),dict(self.valid,km_driven=-1),dict(self.valid,km_driven=float('nan')),dict(self.valid,fuel='Electric'),dict(self.valid,seller_type='<script>'),dict(self.valid,unused=1)]
        cases.append({k:v for k,v in self.valid.items() if k!='year'})
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.predictor.predict(case)
        with self.assertRaises(ValueError): self.predictor.predict(self.valid,method='random_forest')

    def test_negative_prices_remain_visible_with_warning(self):
        result=self.predictor.predict(dict(self.valid,year=1992,km_driven=800000))
        self.assertLess(result['prediction_inr'],0)
        self.assertTrue(any('negative' in w for w in result['warnings']))

    def test_saved_split_has_no_row_overlap(self):
        saved=json.loads((ROOT/'results'/'split_indices.json').read_text())
        train=set(saved['train_source_rows']);test=set(saved['test_source_rows'])
        self.assertFalse(train&test)
        self.assertEqual(len(train)+len(test),self.predictor.metadata['dataset']['clean_rows'])


if __name__=='__main__':
    unittest.main()
