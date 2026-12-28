import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from contributions import decompose

class Tests(unittest.TestCase):
    def test_reference(self):
        x=np.array([[1,8],[3,5],[7,4],[6,1]],float)
        scaler=StandardScaler().fit(x)
        model=LogisticRegression().fit(scaler.transform(x),[0,0,1,1])
        self.assertTrue(np.allclose(decompose(model,scaler,[scaler.mean_])[1],0))
        for row in x:
            prob,values=decompose(model,scaler,[row])
            self.assertGreater(abs(values).sum(),0)
            self.assertAlmostEqual(np.log(prob/(1-prob)),model.intercept_[0]+values.sum())
        with self.assertRaises(ValueError):
            decompose(model,None,x[:1])
