import unittest
from unittest.mock import patch
import experiment as e
import numpy as np


class TestExperiment(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(42)
        self.p = e.initialize(r)
        self.x = e.moons(r, 12)

    def test_gradient(self):
        p = [a.astype(float) for a in self.p]
        t = np.full((12,1),.4)
        def loss():
            return np.mean((e.forward(p,self.x,t)[0]-self.x)**2)
        y,h,cache = e.forward(p,self.x,t)
        grads = e.backward(p,h,cache,y-self.x)
        for a,g in zip(p,grads):
            i = np.abs(g).argmax()
            orig = a.flat[i]
            a.flat[i] = orig+1e-5
            hi = loss()
            a.flat[i] = orig-1e-5
            lo = loss()
            a.flat[i] = orig
            self.assertAlmostEqual(g.flat[i], (hi-lo)/2e-5, places=6)

    def test_calls(self):
        for m in e.METHODS:
            for n in [1,2,7,16,100]:
                with patch.object(e,"forward",wraps=e.forward) as fn:
                    a = e.sample(self.p,m,self.x,n,True)
                    self.assertEqual(fn.call_count,n)
                    self.assertEqual(len(a),n+1)
                    np.testing.assert_array_equal(a[0],self.x)
                np.testing.assert_array_equal(a[-1],e.sample(self.p,m,self.x,n))

    def test_exact_endpoints(self):
        z = np.ones_like(self.x)
        with patch.object(e,"forward",return_value=(z,None,None)):
            initial = e.A[-1]*self.x + e.B[-1]*z
            np.testing.assert_allclose(e.sample(self.p,"DDIM",initial,8),self.x,atol=1e-4)
            np.testing.assert_allclose(e.sample(self.p,"FM",self.x,8),self.x+z,atol=1e-6)


if __name__=="__main__":
    unittest.main()
