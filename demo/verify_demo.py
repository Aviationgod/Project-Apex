"""Run on a machine where torch works: python -B demo/verify_demo.py"""
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from inference import RUN,bundled,load_models,predict

def main():
    try:
        frame=bundled('Monza')  # Deliberately no resampling.
        actual,_,_=predict(frame,load_models())
        expected=pd.read_csv(RUN/'Monza_fractions.csv').ensemble_fraction.to_numpy()
        if actual.shape!=expected.shape: raise AssertionError(f'Shape mismatch: {actual.shape} vs {expected.shape}')
        difference=float(np.max(np.abs(actual-expected)))
        np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=0)
        print(f'PASS: Monza ensemble fractions match; max absolute difference={difference:.12g}; tolerance=1e-5')
    except Exception as exc:
        print(f'FAIL: {exc}')
        return 1
    return 0
if __name__=='__main__': sys.exit(main())
