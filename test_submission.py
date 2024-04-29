import unittest
import pandas as pd
from check_submission import validate

class SubmissionTests(unittest.TestCase):
    def test_predictions(self):
        sample = pd.DataFrame({'id':[1,2], 'Rings':[8.,10.]})
        validate(sample.assign(Rings=[0.,9.2]), sample)
        for bad in [sample.iloc[::-1], sample.iloc[:1], sample.assign(id=[1,1]),
                    sample.drop(columns='Rings'), sample.assign(Rings=-1),
                    sample.assign(Rings=float('inf')), sample.assign(Rings=float('nan'))]:
            with self.assertRaises(ValueError):
                validate(bad, sample)
