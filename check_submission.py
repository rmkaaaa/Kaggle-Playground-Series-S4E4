import pandas as pd
import numpy as np

def validate(frame, template):
    if list(frame) != ['id','Rings'] or not frame.id.equals(template.id) or not frame.id.is_unique:
        raise ValueError('Invalid header, ID or order')
    values = frame.Rings.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected finite nonnegative ring counts')

if __name__ == '__main__':
    submission = pd.read_csv('output/submission.csv')
    validate(submission, pd.read_csv('data/sample_submission.csv'))
    print(len(submission), 'rows OK')
