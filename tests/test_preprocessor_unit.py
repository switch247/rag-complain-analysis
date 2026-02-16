import pandas as pd
from src.preprocessing.preprocessor import DatasetPreprocessor


def test_process_dataframe_basic():
    df = pd.DataFrame({
        'review_id': [1, 2, 3],
        'review_text': [' Good  ', None, ''],
        'rating': [5, 4, 3],
        'review_date': ['2021-01-01', '2021-02-01', '2021-03-01'],
        'bank_name': ['A', 'B', 'A']
    })
    pre = DatasetPreprocessor(schema=None, verbose=False)
    out = pre.process_dataframe(df)
    assert out is not None
    assert 'review_text' in out.columns
    assert out['review_text'].str.len().min() > 0
    assert pre.stats['final_count'] > 0
