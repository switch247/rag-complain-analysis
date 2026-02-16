import os
import tempfile
import numpy as np
import pandas as pd
from types import SimpleNamespace

import importlib


def test_rag_parquet_stub(monkeypatch):
    # Create a small parquet file with embeddings
    tmpdir = tempfile.mkdtemp()
    parquet_path = os.path.join(tmpdir, 'test.parquet')
    embeddings = [np.zeros(4).tolist(), np.ones(4).tolist()]
    complaint_text = ['unauthorized charge dispute', 'account closed without notice']
    df = pd.DataFrame({'embeddings': embeddings, 'complaint_text': complaint_text, 'id': [1,2]})
    df.to_parquet(parquet_path)

    # Monkeypatch heavy deps in src.pipeline.rag
    rag_mod = importlib.import_module('src.pipeline.rag')

    class DummyEmbed:
        def __init__(self, *args, **kwargs):
            pass
        def encode(self, texts):
            # return small vectors
            return np.zeros((len(texts), 4), dtype='float32')

    def dummy_pipeline(task, model=None):
        def gen(prompt, max_length=512, truncation=True):
            return [{'generated_text': 'DUMMY ANSWER'}]
        return gen

    monkeypatch.setattr(rag_mod, 'SentenceTransformer', DummyEmbed)
    monkeypatch.setattr(rag_mod, 'pipeline', dummy_pipeline)

    # Now import RAGSystem and run
    from src.pipeline.rag import RAGSystem
    r = RAGSystem(parquet_path=parquet_path)
    res = r.ask('How do I dispute an unauthorized charge?', k=1)
    assert 'answer' in res
    assert 'sources' in res
    assert 'latency' in res
