import csv
import os
import sys
from statistics import mean

from src.pipeline.rag import RAGSystem

EVAL_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'evaluation', 'sample_eval.csv')


def precision_at_k(retrieved_texts, expected_substr, k):
    if not retrieved_texts:
        return 0.0
    hits = 0
    for t in retrieved_texts[:k]:
        text = t['text'] if isinstance(t, dict) and 'text' in t else t
        if expected_substr.lower() in (text or '').lower():
            hits += 1
    return hits / k


def run_eval(rag: RAGSystem, k=5):
    scores = []
    with open(EVAL_PATH, newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            q = row['question']
            expected = row['expected']
            try:
                res = rag.retrieve(q, k=k)
            except Exception as e:
                print('RAG retrieval failed:', e)
                return
            # Make sure we standardize to list of dicts
            retrieved = []
            for r in res:
                if isinstance(r, dict):
                    retrieved.append(r)
                else:
                    retrieved.append({'text': r})
            scores.append(precision_at_k(retrieved, expected, k))
    print(f'Precision@{k}:', mean(scores) if scores else 0.0)


if __name__ == '__main__':
    # Try to initialize RAG using environment settings
    parquet = os.environ.get('RAG_PARQUET')
    chroma = os.environ.get('RAG_CHROMA_DIR')
    if not parquet and not chroma:
        print('Set RAG_PARQUET (parquet path) or RAG_CHROMA_DIR to run evaluation')
        sys.exit(1)
    rag = RAGSystem(parquet_path=parquet, chromadb_dir=chroma)
    run_eval(rag, k=5)
