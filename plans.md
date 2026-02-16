1) Which project have you selected for your capstone?
Week 7: Complaint Analysis RAG (RAG-powered chatbot for financial services complaints).

2) Why did you choose this project? (3-5 sentences)
The codebase already includes a functional RAG pipeline (FAISS/Chroma options), an embedding/indexing script, and a Gradio UI, which gives a strong foundation for a production-grade demo. The business relevance is clear: complaint intelligence is a daily pain point for finance product, support, and compliance teams. The project demonstrates modern skills (vector search + LLMs) and can be made reliable with testing, CI, and evaluation metrics. There is also visible improvement potential because the current tests are generic and some modules are mismatched, so refactoring will show engineering maturity.

3) What is the business problem your project solves? (2-3 sentences)
Finance teams lose time and visibility by manually reading thousands of complaint narratives to find trends. This project provides a searchable assistant that returns evidence-backed answers from real complaint text, helping stakeholders detect issues faster and reduce customer churn and regulatory risk.

4) What metrics define success for this project?
- Retrieval precision@5 >= 0.75 on a labeled evaluation set
- End-to-end query latency <= 2 seconds for top-5 results
- Evidence coverage >= 80% of answers with cited source excerpts

5) What was completed in the original project?
- Gradio chat UI in app.py that queries a RAG system
- RAG pipeline with ChromaDB/FAISS retrieval and LLM generation in src/pipeline
- Embedding and indexing script to build a ChromaDB collection
- Basic project README with setup and usage instructions
- Basic tests for structure/imports (limited coverage)

6) What was NOT completed or needs improvement?
- No formal retrieval evaluation dataset or metrics
- Tests are not aligned with the RAG pipeline (many unrelated modules)
- API module and some configs reference other projects, indicating cleanup is needed
- No CI pipeline or linting, and minimal error handling/observability

7) What engineering improvements will you implement?
- Refactor pipeline into modular, typed functions with centralized config
- Add unit and integration tests for preprocessing, retrieval, and RAG response
- Build a small labeled evaluation set + metrics script
- Add GitHub Actions for linting/tests and a CI badge
- Improve UI with citations, filters by product category, and latency reporting

8) What is your biggest risk or blocker? How will you mitigate it?
The main risk is compute/memory cost for large vector stores and slow LLM inference. I will use the prebuilt embeddings, evaluate on a stratified sample, cache vector store loading, and keep a lightweight model for demo speed.

9) Day-by-Day Execution Plan
Day 1: Audit current codebase, remove mismatched modules, and define evaluation set.
Day 2: Refactor pipeline + config, add unit tests for preprocessing and retrieval.
Day 3: Add integration tests, implement evaluation metrics, and write results to reports.
Day 4: Add CI workflow + README badge, improve UI with citations and filters.
Day 5: Final documentation polish, business impact summary, and demo walkthrough prep.
