
# =============================================================================
# app.py - Gradio Chatbot UI for Complaint Analysis RAG Pipeline
# =============================================================================
"""
Main Gradio app for interactive RAG question answering.

Features:
- Chat interface for asking questions
- Displays answer and sources
- Clear button to reset conversation
"""

import sys
from pathlib import Path

# Add project root to the Python import path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import RAG system (adapt path as needed)
from src.pipeline.rag import RAGSystem

import gradio as gr

# Configuration (adjust as needed)
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
LLM_MODEL = 'google/flan-t5-base'
CHROMADB_DIR = 'vector_store'  # Path to ChromaDB directory
CHROMA_COLLECTION = 'complaint_embeddings'
TOP_K = 5

# Load RAG system (ChromaDB mode)
rag = RAGSystem(
	embedding_model_name=EMBEDDING_MODEL,
	llm_model_name=LLM_MODEL,
	chromadb_dir=CHROMADB_DIR,
	chromadb_collection=CHROMA_COLLECTION,
	top_k=TOP_K
)

def chat_fn(message, history, k=TOP_K, show_citations=True, product_filter='All'):
	if not message or not message.strip():
		return "Please enter a question.", ""
	try:
		# Pass simple metadata filter if using parquet-backed RAG
		metadata_filter = {}
		if product_filter and product_filter != 'All':
			metadata_filter['product'] = product_filter
		result = rag.ask(message, k=k)
		answer = result.get("answer", "")
		sources = result.get("sources", [])
		latency = result.get("latency", {})

		# Format sources for display (support dict or plain text)
		if show_citations and sources:
			def fmt(s, i):
				if isinstance(s, dict):
					meta = s.get('meta', {})
					meta_str = ' '.join([f"{k}={v}" for k, v in meta.items()])
					return f"**Source {i+1}:** {s.get('text','')}\n\n*{meta_str}*"
				return f"**Source {i+1}:**\n{s}"
			sources_md = "\n\n".join([fmt(s, i) for i, s in enumerate(sources)])
		else:
			sources_md = ""

		# Latency display
		if latency:
			latency_md = f"\n\n**Latency:** retrieval={latency.get('retrieval_s'):.2f}s generation={latency.get('generation_s'):.2f}s total={latency.get('total_s'):.2f}s"
		else:
			latency_md = ""

		return answer + latency_md, sources_md
	except Exception as e:
		return f"Error: {e}", ""

with gr.Blocks(title="Complaint Analysis RAG Chatbot") as app:
	gr.Markdown("# Complaint Analysis RAG Chatbot")
	gr.Markdown(
		"""
		Ask questions about customer complaints.\n
		<small>Built with RAG, ChromaDB, and Gradio.</small>
		"""
	)
	chatbot = gr.Chatbot(label="Chat", height=400)
	with gr.Row():
		msg_input = gr.Textbox(placeholder="Type your question...", show_label=False, scale=4)
		send_btn = gr.Button("Ask", variant="primary", scale=1)
	clear_btn = gr.Button("Clear")
	answer_box = gr.Markdown(label="Answer")
	sources_box = gr.Markdown(label="Sources")

	def respond(message, chat_history):
		answer, sources = chat_fn(message, chat_history)
		if chat_history is None:
			chat_history = []
			chat_history = chat_history + [
				gr.ChatMessage(role="user", content=message),
				gr.ChatMessage(role="assistant", content=answer)
			]
		return "", chat_history, answer, sources

	def clear_chat():
		return [], "", ""

	send_btn.click(
		fn=respond,
		inputs=[msg_input, chatbot],
		outputs=[msg_input, chatbot, answer_box, sources_box],
	)
	msg_input.submit(
		fn=respond,
		inputs=[msg_input, chatbot],
		outputs=[msg_input, chatbot, answer_box, sources_box],
	)
	clear_btn.click(
		fn=clear_chat,
		outputs=[chatbot, answer_box, sources_box],
	)

if __name__ == "__main__":
	print("Starting Complaint Analysis RAG Chatbot...")
	app.launch(theme=gr.themes.Soft())
