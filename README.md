# ⚖️ Knowledge Analyst Portal — Legal Document Intelligence

An elite Legal Document Intelligence and Contract Risk Analysis AI system operating inside a rigid **Retrieval-Augmented Generation (RAG)** pipeline. This system utilizes a zero-temperature model execution pattern to provide bounded, hallucination-free grounding over multiple uploaded legal contracts and PDFs.

The portal provides an automated high-level compliance dashboard alongside an interactive drill-down audit chat interface with mandatory metadata citation enforcement.

---

## 🚀 Features

* **Multi-Document Intelligence:** Automatically processes and isolates data blocks from multiple legal documents simultaneously without cross-contaminating facts.
* **Automated Audit Dashboard:** Instantly generates structured markdown tables parsing *Key Stakeholders*, *Critical Dates & Deadlines*, and *Identified Legal & Financial Risks* right upon document indexing.
* **Grounded Interactive Chat:** Execute continuous verification and evaluation queries against document boundaries with an absolute top-to-bottom chat rendering stream.
* **Strict Citation Enforcement:** Every factual statement or risk parameter explicitly maps back to its origin using structured tracking metadata formats: `[DocumentName | Page X]`.
* **Zero-Hallucination Guardrails:** Programmed with a strict boundary enforcement policy to prevent conversational filler, clause extrapolation, or simulated legal interpretations.

---
1.  **Ingestion & Parsing:** `PyPDFLoader` handles raw layout streams. Metadata parameters are re-mapped dynamically onto a 1-based index tracker.
2.  **Structural Chunk Alignments:** A `RecursiveCharacterTextSplitter` breaks text blocks into $1000$-character slices with a $200$-character sliding overlap.
3.  **Context Injection Injection:** Metadata headers are explicitly hardcoded into the text chunks to force clean parsing by the LLM.
4.  **Vector Store Map:** Chunks are embedded via `all-MiniLM-L6-v2` and mapped inside a local `FAISS` CPU database index.
5.  **Inference Chain:** A zero-temperature LLaMA-3.1-8b pipeline running on Groq takes the top 8 similarity matches to synthesize context-constrained legal summaries.

---

## 📦 Project Structure

* `app.py`: Core Streamlit UI web framework containing view layouts, session state initializations, handling lifecycle resets, and chat rendering structures.
* `core_engine3.py`: Houses the LangChain Expression Language (LCEL) chain pipelines, custom visual prompt templates, and the batch asynchronous dashboard generation tasks.
* `document_processor.py`: Manages the local caching, document metadata mutations, content text splitting alignments, and vector database conversions.
* `requirements.txt`: Master Python dependencies matrix definition file.

---


⚖️ Core Pipeline Safeguards
Important Implementation Detail: This engine uses a highly constrained, zero-temperature deployment model (temperature=0.0).
If the retrieval space does not contain explicit parameters matching a user query, the chain is instructed to return: 
"Information not found in the provided document." or "Insufficient grounded information available in retrieved context." rather than risk fallback hallucinations.
