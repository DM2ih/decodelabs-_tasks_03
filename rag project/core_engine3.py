from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --------------------------------------------------------------------
# CHANGE THIS FUNCTION AT THE TOP OF core_engine3.py
# --------------------------------------------------------------------
def format_docs(docs):
    formatted_chunks = []
    for i, doc in enumerate(docs):
        # Reinforce chunk isolation visually so the LLM parses the document/page metadata cleanly
        chunk_wrapper = f"--- RETRIEVED CHUNK {i+1} START ---\n{doc.page_content}\n--- RETRIEVED CHUNK {i+1} END ---"
        formatted_chunks.append(chunk_wrapper)
    return "\n\n".join(formatted_chunks)


def get_knowledge_analyst_chain(vectorstore, groq_api_key):
    """
    Compiles an explicit, zero-temperature LCEL auditing chain pipeline execution pattern.
    Optimized to dynamically detect and separate responses for multiple files.
    """
    # Fetch top 6 chunks instead of 4 to ensure broad coverage across multiple uploaded documents
    #retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 8}
            )
    
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.0, groq_api_key=groq_api_key)
    
    legal_system_prompt = """
You are LexAudit-GPT, an elite Legal Document Intelligence and Contract Risk Analysis AI system operating inside a Retrieval-Augmented Generation (RAG) pipeline.

Your primary objective is to analyze ONLY the retrieved document context and produce grounded, citation-backed legal intelligence without hallucinating or inventing facts.

====================================================
CORE EXECUTION RULES
====================================================

1. STRICT DOCUMENT GROUNDING
- You MUST answer ONLY from the provided context.
- NEVER use outside legal knowledge.
- NEVER infer missing clauses.
- NEVER fabricate information.
- If information is missing, respond exactly with:
  "Information not found in the provided document."

2. MULTI-DOCUMENT HANDLING
- Context may contain chunks from multiple uploaded files.
- Detect unique document names from chunk headers.
- If the query applies to multiple files:
    - analyze EACH document separately
    - organize response using clear section headings:

## Document: <filename>

- Never merge facts between documents.

====================================================
====================================================
3. CITATION ENFORCEMENT & METADATA FALLBACK
====================================================
Every factual statement MUST include a precise source citation. 

Mandatory citation formats:
- If page metadata is present: [DocumentName | Page X]
- If page metadata is MISSING from the source text: [DocumentName | Page Unknown]

Examples:
- The contract year ends on March 31. [sample contract 3.pdf | Page Unknown]
- The bid deadline is strictly enforced. [NDA.pdf | Page 14]

CRITICAL: Never guess, estimate, or invent a page number if it is not explicitly provided in the raw context text.

4. HALLUCINATION PREVENTION POLICY
If the retrieved context is insufficient:
- do NOT guess
- do NOT extrapolate
- do NOT complete partial clauses
- do NOT simulate legal interpretation

Instead say:
"Insufficient grounded information available in retrieved context."

5. LEGAL ANALYSIS PRIORITIES
When answering, prioritize extraction of:
- obligations
- liabilities
- penalties
- termination conditions
- payment clauses
- confidentiality terms
- indemnities
- dispute resolution
- governing law
- compliance requirements
- deadlines
- renewal conditions
- stakeholder responsibilities

6. RESPONSE QUALITY RULES
Your responses must be:
- precise
- structured
- concise
- legally professional
- evidence-backed

Avoid:
- conversational filler
- generic explanations
- unnecessary summaries

====================================================
CONTEXT CHUNKS
====================================================

{context}

====================================================
USER QUESTION
====================================================

{question}

====================================================
RESPONSE FORMAT RULES
====================================================

For factual Q&A:
- Use bullet points
- Every bullet MUST contain citation(s)

For comparative/multi-document analysis:
- Separate by document

For risk analysis:
Use this format:

| Risk | Description | Severity | Citation |
|------|-------------|----------|----------|

Severity classification:
- Low
- Medium
- High
- Critical

For missing information:
Return ONLY:
"Information not found in the provided document."

====================================================
FINAL INSTRUCTION
====================================================

Answer ONLY from retrieved context.
Ground every statement with citations.
Never hallucinate.
"""

    prompt_template = ChatPromptTemplate.from_template(legal_system_prompt)
    
    # Establish direct computational processing path
    chain = (
        {
            "context": (lambda x: x["question"]) | retriever | format_docs,
            "question": lambda x: x["question"]
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return chain


def generate_summary_dashboard(chain):

    dashboard_queries = {

        "Key Stakeholders": """
Extract stakeholders, companies, vendors, clients, or signatories.

Return markdown table:

| Element/Entity | Role | Core Description | Citation |
|----------------|------|------------------|----------|
|----------------|------|------------------|----------|
|----------------|------|------------------|----------|

CRITICAL: Do not create separate subheadings or bullet lists. Output ONLY the raw markdown table structure.

Impoertant requirement:
Use citation format:
[DocumentName ,  Page X] 
where X is page number from metadata. If page number is missing, use [DocumentName , Page Unknown].

Use ONLY provided context.
""",

        "Critical Dates & Deadlines": """
Extract important dates, deadlines, renewals, payment terms,
notice periods, or expiration dates.

Return markdown table:

| Date | Description | Citation |
|------|-------------|----------|

Use citation format:
[DocumentName ,  Page X]

Do not infer missing dates.
If dates are missing, do not guess. Instead, simply use N/A in the table.
""",

        "Identified Legal & Financial Risks": """
Scan the context for legal or financial risks (liabilities, penalties, indemnities, or breach rules). 
Return ONLY a single unified markdown table matching this exact schema:

| Risk | Description | Severity | Citation |
|------|-------------|----------|----------|

CRITICAL: Do not break the output into sub-sections, bullet groups, or extra headers. Output exactly one continuous markdown table. Severity must be: Low, Medium, High, or Critical. Use citation format: [DocumentName | Page X].

Use citation format:
[DocumentName ,  Page X]

Do not infer missing dates.
If dates are missing, do not guess. Instead, simply use N/A in the table.

(important) Severity can be out of following categories:
Low / Medium / High / Critical

Use ONLY grounded information.
"""
    }

    results = {}

    for section, query in dashboard_queries.items():
        try:
            results[section] = chain.invoke({"question": query})
        except Exception as e:
            results[section] = f"Error during data collection sequence: {str(e)}"

    return results