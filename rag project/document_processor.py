import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def process_and_index_pdfs(uploaded_files):
    """
    Accepts Streamlit uploaded file buffers, writes them temporarily to read 
    structural data streams, processes chunk splits, and returns a verified FAISS index.
    """
    all_documents = []
    temp_dir = Path("./temp_pdf_cache")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Write binary buffers to isolated cache targets for PyPDF processing
        for uploaded_file in uploaded_files:
            temp_path = temp_dir / uploaded_file.name
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            loader = PyPDFLoader(str(temp_path))
            documents = loader.load()
            
            # Re-map absolute indexing variables (1-based index parsing)
            for doc in documents:
                doc.metadata['source_file'] = uploaded_file.name
                doc.metadata['page'] = doc.metadata.get('page', 0) + 1
            all_documents.extend(documents)
            
        if not all_documents:
            return None

        # Build chunks preserving contract clause block structural alignments
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        processed_chunks = []
        
        for doc in all_documents:
            page_num = doc.metadata.get("page", 1)
            source_file = doc.metadata.get("source_file", "Unknown_Document")
            chunks_split = text_splitter.split_text(doc.page_content)
            
            for chunk_text in chunks_split:
                # Prepend the structural context mapping tracking metadata directly into string block
                #structured_content = f"[Source File: {source_file} | Reference Page: {page_num}]\nContent:\n{chunk_text}"
                            
                 # Dedent the block formatting completely so no empty spaces are indexed
                structured_content = (
                            f"DOCUMENT: {source_file}\n"
                            f"PAGE: {page_num}\n\n"
                            f"CONTENT:\n{chunk_text}"
                )
                
  
                new_doc = Document(
                    page_content=structured_content,
                    metadata={
                        "source_file": source_file,
                        "page": page_num,
                        "file_type": "pdf"
                    }
                )
                processed_chunks.append(new_doc)
                
        # Vector store creation
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(processed_chunks, embeddings)
        return vectorstore

    finally:
        # Clean up temporary disk files
        for temp_file in temp_dir.glob("*"):
            try:
                os.remove(temp_file)
            except Exception:
                pass
        if temp_dir.exists():
            try:
                temp_dir.rmdir()
            except Exception:
                pass