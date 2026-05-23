import streamlit as st
import os
from document_processor import process_and_index_pdfs
from core_engine3 import get_knowledge_analyst_chain, generate_summary_dashboard

# Application Layout & Visual Configuration Styles
st.set_page_config(page_title="Knowledge Analyst Portal", page_icon="⚖️", layout="wide")

st.markdown("# ⚖️ Knowledge Analyst Portal — Legal Document Intelligence")
st.markdown("*Precision contract auditing environment utilizing bounded grounding verification workflows.*")
st.markdown("---")

# Session State Variable Tracking Initializations
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "analyst_chain" not in st.session_state:
    st.session_state.analyst_chain = None
if "dashboard_summary" not in st.session_state:
    st.session_state.dashboard_summary = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar Infrastructure: Identity, Upload, and Index Lifecycle Control
with st.sidebar:
    st.header("⚙️ Core Controls")
    
    # Secure Password Target Input Fields
    groq_api_key = st.text_input("Groq API Key", type="password", help="Enter your gsk_ production runtime access matrix key.")
    
    # API Key Confirmation Message Layout Inline Block Tracker
    if groq_api_key:
        if groq_api_key.startswith("gsk_"):
            st.success("✅ Valid Groq API Key Configured")
        else:
            st.warning("⚠️ API Key should start with 'gsk_'")
    
    # Enforce strict PDF document matrix parameters
    uploaded_files = st.file_uploader(
        "Upload Contract Matrices (PDF)", 
        type=["pdf"], 
        accept_multiple_files=True,
        key="file_uploader_widget"
    )
    
    process_button = st.button("🚀 Process & Index Data Blocks", use_container_width=True)
    
    if process_button:
        if not groq_api_key:
            st.error("❌ Authentication Missing: Provide a valid Groq API key configuration sequence.")
        elif not uploaded_files:
            st.error("❌ Matrix Error: Upload target PDF data contexts to parse.")
        else:
            with st.spinner("🛰️ Constructing local database index maps... Please hold."):
                try:
                    os.environ["GROQ_API_KEY"] = groq_api_key
                    vstore = process_and_index_pdfs(uploaded_files)
                    if vstore:
                        st.session_state.vectorstore = vstore
                        st.session_state.analyst_chain = get_knowledge_analyst_chain(vstore, groq_api_key)
                        # Automatically generate the summary dashboard on initialization
                        st.session_state.dashboard_summary = generate_summary_dashboard(st.session_state.analyst_chain)
                        st.success("✅ Engine connected and vector chains active!")
                        st.rerun()
                    else:
                        st.error("❌ Processing Exception: Provided files were blank or unparseable.")
                except Exception as e:
                    st.error(f"💥 Backend Setup Error: {str(e)}")
                    
    st.markdown("---")
    
    # Delete / Clear conversation history button
    if st.button("🗑️ Clear Chat History", use_container_width=True, help="Removes active execution history and purges temporary memory states."):
        st.session_state.chat_history = []
        st.success("✅ Chat history cleared!")
        st.rerun()
    
    # Full Application Reset Button
    if st.button("💥 Reset Full Application", use_container_width=True, help="Purges all processed documents, vectors, summaries, and chat history."):
        st.session_state.vectorstore = None
        st.session_state.analyst_chain = None
        st.session_state.dashboard_summary = None
        st.session_state.chat_history = []
        if "file_uploader_widget" in st.session_state:
            del st.session_state["file_uploader_widget"]
        st.success("✅ Full application reset complete!")
        st.rerun()

# Primary Interface Segment: Summary vs Interactive Drill-Down Audit Engine
if st.session_state.analyst_chain and st.session_state.dashboard_summary:
    tab1, tab2 = st.tabs(["📊 Summary", "🔎 Interactive Precision Audit Chat"])
    
    with tab1:
        st.subheader("📋 Bounded Audit Summary Dashboard")
        for section, table_markdown in st.session_state.dashboard_summary.items():
            with st.expander(f"🏢 {section.upper()}", expanded=True):
                st.markdown(table_markdown)
                
    with tab2:
        st.subheader("💬 Legal Document Grounded Chat Execution")
        st.caption("Ask continuous clarifying evaluation queries against the uploaded document contents.")
        
        # Explicit container mapping to enforce perfect top-to-bottom chat rendering
        chat_container = st.container()
        
        with chat_container:
            # 1. First display all prior history lines sequentially
            for speaker, text in st.session_state.chat_history:
                if speaker == "User":
                    with st.chat_message("user"):
                        st.write(text)
                else:
                    with st.chat_message("assistant", avatar="⚖️"):
                        st.markdown(text)
                        
        # 2. Accept new inputs at the absolute bottom of the tab view
        if user_query := st.chat_input("Ex: Identify the governing law and designated jurisdiction array for dispute handling."):
            
            # Instantly capture and push query into history log state
            st.session_state.chat_history.append(("User", user_query))
            
            with chat_container:
                # Force print question instantly at bottom of screen
                with st.chat_message("user"):
                    st.write(user_query)
                    
                # Compute response logic context directly below it
                with st.chat_message("assistant", avatar="⚖️"):
                    with st.spinner("Auditing contract boundaries..."):
                        try:
                            response = st.session_state.analyst_chain.invoke({"question": user_query})
                            st.markdown(response)
                            # Log response into historical context sequence
                            st.session_state.chat_history.append(("Analyst", response))
                        except Exception as e:
                            error_msg = f"❌ Chain Routing Run Error: {str(e)}"
                            st.error(error_msg)
            
            # Cleanly reload window layout to display updated chain entries
            st.rerun()
else:
    st.info("👈 System Initialization Pending: Provide a valid Groq API Key and process your PDF documents in the sidebar configuration hub to unlock analysis operations.")