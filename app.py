import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import tensorflow as tf
import time
import docx
from utils import (
    english_to_braille,
    hindi_to_braille,
    process_docx_to_braille,
    extract_text_from_image,
    smart_predict,
    MODEL_PATH
)

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# Page configuration
st.set_page_config(
    page_title="Visionary - Braille AI",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Masterclass Custom CSS for a Stunning, Professional UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
    }
    
    /* Deep Rich Background */
    .stApp {
        background: radial-gradient(circle at 10% 20%, #0B0F19 0%, #111827 100%);
        color: #F3F4F6;
    }

    /* Hide Streamlit Default UI */
    footer {visibility: hidden;}

    /* Premium Headers */
    h1, h2, h3 {
        color: #FFFFFF !important;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }
    
    .gradient-text {
        background: linear-gradient(135deg, #A78BFA 0%, #3B82F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
    }

    .main-title {
        text-align: center;
        font-size: 3.5rem;
        margin-bottom: 0.5rem;
        padding-top: 1rem;
        text-shadow: 0 0 40px rgba(139, 92, 246, 0.3);
    }
    
    .subtitle {
        text-align: center;
        color: #9CA3AF;
        font-size: 1.2rem;
        font-weight: 300;
        margin-bottom: 3rem;
        letter-spacing: 0.5px;
    }

    /* Target Streamlit's native st.container(border=True) to make them Glassmorphism Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 24, 39, 0.6) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 20px !important;
        padding: 1.5rem !important;
        box-shadow: 0 20px 40px -10px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1) !important;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
    }
    
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-5px);
        border-color: rgba(139, 92, 246, 0.4) !important;
        box-shadow: 0 30px 60px -15px rgba(0, 0, 0, 0.6), 0 0 30px rgba(139, 92, 246, 0.15) !important;
    }

    /* Braille Output Display - The Wow Factor */
    .braille-output {
        font-size: 4rem;
        letter-spacing: 0.8rem;
        color: #FFFFFF;
        background: linear-gradient(180deg, rgba(30, 58, 138, 0.4) 0%, rgba(88, 28, 135, 0.4) 100%);
        padding: 3rem 2rem;
        border-radius: 20px;
        border: 1px solid rgba(139, 92, 246, 0.3);
        box-shadow: inset 0 2px 20px rgba(255,255,255,0.05), 0 0 40px rgba(139, 92, 246, 0.2);
        text-align: center;
        margin: 1.5rem 0;
        min-height: 150px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-shadow: 0 0 20px rgba(167, 139, 250, 0.8);
        animation: pulse-glow 3s infinite alternate;
    }
    
    @keyframes pulse-glow {
        0% { box-shadow: inset 0 2px 20px rgba(255,255,255,0.05), 0 0 30px rgba(139, 92, 246, 0.1); }
        100% { box-shadow: inset 0 2px 20px rgba(255,255,255,0.05), 0 0 50px rgba(59, 130, 246, 0.4); }
    }

    /* Inputs & Text Areas */
    .stTextArea textarea, .stTextInput input, .stChatInput input {
        background: rgba(15, 23, 42, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #FFFFFF !important;
        border-radius: 12px !important;
        font-size: 1.1rem !important;
        padding: 1rem !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus, .stChatInput input:focus {
        border-color: #8B5CF6 !important;
        box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.2) !important;
    }

    /* Custom Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        background-size: 200% auto;
        color: white !important;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 2rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        transition: 0.5s;
        box-shadow: 0 4px 15px rgba(168, 85, 247, 0.4);
        width: 100%;
        text-transform: uppercase;
    }
    .stButton>button:hover {
        background-position: right center;
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(236, 72, 153, 0.5);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
        color: #F9FAFB !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1rem !important;
        color: #9CA3AF !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)

# Load Model
@st.cache_resource
def load_keras_model():
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            return model
        except Exception as e:
            st.error(f"System Critical: Neural Engine failed to initialize: {e}")
            return None
    else:
        st.warning("Neural Engine offline. Please configure 'braille_model_v6.keras' in 'ProjectOutput/'.")
        return None

model = load_keras_model()

# Sidebar Navigation
with st.sidebar:
    st.markdown("<h2 style='text-align: center; font-weight: 800; font-size: 2rem; margin-bottom: 0;'><span class='gradient-text'>Visionary</span></h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #9CA3AF; font-size: 0.9rem; margin-top: 0; margin-bottom: 2.5rem; letter-spacing: 1px;'>AI BRAILLE ENGINE</p>", unsafe_allow_html=True)
    
    page = st.radio("Navigation", [
        "✨ AI Dashboard",
        "🌌 Neural Image Analysis",
        "👁️ Live Optical Feed",
        "💬 Semantic Text Engine",
        "📄 Batch Document Engine",
        "🤖 Document Assistant",
        "🇮🇳 Indic Localization"
    ], label_visibility="collapsed")
    
    # Global AI Configuration
    st.markdown("<hr style='border-color: rgba(255,255,255,0.1); margin: 2rem 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color: #F3F4F6; margin-bottom: 0.5rem; font-size: 0.9rem;'>GLOBAL AI CONFIG</h4>", unsafe_allow_html=True)
    
    api_key_input = st.text_input("Gemini API Key:", type="password", value=st.session_state.get('gemini_api_key', ''), placeholder="AIzaSy...")
    if api_key_input:
        st.session_state.gemini_api_key = api_key_input
        if HAS_GENAI:
            genai.configure(api_key=api_key_input)
    
    ai_status = "Authenticated" if st.session_state.get('gemini_api_key') else "Requires API Key"
    ai_color = "#10B981" if st.session_state.get('gemini_api_key') else "#F59E0B"
    
    status_html = f"""
    <div style='margin-top: 2rem; padding: 1.5rem; border-radius: 16px; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.05);'>
        <h4 style='color: #F3F4F6; margin-bottom: 0.5rem; font-size: 0.9rem;'>SYSTEM STATUS</h4>
        <div style='display: flex; align-items: center; gap: 10px;'>
            <div style='width: 8px; height: 8px; background: #10B981; border-radius: 50%; box-shadow: 0 0 10px #10B981;'></div>
            <span style='color: #D1D5DB; font-size: 0.85rem;'>Core Engine: Online</span>
        </div>
        <div style='display: flex; align-items: center; gap: 10px; margin-top: 0.5rem;'>
            <div style='width: 8px; height: 8px; background: {'#10B981' if model else '#EF4444'}; border-radius: 50%; box-shadow: 0 0 10px {'#10B981' if model else '#EF4444'};'></div>
            <span style='color: #D1D5DB; font-size: 0.85rem;'>CNN Net: {'Connected' if model else 'Offline'}</span>
        </div>
        <div style='display: flex; align-items: center; gap: 10px; margin-top: 0.5rem;'>
            <div style='width: 8px; height: 8px; background: {'#10B981' if HAS_GENAI else '#EF4444'}; border-radius: 50%; box-shadow: 0 0 10px {'#10B981' if HAS_GENAI else '#EF4444'};'></div>
            <span style='color: #D1D5DB; font-size: 0.85rem;'>LLM Package: {'Available' if HAS_GENAI else 'Missing Package'}</span>
        </div>
        <div style='display: flex; align-items: center; gap: 10px; margin-top: 0.5rem;'>
            <div style='width: 8px; height: 8px; background: {ai_color}; border-radius: 50%; box-shadow: 0 0 10px {ai_color};'></div>
            <span style='color: #D1D5DB; font-size: 0.85rem;'>API Key: {ai_status}</span>
        </div>
    </div>
    """
    st.markdown(status_html, unsafe_allow_html=True)

# Main Content Routing
if page == "✨ AI Dashboard":
    st.markdown("<h1 class='main-title'>Welcome to <span class='gradient-text'>Visionary</span></h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>The next frontier in tactile accessibility, powered by advanced deep learning.</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        with st.container(border=True):
            st.markdown("### 🧠 Neural Vision")
            st.markdown("State-of-the-art Convolutional Neural Networks trained specifically for high-accuracy Braille dot recognition.")
            
    with col2:
        with st.container(border=True):
            st.markdown("### 🤖 Agentic Co-Pilots")
            st.markdown("RAG Assistants and Smart OCR correction agents powered by Google Gemini to ensure absolute accuracy.")
            
    with col3:
        with st.container(border=True):
            st.markdown("### 🌐 Omni-Format")
            st.markdown("Seamlessly process high-resolution images, live optical feeds, semantic text, and enterprise-scale DOCX pipelines.")
        
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="border-radius: 20px; overflow: hidden; position: relative; height: 300px; background: linear-gradient(135deg, rgba(30, 58, 138, 0.8) 0%, rgba(139, 92, 246, 0.8) 100%); display: flex; align-items: center; justify-content: center; box-shadow: 0 10px 30px rgba(0,0,0,0.5); border: 1px solid rgba(255,255,255,0.1);">
        <div style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; background-image: radial-gradient(rgba(255,255,255,0.1) 1px, transparent 1px); background-size: 20px 20px;"></div>
        <div style="text-align: center; z-index: 1;">
            <h2 style="font-size: 3rem; color: #FFFFFF; font-weight: 800; text-shadow: 0 4px 20px rgba(0,0,0,0.5); margin-bottom: 0.5rem;">Empowering Accessibility</h2>
            <p style="color: #E5E7EB; font-size: 1.2rem; font-weight: 300;">Breaking down barriers with machine intelligence.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

elif page == "🤖 Document Assistant":
    st.markdown("<h1 class='main-title' style='font-size: 3rem;'>Document <span class='gradient-text'>Assistant</span></h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Chat with your documents using an Agentic LLM, with Braille translations.</p>", unsafe_allow_html=True)
    
    if not HAS_GENAI:
        st.error("🚨 The `google-generativeai` package is missing! Please install it by running `pip install google-generativeai` in your terminal to use this feature.")
    elif not st.session_state.get('gemini_api_key'):
        st.warning("Please enter your free Gemini API Key in the sidebar configuration to unlock the AI Assistant.")
    else:
        with st.container(border=True):
            st.markdown("### Document Ingestion")
            docx_file = st.file_uploader("Upload a DOCX Document to chat with:", type=["docx"])

            if docx_file:
                # Initialize Gemini Model
                llm = genai.GenerativeModel('gemini-2.5-flash')
                
                # Extract Text from DOCX
                if "doc_text" not in st.session_state or st.session_state.get("last_uploaded") != docx_file.name:
                    with st.spinner("Extracting document text..."):
                        doc = docx.Document(docx_file)
                        full_text = "\\n".join([para.text for para in doc.paragraphs])
                        st.session_state.doc_text = full_text
                        st.session_state.last_uploaded = docx_file.name
                        st.session_state.chat_history = []
                
                st.success("Document analyzed and LLM configured! Ask a question below.")

        if "doc_text" in st.session_state:
            st.markdown("### Agentic Chat")
            
            # Display Chat History
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if message["role"] == "assistant":
                        # Display Braille for assistant's response
                        braille_res = english_to_braille(message["content"])
                        st.markdown(f"<div style='font-size: 2rem; color: #34D399; letter-spacing: 2px; margin-top: 1rem;'>{braille_res}</div>", unsafe_allow_html=True)

            # Chat Input
            prompt = st.chat_input("Ask a question about the document...")
            
            if prompt:
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Analyzing context..."):
                        # Combine document text and prompt
                        context_prompt = f"Here is the document context:\\n\\n{st.session_state.doc_text}\\n\\nBased ONLY on the document context above, answer this question: {prompt}"
                        try:
                            response = llm.generate_content(context_prompt)
                            bot_reply = response.text
                            st.markdown(bot_reply)
                            
                            # Braille output
                            braille_res = english_to_braille(bot_reply)
                            st.markdown(f"<div style='font-size: 2rem; color: #34D399; letter-spacing: 2px; margin-top: 1rem;'>{braille_res}</div>", unsafe_allow_html=True)
                            
                            st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})
                        except Exception as e:
                            st.error(f"Error calling LLM: {e}")


elif page == "🌌 Neural Image Analysis":
    st.markdown("<h1 class='main-title' style='font-size: 3rem;'>Neural <span class='gradient-text'>Analysis</span></h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Execute deep learning inference on visual Braille patterns</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        with st.container(border=True):
            st.markdown("### Input Tensor")
            uploaded_file = st.file_uploader("Inject visual data (.jpg, .png)", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            
            if uploaded_file:
                image = Image.open(uploaded_file).convert('L')
                st.image(image, use_column_width=True)
            
    with col2:
        with st.container(border=True):
            st.markdown("### Inference Output")
            
            if uploaded_file:
                if st.button("Initialize Neural Sequence"):
                    if model is None:
                        st.error("System Error: Neural network offline.")
                    else:
                        img_array = np.array(image)
                        
                        with st.spinner("Executing convolutional layers..."):
                            time.sleep(0.5)
                            pred_char, conf = smart_predict(img_array, model)
                        
                        st.markdown(f"""
                        <div style='text-align: center; margin-top: 1rem;'>
                            <div style='font-size: 6rem; font-weight: 800; line-height: 1; margin-bottom: 1rem; background: linear-gradient(135deg, #34D399 0%, #3B82F6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
                                {pred_char.upper()}
                            </div>
                            <div style='display: inline-block; background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); padding: 0.8rem 2rem; border-radius: 30px;'>
                                <span style='color: #A7F3D0; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 2px;'>Confidence Level</span><br>
                                <span style='color: #34D399; font-size: 1.5rem; font-weight: 700;'>{conf*100:.2f}%</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.info("Awaiting visual data injection...")

elif page == "👁️ Live Optical Feed":
    st.markdown("<h1 class='main-title' style='font-size: 3rem;'>Live <span class='gradient-text'>Optical</span> Feed</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Real-time sensory capture with optional Smart OCR Correction</p>", unsafe_allow_html=True)
    
    with st.container(border=True):
        camera_image = st.camera_input("Initialize optical sensor")
        
        smart_correction = st.toggle("Enable AI Smart OCR Correction", value=True)
        if smart_correction and not st.session_state.get('gemini_api_key'):
            st.warning("⚠️ Smart Correction requires an API Key. Please add it in the sidebar.")
    
    if camera_image is not None:
        image = Image.open(camera_image)
        with st.spinner("Engaging OCR engine..."):
            extracted_text = extract_text_from_image(image)
            final_text = extracted_text
        
        if extracted_text and not extracted_text.startswith("OCR Error"):
            
            if smart_correction and st.session_state.get('gemini_api_key') and HAS_GENAI:
                with st.spinner("AI Agent correcting OCR errors..."):
                    llm = genai.GenerativeModel('gemini-2.5-flash')
                    prompt = f"You are a proofreader. The following text was extracted from an image using OCR and may contain spelling mistakes or missed characters. Please correct ONLY the obvious OCR errors and output ONLY the corrected text. Do not add any extra commentary or explanations.\\n\\nRaw OCR Text: {extracted_text}"
                    try:
                        response = llm.generate_content(prompt)
                        final_text = response.text.strip()
                    except Exception as e:
                        st.error(f"AI Correction failed: {e}")
            
            col1, col2 = st.columns(2, gap="large")
            with col1:
                with st.container(border=True):
                    st.markdown(f"### 📝 Extracted Syntax {'(AI Corrected)' if final_text != extracted_text else ''}")
                    st.info(final_text)
                    if final_text != extracted_text:
                        st.markdown("<p style='color: #6B7280; font-size: 0.9rem;'>Original OCR Output:</p>", unsafe_allow_html=True)
                        st.code(extracted_text)
            
            with col2:
                with st.container(border=True):
                    st.markdown("### ✨ Braille Render")
                    braille_output = english_to_braille(final_text)
                    st.markdown(f"<div style='font-size: 2.5rem; letter-spacing: 5px; color: #34D399;'>{braille_output}</div>", unsafe_allow_html=True)
                
        elif extracted_text.startswith("OCR Error"):
            st.error(extracted_text)

elif page == "💬 Semantic Text Engine":
    st.markdown("<h1 class='main-title' style='font-size: 3rem;'>Semantic <span class='gradient-text'>Engine</span></h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Instantaneous translation from structured text to standardized Braille</p>", unsafe_allow_html=True)
    
    with st.container(border=True):
        text_input = st.text_area("Input linguistic data", height=200, placeholder="Initiate text stream...", label_visibility="collapsed")
    
    if text_input:
        braille_output = english_to_braille(text_input)
        st.markdown(f"<div class='braille-output'>{braille_output}</div>", unsafe_allow_html=True)

elif page == "📄 Batch Document Engine":
    st.markdown("<h1 class='main-title' style='font-size: 3rem;'>Batch <span class='gradient-text'>Processor</span></h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Enterprise-scale document compilation into tactile formats</p>", unsafe_allow_html=True)
    
    with st.container(border=True):
        st.markdown("<div style='text-align: center;'><h3 style='margin-bottom: 2rem;'>Load DOCX Payload</h3></div>", unsafe_allow_html=True)
        docx_file = st.file_uploader("", type=["docx"], label_visibility="collapsed")
        
        if docx_file is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Execute Batch Translation Sequence"):
                with st.spinner("Compiling document nodes..."):
                    time.sleep(1)
                    try:
                        braille_docx_io = process_docx_to_braille(docx_file)
                        st.success("Sequence completed. Binary ready for extraction.")
                        
                        st.download_button(
                            label="EXTRACT BRAILLE PAYLOAD",
                            data=braille_docx_io,
                            file_name="visionary_output.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                        )
                    except Exception as e:
                        st.error(f"Critical Sequence Error: {e}")

elif page == "🇮🇳 Indic Localization":
    st.markdown("<h1 class='main-title' style='font-size: 3rem;'>Indic <span class='gradient-text'>Localization</span></h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Devanagari script mapped to Bharati Braille architecture</p>", unsafe_allow_html=True)
    
    with st.container(border=True):
        hindi_input = st.text_area("Input Devanagari Stream", height=200, placeholder="यहाँ डेटा प्रविष्ट करें...", label_visibility="collapsed")
    
    if hindi_input:
        braille_output = hindi_to_braille(hindi_input)
        st.markdown(f"<div class='braille-output'>{braille_output}</div>", unsafe_allow_html=True)
