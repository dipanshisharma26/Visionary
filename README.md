# 🌌 Visionary - AI Braille Engine

Visionary is a state-of-the-art accessibility suite powered by deep learning and LLMs, designed to bridge the gap between digital content and tactile Braille communication.

## 🚀 Key Features

* **🧠 Neural Image Analysis**: Execute deep learning inference on visual Braille patterns using a custom-trained Convolutional Neural Network (CNN).
* **👁️ Live Optical Feed**: Real-time sensory capture with OCR and optional Smart AI correction powered by Google Gemini.
* **🤖 Document Assistant**: Upload `.docx` documents and chat with them using an agentic LLM (Gemini 2.5), complete with instant Braille translation of responses.
* **📄 Batch Document Engine**: Translate entire enterprise-scale `.docx` documents into tactile Braille format in batch mode.
* **💬 Semantic Text Engine**: Instant mapping of structured English text streams to standardized Braille.
* **🇮🇳 Indic Localization**: Devanagari script mapped directly to the Bharati Braille architecture.

---

## 🛠️ Tech Stack & Architecture

* **Frontend/UI**: [Streamlit](https://streamlit.io/)
* **Deep Learning Engine**: TensorFlow / Keras (CNN)
* **Computer Vision**: OpenCV (Hough Circles & image preprocessing), Pillow
* **AI Copilot & OCR Correction**: Google Generative AI (Gemini 2.5 Flash API)
* **OCR**: Tesseract OCR
* **Document Processing**: `python-docx`

---

## 📦 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/dipanshisharma26/Visionary.git
   cd Visionary
   ```

2. **Install dependencies**:
   ```bash
   pip install streamlit numpy opencv-python Pillow tensorflow python-docx google-generativeai pytesseract
   ```

3. **Install Tesseract OCR (Optional for OCR Fallback)**:
   * Windows: Install Tesseract to `C:\Program Files\Tesseract-OCR\tesseract.exe`.
   * Linux: `sudo apt-get install tesseract-ocr`

4. **Launch the Application**:
   ```bash
   streamlit run app.py
   ```
