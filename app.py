import streamlit as st
from transformers import pipeline
import PyPDF2
from io import BytesIO

# ---------- Helpers ----------

@st.cache_resource
def load_model():
    # Loads once and reuses
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_model()

def read_pdf(file):
    """Extract text from a PDF file-like object."""
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += "\n" + t
        return text.strip()
    except Exception as e:
        st.error(f"Could not read PDF: {e}")
        return ""

def chunk_text(text, max_words=450):
    """Yield chunks of text with up to max_words words (roughly within model limits)."""
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i+max_words])

def summarize_long_text(text, length_choice="Medium"):
    length_choice = (length_choice or "Medium").lower()
    if length_choice == "short":
        max_len, min_len = 100, 30
    elif length_choice == "long":
        max_len, min_len = 220, 80
    else:
        max_len, min_len = 140, 50  # Medium

    # Summarize chunk by chunk
    chunks = list(chunk_text(text))
    if not chunks:
        return ""

    partial_summaries = []
    for ch in chunks:
        out = summarizer(ch, max_length=max_len, min_length=min_len, do_sample=False)
        partial_summaries.append(out[0]["summary_text"])

    combined = " ".join(partial_summaries)

    # If many chunks, compress once more
    if len(chunks) > 1 and len(combined.split()) > 200:
        out = summarizer(combined, max_length=max_len, min_length=min_len, do_sample=False)
        combined = out[0]["summary_text"]

    return combined.strip()

# ---------- UI ----------

st.set_page_config(page_title="AI Notes Summarizer", layout="wide")
st.title("📘 AI Notes Summarizer")
st.caption("Paste text or upload a PDF. Get a concise AI-generated summary.")

col1, col2 = st.columns([3, 2])

with col1:
    mode = st.radio("Input type", ["Paste Text", "Upload PDF"], horizontal=True)

    input_text = ""
    if mode == "Paste Text":
        input_text = st.text_area("✍️ Paste your notes here", height=220, placeholder="Paste or type long notes...")
    else:
        uploaded = st.file_uploader("📂 Upload a PDF", type=["pdf"])
        if uploaded:
            input_text = read_pdf(uploaded)
            if input_text:
                st.success("PDF loaded. Extracted text from pages.")
            else:
                st.warning("No selectable text found. If your PDF is scanned, use an OCR tool to convert it to text.")

    length_choice = st.selectbox("Summary length", ["Short", "Medium", "Long"], index=1)

    summarize_btn = st.button("✨ Summarize")

    if summarize_btn:
        if input_text.strip():
            with st.spinner("Generating summary..."):
                summary = summarize_long_text(input_text, length_choice)
            if summary:
                st.subheader("📌 Summary")
                st.write(summary)
                st.download_button("⬇️ Download summary.txt", data=summary, file_name="summary.txt")
            else:
                st.warning("I couldn't create a summary from the given input.")
        else:
            st.warning("Please provide text or upload a PDF first.")

with col2:
    st.markdown("### Tips")
    st.markdown("- Use **Paste Text** for fastest results.")
    st.markdown("- For long PDFs, the app summarizes in **chunks** and then compresses.")
    st.markdown("- If a PDF is **scanned**, use an OCR tool to convert it to text.")
    st.markdown("- First run downloads model files; subsequent runs are faster.")
    st.markdown("— Built with **Streamlit** + **Hugging Face Transformers**")