import streamlit as st
import nltk
from nltk.tokenize import sent_tokenize
from PyPDF2 import PdfReader

# Make sure punkt is available (same style as lecturer sample)
nltk.download("punkt", quiet=True)

st.set_page_config(page_title="Text Chunking (NLTK Sentence Tokenizer)", layout="wide")

st.title("Text Chunking Web App (NLTK Sentence Tokenizer)")
st.write("Upload a PDF → extract text → split into sentences → show index 58 to 68 → chunk them.")

# ----------------------------
# Step 1: Upload PDF and read using PdfReader
# ----------------------------
pdf_file = st.file_uploader("Upload PDF file", type=["pdf"])

if pdf_file is None:
    st.info("Please upload a PDF to start.")
    st.stop()

reader = PdfReader(pdf_file)

# ----------------------------
# Step 2: Extract text from PDF
# ----------------------------
full_text = ""
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        full_text += page_text + "\n"

full_text = full_text.strip()

if not full_text:
    st.error("No text extracted. This PDF may be scanned (image-based).")
    st.stop()

st.success(f"PDF loaded! Pages: {len(reader.pages)}")

# ----------------------------
# Run button (lecturer style)
# ----------------------------
if st.button("Run Sentence Tokenizer + Chunking"):

    # ----------------------------
    # Step 3: Split into sentences and show index 58 to 68
    # ----------------------------
    sentences = sent_tokenize(full_text)

    st.subheader("Step 3: Sentence Tokenization")
    st.write(f"Total sentences found: **{len(sentences)}**")

    start_idx = 58
    end_idx = 68

    if len(sentences) <= start_idx:
        st.warning(
            f"This PDF only has {len(sentences)} sentences, so index {start_idx} is not available. "
            "Please upload a longer PDF."
        )
        st.stop()

    sample_sentences = sentences[start_idx : min(end_idx + 1, len(sentences))]

    st.subheader(f"Sample Extracted Text (Sentence Index {start_idx} to {end_idx})")
    for i, s in enumerate(sample_sentences, start=start_idx):
        st.markdown(f"**[{i}]** {s}")

    # ----------------------------
    # Step 4: Semantic sentence chunking (each sentence = 1 chunk)
    # ----------------------------
    st.subheader("Step 4: Semantic Sentence Chunking Output")

    chunk_list = []
    for chunk_no, sent in enumerate(sample_sentences, start=1):
        chunk_list.append({
            "Chunk #": chunk_no,
            "Sentence Chunk": sent
        })

    st.table(chunk_list)

    st.subheader("Chunked Text (Combined)")
    st.write(" ".join(sample_sentences))

