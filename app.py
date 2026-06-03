import streamlit as st
import pickle
import pandas as pd
import re
from PyPDF2 import PdfReader
from docx import Document
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt_tab')
nltk.download('punkt')

# Ensure NLP assets are available locally
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

def clean_text(text):
    return text
# Load the saved Hybrid Model components [cite: 75]
with open('main_resume_model.pkl', 'rb') as f:
    model_assets = pickle.load(f)

vectorizer = model_assets["vectorizer"]

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

def extract_text(file):
    if file.name.endswith('.pdf'):
        reader = PdfReader(file)
        return " ".join([page.extract_text() for page in reader.pages])
    elif file.name.endswith('.docx'):
        doc = Document(file)
        return " ".join([para.text for para in doc.paragraphs])
    return ""

# UI Design 
st.set_page_config(page_title="Hybrid AI Resume Screener", layout="wide")
st.title("📄 Hybrid AI-Powered Resume Screening System")
st.write("Ensuring Transparency, Fairness, and Accuracy in Recruitment [cite: 3, 9]")

# Sidebar for Rule-Based Criteria [cite: 5, 62, 108]
st.sidebar.header("Rule-Based Eligibility Filters")
required_skill = st.sidebar.text_input("Mandatory Skill (e.g., Python)", "Python").lower()
min_score_threshold = st.sidebar.slider("Minimum Relevance Score %", 0, 100, 40)

# Main Inputs
col1, col2 = st.columns(2)
with col1:
    jd_input = st.text_area("Step 1: Paste Job Description", height=200)
with col2:
    uploaded_resumes = st.file_uploader("Step 2: Upload Resumes (PDF/DOCX)", accept_multiple_files=True)

if st.button("Run Hybrid Screening"):
    if jd_input and uploaded_resumes:
        processed_data = []
        clean_jd = clean_text(jd_input)
        
        for file in uploaded_resumes:
            raw_text = extract_text(file)
            cleaned_resume = clean_text(raw_text)
            
            # --- LAYER 1: Rule-Based Filtering [cite: 5, 62, 80] ---
            if required_skill not in cleaned_resume:
                status = "Rejected"
                score = 0
                reason = f"Missing mandatory skill: {required_skill}"
            else:
                # --- LAYER 2: ML-Based Ranking [cite: 5, 66, 82, 110] ---
                tfidf_matrix = vectorizer.fit_transform([cleaned_resume, clean_jd])
                score = round(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100, 2)
                
                # Classification [cite: 67, 88, 116]
                if score >= 70: status = "Fit"
                elif score >= min_score_threshold: status = "Partial Fit"
                else: status = "Not Fit"
                reason = "Passed eligibility; scored via semantic match"

            processed_data.append({
                "Candidate Name": file.name,
                "Match Score %": score,
                "Status": status,
                "Justification": reason
            })

        # Display Result Table [cite: 72, 90]
        results_df = pd.DataFrame(processed_data).sort_values(by="Match Score %", ascending=False)
        st.subheader("Ranked Candidates")
        st.table(results_df)
    else:
        st.warning("Please provide both a Job Description and Resumes.")