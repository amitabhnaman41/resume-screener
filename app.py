import pdfplumber
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract_text(file):
    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)

def show_ranking(job_description, resumes, title):
    all_texts = [job_description] + [text for name, text in resumes]
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(all_texts)
    scores = cosine_similarity(vectors[0:1], vectors[1:])[0]
    ranked = sorted(zip(resumes, scores), key=lambda item: item[1], reverse=True)

    st.subheader(title)
    for rank, ((name, text), score) in enumerate(ranked, start=1):
        st.write(f"{rank}. {name} - Match: {score * 100:.1f}%")
        with st.expander(name + " ka text dekho"):
            st.text_area("Nikla hua text", text, height=250, key=title + name)

st.title("Resume Screening System")

job_description = st.text_area(
    "Job Description yahan paste karo",
    height=150,
    placeholder="Example: Python, SQL, Excel, communication skills chahiye",
)

if st.button("Try sample data"):
    sample_job = job_description.strip() or "Python SQL Excel communication data analysis"
    sample_resumes = [
        ("Rahul - Data Analyst.pdf", "Python SQL Excel data analysis communication reports dashboards"),
        ("Priya - Web Developer.pdf", "HTML CSS JavaScript React website design frontend"),
        ("Amit - IT Support.pdf", "Windows troubleshooting Excel communication hardware software support"),
    ]
    st.info("Sample data chal raha hai. Job: " + sample_job)
    show_ranking(sample_job, sample_resumes, "Sample Ranking")

files = st.file_uploader(
    "Resume PDF upload karo", type="pdf", accept_multiple_files=True
)

if files and job_description.strip():
    resumes = []
    for file in files:
        try:
            text = extract_text(file)
        except Exception:
            st.error(file.name + " read nahi ho payi.")
            continue
        if text.strip():
            resumes.append((file.name, text))
        else:
            st.warning(file.name + " me text nahi mila. Shayad ye scanned PDF hai.")
    if resumes:
        show_ranking(job_description, resumes, "Resume Ranking")
elif files:
    st.info("Ranking ke liye upar Job Description bhi likho.")
    
