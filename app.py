import os

import streamlit as st
from groq import Groq
from pypdf import PdfReader

MODEL = "llama-3.3-70b-versatile"

TASKS = {
    "ATS Match Analysis": (
        "You are an expert resume reviewer and ATS specialist. Compare the resume with the job "
        "description. Respond in Markdown with these sections: ## Match Score (out of 100, with a "
        "one-line reason), ## Matching Skills, ## Missing Skills & Keywords, ## Strengths, "
        "## Weaknesses, ## Top 5 Actionable Improvements."
    ),
    "Tailor Resume to Job": (
        "You are a professional resume writer. Rewrite the resume so it is tailored to the job "
        "description. Keep only facts present in the original resume; do not invent experience. "
        "Output the full tailored resume in clean Markdown, then a short list of the changes made."
    ),
    "Cover Letter": (
        "You are a career coach. Write a concise, professional, and personalized cover letter "
        "(about 250-300 words) for the candidate applying to the job. Use only facts from the "
        "resume. Output only the letter."
    ),
    "Improve Bullet Points": (
        "You are a resume coach. Rewrite the experience and project bullet points in the resume "
        "using strong action verbs and measurable impact where the resume supports it. Group the "
        "output by role or project. Output in Markdown."
    ),
}


def get_api_key():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    return key


def extract_text(uploaded_file):
    if uploaded_file.type == "application/pdf":
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def run_task(client, system_prompt, resume, job_description):
    user_prompt = (
        f"RESUME:\n{resume}\n\n"
        f"JOB DESCRIPTION:\n{job_description or 'Not provided.'}"
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
    )
    return response.choices[0].message.content


st.set_page_config(page_title="AI Resume Assistant", page_icon="📄", layout="wide")
st.title("📄 AI Resume Assistant")
st.caption("Powered by Groq + Llama 3.3")

# Sidebar: API key and task selection
with st.sidebar:
    st.header("Settings")
    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API Key", type="password")
    else:
        st.success("Groq API key loaded")
    task = st.selectbox("What do you want to do?", list(TASKS.keys()))

# Main inputs
col1, col2 = st.columns(2)
with col1:
    st.subheader("Your Resume")
    uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    resume_text = st.text_area("Or paste your resume here", height=300)

with col2:
    st.subheader("Job Description")
    job_description = st.text_area("Paste the job description", height=360)

if st.button("Run Assistant", type="primary", use_container_width=True):
    resume = resume_text.strip()
    if uploaded is not None:
        resume = extract_text(uploaded).strip() or resume

    if not api_key:
        st.error("Please provide a Groq API key.")
    elif not resume:
        st.error("Please upload or paste your resume.")
    elif task != "Improve Bullet Points" and not job_description.strip():
        st.error("Please paste a job description for this task.")
    else:
        try:
            client = Groq(api_key=api_key)
            with st.spinner("Thinking..."):
                result = run_task(client, TASKS[task], resume, job_description)
            st.divider()
            st.markdown(result)
            st.download_button(
                "Download result",
                data=result,
                file_name="resume_assistant_output.md",
                mime="text/markdown",
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
