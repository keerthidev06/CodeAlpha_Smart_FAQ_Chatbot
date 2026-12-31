import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CodeAlpha FAQ Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 Smart FAQ Chatbot")
st.caption("Ask a question and get the closest answer from our FAQ knowledge base.")

# Sample topic: Student / internship support. Edit these pairs for another topic.
FAQS = [
    ("What is an internship?",
     "An internship is a short-term learning experience that helps students gain practical skills and workplace exposure."),
    ("How do I apply for an internship?",
     "Prepare your resume, review the internship requirements, and submit your application through the official application channel."),
    ("What skills are useful for an AI internship?",
     "Python, basic mathematics, data handling, machine learning concepts, and problem-solving are useful skills."),
    ("What is artificial intelligence?",
     "Artificial intelligence is a field of computing that develops systems capable of performing tasks that usually require human intelligence."),
    ("What is machine learning?",
     "Machine learning is a branch of AI in which computers learn patterns from data and use them to make predictions or decisions."),
    ("What is NLP?",
     "Natural Language Processing (NLP) is a field of AI that helps computers process, understand, and work with human language."),
    ("What is Python?",
     "Python is a high-level programming language widely used in automation, web development, data science, and AI."),
    ("How can I create a GitHub repository?",
     "Sign in to GitHub, select New repository, enter a repository name, choose visibility, and create the repository."),
    ("How do I run a Streamlit application?",
     "Install Streamlit and run the application from the terminal using: streamlit run app.py"),
    ("What is a resume?",
     "A resume is a concise document describing your education, skills, projects, achievements, and experience."),
    ("How do I prepare for an interview?",
     "Understand the role, revise your fundamentals, practise explaining your projects, and prepare clear examples of your work."),
    ("What is a project README file?",
     "A README explains what a project does, its features, installation steps, how to run it, and other useful information."),
]

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

questions = [item[0] for item in FAQS]
answers = [item[1] for item in FAQS]

@st.cache_resource
def build_search_model(question_list):
    cleaned_questions = [preprocess(q) for q in question_list]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(cleaned_questions)
    return vectorizer, matrix

vectorizer, faq_matrix = build_search_model(questions)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("About this project")
    st.write("This chatbot uses NLP preprocessing, TF-IDF vectorization, and cosine similarity to find the closest FAQ.")
    st.write(f"**Knowledge base:** {len(FAQS)} FAQs")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_question = st.chat_input("Type your question here...")
if user_question:
    st.session_state.chat_history.append({"role": "user", "content": user_question})

    cleaned_question = preprocess(user_question)
    if not cleaned_question:
        answer = "Please enter a meaningful question."
    else:
        query_vector = vectorizer.transform([cleaned_question])
        scores = cosine_similarity(query_vector, faq_matrix)[0]
        best_index = int(scores.argmax())
        best_score = float(scores[best_index])

        # Threshold avoids confidently returning an unrelated FAQ.
        if best_score >= 0.18:
            answer = answers[best_index]
            answer += f"\n\n_(FAQ match confidence: {best_score:.0%})_"
        else:
            answer = "Sorry, I couldn't find a close match in my FAQ knowledge base. Please rephrase your question or ask about AI, Python, internships, GitHub, or interviews."

    st.session_state.chat_history.append({"role": "assistant", "content": answer})
    st.rerun()

st.divider()
st.caption("Built as a CodeAlpha AI internship project: FAQ Chatbot.")
