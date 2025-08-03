import streamlit as st
import pickle
import re

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Text cleaning function
def clean_text(text):
    text = text.replace("<br />", " ")
    text = re.sub(r'<.*?>', '', text)
    return text.lower().strip()

# Streamlit UI
st.set_page_config(page_title="🎬 Sentiment Analysis", layout="centered")

st.markdown("""
    <div style="background-color: #1c1e24; padding: 25px 20px; border-radius: 12px; 
                box-shadow: 0 0 10px rgba(0,0,0,0.2);">
        <h2 style="color: #F4F4F4; text-align: center; font-family: 'Segoe UI', sans-serif;">
            🎬 Movie Review Sentiment Analysis
        </h2>
        <p style="color: #B0B0B0; text-align: center; font-size: 16px;">
            Analyze IMDb movie reviews using a trained machine learning model
        </p>
    </div>
    <br>
""", unsafe_allow_html=True)

user_input = st.text_area("✍️ Write your movie review here...", height=160)

if st.button("🔎 Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text to analyze!")
    else:
        cleaned_input = clean_text(user_input)
        transformed_input = vectorizer.transform([cleaned_input])
        prediction = model.predict(transformed_input)[0]

        if prediction == 'positive':
            st.markdown("""
                <div style="
                    background-color: #d4edda;
                    color: #155724;
                    border-radius: 10px;
                    padding: 15px;
                    text-align: center;
                    font-size: 20px;
                    font-weight: 600;
                    box-shadow: 0 2px 8px rgba(21, 87, 36, 0.4);
                ">
                    ✅ This review expresses a <span style="color:#2e7d32;">Positive</span> sentiment! 😄
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div style="
                    background-color: #f8d7da;
                    color: #721c24;
                    border-radius: 10px;
                    padding: 15px;
                    text-align: center;
                    font-size: 20px;
                    font-weight: 600;
                    box-shadow: 0 2px 8px rgba(114, 28, 36, 0.4);
                ">
                    ❌ This review expresses a <span style="color:#b71c1c;">Negative</span> sentiment! 😞
                </div>
            """, unsafe_allow_html=True)

st.markdown("""
    <hr style="border-top: 2px solid #00f2fe; margin-top: 40px; margin-bottom: 10px;">
    <div style="text-align: center; font-size: 14px; color: #555;">
        🔍 Developed with by <b>Safayet Ullah</b> | Dept. of CSE, Southeast University
    </div>
""", unsafe_allow_html=True)
