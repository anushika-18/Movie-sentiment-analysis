import re
import joblib
import numpy as np
import streamlit as st

@st.cache_resource
def load():
    return joblib.load("model.joblib")

saved = load()
W1, b1, W2, b2, W3, b3 = saved["weights"]

def predict(review):
    text = re.sub(r"<br\s*/?>", " ", review.lower())
    x = saved["vectorizer"].transform([text]).toarray()
    h = np.maximum(0, x @ W1 + b1)                  # ReLU layer 1
    h = np.maximum(0, h @ W2 + b2)                  # ReLU layer 2
    z = h @ W3 + b3
    return float(1 / (1 + np.exp(-z[0, 0])))        # sigmoid

st.title("Movie Review Sentiment Analyzer")
review = st.text_area("Write a movie review (in English)", height=150)

if st.button("Analyze"):
    if not review.strip():
        st.warning("Please type a review first.")
    else:
        p = predict(review)
        if p > 0.5:
            st.success(f"Positive ({p:.0%})")
        else:
            st.error(f"Negative ({1 - p:.0%})")
