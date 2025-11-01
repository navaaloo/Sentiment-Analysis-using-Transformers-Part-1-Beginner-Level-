# =========================
# Sentiment Analysis Streamlit App
# Part 1 – Beginner Level (Transformer Foundation)
# =========================

# ---------- INSTALL DEPENDENCIES ----------
# Run once in terminal before running app:
# pip install streamlit transformers datasets torch scikit-learn matplotlib pandas tqdm

# ---------- IMPORTS ----------
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")

# ---------- APP TITLE ----------
st.set_page_config(page_title="Sentiment Analysis - Transformers", layout="wide")
st.title("🤖 Sentiment Analysis using Transformers (Beginner Level)")
st.write("This app demonstrates sentiment analysis using a pre-trained Transformer model (DistilBERT) and compares it with a Logistic Regression baseline.")

# ---------- SIDEBAR OPTIONS ----------
st.sidebar.header("Options")
run_full_demo = st.sidebar.checkbox("Run Full Comparison (with IMDB dataset)", value=False)

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_transformer():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
        max_length=512,
        padding=True
    )

classifier = load_transformer()

# ---------- USER INPUT ----------
st.subheader("Try it Yourself")
user_input = st.text_area("Enter a customer review here:", "I absolutely loved this product! It works perfectly and exceeded my expectations.")

if st.button("Analyze Sentiment"):
    with st.spinner("Analyzing..."):
        result = classifier(user_input)[0]
    st.success(f"**Sentiment:** {result['label']}  \n**Confidence:** {result['score']:.2f}")

# ---------- OPTIONAL FULL ANALYSIS ----------
if run_full_demo:
    st.subheader("📊 Running Full Sentiment Analysis on IMDB Dataset")

    with st.spinner("Loading dataset..."):
        dataset = load_dataset("imdb")
        train_df = pd.DataFrame(dataset["train"]).sample(2000, random_state=42)
        test_df = pd.DataFrame(dataset["test"]).sample(500, random_state=42)

    # Transformer predictions
    st.info("Running DistilBERT on test set...")
    test_df["transformer_pred"] = [classifier(t)[0]["label"] for t in test_df["text"]]

    # Logistic Regression baseline
    st.info("Training Logistic Regression baseline...")
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, train_df["label"])
    lr_preds = lr.predict(X_test)
    test_df["logreg_pred"] = lr_preds

    # Compare results
    def label_to_binary(label):
        return 1 if label == "POSITIVE" else 0

    transformer_acc = accuracy_score(test_df["label"], test_df["transformer_pred"].map(label_to_binary))
    logreg_acc = accuracy_score(test_df["label"], test_df["logreg_pred"])

    st.write(f"### ⚙️ Accuracy Comparison")
    st.write(f"- **Transformer (DistilBERT):** {transformer_acc:.4f}")
    st.write(f"- **Logistic Regression:** {logreg_acc:.4f}")

    # Plot sentiment distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    test_df["transformer_pred"].value_counts().plot(
        kind="bar",
        color=["lightgreen", "salmon"],
        title="Sentiment Distribution (Transformer Predictions)",
        ax=ax
    )
    st.pyplot(fig)

    # Classification report
    st.write("### Classification Report (Transformer)")
    report = classification_report(
        test_df["label"],
        test_df["transformer_pred"].map(label_to_binary),
        output_dict=True
    )
    st.dataframe(pd.DataFrame(report).transpose())

    # Summary
    st.success(f"""
    **Summary:**
    - Dataset: IMDB (real customer/movie reviews)
    - Model: `distilbert-base-uncased-finetuned-sst-2-english`
    - Baseline: Logistic Regression (TF-IDF)
    - Transformer Accuracy: {transformer_acc:.4f}
    - Logistic Regression Accuracy: {logreg_acc:.4f}
    
    Transformers outperform simple ML baselines because they capture context and semantics from large-scale pretraining.
    """)



