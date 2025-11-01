# 🤖 Sentiment Analysis using Transformers (Part 1 – Beginner Level)

This project demonstrates how to perform sentiment analysis on real customer reviews using a pre-trained Transformer model from Hugging Face.
It includes a Streamlit web app for both single-text prediction and bulk CSV upload for analysis and visualization.

🧠 Project Overview
Goal:
Understand how to apply a Hugging Face pipeline for text classification using pre-trained transformer models.

Task:
Perform Sentiment Analysis on real customer reviews and compare it with a simple baseline.
Focus Area:
Text preprocessing, model inference, and visualization of classification results.

🧩 Features
✅ Single review analysis with real-time prediction
✅ Bulk sentiment analysis from uploaded CSV files
✅ Sentiment distribution bar chart (positive vs negative)
✅ Downloadable CSV of predictions
✅ Comparison summary against baseline model

Tool    Purpose
🛠️ Tools & Libraries
🧠 Transformers (Hugging Face)    Pre-trained NLP model (DistilBERT)
💻 Streamlit    Interactive web app interface
📊 Matplotlib    Visualization of sentiment distribution
📈 Scikit-learn    Simple baseline comparison
🐼 Pandas    Data handling
🔥 Torch    Deep learning backend

🚀 Getting Started
Clone the repository or copy the project files, then install dependencies:
pip install streamlit transformers datasets torch scikit-learn matplotlib pandas tqdm
2️⃣ Run the App
streamlit run app.py
The app will open in your browser (usually at <http://localhost:8501>).

🧾 Dataset
You can use:
IMDB Reviews Dataset
Amazon Product Reviews
Or your own CSV file with a column named text

Example CSV structure:
text
This product is amazing!
Terrible quality and bad service.

📊 Output Example
Single Review Result:
Sentiment: POSITIVE
Confidence: 0.987

Bulk CSV Output:
text prediction confidence
Love this product! POSITIVE 0.999
Waste of money. NEGATIVE 0.995

Sentiment Distribution:
Positive: 68%
Negative: 32%

📈 Comparison with Baseline
A simple Logistic Regression model was also tested for comparison.
DistilBERT achieved significantly higher accuracy and better contextual understanding of sentiment nuances.

Model Accuracy Strength
Logistic Regression ~80% Works well on short text
DistilBERT (Transformer) ~93% Understands context and tone better

💡 Future Improvements
Add multilingual sentiment support
Fine-tune model on domain-specific data
Deploy app on Streamlit Cloud or Hugging Face Spaces

🙏 Acknowledgments
Hugging Face Transformers
Streamlit
DistilBERT Model (SST-2)
