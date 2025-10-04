🧠 Mental Health Chatbot (NLP + Emotion Classification)

This project implements a Mental Health Chatbot using Natural Language Processing (NLP) and Machine Learning.
The chatbot analyzes user text, predicts their emotion, and responds empathetically.

📌 Features

Uses TF-IDF Vectorization + Logistic Regression for emotion classification

Trained on the Emotion Dataset (Emotion_final.csv)

Supports 7 emotions: joy, sadness, anger, fear, love, surprise, disgust

Interactive chatbot loop that gives emotion-based responses

📂 Dataset

The project uses the Emotion Dataset:
🔗 Download Emotion_final.csv from Kaggle

Place the file in your project root directory:

Emotion_final.csv

🚀 Installation

Clone this repository or copy project files.

Install dependencies:

pip install -r requirements.txt


Ensure Emotion_final.csv is in the same folder as your notebook/script.

🛠 Requirements

requirements.txt should include:

pandas
scikit-learn

▶️ Usage

Run the script:

python chatbot.py


Example interaction:

Chatbot is ready! Type 'quit' to exit.

You: I feel so hopeless today
Bot: I'm sorry to hear that. Want to talk about it? 💙

You: I just got a new job!
Bot: That's wonderful! Tell me more about it 😊

📊 Model

Vectorizer: TfidfVectorizer

Classifier: LogisticRegression (max_iter=200)

Accuracy: ~92% on test set

💡 Future Improvements

Deploy as a web app with Flask/Streamlit

Integrate deep learning models (BERT, LSTM) for better accuracy

Add context-aware dialogue

✨ This chatbot is for educational purposes only. It is not a replacement for professional mental health support.