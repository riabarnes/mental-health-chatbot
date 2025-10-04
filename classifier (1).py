#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.read_csv("Emotion_final.csv")

print("Dataset sample:")
print(data.head())

X = data["Text"]
y = data["Emotion"]


vectorizer = TfidfVectorizer(stop_words="english")
X_vectors = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vectors, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Validation Accuracy:", accuracy_score(y_test, y_pred))

responses = {
    "happy": [
        "That's wonderful! 🌸 Keep smiling.",
        "I'm so glad you're feeling good! ✨"
    ],
    "sad": [
        "I'm really sorry you're feeling this way 💙 You're not alone.",
        "That sounds tough... want to share more?"
    ],
    "angry": [
        "I understand your frustration 😔 It's okay to let it out.",
        "That must feel upsetting. I'm here to listen."
    ],
    "fear": [
        "It's okay to feel scared sometimes 🌿",
        "You're not alone, I'm right here with you."
    ],
    "love": [
        "That’s beautiful ❤️ Love makes life brighter.",
        "It’s wonderful to feel love. Cherish it ✨"
    ],
    "surprise": [
        "Wow! That sounds surprising 😮",
        "Life is full of unexpected moments, right?"
    ],
    "neutral": [
        "I see 👂 Go on, tell me more.",
        "I'm listening. What's on your mind?"
    ]
}

def chatbot():
    print("🌼 Mental Health Chatbot 🌼")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit", "bye"]:
            print("Bot: Take care 💖 Remember, you’re never alone.")
            break

        user_vec = vectorizer.transform([user_input])
        predicted_emotion = model.predict(user_vec)[0]

        if predicted_emotion not in responses:
            predicted_emotion = "neutral"

        bot_response = random.choice(responses[predicted_emotion])
        print(f"Bot ({predicted_emotion}): {bot_response}")


if __name__ == "__main__":
    chatbot()


# In[ ]:




