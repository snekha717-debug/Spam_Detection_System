import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# --- 1. UI SETUP ---
st.set_page_config(page_title="Spam Detector", page_icon="🛡️")
st.title("🛡️ Smart Spam Detector")
st.write("Type a message below to see if our AI thinks it's Spam or Ham!")

# --- 2. TRAIN THE MODEL (Cached for speed) ---
# We use @st.cache_resource so the app only trains the model once when it loads
@st.cache_resource
def load_and_train_model():
    data = {
        'message': [
            "Win a free iPhone now! Click here.",
            "Hey, are we still on for lunch today?",
            "URGENT: Your bank account has been compromised. Log in to verify.",
            "Please find the attached meeting notes from yesterday.",
            "Cheap loans available, no credit check required!",
            "Can you pick up some milk on the way home?",
            "Congratulations! You've been selected for a $1000 gift card."
        ],
        'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam']
    }
    df = pd.DataFrame(data)
    model = make_pipeline(CountVectorizer(), MultinomialNB())
    model.fit(df['message'], df['label'])
    return model

model = load_and_train_model()

# --- 3. THE WEB INTERFACE ---
# Create a text box for user input
user_message = st.text_area("Paste your email or text message here:", height=150)

# Create a button to trigger the analysis
if st.button("Analyze Message"):
    if user_message.strip() == "":
        st.warning("Please enter a message first!")
    else:
        # Make the prediction
        prediction = model.predict([user_message])[0]
        
        # Display the results on the webpage
        st.markdown("---")
        if prediction == 'spam':
            st.error("🚨 **WARNING:** This message looks like SPAM!")
        else:
            st.success("✅ **SAFE:** This looks like a normal 'Ham' message.")