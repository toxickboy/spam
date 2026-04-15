import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# App title
st.title("📧 Email Spam Classifier")

st.write("Enter an email message to check whether it is Spam or Not Spam")

# Input box
email_input = st.text_area("Enter Email Text")

# Button
if st.button("Classify"):

    if email_input.strip() == "":
        st.warning("Please enter some text")
    else:
        # Transform input
        email_vec = vectorizer.transform([email_input])

        # Predict
        prediction = model.predict(email_vec)

        # Output
        if prediction[0] == 1:
            st.error("🚨 Spam Email")
        else:
            st.success("✅ Not Spam")