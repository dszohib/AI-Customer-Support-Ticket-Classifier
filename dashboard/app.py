import streamlit as st
import sys
import os

sys.path.append(os.path.abspath("src"))

from predict import predict_ticket

st.set_page_config(page_title="AI Support Ticket Classifier", layout="centered")

st.title("📩 AI Customer Support Ticket Classifier")
st.write("This app predicts the **Category** and **Priority** of customer support tickets using NLP + ML.")

ticket_text = st.text_area("Enter your support ticket text:", height=150)

if st.button("Predict"):
    if ticket_text.strip() == "":
        st.warning("⚠️ Please enter ticket text.")
    else:
        category, priority = predict_ticket(ticket_text)

        st.success("✅ Prediction Completed!")
        st.subheader("📌 Results")
        st.write(f"**Category:** {category}")
        st.write(f"**Priority:** {priority}")
