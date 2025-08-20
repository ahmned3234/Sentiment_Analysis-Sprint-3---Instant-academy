import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# 🎨 Page setup
st.set_page_config(page_title="Twitter Sentiment Analyzer", page_icon="🐦", layout="centered")

# 🎯 Load Model + Tokenizer
@st.cache_resource
def load_model():
    model_path = "Sentiment_Analysis"  # <-- your folder with the 9 files (config.json, pytorch_model.bin, etc.)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return tokenizer, model

tokenizer, model = load_model()

# 🏷️ Header
st.title("🐦 Twitter Sentiment Analysis")
st.markdown("Paste a tweet below and analyze its sentiment using a fine-tuned RoBERTa model.")

# ✍️ Input
tweet_text = st.text_area("Enter Tweet:", placeholder="Type or paste a tweet here...")

# 🔍 Predict button
if st.button("Analyze Tweet"):
    if tweet_text.strip() == "":
        st.warning("⚠️ Please enter a tweet first.")
    else:
        # Preprocess
        inputs = tokenizer(tweet_text, return_tensors="pt", truncation=True, padding=True)

        # Inference
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_class].item()

        # Sentiment mapping (change labels if needed)
        label_map = {0: ("Negative", "❌", "red"), 
                     1: ("Neutral", "😐", "gray"), 
                     2: ("Positive", "✅", "green")}

        sentiment, emoji, color = label_map[pred_class]

        # 🎨 Result card
        st.markdown(
            f"""
            <div style='
                background-color:{color};
                color:white;
                padding:20px;
                border-radius:15px;
                text-align:center;
                font-size:24px;
                font-weight:bold;
            '>
            {emoji} Sentiment: {sentiment} <br>
            🔒 Confidence: {confidence*100:.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

# Footer
st.markdown("---")
st.caption("Built with ❤️ using Streamlit + RoBERTa")
