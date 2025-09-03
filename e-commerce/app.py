import streamlit as st
from dotenv import load_dotenv
import pandas as pd
from faiss_manager import FAISSManager
from gemini_bot import GeminiBot
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*encoder_attention_mask.*")

load_dotenv()

# Initialize Managers
faiss_manager = FAISSManager()
bot = GeminiBot(faiss_manager)

# Streamlit UI
st.set_page_config(page_title="🛍️ Product Inventory Chatbot", layout="wide")
st.title("🛍️ Product Inventory Chatbot")
st.write("Ask me anything about your product inventory!")

# Sidebar
st.sidebar.header("⚙️ Settings")
top_k = st.sidebar.slider("Number of Products to Retrieve", 5, 100, 20)

# Chat History
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# User Input
user_input = st.chat_input("Ask me about products...")

if user_input:
    reply = bot.ask(user_input, top_k=top_k)
    st.session_state.chat_history.append(("🧑 You", user_input))
    st.session_state.chat_history.append(("🤖 Bot", reply))

# Display Chat
for sender, msg in st.session_state.chat_history:
    if "Error" in msg or "⚠️" in msg or "❌" in msg:
        st.error(f"**{sender}:** {msg}")
    else:
        st.markdown(f"**{sender}:** {msg}")

# Show Retrieved Products
if user_input:
    retrieved = faiss_manager.hybrid_search(user_input, top_k=5)
    if retrieved:
        st.subheader("📦 Retrieved Products")
        df_display = pd.DataFrame([{"Product": p.split("\n")[0]} for p in retrieved])
        st.dataframe(df_display)

st.markdown("---")
st.caption("💡 Powered by FAISS + Gemini + Streamlit")
