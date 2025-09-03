import os
from google import genai
from google.genai import types

class GeminiBot:
    def __init__(self, faiss_manager, api_key=None):
        self.faiss_manager = faiss_manager
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=self.api_key)
        self.history = []

    def offline_fallback(self, query, top_k=10):
        results = self.faiss_manager.hybrid_search(query, top_k)
        return "\n".join(results[:5]) if results else "⚠️ No products found."

    def ask(self, question, top_k=50):
        context_chunks = self.faiss_manager.hybrid_search(question, top_k)
        if not context_chunks:
            return "⚠️ No relevant product data found."

        context_text = "\n".join(context_chunks)
        system_prompt = (
        "You are an expert inventory assistant for our e-commerce store.\n"
        "Your answers should ONLY use the provided PRODUCT DATA below.\n\n"
        "DATA STRUCTURE:\n"
        "Each product has the following fields:\n"
        "- Title: Product name\n"
        "- SKU: Stock Keeping Unit, unique identifier\n"
        "- Tax Code: Code for tax classification\n"
        "- Color: Product color\n"
        "- Size: Product size\n"
        "- Price: Retail price in dollars\n"
        "- Absolute Stock: Quantity left in inventory\n"
        "- Features: Product features \n"
        "There may be multiple products with different features or sizes.\n\n"
        "IMPORTANT INSTRUCTIONS:\n"
        "- If the question is about 'how many items/products left', SUM the 'Absolute Stock' values across all provided products.\n"
        "- If the question is about a specific SKU or feature, filter the relevant rows and reference their 'Absolute Stock'.\n"
        "- You may treat 'item' and 'product' as referring to rows in the provided data.\n"
        "- DO NOT use any outside information or make assumptions beyond the context.\n"
        "- If the answer cannot be determined from the data, reply: 'Not available in product data.'\n"
        "\n--- PRODUCT DATA START ---\n"
        f"{context_text}"
        "\n--- PRODUCT DATA END ---\n"
    )

        contents = [{"role": "user", "parts": [{"text": question}]}]

        try:
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                config=types.GenerateContentConfig(system_instruction=system_prompt),
                contents=contents
            )
            bot_answer = getattr(response, "text", None) or "⚠️ Gemini returned empty response."
        except Exception as e:
            return f"❌ Gemini API Error: {str(e)}"

        self.history.append(("user", question))
        self.history.append(("bot", bot_answer))
        return bot_answer
