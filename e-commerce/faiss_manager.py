import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class FAISSManager:
    def __init__(self, index_path="my_faiss_index.index", texts_path="my_texts.pkl"):
        self.index_path = index_path
        self.texts_path = texts_path
        self.index = None
        self.texts = []
        self.embeddings = SentenceTransformer("all-MiniLM-L6-v2")
        self.load_data()

    def load_data(self):
        if os.path.exists(self.texts_path):
            with open(self.texts_path, "rb") as f:
                self.texts = pickle.load(f)
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)

    def semantic_search(self, query, top_k=10):
        if self.index is None:
            return []
        query_vec = self.embeddings.encode([query]).astype('float32')
        if query_vec.shape[1] != self.index.d:
            return [t for t in self.texts if query.lower() in t.lower()]
        D, I = self.index.search(query_vec, top_k)
        return [self.texts[i] for i in I[0]]

    def hybrid_search(self, query, top_k=10):
        semantic_results = self.semantic_search(query, top_k)
        keyword_results = [t for t in self.texts if query.lower() in t.lower()]
        return list(dict.fromkeys(keyword_results + semantic_results))[:top_k]
