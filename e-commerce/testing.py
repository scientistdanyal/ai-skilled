import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import time
import faiss
import numpy as np
import pickle


import os
import pandas as pd

data_folder = 'Data'
files = os.listdir(data_folder)
csv_files = [f for f in files if f.endswith('.csv')]

dfs = []
for fname in csv_files:
    path = os.path.join(data_folder, fname)
    try:
        temp_df = pd.read_csv(path)
        if not temp_df.empty:
            dfs.append(temp_df)
        else:
            print(f"Skipped empty file: {fname}")
    except pd.errors.EmptyDataError:
        print(f"Skipped empty file: {fname}")

if dfs:
    df = pd.concat(dfs, ignore_index=True)
    print("Loaded products:", df.shape)
    # print(df.head())
else:
    print("No non-empty CSV files found.")


texts = []
for _, row in df.iterrows():
    features = [str(row[f"feature_{i}"]) for i in range(1, 21) if pd.notna(row[f"feature_{i}"])]
    features_text = ", ".join(features) if features else "No features listed"

    text = (
        f"Title: {row['Title']}\n"
        f"SKU: {row['SKU']}\n"
        f"Tax Code: {row['Tax Code']}\n"
        f"Color: {row.get('color', 'N/A')}\n"
        f"Size: {row.get('size', 'N/A')}\n"
        f"Price: ${row['s_price']}\n"
        f"Stock: {row['Absolute Stock']}\n"
        f"Features: {features_text}\n"

    )
    texts.append(text)

print(f"Created {len(texts)} text chunks for embedding.")
print(texts[0])  # print first example

# Load a pre-trained model from Hugging Face
embeddings = SentenceTransformer('all-MiniLM-L6-v2')

batch_size = 5
all_vectors = []

for i in range(0, len(texts), batch_size):
    print(f"Encoding batch {i//batch_size + 1}/{len(texts)//batch_size + 1}")
    batch = texts[i:i+batch_size]
    try:
        batch_vectors = embeddings.encode(batch)
        all_vectors.extend(batch_vectors)
    except Exception as e:
        print(f"❌ Error at batch {i}: {e}")
        break
    time.sleep(0.5)  # optional delay


# Convert list of vectors to numpy array
embedding_matrix = np.array(all_vectors).astype('float32')
dimension = embedding_matrix.shape[1]

# Create FAISS index and add embeddings
index = faiss.IndexFlatL2(dimension)
index.add(embedding_matrix)

# Save FAISS index to disk
faiss.write_index(index, "my_faiss_index.index")

# Save corresponding texts for retrieval
with open("my_texts.pkl", "wb") as f:
    # Make sure number of texts matches number of vectors
    pickle.dump(texts[:len(all_vectors)], f)

print(f"FAISS index contains {index.ntotal} vectors.")