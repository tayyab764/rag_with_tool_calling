import os
import re
import requests
import fitz  # PyMuPDF for PDFs
import numpy as np
import faiss
import google.generativeai as genai

# ====== API KEYS ======
GEMINI_API_KEY = "AIzaSyAnkLekT8TRYuGxZ9oML5h4pveDkYdfmBg"   # Gemini API key (for embeddings & generation)
GOOGLE_API_KEY = "AIzaSyBdvZ1O4MrRfNR1MaqyvnHCJisDb4YfiLU"  # Google Custom Search API key
OPENWEATHER_API_KEY = "ae960f8b1408f21f6aa375e70987f024"     # OpenWeather
GOOGLE_CX = "d5d6907bc7a304d89"  # Your Google Custom Search Engine ID

# ====== CONFIG ======
PDF_PATH = r"C:\Users\mtayyab.naveed\Documents\rt\cancer.pdf"
HEALTH_KEYWORDS = {
    "cancer", "treatment", "chemotherapy", "radiation", "radiation therapy",
    "symptom", "nutrition", "diet", "nausea", "vomiting", "weight loss",
    "weight gain", "tumor", "tumour", "oncology", "benign", "malignant",
    "metastasis", "fatigue", "immune system", "breast cancer", "liver cancer",
    "lung cancer", "colon cancer"
}

# ====== INIT GEMINI ======
genai.configure(api_key=GEMINI_API_KEY)

# ====== EMBEDDING ======
def get_embedding(text):
    resp = genai.embed_content(
        model="models/embedding-001",
        content=text
    )
    emb = np.array(resp["embedding"], dtype=np.float32)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb

# ====== LOAD & CHUNK PDF ======
def load_pdf_chunks(path, chunk_size=800, overlap=100):
    text = ""
    doc = fitz.open(path)
    for page in doc:
        text += page.get_text()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# ====== VECTOR STORE ======
class RAGStore:
    def __init__(self, embedding_dim):
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.data = []

    def add(self, text, source):
        emb = get_embedding(text)
        self.index.add(np.expand_dims(emb, axis=0))
        self.data.append({"text": text, "source": source})

    def query(self, query, top_k=3):
        q_emb = get_embedding(query)
        D, I = self.index.search(np.expand_dims(q_emb, axis=0), top_k)
        return [(self.data[idx], float(score)) for idx, score in zip(I[0], D[0]) if idx < len(self.data)]

# ====== DOMAIN CHECK ======
def is_health_query(q):
    return any(word in q.lower() for word in HEALTH_KEYWORDS)

# ====== WEATHER ======
def get_weather(location):
    try:
        clean_loc = re.sub(r'[^a-zA-Z\s]', '', location).strip()
        r = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": clean_loc, "appid": OPENWEATHER_API_KEY, "units": "metric"},
            verify=False
        )
        if r.status_code != 200:
            return f"Weather API error: {r.text}"
        d = r.json()
        return f"Weather in {d['name']}: {d['weather'][0]['description']}, {d['main']['temp']}°C"
    except Exception as e:
        return f"[Weather fetch error: {e}]"

# ====== GOOGLE SEARCH ======
def google_search(query):
    try:
        r = requests.get(
            "https://www.googleapis.com/customsearch/v1",
            params={"key": GOOGLE_API_KEY, "cx": GOOGLE_CX, "q": query},
            verify=False
        )
        if r.status_code != 200:
            return f"Google Search API error: {r.text}"
        data = r.json()
        if "items" in data and len(data["items"]) > 0:
            return data["items"][0].get("snippet", "No snippet found.")
        return "No Google search result found."
    except Exception as e:
        return f"[Google search error: {e}]"

# ====== GEMINI PDF ANSWER ======
def generate_answer(question, context):
    context_text = "\n".join([c["text"] for c in context])
    prompt = f"Question: {question}\n\nContext:\n{context_text}\n\nAnswer from context only."
    try:
        model = genai.GenerativeModel("models/gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"[Gemini error: {e}]"

# ====== MAIN HANDLER ======
def handle_query(q, rag):
    # Weather questions
    if "weather" in q.lower():
        loc = q.split(" in ")[-1] if " in " in q else q.split()[-1]
        return get_weather(loc)

    # Health questions → Always try PDF first
    if is_health_query(q):
        results = rag.query(q)
        if results:  # If there is any PDF match
            return generate_answer(q, [r[0] for r in results])
        else:
            return google_search(q)

    # General questions → Google Search
    return google_search(q)

# ====== MAIN ======
def main():
    chunks = load_pdf_chunks(PDF_PATH)
    test_emb = get_embedding(chunks[0])
    rag = RAGStore(embedding_dim=len(test_emb))
    for c in chunks:
        rag.add(c, PDF_PATH)

    print("RAG system ready. Type 'exit' to quit.")
    while True:
        q = input("\nYour question: ")
        if q.lower() in ["exit", "quit"]:
            break
        print("\nAnswer:", handle_query(q, rag))

if __name__ == "__main__":
    main()
