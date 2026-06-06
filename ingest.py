import chromadb
import ollama
from pypdf import PdfReader

# ── Step 1: Read the PDF ──────────────────────────────────────────────
# PdfReader opens the file and gives us access to each page.
# We loop through all pages and concatenate their text into one big string.
# Think of this as: PDF → plain text.
reader = PdfReader("resume.pdf")
full_text = ""
for page in reader.pages:
    full_text += page.extract_text()

print(f"Extracted {len(full_text)} characters from resume")

# ── Step 2: Chunk the text ────────────────────────────────────────────
# WHY chunk at all?
#   LLMs have a token/context limit — you can't just dump the entire resume
#   into every query. More importantly, smaller focused chunks = more precise
#   retrieval. If someone asks "what databases do you know?", you want to
#   return just the skills section, not the entire document.
#
# HOW this chunker works:
#   - chunk_size=500: each chunk is ~500 characters
#   - overlap=50: each chunk shares 50 chars with the next one
#
# WHY overlap?
#   Sentences get cut at chunk boundaries. Overlap ensures a sentence that
#   falls at the edge of chunk 1 also appears in chunk 2, so nothing is lost.
def chunk_text(text, chunk_size = 500, overlap = 50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks = chunk_text(full_text)
print(f"Split into {len(chunks)} chunks")

# ── Step 3: Embed each chunk ──────────────────────────────────────────
# WHY embeddings?
#   Computers can't compare meaning — only numbers. An embedding model
#   converts text into a list of ~768 floats (a vector) that captures
#   its semantic meaning. Texts with similar meaning end up with vectors
#   that are mathematically close to each other.
#
#   Example:
#     "I built REST APIs" → [0.12, -0.83, 0.44, ...]
#     "backend development experience" → [0.11, -0.79, 0.41, ...]
#     "I love pizza" → [0.91, 0.23, -0.67, ...]  ← far away
#
#   This is what makes RAG smarter than keyword search.
#
# nomic-embed-text is the embedding model we pulled via Ollama earlier.
# It runs fully locally on your M2 — no API calls, no cost.

def get_embedding(text):
    response = ollama.embeddings(model="nomic-embed-text", prompt=text)
    return response["embedding"]

print(f"Embedding chunks (takes ~30 seconds)...")
embeddings = [get_embedding(chunk) for chunk in chunks]
print(f"Generated {len(embeddings)} embeddings")

# ── Step 4: Store in ChromaDB ─────────────────────────────────────────
# WHY ChromaDB?
#   You have vectors now, but you need somewhere to store them AND
#   be able to search them fast. ChromaDB is a vector database — it stores
#   each chunk's text alongside its embedding, and lets you query:
#   "give me the 3 chunks most similar to this question."
#
# PersistentClient means it saves to disk (./chroma_db folder).
# If you restart the app, your data is still there — no need to re-ingest.
#
# A "collection" is like a table in SQL. We're calling ours "resume".
# We delete and recreate it each run so you can safely re-run ingest.py
# if you update your resume without getting duplicate chunks.
client = chromadb.PersistentClient(path="./chroma_db")

try:
    client.delete_collection("resume")
except:
    pass

collection = client.create_collection("resume")

# Each chunk needs a unique ID. We just use its index: chunk_0, chunk_1, etc.
collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print(f"Stored {len(chunks)} chunks in chromaDb")
print(f"Ingestion Complete! Run python3 query.py next.")