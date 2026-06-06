import chromadb
import ollama

# ── Step 1: Connect to ChromaDB ───────────────────────────────────────
# We're not creating anything new here — just opening the database
# we already built in ingest.py. PersistentClient reads from disk.
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("resume")

print(f"Connected to chromeDB")
print(f"Collection has {collection.count()} chunks\n")

# ── Step 2: The retrieval function ────────────────────────────────────
# This is the "R" in RAG — Retrieval.
#
# HOW it works:
#   1. Take the user's question as plain text
#   2. Embed it using the SAME model we used during ingestion
#      (critical — both must use nomic-embed-text, or vectors won't be comparable)
#   3. Ask ChromaDB: "which stored vectors are closest to this question vector?"
#   4. Return the top n matching chunks (n_results=3 is a good starting point)
#
# WHY 3 chunks?
#   Too few → you might miss relevant info
#   Too many → you flood the LLM with noise, answers get worse
#   3 is a sweet spot for a single-page resume

def retrieve(question, n_results=3):
    # Embed the question
    response = ollama.embeddings(model="nomic-embed-text", prompt=question)
    question_embedding = response["embedding"]

    # Search ChromaDB for similar chunks
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results
    )

    # results["documents"] is a list of lists — we just want the inner list
    return results["documents"][0]

# ── Step 3: The generation function ──────────────────────────────────
# This is the "G" in RAG — Generation.
#
# We build a prompt that has two parts:
#   - Context: the chunks we retrieved (what the LLM "knows" for this query)
#   - Question: what the user actually asked
#
# WHY structure the prompt this way?
#   Without context, the LLM answers from its general training data — useless
#   for your specific resume. By injecting the relevant chunks, we're giving
#   the LLM a "cheat sheet" it must use to answer. This is the core idea of RAG.
#
# "Only use the context provided" prevents the LLM from hallucinating details
# that aren't in your resume.

def generate(question, context_chunks):
    context= "\n\n".join(context_chunks)

    prompt = f"""You are an assistant that answers questions about a person's resume.
Only use the context provided blow to answer. If thee answer isn't in the context, say "I don't have that information."

Context:
{context}

Question: {question}
Answer:"""

    response = ollama.chat(
                model="llama3.2",
                messages=[{"role" : "user", "content": prompt}]
            )
    return response["message"]["content"]
    

# ── Step 4: Putting it together ───────────────────────────────────────
# retrieve() finds the most relevant chunks for the question
# generate() passes those chunks + question to the LLM
# Together: Retrieval-Augmented Generation
def ask(question):
    print(f"Question: {question}")
    chunks = retrieve(question)
    answer=generate(question, chunks)
    print(f"Answer: {answer}")
    return answer

# ── Step 5: Test with a few questions ─────────────────────────────────
if __name__ == "__main__":
    ask("What programming languages does Ayush know?")
    ask("What companies has Ayush worked at?")
    ask("Does Ayush have any experience with databases?")