import streamlit as st
import chromadb
import ollama

# ── Page config ───────────────────────────────────────────────────────
# This must be the first Streamlit call. Sets the browser tab title and layout.
st.set_page_config(page_title="Resume RAG", page_icon="📄")
st.title("📄 Chat with your Resume")
st.caption("Powered by LLaMA 3.2 + ChromaDB - running 100'\%' locally")

# ── Load ChromaDB once ────────────────────────────────────────────────
# WHY @st.cache_resource?
#   Streamlit reruns the entire script on every user interaction.
#   Without caching, it would reconnect to ChromaDB on every keystroke.
#   cache_resource runs this once and reuses the connection across reruns.

@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_collection("resume")

collection = load_collection()

# ── Chat history ──────────────────────────────────────────────────────
# WHY st.session_state?
#   Streamlit is stateless by default — every rerun starts fresh.
#   session_state persists data across reruns within the same browser session.
#   We use it to store the conversation history so the chat doesn't reset
#   every time the user sends a message.

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render all previous messages on each rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ── Retrieval + Generation ────────────────────────────────────────────
# Same logic as query.py — just wired into the UI now.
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


def generate(question, context_chunks):
    context= "\n\n".join(context_chunks)

    prompt = f"""You are an assistant that answers questions about a person's resume.
Only use the context provided blow to answer. If thee answer isn't in the context, say "I don't have that information."

Context:
{context}

Question: {question}
Answer:"""

    return ollama.chat(
                model="llama3.2",
                messages=[{"role" : "user", "content": prompt}],
                stream=True
            )
    


# ── Chat input ────────────────────────────────────────────────────────
# st.chat_input renders the message box at the bottom of the screen.
# It returns the user's message when they hit Enter, otherwise None.

if question := st.chat_input("Ask anything about the resume..."):
    
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Retrieve + stream the answer
    with st.chat_message("assistant"):
        chunks = retrieve(question)

    # st.write_stream consumes the streaming generator and renders
    # each token as it arrives — gives the typewriter effect

    answer = st.write_stream(
        token["message"]["content"]
        for token in generate(question, chunks)
    )

    # Save assistant response to history
    st.session_state.messages.append({"role":"assistant", "content": answer})
