import os
import time
from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings
)

# ===================== ENV =====================
load_dotenv()

Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.7)
Settings.chunk_size = 512
Settings.chunk_overlap = 50

DATA_PATH = "./data"
STORAGE_PATH = "./storage_personality"

if not os.path.exists(DATA_PATH):
    os.makedirs(DATA_PATH)

# ===================== LOAD INDEX =====================
if os.path.exists(STORAGE_PATH):
    sc = StorageContext.from_defaults(persist_dir=STORAGE_PATH)
    index = load_index_from_storage(sc)
else:
    docs = SimpleDirectoryReader(DATA_PATH).load_data()
    index = VectorStoreIndex.from_documents(docs)
    index.storage_context.persist(STORAGE_PATH)

query_engine = index.as_query_engine(
    similarity_top_k=5,
    response_mode="compact"
)

# ===================== BOT =====================
def personality_bot():
    print("\n🌟 Personality Analyzer 🌟\n")
    print("Analysis based on: MBTI | Enneagram | Career | Celebrity\n")

    questions = [
        "Do you prefer spending time alone or with others?",
        "Do you focus on real details or future possibilities?",
        "Logic or emotions in decision-making?",
        "Planning or spontaneity?",
        "What is your biggest fear?",
        "How do you behave under pressure?",
        "Perfection, helping, or achievement?",
        "Withdraw or seek support when sad?",
        "How is your relationship with time?",
        "What hobby best represents you?"
    ]

    answers = ""
    for i, q in enumerate(questions):
        ans = input(f"{q}\n> ")
        answers += f"Q{i+1}: {q} | A: {ans}\n"

    print("\n⏳ Analyzing...\n")
    time.sleep(1.5)

    prompt = f"""
    Using ONLY the indexed documents:
    Analyze the following answers strictly based on:
    1. MBTI
    2. Enneagram
    3. Suitable Career
    4. Similar Famous Personality

    Answers:
    {answers}
    """

    response = query_engine.query(prompt)

    print("=" * 60)
    print("📊 FINAL REPORT")
    print("=" * 60)
    print(response.response)

    print("\n📚 SOURCES USED")
    for i, node in enumerate(response.source_nodes):
        print(f"\nSource {i+1}")
        print(f"File: {node.node.metadata.get('file_name','Unknown')}")
        print(f"Score: {round(node.score,3)}")
        print(node.node.text[:300])

if __name__ == "__main__":
    personality_bot()
