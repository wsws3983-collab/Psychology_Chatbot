import os
from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    StorageContext,
    load_index_from_storage
)
from llama_index.core.evaluation import (
    FaithfulnessEvaluator,
    RelevancyEvaluator
)
from llama_index.llms.openai import OpenAI

# ===================== ENV =====================
load_dotenv()

# ===================== LLM SETTINGS (MATCH APP & MAINBOT) =====================
Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.7)
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# ===================== LOAD INDEX =====================
STORAGE_PATH = "./storage_personality"

if not os.path.exists(STORAGE_PATH):
    raise FileNotFoundError("❌ storage_personality not found")

storage_context = StorageContext.from_defaults(persist_dir=STORAGE_PATH)
index = load_index_from_storage(storage_context)

query_engine = index.as_query_engine(
    similarity_top_k=5,
    response_mode="compact"
)

# ===================== EVALUATORS =====================
faith_evaluator = FaithfulnessEvaluator(llm=Settings.llm)
relevancy_evaluator = RelevancyEvaluator(llm=Settings.llm)

# ===================== TEST QUERY =====================
test_query = "What jobs are suitable for an INTJ personality based on your documents?"

response = query_engine.query(test_query)

# ===================== EVALUATION =====================
faith_result = faith_evaluator.evaluate_response(response=response)
rel_result = relevancy_evaluator.evaluate_response(
    query=test_query,
    response=response
)

# ===================== OUTPUT =========================
print("=" * 60)
print("🧪 EVALUATION TEST RESULT")
print("=" * 60)

print("\n📊 MODEL RESPONSE:\n")
print(response.response)

print("\n📚 SOURCES USED:\n")
for i, node in enumerate(response.source_nodes):
    print(f"Source {i+1}")
    print(f"File: {node.node.metadata.get('file_name', 'Unknown')}")
    print(f"Score: {round(node.score, 3)}")
    print(node.node.text[:300])
    print("-" * 40)

print("\n✅ FAITHFULNESS")
print(f"Answer grounded in documents: {faith_result.passing}")

print("\n✅ RELEVANCY")
print(f"Answer relevant to question: {rel_result.passing}")

print("=" * 60)
