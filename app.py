import streamlit as st
import os
import time
from dotenv import load_dotenv
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings
)
from llama_index.llms.openai import OpenAI

# ===================== PAGE =====================
st.set_page_config(
    page_title="Personality Analyzer Pro",
    layout="wide",
    page_icon="🧠"
)
# ===================== STYLE =====================
st.markdown("""
<style>
.stApp { color: #000000 !important; }
h1, h2, h3 { font-family: 'Arial Black'; }
.stTextInput label { font-weight: 700; }
.stSuccess {
    background-color: #f0fdf4;
    border: 2px solid #bbf7d0;
    font-size: 1.1rem;
}
</style>
""", unsafe_allow_html=True)

# ===================== ENV =====================
load_dotenv()
Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.7)
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# ===================== STATE ====================
if "lang" not in st.session_state:
    st.session_state.lang = "Arabic"

if "history" not in st.session_state:
    st.session_state.history = []

def toggle_lang():
    st.session_state.lang = "English" if st.session_state.lang == "Arabic" else "Arabic"

# ===================== SIDEBAR ====================
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.button("🔄 Switch Language", on_click=toggle_lang, use_container_width=True)

    if st.button("🧹 Clear History"):
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.markdown("### 🕒 Analysis History")
    for i, item in enumerate(reversed(st.session_state.history)):
        with st.expander(f"Analysis {i+1} - {item['time']}"):
            st.write(item["result"][:300] + "...")

    st.divider()
    st.markdown("### ℹ️ System Info")
    st.write("Model: GPT-4o-mini")
    st.write("RAG: Enabled")
    st.write("Sources: All uploaded files")

# ===================== TEXT =====================
TEXT = {
    "Arabic": {
        "title": "🧠 محلل الشخصية الذكي المتقدم",
        "desc": "تحليل شخصيتك اعتمادًا على أربعة أسس: MBTI، الإنياغرام، الوظيفة المناسبة، والمشهور الأقرب لك",
        "btn": "بدء التحليل ✨",
        "error": "يرجى الإجابة على جميع الأسئلة",
        "loading": "جاري تحليل الإجابات...",
        "result": "📊 التقرير النهائي لتحليل الشخصية",
        "questions": [
            "1. هل تفضل قضاء وقتك بمفردك أم مع الآخرين؟",
            "2. هل تركّز أكثر على التفاصيل الواقعية أم على الاحتمالات المستقبلية؟",
            "3. عند اتخاذ القرارات، هل تعتمد على المنطق أم على المشاعر؟",
            "4. هل تفضل التخطيط المسبق أم العفوية؟",
            "5. ما هو أكبر خوف يؤثر على قراراتك؟",
            "6. كيف تتصرف عندما تتعرض لضغط شديد؟",
            "7. هل تميل أكثر إلى الكمال، مساعدة الآخرين، أم تحقيق الإنجازات؟",
            "8. عندما تحزن، هل تنعزل أم تبحث عن الدعم؟",
            "9. كيف تصف علاقتك بالوقت والمواعيد؟",
            "10. ما الهواية أو النشاط الذي تشعر أنه يعبّر عن شخصيتك؟"
        ]
    },
    "English": {
        "title": "🧠 Advanced Personality Analyzer",
        "desc": "Personality analysis based on four pillars: MBTI, Enneagram, Career Match, and Similar Celebrity",
        "btn": "Start Analysis ✨",
        "error": "Please answer all questions",
        "loading": "Analyzing responses...",
        "result": "📊 Final Personality Report",
        "questions": [
            "1. Do you prefer spending time alone or with others?",
            "2. Do you focus more on real details or future possibilities?",
            "3. When making decisions, do you rely on logic or emotions?",
            "4. Do you prefer planning ahead or being spontaneous?",
            "5. What is the biggest fear that affects your decisions?",
            "6. How do you behave under intense pressure?",
            "7. Do you lean more toward perfection, helping others, or achieving success?",
            "8. When you feel sad, do you withdraw or seek support?",
            "9. How would you describe your relationship with time and deadlines?",
            "10. What hobby or activity best represents who you are?"
        ]
    }
}

L = TEXT[st.session_state.lang]

# ===================== RAG ==========================
@st.cache_resource
def load_rag():
    STORAGE = "./storage_personality"
    if os.path.exists(STORAGE):
        sc = StorageContext.from_defaults(persist_dir=STORAGE)
        return load_index_from_storage(sc)
    docs = SimpleDirectoryReader("./data").load_data()
    index = VectorStoreIndex.from_documents(docs)
    index.storage_context.persist(STORAGE)
    return index

index = load_rag()
query_engine = index.as_query_engine(
    similarity_top_k=5,
    response_mode="compact"
)
# ===================== UI =======================
st.title(L["title"])
st.markdown(f"<h4 style='text-align:center'>{L['desc']}</h4>", unsafe_allow_html=True)

st.divider()

# ====================  ICONS  ====================
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown("### 🧩 MBTI\n16 Personalities")
with col_b:
    st.markdown("### 🎡 Enneagram\n9 Types")
with col_c:
    st.markdown("### 💼 Career\nJob Matching")
    
st.divider()


col1, col2 = st.columns(2)
answers = []

for i, q in enumerate(L["questions"]):
    with col1 if i % 2 == 0 else col2:
        a = st.text_input(q, key=f"q{i}")
        answers.append(f"Q{i+1}: {q} | A: {a}")

st.divider()

if st.button(L["btn"], type="primary", use_container_width=True):
    if any(len(a.split("| A: ")[1].strip()) < 2 for a in answers):
        st.error(L["error"])
    else:
        with st.spinner(L["loading"]):
            prompt = f"""
            Using ONLY the indexed documents:
            Analyze the following answers and provide results strictly based on these four pillars:
            1. MBTI
            2. Enneagram
            3. Suitable Career
            4. Similar Famous Personality

            Answers:
            {chr(10).join(answers)}

            Respond in {st.session_state.lang}.
            """

            response = query_engine.query(prompt)

            st.markdown(f"## {L['result']}")
            st.success(response.response)

            with st.expander("📚 Sources Used"):
                for i, node in enumerate(response.source_nodes):
                    st.markdown(f"""
                    **Source {i+1}**
                    - File: `{node.node.metadata.get('file_name', 'Unknown')}`
                    - Similarity Score: `{round(node.score,3)}`
                    > {node.node.text[:400]}...
                    """)

            st.download_button(
                "⬇️ Download Report",
                response.response,
                file_name="personality_report.txt"
            )

            st.session_state.history.append({
                "time": time.strftime("%Y-%m-%d %H:%M"),
                "result": response.response
            })

            st.balloons()
