"""
⚾ 야구 RAG 챗봇 (Streamlit UI)
실행:  streamlit run app.py
"""
import streamlit as st

from rag_core import (DATA_DIR, DB_DIR, LLM_MODEL, answer, build_vectorstore,
                      get_embeddings, get_llm, load_vectorstore)

st.set_page_config(page_title="야구 RAG 챗봇", page_icon="⚾", layout="wide")


# ------------------------------------------------------------------ 리소스 캐시
@st.cache_resource(show_spinner="임베딩 모델 불러오는 중...")
def cached_embeddings():
    return get_embeddings()


@st.cache_resource
def cached_llm(model_name):
    return get_llm(model_name)


@st.cache_resource(show_spinner="벡터DB 불러오는 중...")
def cached_vectorstore(version: int):
    return load_vectorstore(DB_DIR, cached_embeddings())


if "db_version" not in st.session_state:
    st.session_state.db_version = 0
if "messages" not in st.session_state:
    st.session_state.messages = []

# ------------------------------------------------------------------ 사이드바
with st.sidebar:
    st.header("⚙️ 설정")
    model_name = st.text_input("Ollama 모델", LLM_MODEL)
    mode_label = st.radio("답변 방식", ["자동 (RAG → 웹 검색)", "PDF(RAG)만", "웹 검색만"])
    mode = {"자동 (RAG → 웹 검색)": "auto", "PDF(RAG)만": "rag", "웹 검색만": "web"}[mode_label]
    k = st.slider("검색할 청크 수 (k)", 1, 8, 4)
    threshold = st.slider("RAG 유사도 임계값", 0.0, 1.0, 0.45, 0.05,
                          help="PDF 검색 최고 유사도가 이 값보다 낮으면 웹 검색으로 전환")

    st.divider()
    st.header("📚 야구 자료 (PDF)")
    DATA_DIR.mkdir(exist_ok=True)
    uploads = st.file_uploader("PDF 추가", type="pdf", accept_multiple_files=True)
    if uploads:
        for f in uploads:
            (DATA_DIR / f.name).write_bytes(f.getbuffer())
        st.success(f"{len(uploads)}개 저장됨 → 아래 버튼으로 DB를 다시 만드세요.")

    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    for p in pdfs:
        st.caption(f"• {p.name}")
    if st.button("🔨 벡터DB 구축/재구축", use_container_width=True, disabled=not pdfs):
        with st.spinner("PDF 분할 → 임베딩 → FAISS 저장 중..."):
            build_vectorstore(DATA_DIR, DB_DIR, embeddings=cached_embeddings())
        st.session_state.db_version += 1
        st.success("벡터DB 구축 완료")

    vs = cached_vectorstore(st.session_state.db_version)
    if vs is None:
        st.warning("벡터DB가 없습니다. PDF를 넣고 구축하세요.")
    else:
        st.info(f"저장된 벡터 수: {vs.index.ntotal}")

    if st.button("🗑️ 대화 지우기", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------ 본문
st.title("⚾ 야구 RAG 챗봇")
st.caption("야구 PDF 자료(규칙·용어·기록)에서 먼저 답을 찾고, 없으면 웹을 검색합니다.  "
           "LangChain · Ollama · FAISS · KR-SBERT")

BADGE = {"rag": ":green-background[📚 PDF 자료(RAG)]", "web": ":blue-background[🌐 웹 검색]"}


def render_sources(msg):
    if not msg.get("sources"):
        return
    with st.expander(f"근거 보기 · {msg.get('reason', '')}"):
        for i, s in enumerate(msg["sources"], 1):
            if s["type"] == "pdf":
                st.markdown(f"**[{i}] {s['source']} p.{s['page']}** · 유사도 `{s['score']:.3f}`")
            else:
                st.markdown(f"**[{i}] [{s['title']}]({s['url']})**")
            st.caption(s["text"][:300] + ("..." if len(s["text"]) > 300 else ""))


# 지난 대화 출력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "⚾"):
        if msg["role"] == "assistant":
            st.markdown(BADGE[msg["route"]])
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg)

# 예시 질문 버튼
examples = ["인필드 플라이는 언제 선언되나요?", "OPS는 어떻게 계산해?",
            "2026년 KBO 한국시리즈 우승팀은?"]
clicked = None
if not st.session_state.messages:
    cols = st.columns(len(examples))
    for c, q in zip(cols, examples):
        if c.button(q, use_container_width=True):
            clicked = q

question = st.chat_input("야구에 대해 무엇이든 물어보세요") or clicked
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="⚾"):
        with st.spinner("자료를 찾고 답변을 생성하는 중..."):
            try:
                res = answer(question, vs, cached_llm(model_name), k=k,
                             threshold=threshold, mode=mode)
            except Exception as e:
                st.error(f"오류: {e}\n\nOllama가 실행 중인지, `ollama pull {model_name}` 을 했는지 확인하세요.")
                st.stop()
        msg = {"role": "assistant", "content": res["answer"], "route": res["route"],
               "sources": res["sources"], "reason": res["reason"]}
        st.markdown(BADGE[msg["route"]])
        st.markdown(msg["content"])
        render_sources(msg)
    st.session_state.messages.append(msg)
