"""
야구 RAG 챗봇 - 핵심 로직
  (1) PDF 불러오기 → (2) 청크 분할 → (3) 임베딩 + FAISS 벡터DB 저장
  (4) 검색기(retriever) → (5) 프롬프트 → (6) 체인(prompt | LLM) → (7) 질의응답
  + RAG로 답을 찾지 못하면 웹 검색 도구(DuckDuckGo)로 자료를 찾아 답변
"""
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ------------------------------------------------------------------ 설정
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"              # 야구 PDF 파일을 넣는 폴더
DB_DIR = BASE_DIR / "faiss_baseball"      # 벡터DB 저장 폴더
EMBEDDING_MODEL = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"   # 한국어 문장 임베딩
LLM_MODEL = "gemma3:4b"                   # ollama 모델
NO_INFO = "정보가 부족하여 답변할 수 없습니다"
# 정규화된 임베딩 + 내적(MAX_INNER_PRODUCT) = 코사인 유사도
DISTANCE = DistanceStrategy.MAX_INNER_PRODUCT


# ------------------------------------------------------------------ 모델
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm(model_name: str = LLM_MODEL, temperature: float = 0.2):
    return ChatOllama(model=model_name, temperature=temperature)


# ------------------------------------------------------------------ (1)~(3) Indexing
def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)          # 연속 공백 정리
    text = re.sub(r"\n{3,}", "\n\n", text)       # 과도한 줄바꿈 정리
    return text.strip()


def load_pdfs(data_dir: Path = DATA_DIR):
    """data 폴더의 모든 PDF를 페이지 단위 Document로 불러온다."""
    docs = []
    for pdf in sorted(Path(data_dir).glob("*.pdf")):
        pages = PyPDFLoader(str(pdf)).load()
        for p in pages:
            p.page_content = _clean(p.page_content)
            p.metadata["source"] = pdf.name                    # 파일명만 저장
            p.metadata["page"] = int(p.metadata.get("page", 0)) + 1  # 1부터
        docs.extend(p for p in pages if p.page_content)
        print(f"  - {pdf.name}: {len(pages)} 페이지")
    return docs


def split_docs(docs, chunk_size: int = 500, chunk_overlap: int = 100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if len(c.page_content.strip()) >= 20]  # 너무 짧은 조각 제거


def build_vectorstore(data_dir: Path = DATA_DIR, db_dir: Path = DB_DIR,
                      chunk_size: int = 500, chunk_overlap: int = 100, embeddings=None):
    print(f"[1] PDF 불러오기: {data_dir}")
    docs = load_pdfs(data_dir)
    if not docs:
        raise FileNotFoundError(f"{data_dir} 폴더에 PDF 파일이 없습니다.")
    print(f"[2] 청크 분할 (size={chunk_size}, overlap={chunk_overlap})")
    chunks = split_docs(docs, chunk_size, chunk_overlap)
    print(f"    페이지 {len(docs)}개 → 청크 {len(chunks)}개")
    print("[3] 임베딩 생성 + FAISS 저장")
    vs = FAISS.from_documents(chunks, embeddings or get_embeddings(), distance_strategy=DISTANCE)
    vs.save_local(str(db_dir))
    print(f"    저장된 벡터 수: {vs.index.ntotal} → {db_dir}")
    return vs


def load_vectorstore(db_dir: Path = DB_DIR, embeddings=None):
    if not (Path(db_dir) / "index.faiss").exists():
        return None
    return FAISS.load_local(
        str(db_dir), embeddings or get_embeddings(),
        allow_dangerous_deserialization=True,   # 직접 만든 로컬 파일이므로 허용
        distance_strategy=DISTANCE,
    )


# ------------------------------------------------------------------ (4) 검색기
def retrieve(vs, question: str, k: int = 4):
    """[(Document, 코사인유사도)] 를 유사도 높은 순으로 반환"""
    return vs.similarity_search_with_score(question, k=k)


# ------------------------------------------------------------------ 웹 검색 도구
def search_web_raw(query: str, max_results: int = 5):
    """DuckDuckGo 검색 (API 키 불필요). [{title, href, body}] 반환"""
    try:
        from ddgs import DDGS
    except ImportError:                       # 구버전 패키지명
        from duckduckgo_search import DDGS
    try:
        return list(DDGS().text(query, region="kr-kr", max_results=max_results))
    except Exception as e:
        print(f"[웹 검색 오류] {e}")
        return []


@tool
def web_search(query: str) -> str:
    """벡터DB(PDF)에 없는 야구 정보를 웹에서 검색한다. 최신 기록, 선수 근황, 경기 결과 등에 사용."""
    results = search_web_raw(query)
    if not results:
        return "검색 결과 없음"
    return "\n\n".join(
        f"[{i}] {r.get('title', '')}\n{r.get('body', '')}\n출처: {r.get('href', '')}"
        for i, r in enumerate(results, 1)
    )


# ------------------------------------------------------------------ (5) 프롬프트
RAG_TEMPLATE = """당신은 야구 규칙과 야구 지식에 정통한 전문가로서 QA(Question-Answering)를 수행하는 Assistant입니다.
반드시 아래 Context(야구 PDF 자료에서 검색된 내용)만 이용하여 Question에 한국어로 답변하세요.
최소 3문장, 최대 5문장으로 답변하세요.
Context에 질문과 관련된 내용이 없다면 다른 말 없이 "{no_info}." 만 출력하세요.

Context:
{context}

Question: {question}
Answer:"""

WEB_TEMPLATE = """당신은 야구 전문가 Assistant입니다.
아래는 웹 검색 결과입니다. 이 내용을 근거로 Question에 한국어로 3~5문장 답변하세요.
검색 결과에 없는 내용은 지어내지 말고, 답변 끝에 참고한 출처 번호를 [1], [2] 처럼 표시하세요.

웹 검색 결과:
{context}

Question: {question}
Answer:"""

rag_prompt = ChatPromptTemplate.from_template(RAG_TEMPLATE).partial(no_info=NO_INFO)
web_prompt = ChatPromptTemplate.from_template(WEB_TEMPLATE)


def format_docs(hits) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('source')} p.{d.metadata.get('page')}]\n{d.page_content}"
        for d, _ in hits
    )


def _is_no_info(answer: str) -> bool:
    a = answer.replace(" ", "")
    return "정보가부족" in a or "답변할수없" in a


# ------------------------------------------------------------------ (6)~(7) 체인 + 라우팅
def answer(question: str, vs, llm, k: int = 4, threshold: float = 0.45, mode: str = "auto"):
    """
    mode = "auto" : RAG 먼저 → (유사도 < threshold) 또는 (LLM이 정보 부족 응답) 이면 웹 검색
           "rag"  : PDF(RAG)만 사용
           "web"  : 웹 검색만 사용
    반환: {"route": "rag"|"web", "answer": str, "sources": [...], "reason": str}
    """
    reason = ""
    if mode in ("auto", "rag") and vs is not None:
        hits = retrieve(vs, question, k)
        best = hits[0][1] if hits else 0.0
        rag_sources = [
            {"type": "pdf", "source": d.metadata.get("source"), "page": d.metadata.get("page"),
             "score": float(s), "text": d.page_content}
            for d, s in hits
        ]
        if mode == "rag" or best >= threshold:
            res = (rag_prompt | llm).invoke({"context": format_docs(hits), "question": question})
            text = res.content.strip()
            if mode == "rag" or not _is_no_info(text):
                return {"route": "rag", "answer": text, "sources": rag_sources,
                        "reason": f"최고 유사도 {best:.3f}"}
            reason = f"PDF 검색 결과(유사도 {best:.3f})로 LLM이 답을 찾지 못함 → 웹 검색"
        else:
            reason = f"PDF 최고 유사도 {best:.3f} < 임계값 {threshold} → 웹 검색"
    elif vs is None:
        reason = "벡터DB 없음 → 웹 검색"
    else:
        reason = "웹 검색 모드"

    # ---- 웹 검색 도구 호출
    query = question if "야구" in question else f"야구 {question}"
    results = search_web_raw(query)
    if not results:
        return {"route": "web", "answer": "웹 검색 결과를 가져오지 못했습니다. 네트워크 상태를 확인해 주세요.",
                "sources": [], "reason": reason}
    context = "\n\n".join(f"[{i}] {r.get('title', '')}\n{r.get('body', '')}"
                          for i, r in enumerate(results, 1))
    res = (web_prompt | llm).invoke({"context": context, "question": question})
    web_sources = [{"type": "web", "title": r.get("title", ""), "url": r.get("href", ""),
                    "text": r.get("body", "")} for r in results]
    return {"route": "web", "answer": res.content.strip(), "sources": web_sources, "reason": reason}
