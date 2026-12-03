import os
import streamlit as st
from ddgs import DDGS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter


@st.cache_resource  # 앱을 처음 열 때 한 번만 실행
def make_retriever():
    # (1) 문서 불러오기 : data 폴더의 야구 PDF 전부
    docs = PyPDFDirectoryLoader("data").load()

    # (2) 문서 나누기 (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunked_docs = text_splitter.split_documents(docs)

    # (3) 벡터 데이터베이스에 임베딩 저장
    embedding_model = HuggingFaceEmbeddings(
        model_name="snunlp/KR-SBERT-V40K-klueNLI-augSTS",
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.from_documents(
        documents=chunked_docs, embedding=embedding_model,
        distance_strategy=DistanceStrategy.EUCLIDEAN_DISTANCE,
    )
    print(f"저장된 벡터의 개수: {vectorstore.index.ntotal}")

    # (4) 검색기(retriever) 만들기
    return vectorstore.as_retriever(search_kwargs={"k": 3})


# 웹 검색 도구 : RAG로 답을 못 찾았을 때 사용
@tool
def web_search(query: str) -> str:
    """웹에서 야구 관련 자료를 검색한다."""
    results = DDGS().text(query, region="kr-kr", max_results=5)
    return "\n\n".join(f"{r['title']}\n{r['body']}\n출처: {r['href']}" for r in results)


# (5) 프롬프트 준비하기
rag_template = """당신은 야구 전문가로서 QA(Question-Answering)을 수행하는 Assistant입니다.
다음의 Context를 이용하여 Question에 답변하세요. 최소 3문장 최대 5문장으로 답변하세요.
Context에 답이 없다면 "정보가 부족하여 답변할 수 없습니다."만 출력하세요.
Context: {context}
Question: {question}
Answer:"""

web_template = """당신은 야구 전문가입니다. 다음의 웹 검색 결과를 이용하여 Question에 3~5문장으로 답변하세요.
웹 검색 결과: {context}
Question: {question}
Answer:"""

# (6) 체인 구성하기
llm_model = ChatOllama(model="gemma3:4b")
rag_chain = ChatPromptTemplate.from_template(rag_template) | llm_model
web_chain = ChatPromptTemplate.from_template(web_template) | llm_model


# (7) 질문하고 답변 받기 (Streamlit UI)
st.title("⚾ 야구 RAG 챗봇")
st.caption("야구 PDF 자료에서 먼저 찾고, 없으면 웹에서 검색합니다.")

retriever = make_retriever()
question = st.chat_input("야구에 대해 질문하세요")

if question:
    st.chat_message("user").write(question)

    with st.chat_message("assistant"):
        # 1단계 : RAG (PDF 검색)
        basic_docs = retriever.invoke(question)
        st.write("📚 **PDF 자료 검색 결과로 답변**")
        answer = st.write_stream(
            chunk.content for chunk in rag_chain.stream({"context": basic_docs, "question": question})
        )
        st.caption("참고: " + ", ".join(
            f"{os.path.basename(d.metadata['source'])} p.{d.metadata['page'] + 1}"
            for d in basic_docs))

        # 2단계 : PDF에 정보가 없으면 웹 검색 도구 사용
        if "정보가 부족" in answer:
            st.write("🌐 **PDF에 정보가 없어 웹에서 검색합니다**")
            search_result = web_search.invoke(question + " 야구")
            st.write_stream(
                chunk.content for chunk in web_chain.stream({"context": search_result, "question": question})
            )
            with st.expander("웹 검색 결과 보기"):
                st.text(search_result)