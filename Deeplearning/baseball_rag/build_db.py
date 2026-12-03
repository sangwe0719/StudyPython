"""
야구 PDF → FAISS 벡터DB 구축 스크립트
사용법:  python build_db.py            (data/ 폴더의 PDF 사용)
        python build_db.py --chunk 500 --overlap 100
"""
import argparse

from rag_core import DATA_DIR, DB_DIR, build_vectorstore, retrieve

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=100)
    args = ap.parse_args()

    vs = build_vectorstore(DATA_DIR, DB_DIR, args.chunk, args.overlap)

    # 검색 테스트
    q = "인필드 플라이는 언제 선언되나요?"
    print(f"\n[검색 테스트] {q}")
    for doc, score in retrieve(vs, q, k=3):
        print(f"  ({score:.3f}) {doc.metadata['source']} p.{doc.metadata['page']}: "
              f"{doc.page_content[:80].replace(chr(10), ' ')}...")
