#############################################################
# CrewAI 가 gemma3의 context window size 를 8k 로 인식하는 문제 해결
# gemma3의 context window size 는 128k 이지만 실습은 32K 로도 충분

import requests

OLLAMA_URL = "http://localhost:11434"

BASE_MODEL = "gemma3:4b"
CUSTOM_MODEL = "gemma3:4b-32k"

CONTEXT_SIZE = 32768         # 32k

def setup_ollama_model():

    print("\n[Ollama] Context Window 설정 확인 중...")

    # 기존 모델 목록 확인
    response = requests.get(
        f"{OLLAMA_URL}/api/tags",
        timeout=10
    )
    response.raise_for_status()

    models = [
        model["name"]
        for model in response.json().get("models", [])
    ]

    # 이미 생성된 모델이면 재사용
    if CUSTOM_MODEL in models:
        print(f"[Ollama] 기존 모델 사용: {CUSTOM_MODEL}")
        return

    print(f"[Ollama] {CUSTOM_MODEL} 모델 생성 중...")

    # Ollama API를 이용해 Context Window 설정
    response = requests.post(
        f"{OLLAMA_URL}/api/create",
        json={
            "model": CUSTOM_MODEL,
            "from": BASE_MODEL,
            "parameters": {
                "num_ctx": CONTEXT_SIZE
            },
            "stream": False
        },
        timeout=600
    )

    response.raise_for_status()

    print("[Ollama] 모델 생성 완료!")
    print(f"[Ollama] Context Window: {CONTEXT_SIZE:,} tokens")

###################################################################    

if __name__ == "__main__":
    setup_ollama_model() 