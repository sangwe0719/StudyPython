from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from ddgs import DDGS

# 1. duckduckgo serach tool 정의
@tool
def web_search(query: str, max_results: int = 3) -> str:
    """최신 정보, 뉴스, 일반 웹 자료를 검색할 때 사용합니다.
    Args:
    query: 검색할 키워드 또는 질문
    max_results: 반환할 최대 검색 결과 개수
    """
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    
    if not results:
        return "검색 결과를 찾지 못했습니다."
    
    formatted = []
    for r in results:
        formatted.append(
            f"- 제목: {r.get('title')}\n 내용: {r.get('body')}\n 링크:{r.get('href')}"
                     )
    return "\n".join(formatted)

# 2. 사용자 도구 정의
@tool
def calculate_discount_price(original_price: float, discount_rate: float) -> str:
    """정가와 할인율(%)을 받아 할인액과 최종 결제 금액을 계산합니다.
    Args:
    original_price: 원래 가격 (원)
    discount_rate: 할인율 (예: 20은 20%를 의미)
    """
    discount_amount = original_price * (discount_rate / 100.0)
    final_price = original_price - discount_amount
    return (
    f"원가 {original_price:,.0f}원에서 {discount_rate}% 할인 시 "
    f"할인액은 {discount_amount:,.0f}원이고, 최종 금액은 {final_price:,.0f}원입니다."
    )

tools = [web_search, calculate_discount_price]
tools_by_name = {t.name: t for t in tools}

llm = ChatOllama(
 model="qwen3.5:4b",
 temperature=0,
)
llm_with_tools = llm.bind_tools(tools) # tool 들을 llm에 부착

def run_agent(query: str, max_steps: int = 5) -> str:
    messages = [
    (
    "system",
    "필요하면 웹 검색 도구를 사용해 최신 정보를 찾고, "
    "할인 계산이 필요하면 calculate_discount_price 도구를 호출하세요.",
    ),
    HumanMessage(content=query),
    ]
    for step in range(max_steps):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        if not ai_msg.tool_calls:
            return ai_msg.content
        
        for tool_call in ai_msg.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]
            
            print(f"[Step {step + 1}] 도구 호출 -> {tool_name}({tool_args})")
            
            selected_tool = tools_by_name.get(tool_name)
            if selected_tool is None:
                observation = f"오류: '{tool_name}' 도구를 찾을 수 없습니다."
            else:
                try:
                    observation = selected_tool.invoke(tool_args)
                except Exception as e:
                    observation = f"도구 실행 중 오류 발생: {e}"
                
            messages.append(
                ToolMessage(content=str(observation), tool_call_id=tool_call_id)
                )
    return "최대 반복 횟수에 도달했습니다."

print("=== 테스트 1: 사용자 정의 도구 호출 ===")
print(run_agent("정가 89,000원짜리 제품을 20% 할인하면 얼마인가요?"))

print("\n=== 테스트 2: DuckDuckGo 검색 도구 호출 ===")
print(run_agent("최근 Ollama gemma 3 모델 특징을 검색해서 3줄로 요약해 줘."))