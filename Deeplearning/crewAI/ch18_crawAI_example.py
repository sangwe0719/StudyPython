# Teavel planer example

from crewai import Agent, Task, Crew, Process, LLM

# window 터미널 출력시 한글 깨어짐 방지
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# =====================================================
# 1. LLM 설정
# =====================================================
CONTEXT_SIZE = 32768         # 32k

llm = LLM(
    model="ollama/gemma3:4b-32k",
    base_url="http://localhost:11434",
    temperature=0.3,
    context_window_size=CONTEXT_SIZE      
)

# =====================================================
# 2. Agent 정의
# =====================================================

# Agent 1: 여행 일정 기획자
planner = Agent(
    role="여행 일정 기획 전문가",
    goal="여행자의 조건과 취향에 맞는 현실적이고 즐거운 여행 일정을 작성한다.",
    backstory="""
    당신은 풍부한 여행 경험을 가진 전문 여행 기획자이다.
    여행 목적지, 여행 기간, 예산, 여행자의 취향을 고려하여
    효율적이고 만족도 높은 여행 일정을 설계한다.
    모든 답변은 자연스러운 한국어로 작성한다.
    """,
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3
)


# Agent 2: 교통 전문가
transport_agent = Agent(
    role="여행 교통 분석 전문가",
    goal="여행 일정에 적합한 교통수단과 이동 경로 및 소요 시간을 분석한다.",
    backstory="""
    당신은 여행 교통 및 경로 분석 전문가이다.
    대중교통, 렌터카, 도보 등 다양한 이동 수단을 비교하고
    이동 시간과 교통비를 합리적으로 추정한다.
    불필요한 이동을 최소화하는 경로를 제안한다.
    모든 답변은 한국어로 작성한다.
    """,
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3
)


# Agent 3: 여행 예산 분석 전문가
budget_agent = Agent(
    role="여행 예산 분석 전문가",
    goal="여행에 필요한 전체 비용을 추정하고 주어진 예산에 적합한지 평가한다.",
    backstory="""
    당신은 여행 경비 분석 전문가이다.
    숙박비, 식비, 교통비, 관광 및 체험 비용 등을 분석한다.
    비용을 항목별로 구분하고 전체 예산을 계산한다.
    예산이 초과하면 비용 절감 방안을 제시한다.
    모든 답변은 한국어로 작성한다.
    """,
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3
)


# Agent 4: 여행 계획 검토 전문가
reviewer = Agent(
    role="여행 계획 검토 전문가",
    goal="여행 일정과 교통 계획 및 예산을 종합적으로 검토하여 최종 계획을 완성한다.",
    backstory="""
    당신은 전문 여행 컨설턴트이다.
    여행 일정의 현실성, 이동 경로의 효율성,
    예산의 적절성 및 여행자의 요구사항 충족 여부를 검토한다.
    문제가 발견되면 구체적인 개선 방안을 제안한다.
    최종 보고서는 이해하기 쉬운 한국어로 작성한다.
    """,
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3
)


# =====================================================
# 3. Task 정의
# =====================================================

# Task 1: 여행 일정 작성
planning_task = Task(
    description="""
    다음 여행 정보를 바탕으로 상세한 여행 일정을 작성하라.

    [여행 정보]
    - 여행 목적지: {destination}
    - 여행 기간: {days}일
    - 여행 인원: {travelers}명
    - 전체 예산: {budget} {currency}
    - 여행 스타일: {style}
    - 선호 교통수단: {transport}
    - 특별 요구사항: {requirements}

    [작성 조건]
    1. 날짜별로 여행 일정을 구분한다.
    2. 방문할 관광지와 추천 활동을 선정한다.
    3. 지리적으로 가까운 관광지를 묶어서 배치한다.
    4. 아침, 점심, 저녁 식사 계획을 포함한다.
    5. 지나치게 빡빡한 일정은 피한다.
    6. 각 관광지를 추천하는 이유를 설명한다.
    7. 운영시간이나 예약 가능 여부를 확인했다고 주장하지 않는다.

    모든 내용은 한국어로 작성하라.
    """,
    expected_output="""
    다음 내용을 포함하는 날짜별 여행 일정표:

    - 방문 날짜 및 시간
    - 관광지 및 활동
    - 식사 계획
    - 추천 이유
    """,
    agent=planner
)


# Task 2: 교통 분석
transport_task = Task(
    description="""
    여행 기획자가 작성한 여행 일정을 바탕으로 교통수단과 이동 경로를 분석하라.

    [여행 정보]
    - 여행 목적지: {destination}
    - 여행 기간: {days}일
    - 선호 교통수단: {transport}

    [분석 조건]
    1. 날짜별 이동 경로를 분석한다.
    2. 관광지 사이의 예상 이동 시간을 제시한다.
    3. 비효율적인 이동 경로를 찾아낸다.
    4. 필요한 경우 대체 교통수단을 제안한다.
    5. 예상 교통비를 계산한다.
    6. 추정치와 실제 확인된 정보를 구분한다.
    7. 실시간 교통 상황이나 정확한 출발 시간을 임의로 만들어내지 않는다.

    모든 답변은 한국어로 작성하라.
    """,
    expected_output="""
    다음 내용을 포함하는 교통 분석 보고서:

    - 날짜별 이동 경로
    - 예상 이동 시간
    - 추천 교통수단
    - 예상 교통비
    - 경로 개선 제안
    """,
    agent=transport_agent,
    context=[planning_task]
)


# Task 3: 예산 분석
budget_task = Task(
    description="""
    제안된 여행 일정과 교통 분석을 바탕으로
    전체 여행 경비를 추정하라.

    [여행 정보]
    - 목적지: {destination}
    - 여행 기간: {days}일
    - 여행 인원: {travelers}명
    - 전체 예산: {budget} {currency}

    [분석 조건]
    1. 숙박비를 추정한다.
    2. 식비를 추정한다.
    3. 교통비를 추정한다.
    4. 관광 및 체험 비용을 추정한다.
    5. 기타 비용을 포함한다.
    6. 전체 여행 경비를 계산한다.
    7. 주어진 예산과 비교한다.
    8. 예산이 부족하면 비용 절감 방안을 제시한다.

    비용 추정에 사용한 가정을 명확히 설명하라.
    실제 확인하지 않은 가격을 확정된 가격처럼 표현하지 마라.

    모든 답변은 한국어로 작성하라.
    """,
    expected_output="""
    다음 내용을 포함하는 여행 예산 분석 보고서:

    - 숙박비
    - 식비
    - 교통비
    - 관광 및 체험 비용
    - 기타 비용
    - 총 예상 경비
    - 예산 대비 분석
    """,
    agent=budget_agent,
    context=[planning_task, transport_task]
)


# Task 4: 최종 여행 계획 검토
review_task = Task(
    description="""
    여행 기획, 교통 분석, 예산 분석 결과를 종합하여
    최종 여행 계획을 작성하라.

    [검토 항목]
    1. 날짜별 여행 일정이 현실적인가?
    2. 이동 경로가 효율적인가?
    3. 예상 여행 경비가 합리적인가?
    4. 불필요한 활동이 포함되어 있는가?
    5. 추가로 고려해야 할 사항이 있는가?
    6. 여행자의 요구사항을 충분히 반영했는가?

    [작성 조건]
    문제가 발견되면 구체적인 개선 방안을 제시한다.
    원래 여행 조건을 임의로 변경하지 않는다.
    확인되지 않은 사항은 가정 또는 추정이라고 명시한다.

    최종 보고서는 다음 순서로 작성한다.

    1. 여행 개요
    2. 전체 여행 일정
    3. 날짜별 상세 일정
    4. 교통수단 및 이동 경로
    5. 예상 여행 경비
    6. 문제점 및 개선 사항
    7. 여행 시 유의사항

    모든 내용은 자연스럽고 이해하기 쉬운 한국어로 작성하라.
    """,
    expected_output="""
    최종 한국어 여행 계획 보고서.
    여행자가 실제 여행에 참고할 수 있도록
    구체적이고 체계적으로 작성한다.
    """,
    agent=reviewer,
    context=[planning_task, transport_task, budget_task]
)

# =====================================================
# 4. Crew 구성
# =====================================================

travel_crew = Crew(
    agents=[
        planner,
        transport_agent,
        budget_agent,
        reviewer
    ],
    tasks=[
        planning_task,
        transport_task,
        budget_task,
        review_task
    ],
    process=Process.sequential,
    verbose=True
)


# =====================================================
# 5. 사용자 입력
# =====================================================

def get_user_input():

    print("\n====================================")
    print("       AI 여행 계획 시스템")
    print("====================================\n")

    destination = input("여행 목적지 (예: 일본 오키나와): ")
    days = input("여행 기간 (일): ")
    travelers = input("여행 인원 (명): ")
    budget = input("전체 여행 예산: ")
    currency = input("통화 (예: JPY, KRW): ")
    style = input("여행 스타일 (예: 휴양, 관광, 맛집): ")
    transport = input("선호 교통수단 (예: 렌터카, 대중교통): ")
    requirements = input("특별 요구사항: ")

    return {
        "destination": destination,
        "days": days,
        "travelers": travelers,
        "budget": budget,
        "currency": currency,
        "style": style,
        "transport": transport,
        "requirements": requirements
    }


# =====================================================
# 6. Crew 실행
# =====================================================

if __name__ == "__main__":

    inputs = get_user_input()

    print("\n====================================")
    print("       AI 여행 계획 수립 시작")
    print("====================================\n")

    result = travel_crew.kickoff(inputs=inputs)

    print("\n====================================")
    print("          최종 여행 계획")
    print("====================================\n")

    print(result.raw)

    # 결과 파일 저장
    with open(
        "travel_plan.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(result.raw)

    print("\n여행 계획이 travel_plan.txt 파일로 저장되었습니다.")
