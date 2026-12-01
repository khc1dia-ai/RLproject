"""
보상 함수 v2 — 이익 항목 + 마지막 날 위험선(45점) 미만 벌점 항목 (후보 A 확정안)

[v1(reward_v1.py)에서 무엇을 왜 바꿨는가]
1. 바꾼 것: 기존 v1의 '하루 주문별 이익 ÷ 10만 원'에 더해, 마지막 날(30일차) 마감 만족도가
   위험선(45점) 미만일 때만 부족한 1점당 0.20(2만 원 상당, 가정)을 한 번 빼는 벌점 항목을 추가했습니다.
2. 바꾼 이유: v1 진단 결과, 30일이 끝나기 직전(예: 2025-06-28, 남은 2일)에 만족도를 45점 아래(39점)로
   무너뜨리며 단기 이익만 챙기는 행동이 나타났습니다. 실제 매장에서는 월말 평판 추락이 다음 달 손님 이탈로
   이어지므로, 45점 회복(+2점/일)에 드는 다음 달 손실(회복 0.5일/점 × 하루 4만 원 = 1점당 2만 원)을
   마지막 날 벌점으로 반영했습니다.
3. 안전 장치: 1~29일과 45점 이상에서는 벌점이 0이므로, 이익을 포기하고 만족도를 쓸데없이 100점까지
   쌓는 보상 해킹이 생기지 않습니다.
"""

# 숫자 설정은 검토와 수정이 쉽도록 파일 맨 위에 모아 둡니다.
REWARD_VERSION = "v2"
REWARD_SCALE_WON = 100_000.0  # 가정 (보상 1 = 하루 이익 10만 원; 하루 보상 약 1~4 수준)
TERMINAL_SAT_THRESHOLD = 45.0  # 가정 (실제 고객 이탈이 시작되는 위험선 45.0점 미만)
TERMINAL_SAT_PENALTY_PER_POINT = 0.20  # 가정 (45점 미만 1점당 -0.20 = 20,000원, 회복 0.5일 × 4만 원)


def compute_reward_components(
    daily_profit: float,
    satisfaction: float = TERMINAL_SAT_THRESHOLD,
    terminated: bool = False,
) -> dict[str, float]:
    """보상을 이익 항목과 마지막 날 벌점 항목으로 나눠 계산합니다."""
    profit_reward = float(daily_profit / REWARD_SCALE_WON)
    if terminated and satisfaction < TERMINAL_SAT_THRESHOLD:
        terminal_penalty = -float(
            TERMINAL_SAT_PENALTY_PER_POINT * (TERMINAL_SAT_THRESHOLD - satisfaction)
        )
    else:
        terminal_penalty = 0.0
    return {
        "profit_reward": profit_reward,
        "terminal_penalty": terminal_penalty,
        "total_reward": profit_reward + terminal_penalty,
    }


def compute_reward(
    daily_profit: float,
    satisfaction: float = TERMINAL_SAT_THRESHOLD,
    terminated: bool = False,
) -> float:
    """항목별 보상의 합계(v2 보상)를 돌려줍니다."""
    return compute_reward_components(
        daily_profit=daily_profit,
        satisfaction=satisfaction,
        terminated=terminated,
    )["total_reward"]
