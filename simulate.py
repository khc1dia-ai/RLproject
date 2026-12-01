"""Run baseline and trained policy evaluations on CafeDiscountEnv and export replay JSON."""

import argparse
import csv
from datetime import date as dt_date
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from stable_baselines3 import PPO

import config
from env import CafeDiscountEnv
import reward as reward_module

# 숫자·경로 설정 (검토와 수정이 쉽도록 파일 맨 위에 모아 둡니다)
RANDOM_POLICY_SEED_OFFSET = 1000  # 가정 (환경 시드와 분리한 무작위 행동 시드)
CUSTOM_RULE_LOW_SAT_CUTOFF = 50.0  # 가정 (혼잡도 반영 규칙: 만족도 50 미만이면 할인 중단)
V2_ACCEPT_MAX_PROFIT_DROP_WON = 10_000.0  # 가정 (v2 채택 기준: v1 대비 30일 이익 감소 1만 원 이내)
MODEL_V1_PATH = Path("results/models/v1.zip")
MODEL_V2_PATH = Path("results/models/v2.zip")
LOGS_DIR = Path("results/logs")
SUMMARY_PATH = Path("results/sanity_check.md")
SUMMARY_V1_PATH = Path("results/summary_v1.md")
SUMMARY_V2_PATH = Path("results/summary_v2.md")
PUBLIC_DATA_DIR = Path("public/data")
PERSONAS_PATH = Path("data/personas.csv")
TRAITS_PATH = Path("data/customer_traits.csv")
EXTERNAL_PATH = Path("data/external_factors.csv")
WEEKDAY_LABELS = ("월", "화", "수", "목", "금", "토", "일")


def policy_do_nothing(obs: np.ndarray, rng: np.random.Generator) -> int:
    return 0


def policy_always_max(obs: np.ndarray, rng: np.random.Generator) -> int:
    return 2


def policy_random(obs: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.integers(0, len(config.TAKEOUT_DISCOUNT_RATES)))


def policy_custom_busy_aware(obs: np.ndarray, rng: np.random.Generator) -> int:
    """가정 규칙: 비 오는 날 평소 10%, 혼잡 요인 1개면 5%, 2개 이상이거나 만족도 50 미만이면 0%."""
    sat_norm, _days_left_norm, weather, is_wknd, is_hol, is_cin = obs
    sat = float(sat_norm) * config.SATISFACTION_MAX
    if weather < 0.5:
        return 0
    busy_count = int(is_wknd > 0.5) + int(is_hol > 0.5) + int(is_cin > 0.5)
    if sat < CUSTOM_RULE_LOW_SAT_CUTOFF or busy_count >= 2:
        return 0
    if busy_count == 1:
        return 1
    return 2


POLICIES: list[tuple[str, str, Callable[[np.ndarray, np.random.Generator], int]]] = [
    ("do_nothing", "아무것도 안 함 (항상 0%)", policy_do_nothing),
    ("always_max", "매일 최대로 행동 (비 오는 날 10%)", policy_always_max),
    ("random", "무작위 (0%·5%·10% 무작위)", policy_random),
    (
        "custom_busy_aware",
        "내가 정한 규칙 (혼잡도·만족도 반영, 가정)",
        policy_custom_busy_aware,
    ),
]


def load_weather_lookup() -> dict[str, dict[str, float]]:
    lookup: dict[str, dict[str, float]] = {}
    with EXTERNAL_PATH.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[r["date"]] = {
                "temp_max_c": float(r["temp_max_c"]),
                "temp_min_c": float(r["temp_min_c"]),
                "precipitation_mm": float(r["precipitation_mm"]),
                "snowfall_cm": float(r["snowfall_cm"]),
            }
    return lookup


def export_personas_summary() -> None:
    PUBLIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with PERSONAS_PATH.open(encoding="utf-8") as f:
        personas = list(csv.DictReader(f))
    with TRAITS_PATH.open(encoding="utf-8") as f:
        traits = {r["uuid"]: r for r in csv.DictReader(f)}

    summary = []
    for idx, p in enumerate(personas, start=1):
        tr = traits.get(p["uuid"], {})
        summary.append(
            {
                "customer_no": idx,
                "sex": p["sex"],
                "age": int(p["age"]),
                "occupation": p["occupation"],
                "family_type": p["family_type"],
                "takeout_preference": float(tr.get("takeout_preference", 0.55)),
                "cinema_visit_sensitivity": float(
                    tr.get("cinema_visit_sensitivity", 1.0)
                ),
            }
        )

    out_path = PUBLIC_DATA_DIR / "personas_summary.json"
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def evaluate_policy(
    key: str,
    label: str,
    policy_fn: Callable[[np.ndarray, np.random.Generator], int],
    weather_lookup: dict[str, dict[str, float]] | None = None,
    export_outputs: bool = True,
) -> dict[str, Any]:
    if weather_lookup is None:
        weather_lookup = load_weather_lookup()

    if export_outputs:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        PUBLIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{key}.csv"

    ep_profits: list[float] = []
    ep_profit_rewards: list[float] = []
    ep_terminal_penalties: list[float] = []
    ep_total_rewards: list[float] = []
    ep_avg_orders: list[float] = []
    ep_avg_ontime: list[float] = []
    ep_final_sat: list[float] = []
    ep_low_sat_days: list[int] = []
    ep_rainy_discount_rates: list[float] = []
    action_counts = [0] * len(config.TAKEOUT_DISCOUNT_RATES)
    rainy_action_counts = [0] * len(config.TAKEOUT_DISCOUNT_RATES)
    replay_episodes: list[dict] = []
    log_rows: list[list[Any]] = []

    for start_date in config.EVAL_START_DATES:
        env = CafeDiscountEnv(start_date=start_date)
        for seed in config.EVAL_SEEDS:
            obs, _ = env.reset(seed=seed)
            policy_rng = np.random.default_rng(seed + RANDOM_POLICY_SEED_OFFSET)

            total_profit = 0.0
            total_profit_reward = 0.0
            total_terminal_penalty = 0.0
            total_reward = 0.0
            orders_sum = 0.0
            ontime_sum = 0.0
            low_sat_days = 0
            day_records: list[dict] = []
            day_num = 0
            done = False
            info: dict = {}

            while not done:
                day_num += 1
                sat_norm, days_left_norm, weather, is_wknd, is_hol, is_cin = obs
                sat = float(sat_norm) * config.SATISFACTION_MAX
                days_left = round(float(days_left_norm) * config.EPISODE_DAYS)
                action = policy_fn(obs, policy_rng)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                comps = reward_module.compute_reward_components(
                    daily_profit=info["daily_profit"],
                    satisfaction=info["satisfaction"],
                    terminated=terminated,
                )
                total_profit += info["daily_profit"]
                total_profit_reward += comps["profit_reward"]
                total_terminal_penalty += comps["terminal_penalty"]
                total_reward += float(reward)
                orders_sum += info["total_orders"]
                ontime_sum += info["ontime_rate"]
                if info["satisfaction"] < config.LOW_SATISFACTION_THRESHOLD:
                    low_sat_days += 1
                action_counts[int(action)] += 1
                if weather > 0.5:
                    rainy_action_counts[int(action)] += 1
                    ep_rainy_discount_rates.append(info["applied_discount_rate"])

                if export_outputs:
                    d_str = info["date"]
                    wd = WEEKDAY_LABELS[dt_date.fromisoformat(d_str).weekday()]
                    w_extra = weather_lookup[d_str]

                    day_records.append(
                        {
                            "day": day_num,
                            "date": d_str,
                            "weekday": wd,
                            "weather_score": int(weather),
                            "temp_max_c": w_extra["temp_max_c"],
                            "temp_min_c": w_extra["temp_min_c"],
                            "precipitation_mm": w_extra["precipitation_mm"],
                            "snowfall_cm": w_extra["snowfall_cm"],
                            "is_weekend": int(is_wknd),
                            "is_holiday": int(is_hol),
                            "is_busy_cinema": int(is_cin),
                            "action": int(action),
                            "discount_rate": round(info["applied_discount_rate"], 4),
                            "normal_takeout_orders": round(
                                info["normal_takeout_orders"], 1
                            ),
                            "discounted_takeout_orders": round(
                                info["discounted_takeout_orders"], 1
                            ),
                            "delivery_orders": round(info["delivery_orders"], 1),
                            "total_orders": round(info["total_orders"], 1),
                            "ontime_rate": round(info["ontime_rate"], 4),
                            "satisfaction_before": round(float(sat), 1),
                            "satisfaction_after": round(info["satisfaction"], 1),
                            "daily_profit": round(info["daily_profit"], 1),
                            "reward": round(float(reward), 4),
                        }
                    )

                    state_str = (
                        f"sat={sat:.1f}|days={int(days_left)}|rain={int(weather)}"
                        f"|wknd={int(is_wknd)}|hol={int(is_hol)}|cin={int(is_cin)}"
                    )
                    action_str = (
                        f"{round(info['applied_discount_rate'] * 100)}%(act={action})"
                    )
                    response_str = (
                        f"orders={info['total_orders']:.1f}"
                        f"|ontime={info['ontime_rate'] * 100:.1f}%"
                        f"|next_sat={info['satisfaction']:.1f}"
                    )
                    log_rows.append(
                        [
                            start_date,
                            seed,
                            d_str,
                            "store_all",
                            state_str,
                            action_str,
                            response_str,
                            f"{info['daily_profit']:.1f}",
                        ]
                    )
                obs = next_obs

            ep_profits.append(total_profit)
            ep_profit_rewards.append(total_profit_reward)
            ep_terminal_penalties.append(total_terminal_penalty)
            ep_total_rewards.append(total_reward)
            ep_avg_orders.append(orders_sum / config.EPISODE_DAYS)
            ep_avg_ontime.append(ontime_sum / config.EPISODE_DAYS)
            ep_final_sat.append(info["satisfaction"])
            ep_low_sat_days.append(low_sat_days)
            if export_outputs:
                replay_episodes.append(
                    {
                        "episode_id": f"{start_date}_s{seed}",
                        "start_date": start_date,
                        "seed": seed,
                        "total_profit": round(total_profit, 1),
                        "total_reward": round(total_reward, 4),
                        "avg_orders": round(orders_sum / config.EPISODE_DAYS, 1),
                        "avg_ontime_rate": round(ontime_sum / config.EPISODE_DAYS, 4),
                        "final_satisfaction": round(info["satisfaction"], 1),
                        "low_sat_days": low_sat_days,
                        "days": day_records,
                    }
                )

    if export_outputs:
        with log_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "episode_start",
                    "seed",
                    "date",
                    "target",
                    "state",
                    "action",
                    "response",
                    "profit",
                ]
            )
            writer.writerows(log_rows)

        replay_path = PUBLIC_DATA_DIR / f"replay_{key}.json"
        replay_payload = {
            "policy_key": key,
            "policy_label": label,
            "episodes": replay_episodes,
        }
        replay_path.write_text(
            json.dumps(replay_payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    return {
        "key": key,
        "label": label,
        "avg_30d_profit": float(np.mean(ep_profits)),
        "avg_profit_reward": float(np.mean(ep_profit_rewards)),
        "avg_terminal_penalty": float(np.mean(ep_terminal_penalties)),
        "avg_total_reward": float(np.mean(ep_total_rewards)),
        "avg_daily_orders": float(np.mean(ep_avg_orders)),
        "avg_ontime_pct": float(np.mean(ep_avg_ontime) * 100.0),
        "avg_final_sat": float(np.mean(ep_final_sat)),
        "final_sat_lt45_episodes": int(
            sum(s < config.LOW_SATISFACTION_THRESHOLD for s in ep_final_sat)
        ),
        "avg_low_sat_days": float(np.mean(ep_low_sat_days)),
        "avg_rainy_discount_pct": float(np.mean(ep_rainy_discount_rates) * 100.0)
        if ep_rainy_discount_rates
        else 0.0,
        "action_counts": action_counts,
        "rainy_action_counts": rainy_action_counts,
    }


def make_ppo_policy(
    model_path: Path,
) -> Callable[[np.ndarray, np.random.Generator], int]:
    if not model_path.exists():
        raise FileNotFoundError(f"학습된 모델 파일을 찾을 수 없습니다: {model_path}")
    model = PPO.load(model_path, device="cpu")

    def _policy(obs: np.ndarray, rng: np.random.Generator) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return _policy


def export_manifest(
    policies: list[tuple[str, str, Callable[[np.ndarray, np.random.Generator], int]]]
    | None = None,
) -> None:
    target_policies = policies if policies is not None else POLICIES
    manifest = {
        "store_name": config.STORE_NAME,
        "business_type": config.BUSINESS_TYPE,
        "open_hour": config.OPEN_HOUR,
        "close_hour": config.CLOSE_HOUR,
        "episode_days": config.EPISODE_DAYS,
        "capacity_limit": config.DAILY_CAPACITY_LIMIT,
        "low_sat_threshold": config.LOW_SATISFACTION_THRESHOLD,
        "baseline_key": "custom_busy_aware",
        "reward_formula": (
            "v2 : 이익÷10만 − 월말 45↓ 벌점"
            if reward_module.REWARD_VERSION == "v2"
            else "v1 : 하루 주문별 이익(원) ÷ 100,000"
        ),
        "records": [
            {
                "key": k,
                "label": lbl,
                "file": f"/data/replay_{k}.json",
                **(
                    {
                        "learning_curve": "/data/learning_curve_v1.csv",
                        "reward_formula": "v1 : 하루 주문별 이익(원) ÷ 100,000",
                    }
                    if k == "ppo_v1"
                    else (
                        {
                            "learning_curve": "/data/learning_curve_v2.csv",
                            "reward_formula": "v2 : 이익÷10만 − 월말 45↓ 벌점",
                        }
                        if k == "ppo_v2"
                        else {}
                    )
                ),
            }
            for k, lbl, _ in target_policies
        ],
    }
    (PUBLIC_DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def evaluate_v1(model_path: Path = MODEL_V1_PATH) -> list[dict[str, Any]]:
    weather_lookup = load_weather_lookup()
    export_personas_summary()

    ppo_entry = (
        "ppo_v1",
        "학습된 정책 v1 (PPO, CPU)",
        make_ppo_policy(model_path),
    )
    all_policies = [*POLICIES, ppo_entry]
    results = [
        evaluate_policy(k, lbl, fn, weather_lookup) for k, lbl, fn in all_policies
    ]
    export_manifest(all_policies)

    by_key = {r["key"]: r for r in results}
    v1_profit = float(by_key["ppo_v1"]["avg_30d_profit"])
    do_nothing_profit = float(by_key["do_nothing"]["avg_30d_profit"])
    custom_profit = float(by_key["custom_busy_aware"]["avg_30d_profit"])
    total_steps = (
        len(config.EVAL_START_DATES) * len(config.EVAL_SEEDS) * config.EPISODE_DAYS
    )
    rainy_steps = sum(by_key["ppo_v1"]["rainy_action_counts"])

    SUMMARY_V1_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 학습된 정책 v1 평가 요약 (2025년 36판 기준)",
        "",
        f"- **평가 조건:** `1. 매장 정의` 평가 방법과 동일 — 2025년 비겹침 시작일 {len(config.EVAL_START_DATES)}개 × 난수 시드 {len(config.EVAL_SEEDS)}개(`{config.EVAL_SEEDS}`) = 정책별 총 {len(config.EVAL_START_DATES) * len(config.EVAL_SEEDS)}판 평균 (한 판 {config.EPISODE_DAYS}일, 총 {total_steps:,}일 중 비·눈 오는 날 {rainy_steps:,}일)",
        f"- **평가 모델:** `{model_path.as_posix()}` (`PPO` / `CPU`, 평가 시 결정적 선택 `deterministic=True`)",
        f"- **핵심 비교:** v1 평균 30일 이익 **{v1_profit:,.0f}원** (`아무것도 안 함` 대비 **{v1_profit - do_nothing_profit:+,.0f}원**, `내가 정한 규칙` 대비 **{v1_profit - custom_profit:+,.0f}원**)",
        "",
        "## 1. 성공 척도 및 보조 지표 비교",
        "",
        f"| 정책 / 시험 규칙 | 30일 누적 이익(원, 성공 척도) | 하루 평균 주문 수(잔) | 평균 제시간 제공률(%) | 최종 만족도(점) | 만족도 {config.LOW_SATISFACTION_THRESHOLD} 미만 일수(일) | 비 오는 날 평균 할인(%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['label']} | {r['avg_30d_profit']:,.0f} | {r['avg_daily_orders']:.1f} "
            f"| {r['avg_ontime_pct']:.2f}% | {r['avg_final_sat']:.1f} "
            f"| {r['avg_low_sat_days']:.2f} | {r['avg_rainy_discount_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. 행동별 선택 횟수 (36판 합계)",
            "",
            "> 맑은 날은 어떤 행동을 고르든 자동으로 정상가(0%)가 적용되므로, 실제 할인 결정이 반영되는 **비 오는 날 횟수**와 **전체 1,080일 선택 횟수**를 함께 정리했습니다.",
            "",
            "| 정책 / 시험 규칙 | 비 오는 날 `0%` (회) | 비 오는 날 `5%` (회) | 비 오는 날 `10%` (회) | 전체 `행동 0(0%)` (회) | 전체 `행동 1(5%)` (회) | 전체 `행동 2(10%)` (회) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        r0, r1, r2 = r["rainy_action_counts"]
        a0, a1, a2 = r["action_counts"]
        lines.append(
            f"| {r['label']} | {r0:,} | {r1:,} | {r2:,} | {a0:,} | {a1:,} | {a2:,} |"
        )

    SUMMARY_V1_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장 완료: {SUMMARY_V1_PATH}, {LOGS_DIR}/*.csv 및 {PUBLIC_DATA_DIR}/*.json")
    return results


def evaluate_v2(
    model_v2_path: Path = MODEL_V2_PATH, model_v1_path: Path = MODEL_V1_PATH
) -> list[dict[str, Any]]:
    weather_lookup = load_weather_lookup()
    if not (PUBLIC_DATA_DIR / "personas_summary.json").exists():
        export_personas_summary()

    all_policies: list[
        tuple[str, str, Callable[[np.ndarray, np.random.Generator], int]]
    ] = [*POLICIES]
    if model_v1_path.exists():
        all_policies.append(
            ("ppo_v1", "학습된 정책 v1 (PPO, CPU)", make_ppo_policy(model_v1_path))
        )
    all_policies.append(
        ("ppo_v2", "학습된 정책 v2 (PPO, CPU)", make_ppo_policy(model_v2_path))
    )

    # v1 및 기존 시험 규칙의 로그·public/data/ 재생 기록은 덮어쓰지 않고, ppo_v2만 새로 저장
    results = []
    for k, lbl, fn in all_policies:
        should_export = k == "ppo_v2" or not (PUBLIC_DATA_DIR / f"replay_{k}.json").exists()
        results.append(
            evaluate_policy(k, lbl, fn, weather_lookup, export_outputs=should_export)
        )
    export_manifest(all_policies)

    by_key = {r["key"]: r for r in results}
    v2 = by_key["ppo_v2"]
    v1 = by_key.get("ppo_v1")
    custom = by_key["custom_busy_aware"]
    do_nothing = by_key["do_nothing"]
    total_eps = len(config.EVAL_START_DATES) * len(config.EVAL_SEEDS)
    total_steps = total_eps * config.EPISODE_DAYS
    rainy_steps = sum(v2["rainy_action_counts"])

    v2_profit = float(v2["avg_30d_profit"])
    custom_profit = float(custom["avg_30d_profit"])
    dn_profit = float(do_nothing["avg_30d_profit"])
    v1_profit = float(v1["avg_30d_profit"]) if v1 else 0.0
    diff_v1 = v2_profit - v1_profit if v1 else 0.0

    # v2 채택 기준 판정 (project_spec.md 5절 확정안)
    cond_beats_custom = v2_profit > custom_profit
    cond_profit_drop_ok = (v1 is None) or (diff_v1 >= -V2_ACCEPT_MAX_PROFIT_DROP_WON)
    cond_safety_improved = (v1 is None) or (
        v2["final_sat_lt45_episodes"] < v1["final_sat_lt45_episodes"]
        or v2["avg_low_sat_days"] < v1["avg_low_sat_days"]
        or v2["avg_final_sat"] > v1["avg_final_sat"]
    )
    cond_guardrails_ok = (
        v2["avg_ontime_pct"] >= 90.0
        and v2["avg_final_sat"] >= 55.0
        and v2["avg_low_sat_days"] <= 3.0
        and v2["avg_rainy_discount_pct"] <= 7.5
        and v2["avg_daily_orders"] <= 295.0
    )
    accepted = (
        cond_beats_custom
        and cond_profit_drop_ok
        and cond_safety_improved
        and cond_guardrails_ok
    )

    SUMMARY_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 학습된 정책 v2 평가 요약 (2025년 36판 기준 · v1 비교)",
        "",
        f"- **평가 조건:** `1. 매장 정의` 평가 방법과 동일 — 2025년 비겹침 시작일 {len(config.EVAL_START_DATES)}개 × 난수 시드 {len(config.EVAL_SEEDS)}개(`{config.EVAL_SEEDS}`) = 정책별 총 {total_eps}판 평균 (총 {total_steps:,}일 중 비·눈 오는 날 {rainy_steps:,}일)",
        f"- **평가 모델:** `{model_v2_path.as_posix()}` (`PPO` / `CPU`, 보상 `v2`: 마지막 날 45점 미만 시 `−0.20 × (45 − 최종 만족도)`, `deterministic=True`)",
        f"- **핵심 비교:** v2 평균 30일 이익 **{v2_profit:,.0f}원** (`v1` 대비 **{diff_v1:+,.0f}원**, `내가 정한 규칙` 대비 **{v2_profit - custom_profit:+,.0f}원**, `아무것도 안 함` 대비 **{v2_profit - dn_profit:+,.0f}원**)",
        f"- **v2 채택 판정:** **{'채택 (PASS)' if accepted else '보류 (v1 유지 검토)'}** — `내가 정한 규칙 초과({'통과' if cond_beats_custom else '실패'})` · `v1 대비 감소 1만 원 이내({'통과' if cond_profit_drop_ok else '실패'})` · `월말 <45점/보조 지표 개선({'통과' if cond_safety_improved else '실패'})` · `1절 허용 기준 5종({'통과' if cond_guardrails_ok else '실패'})`",
        "",
        "## 1. 성공 척도 및 보조 지표 비교",
        "",
        f"| 정책 / 시험 규칙 | 30일 누적 이익(원) | 하루 평균 주문(잔) | 제시간 제공률(%) | 최종 만족도(점) | 월말 45 미만 판(/{total_eps}) | 45 미만 일수(일) | 비 평균 할인(%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['label']} | {r['avg_30d_profit']:,.0f} | {r['avg_daily_orders']:.1f} "
            f"| {r['avg_ontime_pct']:.2f}% | {r['avg_final_sat']:.1f} "
            f"| {r['final_sat_lt45_episodes']}판 | {r['avg_low_sat_days']:.2f} "
            f"| {r['avg_rainy_discount_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. 보상 항목별 합계 비교 (36판 평균, v2 보상 기준)",
            "",
            "| 정책 / 시험 규칙 | 이익 보상 합계 (이익÷10만 원) | 마지막 날 벌점 합계 (45점 미만) | 총 보상 합계 |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in results:
        lines.append(
            f"| {r['label']} | {r['avg_profit_reward']:.4f} "
            f"| {r['avg_terminal_penalty']:.4f} | {r['avg_total_reward']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. 행동별 선택 횟수 (36판 합계)",
            "",
            "| 정책 / 시험 규칙 | 비 오는 날 `0%` (회) | 비 오는 날 `5%` (회) | 비 오는 날 `10%` (회) | 전체 `행동 0(0%)` (회) | 전체 `행동 1(5%)` (회) | 전체 `행동 2(10%)` (회) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        r0, r1, r2 = r["rainy_action_counts"]
        a0, a1, a2 = r["action_counts"]
        lines.append(
            f"| {r['label']} | {r0:,} | {r1:,} | {r2:,} | {a0:,} | {a1:,} | {a2:,} |"
        )

    SUMMARY_V2_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장 완료: {SUMMARY_V2_PATH}, {LOGS_DIR}/ppo_v2.csv 및 {PUBLIC_DATA_DIR}/replay_ppo_v2.json (기존 v1 기록 보존)")
    return results


def main() -> list[dict[str, float | str]]:
    weather_lookup = load_weather_lookup()
    export_personas_summary()
    results = [
        evaluate_policy(k, lbl, fn, weather_lookup) for k, lbl, fn in POLICIES
    ]
    export_manifest()

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 가상 매장 시험 규칙 점검 결과 (Sanity Check)",
        "",
        f"- **평가 기준:** 2025년 비겹침 시작일 {len(config.EVAL_START_DATES)}개 × 난수 시드 {len(config.EVAL_SEEDS)}개(`{config.EVAL_SEEDS}`) = 규칙별 총 {len(config.EVAL_START_DATES) * len(config.EVAL_SEEDS)}판 평균 (한 판 {config.EPISODE_DAYS}일)",
        "- **내가 정한 규칙(`custom_busy_aware`, 가정):** 비 오는 날 평소 10% 할인, 주말·공휴일·영화관 중 1개 겹치면 5% 할인, 2개 이상 겹치거나 만족도 50 미만이면 0% 할인",
        "",
        f"| 시험 규칙 | 30일 누적 이익(원, 성공 척도) | 하루 평균 주문 수(잔) | 평균 제시간 제공률(%) | 최종 만족도(점) | 만족도 {config.LOW_SATISFACTION_THRESHOLD} 미만 일수(일) | 비 오는 날 평균 할인(%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['label']} | {r['avg_30d_profit']:,.0f} | {r['avg_daily_orders']:.1f} "
            f"| {r['avg_ontime_pct']:.2f}% | {r['avg_final_sat']:.1f} "
            f"| {r['avg_low_sat_days']:.2f} | {r['avg_rainy_discount_pct']:.2f}% |"
        )

    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines[5:]))
    print(f"\n저장 완료: {SUMMARY_PATH}, {LOGS_DIR}/*.csv 및 {PUBLIC_DATA_DIR}/*.json")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CafeDiscountEnv 정책 시뮬레이션 및 평가")
    parser.add_argument(
        "--eval-v1",
        action="store_true",
        help="학습된 v1 정책을 시험 규칙 4종과 함께 평가해 results/summary_v1.md 저장",
    )
    parser.add_argument(
        "--eval-v2",
        action="store_true",
        help="학습된 v2 정책을 v1·시험 규칙 4종과 함께 평가해 results/summary_v2.md 저장",
    )
    args = parser.parse_args()
    if args.eval_v2:
        evaluate_v2()
    elif args.eval_v1:
        evaluate_v1()
    else:
        main()
