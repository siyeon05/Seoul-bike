"""
[응용 SW] 서울시 따릉이 대여량 예측 서비스 (CLI)

bike_model.py가 저장한 모델(bike_model.joblib)을 불러와서
사용자가 입력한 날짜·시간·날씨 정보로 따릉이 대여 대수를 예측한다.

실행:  python bike_app.py
"""
import sys

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "bike_model.joblib"


# ------------------------------------------------------------
# 공통 도구
# ------------------------------------------------------------
def load_bundle():
    """저장된 모델과 통계 정보를 불러온다."""
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        sys.exit(f"[오류] {MODEL_PATH} 파일이 없습니다. 먼저 'python bike_model.py'를 실행하세요.")


def input_number(prompt, low, high, integer=False):
    """low~high 사이의 숫자를 입력받는다. 잘못 입력하면 다시 물어본다."""
    while True:
        text = input(f"{prompt} ({low}~{high}): ").strip()
        try:
            value = int(text) if integer else float(text)
        except ValueError:
            print("  숫자로 입력해주세요.")
            continue
        if low <= value <= high:
            return value
        print(f"  {low}~{high} 사이로 입력해주세요.")


def input_yes_no(prompt):
    """y/n으로 대답을 입력받는다."""
    while True:
        answer = input(f"{prompt} (y/n): ").strip().lower()
        if answer in ("y", "n"):
            return answer == "y"
        print("  y 또는 n으로 입력해주세요.")


def month_to_season(month):
    """월을 데이터에서 쓰는 계절 이름으로 바꾼다."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def ask_conditions(ask_hour=True):
    """예측에 필요한 날짜·날씨 정보를 입력받아 사전(dict)으로 돌려준다."""
    cond = {}
    cond["month"] = input_number("- 월", 1, 12, integer=True)
    cond["weekday"] = "Weekend" if input_yes_no("- 주말(토·일)인가요?") else "Weekday"
    cond["holiday"] = "Holiday" if input_yes_no("- 공휴일인가요?") else "No Holiday"
    if ask_hour:
        cond["hour"] = input_number("- 시간(시)", 0, 23, integer=True)
    cond["temp"] = input_number("- 기온(°C)", -20, 40)
    cond["humidity"] = input_number("- 습도(%)", 0, 100)
    cond["wind"] = input_number("- 풍속(m/s)", 0, 10)
    cond["rain"] = input_number("- 시간당 강수량(mm, 없으면 0)", 0, 40)
    cond["snow"] = input_number("- 적설량(cm, 없으면 0)", 0, 10)
    cond["season"] = month_to_season(cond["month"])
    return cond


def predict(bundle, rows):
    """조건 목록(rows)을 표로 만들어 모델에 넣고 예측 대수를 돌려준다."""
    columns = bundle["num_features"] + bundle["cat_features"]
    X = pd.DataFrame(rows)[columns]
    # 대여 대수는 음수가 될 수 없으므로 0 미만은 0으로 맞춤
    return [max(0, round(float(p))) for p in bundle["model"].predict(X)]


# ------------------------------------------------------------
# 기능 1: 시간대 대여량 예측
# ------------------------------------------------------------
def predict_one_hour(bundle):
    print("\n[기능 1] 시간대 대여량 예측")
    cond = ask_conditions()
    count = predict(bundle, [cond])[0]
    avg = bundle["hourly_mean"][cond["hour"]]
    print(f"\n  ▶ {cond['month']}월 {cond['hour']}시 예상 대여량: 약 {count:,}대")
    print(f"    (1년 평균 {cond['hour']}시 대여량: {avg:,.0f}대, 평균 오차 약 ±{bundle['mae']:.0f}대)")
    return cond, count


# ------------------------------------------------------------
# 기능 2: 하루 대여량 그래프
# ------------------------------------------------------------
def predict_one_day(bundle):
    print("\n[기능 2] 하루 24시간 대여량 그래프")
    print("하루 동안 날씨가 같다고 가정하고 0시~23시를 모두 예측합니다.")
    cond = ask_conditions(ask_hour=False)
    rows = [{**cond, "hour": h} for h in range(24)]
    counts = predict(bundle, rows)

    top = max(counts)
    print(f"\n  {cond['month']}월 시간대별 예상 대여량 (■ 1칸 ≈ {max(1, top // 40)}대)")
    for hour, count in enumerate(counts):
        bar = "■" * round(count / top * 40) if top > 0 else ""
        print(f"  {hour:2d}시 | {bar} {count:,}")

    busiest = counts.index(max(counts))
    quietest = counts.index(min(counts))
    print(f"\n  ▶ 하루 총 예상 대여량: 약 {sum(counts):,}대")
    print(f"  ▶ 가장 붐비는 시간: {busiest}시 ({counts[busiest]:,}대)")
    print(f"  ▶ 가장 한산한 시간: {quietest}시 ({counts[quietest]:,}대)")


# ------------------------------------------------------------
# 기능 3: 따릉이 이용 추천 (혼잡도 + 날씨 주의)
# ------------------------------------------------------------
def congestion_level(bundle, count):
    """1년 전체 시간당 대여량 중 몇 % 위치인지로 혼잡도를 판정한다."""
    below = np.searchsorted(bundle["count_sorted"], count) / len(bundle["count_sorted"])
    if below >= 0.75:
        return "붐빔 🔴", below
    if below >= 0.40:
        return "보통 🟡", below
    return "여유 🟢", below


def recommend(bundle):
    print("\n[기능 3] 따릉이 이용 추천")
    print("타고 싶은 시간과 날씨를 입력하면 혼잡도와 더 좋은 시간을 알려드려요.")
    cond = ask_conditions()
    hours = [h for h in range(cond["hour"] - 2, cond["hour"] + 3) if 0 <= h <= 23]
    counts = dict(zip(hours, predict(bundle, [{**cond, "hour": h} for h in hours])))

    count = counts[cond["hour"]]
    level, below = congestion_level(bundle, count)
    print(f"\n  ▶ {cond['hour']}시 예상 대여량: 약 {count:,}대 → 혼잡도 {level}")
    print(f"    (1년 전체 시간 중 대여량이 이보다 적었던 시간이 {below * 100:.0f}%)")
    if level.startswith("붐빔"):
        print("    이용자가 많아 대여소에 자전거가 없을 수 있어요.")

    print("\n  [앞뒤 2시간 비교]")
    for h, c in counts.items():
        mark = " ← 입력한 시간" if h == cond["hour"] else ""
        print(f"    {h:2d}시: 약 {c:,}대 ({congestion_level(bundle, c)[0]}){mark}")
    best = min(counts, key=counts.get)
    if best != cond["hour"]:
        print(f"  ▶ 추천: {best}시에 타면 덜 붐벼요 (약 {counts[best]:,}대)")
    else:
        print("  ▶ 입력한 시간이 앞뒤 시간 중 가장 한산해요!")

    # 날씨 주의사항
    tips = []
    if cond["rain"] > 0:
        tips.append("비가 와요. 미끄럼에 주의하거나 다른 교통수단을 고려하세요.")
    if cond["snow"] > 0:
        tips.append("눈이 쌓였어요. 자전거 이용은 위험할 수 있어요.")
    if cond["temp"] >= 30:
        tips.append("기온이 높아요. 물을 챙기고 무리하지 마세요.")
    if cond["temp"] <= 0:
        tips.append("영하의 날씨예요. 장갑과 방한복을 챙기세요.")
    if cond["wind"] >= 5:
        tips.append("바람이 강해요. 주행에 주의하세요.")
    print("\n  [날씨 주의]")
    for tip in tips or ["타기 좋은 날씨예요! 안전하게 이용하세요."]:
        print("    - " + tip)


# ------------------------------------------------------------
# 메인 메뉴
# ------------------------------------------------------------
def main():
    bundle = load_bundle()
    print("=" * 50)
    print(" 서울시 따릉이 대여량 예측 서비스")
    print(f" 모델: {bundle['model_name']}, 정확도(R2) {bundle['r2'] * 100:.1f}%")
    print("=" * 50)

    while True:
        print("\n1. 시간대 대여량 예측")
        print("2. 하루 대여량 그래프")
        print("3. 따릉이 이용 추천")
        print("0. 종료")
        choice = input("메뉴를 선택하세요: ").strip()
        if choice == "1":
            predict_one_hour(bundle)
        elif choice == "2":
            predict_one_day(bundle)
        elif choice == "3":
            recommend(bundle)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("메뉴 번호를 다시 확인해주세요.")


if __name__ == "__main__":
    main()
