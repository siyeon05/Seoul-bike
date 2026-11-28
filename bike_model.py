"""
[모델 생성 코드] 서울시 따릉이 시간대별 대여량 예측 모델

하는 일 (위에서 아래로 순서대로 실행)
  1) CSV 불러오기
  2) 전처리: 운영 안 한 날 제거, 날짜에서 요일·월 뽑기, 열 이름 정리
  3) 탐색적 분석: 대여량과 관계가 큰 변수 확인
  4) 알고리즘 4개 비교 + 하이퍼파라미터 튜닝(GridSearchCV)
  5) 가장 좋은 모델을 joblib 파일로 저장 → bike_app.py에서 사용

실행:  python bike_model.py
데이터: UCI Machine Learning Repository "Seoul Bike Sharing Demand"
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/SeoulBikeData.csv"
MODEL_PATH = "bike_model.joblib"
RANDOM_STATE = 42

# 원래 열 이름이 길고 특수문자(°C)가 있어서 짧은 영어 이름으로 바꿈
RENAME = {
    "Date": "date", "Rented Bike Count": "count", "Hour": "hour",
    "Temperature(°C)": "temp", "Humidity(%)": "humidity", "Wind speed (m/s)": "wind",
    "Visibility (10m)": "visibility", "Dew point temperature(°C)": "dew_point",
    "Solar Radiation (MJ/m2)": "solar", "Rainfall(mm)": "rain", "Snowfall (cm)": "snow",
    "Seasons": "season", "Holiday": "holiday", "Functioning Day": "functioning",
}
# 모델 입력값(특성). 이슬점·일사량·가시거리는 일반 사용자가 알기 어려워 제외
NUM_FEATURES = ["hour", "temp", "humidity", "wind", "rain", "snow", "month"]
CAT_FEATURES = ["weekday", "season", "holiday"]
TARGET = "count"


def load_and_preprocess():
    # °C 기호 때문에 latin-1 인코딩으로 읽어야 함
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df = df.rename(columns=RENAME)
    print(f"[전처리] 원본 {df.shape[0]}행 x {df.shape[1]}열, 결측치 {int(df.isna().sum().sum())}개")

    # 따릉이를 운영하지 않은 시간(대여량이 무조건 0)은 예측 대상이 아니므로 제거
    before = len(df)
    df = df[df["functioning"] == "Yes"].copy()
    print(f"- 운영하지 않은 시간 제거: {before}행 → {len(df)}행")

    # 날짜(일/월/년)에서 월과 요일 만들기 (출퇴근 패턴은 평일·주말에 따라 다름)
    date = pd.to_datetime(df["date"], format="%d/%m/%Y")
    df["month"] = date.dt.month
    df["weekday"] = np.where(date.dt.dayofweek >= 5, "Weekend", "Weekday")
    print("- 날짜에서 '월(month)', '평일/주말(weekday)' 변수 생성")
    return df


def explore(df):
    print("\n[탐색적 분석]")
    print(f"- 시간당 대여량: 평균 {df[TARGET].mean():.0f}대, 최소 {df[TARGET].min()}대, 최대 {df[TARGET].max()}대")
    corr = df[NUM_FEATURES + ["dew_point", "solar", "visibility", TARGET]].corr()[TARGET]
    print(f"- 대여량과의 상관계수:\n{corr.drop(TARGET).round(3).sort_values(ascending=False).to_string()}")
    print(f"\n- 시간대별 평균 대여량(일부): {df.groupby('hour')[TARGET].mean().round(0).iloc[[3, 8, 13, 18, 22]].to_dict()}")
    print(f"- 계절별 평균 대여량: {df.groupby('season')[TARGET].mean().round(0).to_dict()}")
    print(f"- 평일/주말 평균 대여량: {df.groupby('weekday')[TARGET].mean().round(0).to_dict()}")


def build_pipeline(estimator):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),                       # 숫자 → 표준화
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),  # 글자 → 원-핫 인코딩
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


CANDIDATES = {
    "LinearRegression": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10]}),
    "RandomForest": (
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        {"model__n_estimators": [200], "model__max_depth": [None, 20],
         "model__min_samples_leaf": [1, 3]},
    ),
    "GradientBoosting": (
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        {"model__n_estimators": [300, 600], "model__learning_rate": [0.05, 0.1],
         "model__max_depth": [4, 6]},
    ),
}


def main():
    df = load_and_preprocess()
    explore(df)

    X, y = df[NUM_FEATURES + CAT_FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f"\n- 학습 {len(X_train)}개 / 테스트 {len(X_test)}개")

    print("\n[알고리즘 비교] 5-겹 교차검증 GridSearchCV → 테스트 데이터로 평가")
    results = []
    for name, (est, grid) in CANDIDATES.items():
        search = GridSearchCV(build_pipeline(est), grid, cv=5, scoring="r2", n_jobs=-1)
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        results.append({
            "모델": name, "CV_R2": search.best_score_,
            "테스트_R2": r2_score(y_test, pred), "MAE": mean_absolute_error(y_test, pred),
            "최적 파라미터": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "_est": search.best_estimator_,
        })
    table = pd.DataFrame(results).drop(columns="_est")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(table.to_string(index=False))

    best = max(results, key=lambda r: r["CV_R2"])
    print(f"\n[최종 선택] {best['모델']}  테스트 R2 {best['테스트_R2']:.4f} → 정확도 {best['테스트_R2'] * 100:.1f}%"
          f", 평균 오차 ±{best['MAE']:.0f}대")

    joblib.dump({
        "model": best["_est"], "model_name": best["모델"],
        "r2": float(best["테스트_R2"]), "mae": float(best["MAE"]),
        "num_features": NUM_FEATURES, "cat_features": CAT_FEATURES,
        "hourly_mean": df.groupby("hour")[TARGET].mean().round(0).to_dict(),
        "count_sorted": np.sort(df[TARGET].to_numpy()),
    }, MODEL_PATH)
    print(f"모델을 '{MODEL_PATH}'에 저장했습니다.")


if __name__ == "__main__":
    main()
