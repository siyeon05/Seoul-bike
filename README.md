# 서울시 따릉이 대여량 예측 SW

날씨와 시간 정보를 입력하면 머신러닝 회귀 모델이 **서울시 공공자전거(따릉이) 시간당 대여 대수**를 예측하는 CLI 프로그램입니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `check_data.py` | 데이터 확인: 행·열 개수, 변수명, 결측치 |
| `bike_model.py` | 모델 생성: 전처리 → 탐색적 분석 → 알고리즘 비교·튜닝 → `bike_model.joblib` 저장 |
| `bike_app.py` | 응용 SW: 저장된 모델을 불러와 3가지 기능 제공 |
| `data/SeoulBikeData.csv` | 학습 데이터 |

## 데이터 출처

- UCI Machine Learning Repository, *Seoul Bike Sharing Demand*
  https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
- 2017.12.1 ~ 2018.11.30, 1시간 단위 8,760행 × 14열, 결측치 없음

## 모델 성능

| 알고리즘 | 교차검증 R² | 테스트 R² | MAE(대) |
|---|---|---|---|
| LinearRegression | 0.533 | 0.550 | 324 |
| Ridge | 0.533 | 0.550 | 324 |
| RandomForest | 0.929 | 0.913 | 100 |
| **GradientBoosting ← 최종** | **0.941** | **0.922** | **96** |

## 실행 방법

```bash
pip install -r requirements.txt
python bike_model.py   # 모델 학습 및 저장 (1~2분)
python bike_app.py     # 응용 SW 실행
```

## 기능

1. **시간대 대여량 예측**: 월·요일·시간·날씨를 입력하면 그 시간의 대여 대수 예측
2. **하루 대여량 그래프**: 하루 24시간 예측값을 막대그래프로 보여주고 가장 붐비는/한산한 시간 안내
3. **따릉이 이용 추천**: 예측 대여량으로 혼잡도를 판정하고, 앞뒤 2시간 중 덜 붐비는 시간과 날씨 주의사항 안내

## 참고

- 강의 예제 코드 구조 참고: https://github.com/cgsong0730/ds_and_ai (assignment 폴더)
- GitHub Copilot 및 AI 코딩 도구를 활용해 개발
