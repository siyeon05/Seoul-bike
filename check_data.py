"""데이터 확인 코드: 불러오기 → 행·열 개수 → 변수명 → 결측치"""
import pandas as pd

# 이 CSV는 °C 같은 특수문자 때문에 utf-8이 아닌 latin-1(=ISO-8859-1)로 읽어야 함
df = pd.read_csv("data/SeoulBikeData.csv", encoding="latin-1")

print("행·열 개수:", df.shape)
print("\n변수명과 자료형:")
print(df.dtypes.to_string())
print("\n결측치 개수:")
print(df.isna().sum().to_string())
print("\n중복 행:", df.duplicated().sum())
print("\n앞 3줄:")
print(df.head(3).to_string())
