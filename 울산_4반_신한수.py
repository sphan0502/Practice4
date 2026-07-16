"""
================================================================================
[프로그램 개요]
- 프로그램명: [Day 2] 실습 4 - 시각화 4종, 통계 검정, sklearn Pipeline, Plotly
- 작성자: 울산_4반_신한수
- 최초 작성일: 2026-07-16
- 주요 기능:
  1. 기초 데이터 로딩 및 IQR 이상치 제거 (Practice 3 연계)
  2. Matplotlib/Seaborn을 활용한 2x2 EDA 서브플롯 시각화
  3. Scipy를 활용한 T-test(평균 차이) 및 카이제곱 검정(독립성) 수행
  4. Scikit-learn Pipeline(ColumnTransformer + Ridge) 구축 및 모델 저장
  5. Plotly Express를 활용한 인터랙티브 차트 생성 및 HTML 저장
================================================================================
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
import joblib
import plotly.express as px
import platform

# 한글 폰트 깨짐 방지 설정
if platform.system() == 'Darwin':  # macOS
    plt.rc('font', family='AppleGothic')
elif platform.system() == 'Windows':  # Windows
    plt.rc('font', family='Malgun Gothic')
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 0) 데이터 준비 (Practice 3 연계)
# ==========================================
def load_and_clean_data(file_name="sales_100k.csv"):
    """
    파일을 읽어 결측치와 이상치를 제거한 깨끗한 DataFrame을 반환합니다.
    """
    if not os.path.exists(file_name):
        raise FileNotFoundError(f"오류: '{file_name}' 파일이 없습니다.")
    
    df = pd.read_csv(file_name)
    df = df.dropna(subset=['amount', 'region', 'category', 'order_date', 'customer_age', 'quantity'])
    
    # IQR 이상치 제거
    Q1 = df['amount'].quantile(0.25)
    Q3 = df['amount'].quantile(0.75)
    IQR = Q3 - Q1
    df_filtered = df[df['amount'].between(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)].copy()
    
    # 날짜 데이터 처리 (월 추출)
    df_filtered['order_date'] = pd.to_datetime(df_filtered['order_date'])
    df_filtered['month'] = df_filtered['order_date'].dt.month
    
    return df_filtered

# ==========================================
# 1) EDA 시각화 4종 (2x2 서브플롯)
# ==========================================
def run_visualizations(df):
    """
    히스토그램(KDE), 박스플롯, 월별 라인 차트, 상관 히트맵을 2x2 서브플롯으로 출력합니다.
    """
    print("\nEDA 시각화 4종 생성 중...")
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 히스토그램 + KDE (분포)
        sns.histplot(df['amount'], kde=True, ax=axes[0, 0], color='blue')
        axes[0, 0].set_title('매출액(Amount) 분포')
        
        # 2. 박스플롯 (그룹 비교)
        sns.boxplot(data=df, x='region', y='amount', ax=axes[0, 1], palette='Set2')
        axes[0, 1].set_title('지역별 매출액 박스플롯')
        
        # 3. 월별 라인 차트 (추세)
        monthly_sales = df.groupby('month')['amount'].sum().reset_index()
        sns.lineplot(data=monthly_sales, x='month', y='amount', marker='o', ax=axes[1, 0], color='green')
        axes[1, 0].set_title('월별 총 매출 추이')
        axes[1, 0].set_xticks(range(1, 13))
        
        # 4. 상관 히트맵 (상관관계)
        corr = df[['amount', 'quantity', 'unit_price', 'customer_age']].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=axes[1, 1])
        axes[1, 1].set_title('수치형 변수 상관 히트맵')
        
        plt.tight_layout()
        plt.savefig("eda_subplots.png") # 파일로도 저장
        print(" -> EDA 시각화 4종 (2×2 서브플롯) 완료 (화면 창을 닫으면 다음 단계가 진행됩니다. 'eda_subplots.png' 저장됨)")
        plt.show()
        
    except Exception as e:
        print(f"시각화 중 오류 발생: {e}")

# ==========================================
# 2) 통계 검정 (t-test + 카이제곱)
# ==========================================
def run_statistics(df):
    """
    서울 vs 부산 평균 매출 차이(t-test) 및 지역-카테고리 독립성(카이제곱)을 검정합니다.
    """
    print("\n" + "="*50)
    print(" 통계 검정 결과")
    print("="*50)
    try:
        # T-test: 서울 vs 부산 평균 매출 차이
        seoul_amount = df[df['region'] == '서울']['amount']
        busan_amount = df[df['region'] == '부산']['amount']
        
        t_stat, p_val_t = stats.ttest_ind(seoul_amount, busan_amount, equal_var=False)
        print(f"[T-test] 서울 vs 부산 매출 차이")
        print(f" - t-통계량: {t_stat:.3f}, p-value: {p_val_t:.4f}")
        
        if p_val_t < 0.05:
            print(" -> [해석] p-value가 0.05 미만이므로 서울과 부산의 평균 매출은 통계적으로 유의미한 차이가 있습니다.")
        else:
            print(" -> [해석] p-value가 0.05 이상이므로 서울과 부산의 평균 매출 차이는 통계적으로 유의미하지 않습니다.")
            
        # 카이제곱 검정: 지역과 카테고리의 독립성
        print("\n[카이제곱 검정] 지역과 상품 카테고리의 독립성")
        cross_tab = pd.crosstab(df['region'], df['category'])
        chi2, p_val_c, dof, expected = stats.chi2_contingency(cross_tab)
        print(f" - 카이제곱 통계량: {chi2:.3f}, p-value: {p_val_c:.4f}")
        
        if p_val_c < 0.05:
            print(" -> [해석] p-value가 0.05 미만이므로 지역과 카테고리는 서로 연관성(종속성)이 있습니다.")
        else:
            print(" -> [해석] p-value가 0.05 이상이므로 지역과 카테고리는 서로 독립적입니다.")
            
    except Exception as e:
        print(f"통계 검정 중 오류 발생: {e}")

# ==========================================
# 3) sklearn Pipeline 구성 + 저장
# ==========================================
def run_ml_pipeline(df):
    """
    전처리(스케일링, 원핫인코딩)와 회귀 모델을 Pipeline으로 묶어 학습하고 평가한 뒤 파일로 저장합니다.
    """
    print("\n" + "="*50)
    print(" ML Pipeline 훈련 및 저장")
    print("="*50)
    try:
        # 특성(X)과 타겟(y) 분리
        X = df[['customer_age', 'quantity', 'region', 'category']]
        y = df['amount']
        
        # 훈련/테스트 세트 분리
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 전처리 파이프라인 설정
        num_cols = ['customer_age', 'quantity']
        cat_cols = ['region', 'category']
        
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ])
        
        # 최종 모델 파이프라인 설정
        pipeline = Pipeline([
            ('prep', preprocessor),
            ('model', Ridge(alpha=1.0))
        ])
        
        # 학습 및 평가
        pipeline.fit(X_train, y_train)
        score = pipeline.score(X_test, y_test)
        
        print(f" - 모델 훈련 완료! 테스트 세트 R2 Score (설명력): {score:.3f}")
        
        # 모델 저장
        model_filename = 'sales_pipeline_model.joblib'
        joblib.dump(pipeline, model_filename)
        print(f" - 모델 저장 완료: '{model_filename}'")
        
        # 모델 재로딩 테스트
        loaded_model = joblib.load(model_filename)
        print(f" - 모델 재로딩 테스트 성공! (로드된 모델 타입: {type(loaded_model).__name__})")
        
    except Exception as e:
        print(f"ML Pipeline 오류 발생: {e}")

# ==========================================
# 4) Plotly 인터랙티브 차트 저장
# ==========================================
def run_plotly_chart(df):
    """
    지역 및 카테고리별 총매출을 Plotly 인터랙티브 막대 차트로 생성하고 HTML로 저장합니다.
    """
    print("\n" + "="*50)
    print(" Plotly 인터랙티브 차트 생성 및 저장")
    print("="*50)
    try:
        # 집계
        grouped = df.groupby(['region', 'category'], as_index=False)['amount'].sum()
        
        # Plotly Express 바 차트 생성
        fig = px.bar(
            grouped, 
            x='region', 
            y='amount', 
            color='category', 
            barmode='group',
            title='지역 및 카테고리별 총 매출액',
            labels={'region': '지역', 'amount': '총 매출액 (원)', 'category': '카테고리'}
        )
        
        # HTML 저장
        html_filename = "plotly_sales_chart.html"
        fig.write_html(html_filename)
        print(f" - 인터랙티브 차트 저장 완료: '{html_filename}'")
        
    except Exception as e:
        print(f"Plotly 차트 생성 중 오류 발생: {e}")

# ==========================================
# 메인 실행부
# ==========================================
def main():
    try:
        # 데이터 준비
        df = load_and_clean_data("sales_100k.csv")
        print(f"데이터 준비 완료: 총 {len(df):,}행")
        
        # 1. 2x2 시각화
        run_visualizations(df)
        
        # 2. 통계 검정
        run_statistics(df)
        
        # 3. ML 파이프라인
        run_ml_pipeline(df)
        
        # 4. Plotly 차트
        run_plotly_chart(df)
        
        print("\n [Practice 4] 1), 2), 3), 4)가 모두 완료되었습니다.")
        
    except Exception as e:
        print(f"메인 실행 중 치명적인 오류 발생: {e}")

if __name__ == "__main__":
    main()