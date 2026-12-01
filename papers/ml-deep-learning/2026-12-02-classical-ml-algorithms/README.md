# Daily AI Paper Recommendations

> **Date:** 2026-12-02
> **Module:** Module 3: Machine Learning and Deep Learning
> **Topic:** Classical ML Algorithms and Foundations

---

## Paper 1 (Classic): Statistical Modeling: The Two Cultures
- **Authors:** Leo Breiman
- **Year:** 2001
- **arXiv:** N/A (Statistical Science, Vol. 16, No. 3, pp. 199–231) — https://doi.org/10.1214/ss/1009213726
- **PDF:** [./statistical-modeling-two-cultures-breiman-2001.pdf](./statistical-modeling-two-cultures-breiman-2001.pdf)
- **Citation Count:** ~8,000+

### 요약
Random Forest의 저자 Breiman이 통계학계에 던진 문제 제기 논문입니다. 데이터가 특정 확률 모델에서 생성되었다고 가정하고 파라미터를 추정하는 "데이터 모델링 문화"와, 데이터 생성 과정을 블랙박스로 두고 예측 정확도로 모델을 평가하는 "알고리즘 모델링 문화"를 대비시키며, 통계학이 후자를 적극적으로 받아들여야 한다고 주장합니다. Cox, Efron, Parzen 등의 반론과 Breiman의 재반론까지 함께 실려 있어 논쟁 자체를 읽을 수 있습니다.

### 핵심 기여
- 모델 평가 기준을 "가정의 적합도(goodness-of-fit)"에서 "예측 정확도(holdout/교차검증)"로 옮겨야 한다는 관점을 명확히 정리
- "라쇼몽 효과(Rashomon effect)": 성능이 비슷한 서로 다른 모델이 여럿 존재하며, 하나의 모델만 해석하는 것이 위험하다는 점을 제시
- 정확도와 해석 가능성 사이의 긴장(Occam 딜레마)과 고차원 데이터에서 차원의 "축복" 개념을 제시하고, Random Forest의 변수 중요도로 해석 문제를 다루는 방법 제안

### 이 논문이 중요한 이유
오늘날 ML 엔지니어가 당연하게 여기는 "train/test 분리 → 예측 성능으로 모델 선택"이라는 사고방식의 철학적 출발점입니다. 동시에 Cox 등의 반론은 "왜 이 모델이 그렇게 예측하는가", "분포가 바뀌면 어떻게 되는가"라는 질문을 던지며, 지금의 설명 가능성(XAI)과 인과 추론, 분포 이동(distribution shift) 논의를 미리 보여줍니다. 모델을 만드는 사람이 "무엇을 최적화하고 있는가"를 스스로 묻게 만드는 논문입니다.

### 사전 지식
- 선형/로지스틱 회귀와 가설 검정의 기본 개념
- 결정 트리, 앙상블(배깅) 개념
- 교차 검증과 과적합

### 관련 논문
- [Random Forests (Breiman, 2001)](https://doi.org/10.1023/A:1010933404324)
- [Breiman's "Two Cultures" Revisited and Reconciled (Mukhopadhyay & Wang, 2020)](https://arxiv.org/abs/2005.13596)
- [Statistical Modeling: The Three Cultures (Daoud & Dubhashi, 2020)](https://arxiv.org/abs/2012.04570)

### 실무 적용
제품 팀에서 "설명이 되는 모델"과 "정확한 모델" 중 무엇을 택할지 논쟁이 생길 때 이 논문의 프레임이 그대로 쓰입니다. 예를 들어 대출 심사·의료처럼 설명 책임이 큰 영역은 데이터 모델링 관점(해석·인과)을, 추천·랭킹·광고처럼 예측 성능이 곧 비즈니스 지표인 영역은 알고리즘 모델링 관점을 우선합니다. 라쇼몽 효과는 "SHAP 값 하나만 보고 피처 중요도를 확정하지 말라"는 실무 원칙으로 이어집니다.

---

## Paper 2 (Classic): Random Search for Hyper-Parameter Optimization
- **Authors:** James Bergstra, Yoshua Bengio
- **Year:** 2012
- **arXiv:** N/A (Journal of Machine Learning Research, Vol. 13, pp. 281–305) — https://jmlr.org/papers/v13/bergstra12a.html
- **PDF:** [./random-search-hyperparameter-optimization-bergstra-2012.pdf](./random-search-hyperparameter-optimization-bergstra-2012.pdf)
- **Citation Count:** ~12,000+

### 요약
하이퍼파라미터 튜닝에서 격자 탐색(grid search)보다 무작위 탐색(random search)이 같은 계산 예산으로 더 좋은 모델을 찾는다는 것을 이론과 실험으로 보인 논문입니다. 핵심 이유는 대부분의 문제에서 성능에 실제로 영향을 주는 하이퍼파라미터는 소수뿐인데(낮은 유효 차원), 격자 탐색은 중요하지 않은 축에 시도를 낭비하기 때문입니다.

### 핵심 기여
- "낮은 유효 차원(low effective dimensionality)" 개념으로 랜덤 탐색이 격자 탐색보다 효율적인 이유를 설명
- 신경망·DBN 실험에서 랜덤 탐색이 격자 탐색 대비 훨씬 적은 시도로 동등 이상의 성능을 냄을 실증
- 랜덤 탐색을 새로운 순차적 최적화 기법(베이지안 최적화 등)의 기준선(baseline)으로 쓰자고 제안

### 이 논문이 중요한 이유
AutoML, Optuna, Ray Tune, Hyperband 같은 도구들이 모두 이 논문의 결론을 출발점으로 삼습니다. "모델 알고리즘"만큼 "모델을 고르는 절차"가 성능을 좌우한다는 점을 알려주며, 실험 예산을 어디에 써야 하는지 판단하는 기준을 줍니다. 오늘 Day 1 토픽의 recent_hint(AutoML)와 직접 연결되는 고전입니다.

### 사전 지식
- 하이퍼파라미터와 파라미터의 차이
- 검증 세트 기반 모델 선택, 교차 검증
- 간단한 확률 개념(균등 분포 샘플링, 기댓값)

### 관련 논문
- [Algorithms for Hyper-Parameter Optimization / TPE (Bergstra et al., 2011)](https://proceedings.neurips.cc/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html)
- [Practical Bayesian Optimization of Machine Learning Algorithms (Snoek et al., 2012)](https://arxiv.org/abs/1206.2944)
- [Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization (Li et al., 2016)](https://arxiv.org/abs/1603.06560)

### 실무 적용
XGBoost/LightGBM 튜닝 시 격자 대신 로그 스케일 분포에서 랜덤 샘플링(예: learning_rate ~ LogUniform)을 쓰는 것이 기본 관행이 되었습니다. 예산이 제한된 스타트업 환경이라면 "랜덤 탐색 50회 → 상위 구간에서 Optuna(TPE)로 좁히기" 같은 2단계 전략이 비용 대비 효과가 좋습니다. 또한 새로운 튜닝 기법을 도입할 때는 반드시 랜덤 탐색 대비 개선폭을 보고하는 것이 실험 설계의 기본입니다.

---

## Paper 3 (Recent): TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks
- **Authors:** Ivan Rubachev, Nikolay Kartashev, Yury Gorishniy, Artem Babenko
- **Year:** 2024 (ICLR 2025)
- **arXiv:** https://arxiv.org/abs/2406.19380
- **PDF:** [./tabred-benchmark-rubachev-2024.pdf](./tabred-benchmark-rubachev-2024.pdf)
- **Citation Count:** ~100+ (2026년 말 기준 추정)

### 요약
테이블 데이터 ML 벤치마크가 실제 산업 환경을 제대로 반영하지 못한다는 문제를 분석하고, 금융부터 음식 배달까지 8개의 산업용 데이터셋으로 구성된 TabReD 벤치마크를 제안합니다. 기존 학술 벤치마크에는 시간에 따라 변하는(temporal shift) 데이터와 피처가 많은 데이터가 부족하고, 일부 데이터셋은 합성·출처 불명·데이터 누수 문제가 있음을 밝혔습니다. 시간 기반 분할로 평가하면 랜덤 분할과 모델 순위가 달라지며, 단순한 MLP 계열과 GBDT가 가장 좋은 성능을 보였습니다.

### 핵심 기여
- 기존 학술 테이블 벤치마크 100여 개 데이터셋을 감사해 합성·출처 불명·비테이블 데이터와 누수가 있는 11개 데이터셋을 지적
- 시간 기반 분할과 풍부한 피처를 가진 8개 산업용 데이터셋 공개(`tabred` 패키지 제공)
- 시간 분할 평가에서는 복잡한 검색 기반·어텐션 기반 모델보다 GBDT와 단순 MLP(앙상블 포함)가 강하다는 결과 제시

### 이 논문이 중요한 이유
Paper 1의 "예측 정확도로 평가하라"는 원칙을 실무에 적용할 때 "어떻게 분할해서 평가하느냐"가 결론을 뒤집을 수 있음을 보여줍니다. 랜덤 분할 벤치마크에서 SOTA라는 모델이 실제 서비스(미래 데이터 예측)에서는 그렇지 않을 수 있다는 경고이며, 고전 ML(GBDT)이 여전히 강력한 기준선이라는 점을 재확인시켜 줍니다.

### 사전 지식
- GBDT(XGBoost/LightGBM/CatBoost)의 기본 원리
- MLP와 테이블 딥러닝 모델(FT-Transformer, TabR 등)의 개념
- 시계열 분할(time-based split)과 데이터 누수(data leakage)

### 관련 논문
- [Why do tree-based models still outperform deep learning on tabular data? (Grinsztajn et al., 2022)](https://arxiv.org/abs/2207.08815)
- [TabR: Tabular Deep Learning Meets Nearest Neighbors (Gorishniy et al., 2023)](https://arxiv.org/abs/2307.14338)
- [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling (Gorishniy et al., 2024)](https://arxiv.org/abs/2410.24210)

### 실무 적용
이탈 예측, 수요 예측, 사기 탐지처럼 "과거 데이터로 미래를 맞히는" 문제에서는 반드시 시간 기반 홀드아웃으로 오프라인 평가를 해야 온라인 A/B 결과와 괴리가 줄어듭니다. 새 모델 도입 검토 시 "튜닝된 GBDT + 단순 MLP 앙상블"을 기준선으로 두고, 시간 분할에서도 이길 때만 복잡한 모델을 채택하는 의사결정 규칙을 세울 수 있습니다.

---

## 추천 읽기 순서
1. **Statistical Modeling: The Two Cultures (Breiman, 2001)** — "무엇을 기준으로 좋은 모델이라 부르는가"라는 관점을 먼저 세웁니다. 본문(pp. 199–215)을 먼저 읽고, 시간이 있으면 Cox·Efron의 코멘트와 재반론을 이어서 읽는 것을 권장합니다.
2. **Random Search for Hyper-Parameter Optimization (Bergstra & Bengio, 2012)** — 모델 선택 절차를 효율적으로 설계하는 방법을 익힙니다. 1–3장과 Figure 1(격자 vs 랜덤)만 봐도 핵심을 잡을 수 있습니다.
3. **TabReD (Rubachev et al., 2024)** — 앞의 두 원칙(예측 기반 평가, 공정한 튜닝)이 실제 벤치마크에서 어떻게 깨지고 보완되는지 확인합니다.

## 핵심 테이크어웨이
- **평가 기준이 모델 선택을 결정한다:** 예측 정확도 중심 평가는 강력하지만, 해석 가능성과 분포 이동에 대한 질문을 함께 던져야 합니다.
- **튜닝 절차도 알고리즘의 일부다:** 같은 예산이라면 격자보다 랜덤(혹은 그 위의 베이지안 최적화)이 낫고, 새 기법은 랜덤 탐색 기준선과 비교해야 합니다.
- **분할 방식이 결론을 뒤집을 수 있다:** 랜덤 분할 벤치마크 결과를 그대로 믿지 말고, 실제 서비스 조건(시간 흐름)을 반영한 평가를 설계해야 합니다.
- **GBDT는 여전히 강력한 기준선이다:** 25년 전 Breiman이 내세운 트리 앙상블 계열이 2025년 산업 벤치마크에서도 최상위권입니다.

## 다음 토픽과의 연결
다음 토픽은 **Neural Network Fundamentals and Training**입니다. 오늘 TabReD에서 "단순 MLP도 잘 튜닝하면 GBDT와 경쟁한다"는 결과를 봤다면, 그 MLP를 안정적으로 학습시키는 기술(Batch Normalization, Dropout, 초기화, 정규화)이 바로 다음 주제입니다. 또한 Bergstra & Bengio의 하이퍼파라미터 탐색 관점은 신경망의 learning rate, dropout 비율 등을 다룰 때 그대로 이어집니다.
