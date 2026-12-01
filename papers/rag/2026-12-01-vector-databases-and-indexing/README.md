# Daily AI Paper Recommendations

> **Date:** 2026-12-01
> **Module:** Module 9: RAG (Retrieval-Augmented Generation)
> **Topic:** Vector Databases and Indexing

---

## Paper 1 (Classic): Approximate Nearest Neighbor Search on High Dimensional Data — Experiments, Analyses, and Improvement
- **Authors:** Wen Li, Ying Zhang, Yifang Sun, Wei Wang, Mingjie Li, Wenjie Zhang, Xuemin Lin
- **Year:** 2016 (arXiv) / 2019 (IEEE TKDE)
- **arXiv:** https://arxiv.org/abs/1610.02455
- **PDF:** [./approximate-nn-search-experiments-li-2016.pdf](./approximate-nn-search-experiments-li-2016.pdf)
- **Citation Count:** ~500+

### 요약
해싱(LSH 계열), 파티셔닝(트리·클러스터), 양자화(PQ 계열), 그래프(KGraph·HNSW 등) 등 서로 다른 커뮤니티에서 나온 ANN 알고리즘 19종을 18개 데이터셋에서 같은 조건으로 비교한 대규모 실험 논문입니다. "어떤 상황에서 어떤 인덱스가 이기는가"를 데이터의 고유 차원(LID), 상대 대비(relative contrast) 같은 데이터 난이도 지표와 연결해 분석했고, 그 결과를 바탕으로 개선된 그래프 기반 방법(DPG)을 제안합니다.

### 핵심 기여
- 데이터베이스·머신러닝·컴퓨터비전 커뮤니티에 흩어져 있던 ANN 방법들을 하나의 공정한 벤치마크(검색 품질, 속도, 인덱스 크기, 구축 시간)로 비교
- 데이터셋 난이도 지표(Local Intrinsic Dimensionality, Relative Contrast)가 알고리즘 성능 순위를 어떻게 바꾸는지 실증 분석
- 그래프 기반 방법이 대부분 조건에서 우세함을 보이고, 이웃 다양성을 높인 개선 그래프 DPG(Diversified Proximity Graph) 제안

### 이 논문이 중요한 이유
벡터 DB를 고를 때 흔히 "HNSW가 제일 좋다"는 결론만 기억하지만, 이 논문은 왜 그런지, 언제 그렇지 않은지를 데이터 특성으로 설명합니다. 임베딩 모델을 바꾸면 벡터의 고유 차원과 분포가 바뀌고 같은 인덱스라도 recall이 크게 달라질 수 있다는 감각을 주기 때문에, 벤치마크 수치를 비판적으로 읽는 AI 엔지니어의 기본기가 됩니다.

### 사전 지식
- k-NN 검색과 ANN(근사 최근접 이웃)의 차이, Recall@k 지표
- LSH, Product Quantization, HNSW 같은 대표 인덱스의 대략적인 동작 원리
- 고차원에서 거리가 비슷해지는 "차원의 저주" 개념

### 관련 논문
- [ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms (Aumüller et al., 2018)](https://arxiv.org/abs/1807.05614)
- [Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs (Malkov & Yashunin, 2016)](https://arxiv.org/abs/1603.09320)
- [A Comprehensive Survey and Experimental Comparison of Graph-Based ANN Search (Wang et al., 2021)](https://arxiv.org/abs/2101.12631)

### 실무 적용
RAG 시스템에서 인덱스를 결정하기 전에 "우리 임베딩 데이터가 어려운 데이터인가"를 먼저 측정하는 습관으로 이어집니다. 예를 들어 사내 문서 임베딩 샘플 1만 개로 LID를 계산해보고, HNSW·IVF-PQ·ScaNN을 같은 recall 목표(예: 0.95)에서 QPS와 메모리로 비교하면, 벤더 마케팅 수치가 아니라 우리 데이터 기준의 선택 근거를 만들 수 있습니다.

---

## Paper 2 (Classic): Asymmetric LSH (ALSH) for Sublinear Time Maximum Inner Product Search (MIPS)
- **Authors:** Anshumali Shrivastava, Ping Li
- **Year:** 2014 (NeurIPS 2014, Outstanding Paper Award)
- **arXiv:** https://arxiv.org/abs/1405.5869
- **PDF:** [./asymmetric-lsh-mips-shrivastava-2014.pdf](./asymmetric-lsh-mips-shrivastava-2014.pdf)
- **Citation Count:** ~800+

### 요약
추천 시스템이나 임베딩 검색에서 자주 필요한 "내적(inner product)이 가장 큰 벡터 찾기(MIPS)"는 거리 공간이 아니어서 기존 LSH를 그대로 쓸 수 없다는 사실을 증명합니다. 대신 질의(query)와 데이터에 서로 다른 변환을 적용하는 비대칭(asymmetric) 해싱을 도입해, MIPS 문제를 L2 최근접 이웃 문제로 바꾸고 최초로 증명 가능한 sublinear 시간 알고리즘을 제시했습니다.

### 핵심 기여
- 기존(대칭) LSH 프레임워크로는 MIPS를 풀 수 없다는 불가능성 결과 제시
- 데이터와 질의에 서로 다른 전처리 변환을 적용하는 Asymmetric LSH 개념 정의
- 노름(norm) 스케일링 + 추가 차원 확장으로 MIPS를 근사 L2 NN 문제로 환원하고, 협업 필터링 데이터에서 실효성 검증

### 이 논문이 중요한 이유
오늘날 벡터 DB에서 고르는 `inner_product`, `cosine`, `L2` 메트릭 옵션의 이론적 차이를 이해하게 해주는 출발점입니다. 정규화되지 않은 임베딩에서 내적 검색을 할 때 왜 결과가 노름이 큰 벡터로 쏠리는지, 왜 많은 시스템이 "MIPS → L2 변환" 트릭을 쓰는지(FAISS, ScaNN 등)가 모두 이 논문의 계보입니다.

### 사전 지식
- 내적, 코사인 유사도, 유클리드 거리의 관계 (정규화 여부에 따른 동치 조건)
- Locality Sensitive Hashing의 기본 아이디어 (가까운 것끼리 같은 버킷에 모일 확률이 높음)
- 행렬 분해 기반 추천 모델(사용자·아이템 임베딩)의 개념

### 관련 논문
- [Similarity Search in High Dimensions via Hashing (Gionis, Indyk, Motwani, 1999)](https://www.vldb.org/conf/1999/P49.pdf)
- [Accelerating Large-Scale Inference with Anisotropic Vector Quantization / ScaNN (Guo et al., 2020)](https://arxiv.org/abs/1908.10396)
- [On Symmetric and Asymmetric LSHs for Inner Product Search (Neyshabur & Srebro, 2015)](https://arxiv.org/abs/1410.5518)

### 실무 적용
임베딩 모델이 정규화된 벡터를 내보내는지 먼저 확인하고, 그에 맞춰 벡터 DB 메트릭을 설정하는 판단에 직접 쓰입니다. 추천 시스템처럼 아이템 인기도가 벡터 노름에 녹아 있는 경우에는 일부러 내적 검색을 써야 하고, 문서 검색처럼 의미 유사도만 필요하면 정규화 후 코사인을 쓰는 것이 안전합니다. 이 차이를 모르면 "검색 결과가 특정 문서로만 쏠린다"는 품질 이슈를 디버깅하기 어렵습니다.

---

## Paper 3 (Recent): When Large Language Models Meet Vector Databases: A Survey
- **Authors:** Zhi Jing, Yongye Su, Yikun Han, Bo Yuan, Haiyun Xu, Chunjiang Liu, Kehai Chen, Min Zhang
- **Year:** 2024 (v4 updated 2025)
- **arXiv:** https://arxiv.org/abs/2402.01763
- **PDF:** [./llm-meet-vector-databases-survey-jing-2024.pdf](./llm-meet-vector-databases-survey-jing-2024.pdf)
- **Citation Count:** ~100+

### 요약
LLM의 한계(환각, 오래된 지식, 비싼 추론 비용, 기억 부재)를 벡터 데이터베이스가 어떻게 보완하는지 정리한 서베이입니다. 벡터 DB의 저장·인덱싱·검색 구조를 짧게 정리한 뒤, RAG, 시맨틱 캐시, 장기 메모리 등 LLM과 벡터 DB가 결합되는 패턴을 분류하고 앞으로의 과제(멀티모달, 하이브리드 검색, 비용·지연 최적화)를 제시합니다.

### 핵심 기여
- LLM의 구조적 문제(hallucination, knowledge freshness, memory, cost)와 벡터 DB의 해결 역할을 1:1로 매핑한 프레임워크 제시
- RAG뿐 아니라 시맨틱 캐싱(유사 질의 응답 재사용), 에이전트 메모리 저장소로서의 벡터 DB 활용을 함께 정리
- 주요 벡터 DB(Milvus, Pinecone, Weaviate, Qdrant, Chroma 등)와 인덱스 기법을 LLM 활용 관점에서 비교하고 미해결 연구 과제 제시

### 이 논문이 중요한 이유
앞의 두 고전 논문이 "인덱스 알고리즘"의 관점이라면, 이 논문은 "LLM 애플리케이션 아키텍처 안에서 벡터 DB가 맡는 역할"의 관점입니다. 강의에서 Module 8(메모리·오케스트레이션)과 Module 9(RAG)를 연결하는 다리 역할을 하며, 짧은 분량(6페이지)으로 전체 지형을 빠르게 잡을 수 있습니다.

### 사전 지식
- RAG의 기본 흐름 (임베딩 → 검색 → 프롬프트 주입 → 생성)
- 임베딩 모델과 벡터 유사도 검색의 개념
- LLM 서비스의 비용·지연 구조 (토큰 비용, 추론 시간)

### 관련 논문
- [Survey of Vector Database Management Systems (Pan, Wang, Li, 2023)](https://arxiv.org/abs/2310.14021)
- [Retrieval-Augmented Generation for Large Language Models: A Survey (Gao et al., 2023)](https://arxiv.org/abs/2312.10997)
- [MemGPT: Towards LLMs as Operating Systems (Packer et al., 2023)](https://arxiv.org/abs/2310.08560)

### 실무 적용
벡터 DB를 "RAG용 검색 엔진" 하나로만 쓰지 않고, 같은 인프라로 시맨틱 캐시(비슷한 질문에는 저장된 답변 재사용으로 LLM 호출 비용 절감)와 사용자별 장기 메모리(에이전트가 과거 대화를 기억)를 함께 설계하는 근거가 됩니다. 제품 관점에서는 "검색 품질" 외에 "LLM 호출 절감률", "캐시 적중률" 같은 지표로 벡터 DB 도입 효과를 측정할 수 있습니다.

---

## 추천 읽기 순서
1. **Paper 3 (Jing et al., 2024)** — 6페이지 서베이로 "LLM 앱에서 벡터 DB가 왜 필요한가"라는 큰 그림을 먼저 잡습니다.
2. **Paper 2 (Shrivastava & Li, 2014)** — 메트릭(내적 vs 거리)의 이론적 차이를 이해해, 벡터 DB 설정의 첫 단추를 이해합니다. 증명 부분은 건너뛰고 1~3장과 실험 위주로 읽어도 충분합니다.
3. **Paper 1 (Li et al., 2016)** — 여러 인덱스 계열을 실험으로 비교하며, 우리 데이터에 맞는 인덱스를 고르는 판단 기준을 세웁니다.

## 핵심 테이크어웨이
- **메트릭 선택이 인덱스 선택보다 먼저다:** 임베딩이 정규화되었는지, 내적과 코사인 중 무엇이 문제에 맞는지가 검색 결과를 근본적으로 결정합니다.
- **벤치마크는 데이터 난이도와 함께 읽어야 한다:** 같은 HNSW라도 데이터의 고유 차원에 따라 recall/QPS가 크게 달라지므로, 반드시 우리 데이터로 재측정해야 합니다.
- **벡터 DB는 검색 엔진 이상이다:** RAG, 시맨틱 캐시, 에이전트 메모리를 하나의 인프라로 설계하면 비용과 품질을 동시에 관리할 수 있습니다.

## 다음 토픽과의 연결
오늘로 Module 9(RAG) 사이클이 마무리되고, 다음 날부터 Module 3의 "Classical ML Algorithms and Foundations"로 다시 시작합니다. 오늘 다룬 ANN 검색의 핵심인 k-NN, 클러스터링(k-means 기반 IVF), 해싱은 모두 고전 머신러닝 알고리즘에 뿌리를 두고 있어서, 다음 사이클의 기초 ML 논문을 "벡터 검색의 원형"이라는 시각으로 다시 읽어보면 좋습니다.
