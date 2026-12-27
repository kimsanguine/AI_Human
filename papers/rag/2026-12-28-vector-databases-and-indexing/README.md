# Daily AI Paper Recommendations

> **Date:** 2026-12-28
> **Module:** Module 9: RAG (Retrieval-Augmented Generation)
> **Topic:** Vector Databases and Indexing

> 이번 사이클에서는 이전에 다룬 FAISS·HNSW·ScaNN·DiskANN·PQ·SPANN·NSG·LSH·ANN-Benchmarks·Manu·IVF-HNSW·ALSH·FreshDiskANN·RaBitQ·ACORN·Seismic 등과 겹치지 않도록, **"10억 개 규모에서는 어떤 인덱스가 실제로 이기는가?"**, **"인덱스 알고리즘과 벡터 데이터베이스는 무엇이 다른가?"**, **"문서 하나를 벡터 여러 개로 표현하면 인덱스는 어떻게 바뀌어야 하는가?"**라는 세 질문에 답하는 논문을 골랐습니다.

---

## Paper 1 (Classic): Results of the NeurIPS'21 Challenge on Billion-Scale Approximate Nearest Neighbor Search
- **Authors:** Harsha Vardhan Simhadri, George Williams, Martin Aumüller, Matthijs Douze, Artem Babenko, Dmitry Baranchuk, Qi Chen, Lucas Hosseini, Ravishankar Krishnaswamy, Gopal Srinivasa, Suhas Jayaram Subramanya, Jingdong Wang
- **Year:** 2022 (NeurIPS 2021 Competitions and Demonstrations Track, PMLR 176)
- **arXiv:** https://arxiv.org/abs/2205.03763
- **PDF:** [./big-ann-neurips21-challenge-simhadri-2022.pdf](./big-ann-neurips21-challenge-simhadri-2022.pdf)
- **Citation Count:** 약 150회 이상 (approximate)

### 요약
대부분의 ANN 벤치마크가 100만 개 규모에 머물러 있던 상황에서, 10억 개 규모 데이터셋 6종으로 ANN 알고리즘을 **하드웨어 비용·정확도·성능** 기준으로 비교한 Big-ANN-Benchmarks 대회의 결과 보고서입니다. 제한된 메모리의 표준 VM(T1), SSD 활용(T2), 맞춤형 하드웨어(T3) 세 트랙으로 나누어, "같은 예산에서 누가 더 잘 찾는가"를 따졌습니다.

### 핵심 기여
- 모달리티·차원·거리 함수가 서로 다른 10억 개 규모 공개 데이터셋 6종(이 중 4종은 신규 공개)을 정리하여 이후 연구의 표준 평가 세트로 만듦
- 메모리 제한 환경(T1), SSD 기반(T2), GPU·전용 가속기(T3)로 트랙을 나누어 **하드웨어 제약을 평가의 1급 조건**으로 올림
- FAISS-IVF·DiskANN 같은 강력한 베이스라인을 여러 참가팀이 넘어섰음을 보이고, 재현 가능한 오픈소스 평가 프레임워크를 공개

### 이 논문이 중요한 이유
벡터 인덱스를 고를 때 "recall이 몇 %인가"만 보면 실무에서 틀린 결정을 내리기 쉽습니다. 이 논문은 **메모리·디스크·전용 하드웨어 비용까지 함께 놓고 비교하는 사고방식**을 정착시켰습니다. 100만 개에서 잘 되던 인덱스가 10억 개에서는 메모리에 올라가지도 않는다는 사실을, 숫자로 확인할 수 있는 거의 유일한 공개 자료입니다.

### 사전 지식
- ANN의 기본 개념과 recall@k, QPS 지표
- IVF(역색인)와 그래프 기반 인덱스(HNSW, DiskANN)의 대략적인 동작 원리
- Product Quantization 등 벡터 압축의 기본 아이디어

### 관련 논문
- [ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms (Aumüller et al., 2018)](https://arxiv.org/abs/1807.05614)
- [Billion-scale similarity search with GPUs (Johnson et al., 2017)](https://arxiv.org/abs/1702.08734)
- [Results of the Big ANN: NeurIPS'23 competition (Simhadri et al., 2024)](https://arxiv.org/abs/2409.17424)

### 실무 적용
RAG 서비스의 문서 수가 수백만에서 수억 개로 늘어날 때, "지금 인덱스를 그대로 키워도 되는가, 디스크 기반으로 옮겨야 하는가"를 판단하는 기준표로 쓸 수 있습니다. 벡터 DB 벤더가 제시하는 벤치마크 수치를 읽을 때도, **어떤 하드웨어에서 어떤 recall 기준으로 잰 QPS인지**를 먼저 묻는 습관을 이 논문에서 배울 수 있습니다.

---

## Paper 2 (Classic): Milvus: A Purpose-Built Vector Data Management System
- **Authors:** Jianguo Wang, Xiaomeng Yi, Rentong Guo, Hai Jin, Peng Xu, Shengjun Li, et al. (Zilliz & Purdue University)
- **Year:** 2021 (SIGMOD 2021)
- **arXiv:** arXiv 미등록 — DOI: https://doi.org/10.1145/3448016.3457550
- **PDF:** [./milvus-vector-data-management-wang-2021.pdf](./milvus-vector-data-management-wang-2021.pdf) (출처: https://www.cs.purdue.edu/homes/csjgwang/pubs/SIGMOD21_Milvus.pdf)
- **Citation Count:** 약 900회 이상 (approximate)

### 요약
FAISS 같은 라이브러리는 "정적인 벡터 묶음에서 빠르게 찾기"는 잘하지만, 데이터가 계속 들어오고 지워지며 속성 필터까지 걸리는 실제 서비스 요구는 감당하지 못합니다. Milvus는 이 간극을 메우기 위해 처음부터 벡터 전용으로 설계한 데이터 관리 시스템으로, 동적 데이터 처리·CPU/GPU 최적화·필터 결합 검색·분산 확장을 한 시스템에 담았습니다.

### 핵심 기여
- LSM 구조 기반 세그먼트 관리와 스냅샷 격리로, **삽입·삭제가 계속되는 중에도** 일관된 검색 결과를 제공
- 최신 CPU의 SIMD·캐시 특성과 GPU를 함께 활용하는 이기종 컴퓨팅 최적화
- 속성 필터링(벡터 + 스칼라 조건)과 다중 벡터 질의 등, 단순 유사도 검색을 넘어선 질의 처리 전략을 체계적으로 제시

### 이 논문이 중요한 이유
"벡터 인덱스"와 "벡터 데이터베이스"가 왜 다른 것인지 가장 명확하게 보여주는 논문입니다. AI 엔지니어가 Pinecone·Milvus·Qdrant·pgvector 중 하나를 고를 때 부딪히는 질문 — 실시간 업데이트, 필터 검색, 일관성, 확장성 — 이 모두 이 논문에서 설계 문제로 정의됩니다. 벡터 DB 제품군의 출발점이 된 설계 문서로 읽을 가치가 있습니다.

### 사전 지식
- IVF·HNSW 등 대표 인덱스의 동작 원리
- LSM-tree, 스냅샷 격리 등 데이터베이스 기초 개념
- 속성 필터가 결합된 벡터 검색(pre-filter / post-filter)의 차이

### 관련 논문
- [Manu: A Cloud Native Vector Database Management System (Guo et al., 2022)](https://arxiv.org/abs/2206.13843)
- [Survey of Vector Database Management Systems (Pan et al., 2023)](https://arxiv.org/abs/2310.14021)
- [ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data (Patel et al., 2024)](https://arxiv.org/abs/2403.04871)

### 실무 적용
사내 RAG에서 "어제 올린 문서가 왜 검색이 안 되지?", "권한 필터를 걸면 왜 결과가 비지?" 같은 문제는 대부분 인덱스가 아니라 **데이터 관리 계층**의 문제입니다. 이 논문의 세그먼트·필터링 전략을 이해하면, 벡터 DB 설정(세그먼트 크기, 인덱스 재빌드 주기, 필터 전략)을 근거 있게 조정할 수 있습니다.

---

## Paper 3 (Recent): MUVERA: Multi-Vector Retrieval via Fixed Dimensional Encodings
- **Authors:** Laxman Dhulipala, Majid Hadian, Rajesh Jayaram, Jason Lee, Vahab Mirrokni
- **Year:** 2024 (NeurIPS 2024)
- **arXiv:** https://arxiv.org/abs/2405.19504
- **PDF:** [./muvera-multi-vector-retrieval-dhulipala-2024.pdf](./muvera-multi-vector-retrieval-dhulipala-2024.pdf)
- **Citation Count:** 약 50회 이상 (approximate)

### 요약
ColBERT 계열의 멀티 벡터 모델은 문서를 토큰별 벡터 묶음으로 표현해 검색 품질이 높지만, 벡터 수가 수십~수백 배로 늘고 점수 계산이 복잡해 기존 벡터 인덱스를 그대로 쓸 수 없습니다. MUVERA는 벡터 묶음을 **고정 차원 단일 벡터(FDE, Fixed Dimensional Encoding)** 하나로 변환하여, 멀티 벡터 검색을 일반적인 단일 벡터 MIPS 문제로 바꿉니다.

### 핵심 기여
- 두 FDE의 내적이 멀티 벡터 유사도(Chamfer/MaxSim)를 근사하도록 설계하고, 이 근사에 대한 **이론적 보장**을 처음으로 제시
- 기존 MIPS 인덱스(DiskANN 등)를 그대로 재사용해 후보를 뽑고, 원래 멀티 벡터 점수로 재순위화하는 단순한 2단계 파이프라인 제안
- BEIR 벤치마크에서 기존 최적화 시스템(PLAID) 대비 더 높은 recall을 훨씬 낮은 지연 시간으로 달성하고, PQ 압축으로 저장 비용까지 크게 절감

### 이 논문이 중요한 이유
"검색 품질을 올리려면 멀티 벡터, 운영 단순성을 지키려면 단일 벡터"라는 오랜 트레이드오프를 푸는 실용적 해법입니다. 새 인덱스를 만들지 않고 **이미 운영 중인 벡터 DB 위에서** 멀티 벡터 검색을 돌릴 수 있게 해주기 때문에, 발표 이후 여러 벡터 DB와 검색 라이브러리가 빠르게 채택했습니다. 인덱스 설계가 임베딩 표현 방식과 함께 진화한다는 점을 보여주는 좋은 사례입니다.

### 사전 지식
- ColBERT의 late interaction과 MaxSim 점수 계산 방식
- MIPS(최대 내적 검색)와 단일 벡터 인덱스의 기본 구조
- SimHash 등 무작위 투영 기반 공간 분할의 직관

### 관련 논문
- [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT (Khattab & Zaharia, 2020)](https://arxiv.org/abs/2004.12832)
- [PLAID: An Efficient Engine for Late Interaction Retrieval (Santhanam et al., 2022)](https://arxiv.org/abs/2205.09707)
- [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction (Santhanam et al., 2021)](https://arxiv.org/abs/2112.01488)

### 실무 적용
단일 임베딩으로는 긴 문서나 전문 용어가 많은 도메인에서 검색 품질이 부족할 때, 인프라를 갈아엎지 않고 멀티 벡터 모델을 도입하는 경로를 제공합니다. 기존 벡터 DB에 FDE를 넣어 1차 후보를 뽑고 상위 후보만 원래 점수로 재순위화하는 구조이므로, **품질 개선 실험을 낮은 비용으로 시작**할 수 있습니다.

---

## 추천 읽기 순서
1. **Milvus (2021)** — 먼저 "벡터 데이터베이스가 풀어야 하는 문제 전체"를 지도로 봅니다. 인덱스는 그 일부일 뿐임을 이해합니다.
2. **Big-ANN NeurIPS'21 Challenge (2022)** — 그 시스템 안의 인덱스를 10억 개 규모에서 어떻게 비교·선택하는지, 비용 관점의 평가 기준을 익힙니다.
3. **MUVERA (2024)** — 마지막으로, 임베딩 표현이 멀티 벡터로 바뀔 때 기존 인덱스를 어떻게 재활용하는지 최신 흐름을 확인합니다.

## 핵심 테이크어웨이
- **Q. 인덱스만 좋으면 되는가?** → 아닙니다. 실서비스의 어려움은 업데이트·필터·일관성·확장성에 있으며, 이것이 벡터 DB가 별도 시스템으로 존재하는 이유입니다 (Milvus).
- **Q. 어떤 인덱스가 가장 좋은가?** → "어떤 하드웨어 예산에서, 어떤 recall 기준으로"가 빠진 질문에는 답이 없습니다. 규모가 커질수록 메모리·디스크 비용이 선택을 결정합니다 (Big-ANN).
- **Q. 더 좋은 임베딩이 나오면 인덱스를 새로 만들어야 하는가?** → 꼭 그렇지 않습니다. 새 표현을 기존 인덱스가 다룰 수 있는 형태로 바꾸는 것이 더 실용적인 길일 수 있습니다 (MUVERA).
- 세 논문을 함께 보면, 벡터 검색의 경쟁 축이 "알고리즘 속도"에서 "비용·운영·표현 방식의 조합"으로 옮겨왔음을 알 수 있습니다.

## 다음 토픽과의 연결
이번 토픽으로 RAG 모듈이 마무리되고, 다음은 **Classical ML Algorithms and Foundations**로 돌아갑니다. 벡터 인덱스에서 본 "공간을 나누어 빠르게 찾는다"는 아이디어(트리·파티션·양자화)는 결정 트리와 앙상블 모델의 공간 분할과 뿌리가 같습니다. 또한 Big-ANN이 강조한 "정확도와 비용을 함께 재는 평가" 관점은, 전통 ML에서 모델을 고를 때도 그대로 적용됩니다.
