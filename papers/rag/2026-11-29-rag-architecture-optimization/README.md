# Daily AI Paper Recommendations

> **Date:** 2026-11-29
> **Module:** Module 9: RAG (Retrieval-Augmented Generation)
> **Topic:** RAG Architecture and Optimization

---

## Paper 1 (Classic): Retrieval-Augmented Generation for Large Language Models: A Survey
- **Authors:** Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang
- **Year:** 2023 (v5: 2024)
- **arXiv:** https://arxiv.org/abs/2312.10997
- **PDF:** [./rag-for-llms-survey-gao-2023.pdf](./rag-for-llms-survey-gao-2023.pdf)
- **Citation Count:** ~4,000+

### 요약
LLM 시대의 RAG 연구를 **Naive RAG → Advanced RAG → Modular RAG**라는 세 단계 패러다임으로 정리한 대표 서베이입니다. RAG를 Retrieval(무엇을, 어떤 단위로, 어떻게 검색할지) · Generation(검색 결과를 어떻게 다듬어 넣을지) · Augmentation(언제, 몇 번 검색할지)의 세 축으로 분해하고, 평가 지표·벤치마크·도구까지 한 장의 지도로 묶었습니다.

### 핵심 기여
- RAG 아키텍처 진화를 Naive / Advanced(사전·사후 검색 최적화) / Modular(모듈 교체·재구성)로 구분하는 공통 어휘 제시
- 인덱싱(청킹, 메타데이터), 쿼리 최적화(재작성·확장·라우팅), 사후 처리(리랭킹·압축) 등 최적화 지점을 파이프라인 단계별로 정리
- 반복(iterative)·재귀(recursive)·적응형(adaptive) 검색 등 Augmentation 프로세스 분류
- RAG vs Fine-tuning 비교, 평가 관점(컨텍스트 관련성·답변 충실도·답변 관련성)과 RAGAS·ARES 등 평가 프레임워크 정리

### 이 논문이 중요한 이유
"RAG 성능이 안 나온다"는 문제를 만났을 때 **어느 단계의 문제인지 진단할 체크리스트**를 줍니다. 수많은 RAG 기법 논문이 이 서베이의 분류 체계 위에서 자기 위치를 설명하고 있어, 이후 논문을 읽는 속도가 크게 빨라집니다. LangChain·LlamaIndex의 모듈 구조도 결국 이 분류와 거의 일치합니다.

### 사전 지식
RAG 원 논문(Lewis et al., 2020)의 retriever-generator 구조, 임베딩/벡터 검색 기본, BM25 vs Dense Retrieval 차이, 프롬프트에 컨텍스트를 넣는 방식

### 관련 논문
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable Frameworks (Gao et al., 2024)](https://arxiv.org/abs/2407.21059)
- [RAGAS: Automated Evaluation of Retrieval Augmented Generation (Es et al., 2023)](https://arxiv.org/abs/2309.15217)

### 실무 적용
사내 문서 Q&A·고객지원 챗봇을 만들 때 이 서베이의 단계 구분을 그대로 **장애 분석 템플릿**으로 쓸 수 있습니다. "검색이 틀렸나(Recall) → 순서가 틀렸나(Rerank) → 넣는 방식이 틀렸나(Prompt/압축) → 생성이 틀렸나(Faithfulness)"로 로그를 나눠 보면, 감으로 프롬프트를 고치는 대신 데이터 기반으로 병목을 찾을 수 있습니다.

---

## Paper 2 (Classic): Dense X Retrieval: What Retrieval Granularity Should We Use?
- **Authors:** Tong Chen, Hongwei Wang, Sihao Chen, Wenhao Yu, Kaixin Ma, Xinran Zhao, Hongming Zhang, Dong Yu
- **Year:** 2023 (EMNLP 2024)
- **arXiv:** https://arxiv.org/abs/2312.06648
- **PDF:** [./dense-x-retrieval-propositions-chen-2023.pdf](./dense-x-retrieval-propositions-chen-2023.pdf)
- **Citation Count:** ~250+

### 요약
RAG에서 거의 논의되지 않던 질문, **"검색 단위(청크)를 무엇으로 잡아야 하는가?"**를 정면으로 다룬 논문입니다. 문서를 passage나 sentence가 아니라 **proposition(하나의 사실을 담은 자기완결적 최소 문장)** 단위로 쪼개 인덱싱하면, 별도 재학습 없이도 검색 정확도와 하위 QA 성능이 좋아진다는 것을 보였습니다.

### 핵심 기여
- 검색 단위를 passage / sentence / proposition 세 가지로 비교하는 체계적 실험 설계
- GPT-4로 생성한 데이터로 Flan-T5를 파인튜닝한 **Propositionizer**와, 이를 적용한 위키피디아 인덱스 **FactoidWiki** 공개
- 특히 학습되지 않은 retriever(Contriever 등)와 롱테일 질문에서 proposition 인덱싱의 일반화 이득이 크다는 점 확인
- 같은 토큰 예산 안에서 질문 관련 정보 밀도가 높아져 retrieve-then-read QA 성능도 향상됨을 보임

### 이 논문이 중요한 이유
실무 RAG에서 성능을 가장 크게 흔드는 변수 중 하나가 **청킹 전략**인데, 대부분 "512토큰, 오버랩 50" 같은 감으로 정합니다. 이 논문은 청킹을 하이퍼파라미터가 아니라 **설계 결정**으로 보게 만들고, "모델을 바꾸기 전에 인덱스 단위를 바꿔 보라"는 저비용·고효율 최적화 레버를 알려줍니다.

### 사전 지식
Dense Retrieval(DPR, Contriever)의 동작 방식, Recall@k 지표, 청킹(chunking)과 오버랩 개념, Open-domain QA 벤치마크(NQ, TriviaQA 등)

### 관련 논문
- [Dense Passage Retrieval for Open-Domain Question Answering (Karpukhin et al., 2020)](https://arxiv.org/abs/2004.04906)
- [Unsupervised Dense Information Retrieval with Contrastive Learning / Contriever (Izacard et al., 2021)](https://arxiv.org/abs/2112.09118)
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval (Sarthi et al., 2024)](https://arxiv.org/abs/2401.18059)

### 실무 적용
FAQ, 정책 문서, 제품 스펙처럼 **사실 단위 질문이 많은 도메인**에서 LLM으로 문서를 proposition으로 분해해 별도 인덱스를 만들고, 검색은 proposition으로 하되 LLM에는 원문 passage를 함께 넘기는 "small-to-big" 구조로 응용하기 좋습니다. 인덱싱 비용(LLM 호출)이 늘어나는 대신 검색 정확도를 올리는 트레이드오프이므로, 질의 로그의 실패 케이스를 기준으로 A/B 테스트하는 것을 권장합니다.

---

## Paper 3 (Recent): Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach
- **Authors:** Zhuowan Li, Cheng Li, Mingyang Zhang, Qiaozhu Mei, Michael Bendersky
- **Year:** 2024 (EMNLP 2024 Industry Track)
- **arXiv:** https://arxiv.org/abs/2407.16833
- **PDF:** [./self-route-rag-vs-long-context-li-2024.pdf](./self-route-rag-vs-long-context-li-2024.pdf)
- **Citation Count:** ~200+

### 요약
Gemini-1.5-Pro, GPT-4o처럼 수십만~백만 토큰 컨텍스트를 처리하는 LLM이 등장하면서 "이제 RAG는 필요 없나?"라는 질문이 생겼습니다. 이 논문은 RAG와 Long-Context(LC)를 체계적으로 비교해 **LC가 평균 성능은 더 높지만 RAG가 비용이 훨씬 낮다**는 것을 보이고, 둘을 결합한 **Self-Route**(쿼리마다 모델이 스스로 RAG/LC를 고르는 라우팅)를 제안합니다.

### 핵심 기여
- 최신 LLM 3종과 LongBench·∞Bench 데이터셋으로 RAG vs LC를 동일 조건에서 비교한 대규모 벤치마크
- 많은 쿼리에서 RAG와 LC의 예측이 동일하다는 관찰 → 쉬운 쿼리는 저렴한 RAG로 충분하다는 근거 제시
- **Self-Route:** 먼저 RAG로 답하되 "검색 결과만으로 답할 수 없음"을 모델이 스스로 판단하면 LC로 넘기는 2단계 라우팅으로, LC와 비슷한 성능을 유지하면서 비용을 크게 절감 (Gemini-1.5-Pro 기준 약 65%, GPT-4o 기준 약 39% 토큰 절감)
- RAG 실패 유형 분석: 다단계 추론, 일반적·포괄적 질문, 길고 복잡한 질문, 암묵적 질문

### 이 논문이 중요한 이유
"RAG냐 롱컨텍스트냐"는 2024-2025년 AI 제품 아키텍처 회의에서 가장 자주 나오는 논쟁입니다. 이 논문은 이를 **이분법이 아닌 라우팅 문제**로 재정의하고, 품질·비용을 함께 최적화하는 실용적 패턴을 보여줍니다. 오늘 토픽인 "RAG 최적화"가 검색 품질만이 아니라 **비용 대비 품질(unit economics)** 의 문제라는 점을 일깨워 줍니다.

### 사전 지식
RAG 기본 파이프라인, Long-context LLM과 "Lost in the Middle" 현상, 토큰 단가 기반 비용 계산, LLM 라우팅/캐스케이드 개념

### 관련 논문
- [Lost in the Middle: How Language Models Use Long Contexts (Liu et al., 2023)](https://arxiv.org/abs/2307.03172)
- [LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs (Jiang et al., 2024)](https://arxiv.org/abs/2406.15319)
- [Adaptive-RAG: Learning to Adapt Retrieval-Augmented LLMs through Question Complexity (Jeong et al., 2024)](https://arxiv.org/abs/2403.14403)

### 실무 적용
B2B SaaS에서 계약서·회의록·리포트 같은 긴 문서 Q&A를 제공할 때, 모든 요청을 롱컨텍스트로 처리하면 토큰 비용이 매출을 잠식합니다. Self-Route 패턴을 적용하면 **기본은 RAG, "답할 수 없음" 신호가 나올 때만 전체 문서 투입**으로 비용 구조를 설계할 수 있습니다. 라우팅 비율, LC 전환율, 쿼리당 평균 비용을 핵심 지표로 대시보드화하면 그로스·가격 정책과도 바로 연결됩니다.

---

## 추천 읽기 순서
1. **RAG for LLMs: A Survey (Gao et al.)** — 전체 지도를 먼저 펼친다. Naive/Advanced/Modular 구분과 최적화 지점 목록을 머릿속에 넣는다.
2. **Dense X Retrieval** — 지도의 "인덱싱/검색 단위" 한 칸을 깊게 판다. 작은 설계 결정이 성능을 크게 바꾼다는 감각을 익힌다.
3. **Self-Route** — 마지막으로 "RAG를 쓸지 말지" 자체를 최적화 대상으로 보는 시스템 레벨 관점으로 확장한다.

## 핵심 테이크어웨이
- **Q. RAG 최적화는 어디서부터 시작해야 하나?** → 모델 교체보다 먼저 파이프라인을 단계별(인덱싱 → 쿼리 → 검색 → 후처리 → 생성)로 쪼개 병목을 진단한다. (Gao et al.)
- **Q. 청크 크기는 어떻게 정하나?** → 감으로 고정하지 말고, "질문이 요구하는 정보 단위"에 맞춘다. 사실형 질문이 많다면 proposition 단위 인덱싱이 저비용 고효율 레버다. (Dense X)
- **Q. 롱컨텍스트 모델이 있으면 RAG는 필요 없나?** → 아니다. 품질은 LC가 앞설 수 있지만 비용은 RAG가 압도적으로 낮다. 쿼리별로 라우팅하는 하이브리드가 현실적인 정답이다. (Self-Route)
- **Q. 세 논문의 공통 원리는?** → RAG 최적화는 "검색을 잘하는 것"이 아니라 **"주어진 비용 안에서 LLM에 가장 정보 밀도 높은 컨텍스트를 전달하는 것"** 이다.

## 다음 토픽과의 연결
다음 토픽 **Advanced RAG (Self-RAG, Corrective RAG)** 는 오늘 Self-Route에서 본 "모델이 스스로 검색 결과의 충분성을 판단한다"는 아이디어를 더 정교하게 발전시킵니다. Self-Route의 "답할 수 없음" 판단 → Self-RAG의 reflection token, Gao 서베이의 적응형 검색 분류 → CRAG의 검색 품질 평가기와 웹 검색 폴백으로 자연스럽게 이어집니다.
