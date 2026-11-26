# Daily AI Paper Recommendations

> **Date:** 2026-11-27
> **Module:** Module 8: LangChain and LLM Orchestration
> **Topic:** Memory and Long-Context Management

---

## Paper 1 (Classic): Lost in the Middle: How Language Models Use Long Contexts
- **Authors:** Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang
- **Year:** 2023 (TACL 2024)
- **arXiv:** https://arxiv.org/abs/2307.03172
- **PDF:** [./lost-in-the-middle-liu-2023.pdf](./lost-in-the-middle-liu-2023.pdf)
- **Citation Count:** ~2,500+

### 요약
긴 컨텍스트를 지원하는 LLM이 실제로 그 컨텍스트를 고르게 활용하는지를 다중 문서 QA와 key-value 검색 과제로 검증한 논문입니다. 정답 정보가 입력의 처음이나 끝에 있을 때 성능이 가장 높고, 가운데에 있을 때 크게 떨어지는 U자형 곡선을 발견했습니다. "컨텍스트 윈도우가 길다 = 잘 쓴다"는 가정을 깨뜨렸습니다.

### 핵심 기여
- 정보 위치에 따른 성능 저하(U자형 곡선, primacy/recency bias)를 체계적으로 실증
- 컨텍스트 길이를 늘린 모델(extended-context)도 짧은 버전보다 활용 능력이 반드시 좋지 않음을 보임
- 검색 문서 수를 늘려도 리더(reader) 성능은 빠르게 포화된다는 RAG 설계 시사점 제시

### 이 논문이 중요한 이유
에이전트 메모리, RAG, 긴 대화 히스토리 설계에서 "무엇을 어디에 넣을지"가 성능을 좌우한다는 점을 처음으로 명확하게 보여줬습니다. 이후 Needle-in-a-Haystack, RULER 같은 롱컨텍스트 평가의 출발점이 된 논문입니다.

### 사전 지식
- Transformer 어텐션과 위치 인코딩 기본
- RAG의 retriever–reader 구조
- 오픈도메인 QA(NaturalQuestions) 평가 방식

### 관련 논문
- [RULER: What's the Real Context Size of Your Long-Context LMs? (Hsieh et al., 2024)](https://arxiv.org/abs/2404.06654)
- [Found in the Middle: Calibrating Positional Attention Bias (Hsieh et al., 2024)](https://arxiv.org/abs/2406.16008)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)

### 실무 적용
- 시스템 프롬프트의 핵심 지시와 가장 관련도 높은 문서를 컨텍스트의 앞/뒤에 배치 (reranking 후 순서 재배열)
- "많이 넣기"보다 상위 k개를 엄선하는 컨텍스트 엔지니어링 → 토큰 비용과 정확도 동시 개선
- 에이전트의 장기 대화에서는 오래된 턴을 요약/압축해 중간 구간의 정보 손실을 줄이기

---

## Paper 2 (Classic): Extending Context Window of Large Language Models via Positional Interpolation
- **Authors:** Shouyuan Chen, Sherman Wong, Liangjian Chen, Yuandong Tian
- **Year:** 2023
- **arXiv:** https://arxiv.org/abs/2306.15595
- **PDF:** [./positional-interpolation-chen-2023.pdf](./positional-interpolation-chen-2023.pdf)
- **Citation Count:** ~800+

### 요약
RoPE 기반 LLM(LLaMA)의 컨텍스트 윈도우를 2K에서 최대 32K까지 확장하는 간단한 방법인 Positional Interpolation(PI)을 제안합니다. 학습 범위를 넘는 위치로 외삽(extrapolation)하는 대신 위치 인덱스를 학습 범위 안으로 선형 축소(interpolation)하고, 1,000 스텝 내외의 짧은 파인튜닝만으로 긴 컨텍스트를 안정적으로 다루게 만듭니다.

### 핵심 기여
- 위치 인덱스를 L/L' 비율로 스케일링하는 선형 보간 아이디어 — 코드 몇 줄로 구현 가능
- 보간이 외삽보다 어텐션 점수 상한이 훨씬 작아 안정적이라는 이론적 분석
- 적은 파인튜닝 비용으로 긴 문서 perplexity·passkey retrieval·요약 성능 확보, 원래 길이 성능도 유지

### 이 논문이 중요한 이유
오늘날 128K~1M 컨텍스트 모델들이 쓰는 RoPE 스케일링 계열(NTK-aware, YaRN, LongRoPE)의 출발점입니다. "롱컨텍스트는 처음부터 다시 학습해야 한다"는 통념을 깨고, 기존 모델을 저비용으로 확장하는 실무 경로를 열었습니다.

### 사전 지식
- RoPE(Rotary Position Embedding)의 원리
- 외삽(extrapolation) vs 보간(interpolation) 개념
- LLM 파인튜닝과 perplexity 평가

### 관련 논문
- [RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864)
- [YaRN: Efficient Context Window Extension of LLMs (Peng et al., 2023)](https://arxiv.org/abs/2309.00071)
- [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens (Ding et al., 2024)](https://arxiv.org/abs/2402.13753)

### 실무 적용
- 오픈소스 모델(Llama, Qwen 등) 서빙 시 `rope_scaling` 설정으로 컨텍스트 확장 — 그 원리를 이해하고 튜닝
- 사내 긴 문서(계약서, 회의록, 코드베이스) 처리용 모델을 적은 GPU 비용으로 파인튜닝
- 단, 확장한 길이를 "실제로 잘 쓰는지"는 Paper 1·RULER 방식으로 별도 검증 필요

---

## Paper 3 (Recent): Zep: A Temporal Knowledge Graph Architecture for Agent Memory
- **Authors:** Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, Daniel Chalef
- **Year:** 2025
- **arXiv:** https://arxiv.org/abs/2501.13956
- **PDF:** [./zep-temporal-knowledge-graph-rasmussen-2025.pdf](./zep-temporal-knowledge-graph-rasmussen-2025.pdf)
- **Citation Count:** ~100+ (빠르게 증가 중)

### 요약
에이전트 메모리를 단순 벡터 검색이 아닌 "시간을 아는 지식 그래프"로 구성하는 Zep(엔진: Graphiti)을 제안합니다. 대화와 비즈니스 데이터를 episode → semantic entity → community 3계층 그래프로 저장하고, 사실이 언제 유효했는지와 언제 수집됐는지를 함께 기록하는 bi-temporal 모델로 변화하는 사실을 관리합니다. DMR 벤치마크에서 MemGPT를 앞서고(94.8% vs 93.4%), LongMemEval에서 정확도 최대 18.5% 향상과 응답 지연 약 90% 감소를 보고했습니다.

### 핵심 기여
- Episode / Entity / Community 3계층 temporal knowledge graph 메모리 아키텍처
- 사실의 유효 기간(valid_at/invalid_at)을 관리해 "이전엔 A였지만 지금은 B" 같은 모순을 해결하는 bi-temporal 엣지 무효화
- 의미 검색 + 전문(BM25) 검색 + 그래프 탐색을 결합한 하이브리드 검색과 리랭킹

### 이 논문이 중요한 이유
Paper 1이 보여준 "긴 컨텍스트를 통째로 넣는 방식의 한계"에 대한 실무적 해답입니다. 전체 히스토리를 넣지 않고 필요한 사실만 구조적으로 꺼내 짧은 컨텍스트로 만들어 정확도와 지연 시간을 함께 개선합니다. 단, 독립 연구(arXiv:2604.01707)에서는 문서에 적힌 것보다 높은 검색 지연(평균 ~537ms)과 긴 인덱스 구축 시간이 관찰되어, 벤더 수치는 직접 검증이 필요합니다.

### 사전 지식
- 지식 그래프(노드, 엣지, 엔티티 추출) 기초
- MemGPT 등 에이전트 메모리 계층 개념
- 하이브리드 검색(dense + sparse)과 리랭킹

### 관련 논문
- [MemGPT: Towards LLMs as Operating Systems (Packer et al., 2023)](https://arxiv.org/abs/2310.08560)
- [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory (Chhikara et al., 2025)](https://arxiv.org/abs/2504.19413)
- [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory (Wu et al., 2024)](https://arxiv.org/abs/2410.10813)
- [From Local to Global: A Graph RAG Approach (Edge et al., 2024)](https://arxiv.org/abs/2404.16130)

### 실무 적용
- B2B 에이전트(CS, 세일즈 코파일럿)에서 고객의 요금제·담당자·선호 등 "시간에 따라 바뀌는 사실" 관리
- Graphiti 오픈소스로 LangGraph 에이전트에 장기 메모리 레이어 부착
- 개인화 B2C 서비스에서 사용자 프로필 업데이트 시 과거 사실을 삭제하지 않고 무효화하여 감사 추적 가능

---

## 추천 읽기 순서
1. **Lost in the Middle** — 문제 정의: 긴 컨텍스트는 생각만큼 잘 쓰이지 않는다
2. **Positional Interpolation** — 모델 쪽 해법: 컨텍스트 윈도우 자체를 늘리는 방법
3. **Zep** — 시스템 쪽 해법: 컨텍스트를 늘리는 대신 외부 메모리에서 필요한 것만 꺼낸다

## 핵심 테이크어웨이
- 컨텍스트 윈도우 크기와 컨텍스트 활용 능력은 다르다 — 항상 위치·길이별로 평가하자
- 롱컨텍스트 확장(모델 레벨)과 외부 메모리(시스템 레벨)는 경쟁이 아니라 상호 보완 관계
- 에이전트 메모리의 다음 과제는 "얼마나 많이 기억하나"보다 "언제의 사실인가(시간성)"와 "무엇을 잊을 것인가"
- 벤더 논문의 벤치마크 수치는 자체 데이터로 재현·검증하는 습관이 필요

## 다음 토픽과의 연결
다음 모듈은 **RAG — Dense Retrieval and Embedding Search**입니다. 오늘 본 Zep의 하이브리드 검색과 Lost in the Middle의 retriever–reader 분석은 결국 "어떤 임베딩으로 무엇을 검색해 컨텍스트에 넣는가"라는 질문으로 이어집니다. DPR과 Sentence-BERT를 통해 메모리 검색의 기반이 되는 dense retrieval을 깊이 다룹니다.
