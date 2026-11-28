# Daily AI Paper Recommendations

> **Date:** 2026-11-29
> **Module:** Module 9: RAG (Retrieval-Augmented Generation)
> **Topic:** RAG Architecture and Optimization

---

## Paper 1 (Classic): Retrieval-Augmented Generation for Large Language Models: A Survey
- **Authors:** Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang
- **Year:** 2023 (v5: 2024)
- **arXiv:** https://arxiv.org/abs/2312.10997
- **PDF:** [./rag-survey-gao-2023.pdf](./rag-survey-gao-2023.pdf)
- **Citation Count:** ~4,000+ (approximate)

### 요약
LLM 시대의 RAG 연구를 **Naive RAG → Advanced RAG → Modular RAG** 3단계 패러다임으로 정리한 대표 서베이입니다. RAG를 Retrieval · Generation · Augmentation 세 축으로 분해하고, 각 단계의 최적화 기법(쿼리 재작성, 청킹, 리랭킹, 컨텍스트 압축, 반복/적응형 검색 등)과 평가 지표·벤치마크를 한 장의 지도로 보여줍니다.

### 핵심 기여
- RAG 아키텍처 진화를 Naive / Advanced / Modular 3개 패러다임으로 체계화 — 현업 RAG 설계 논의의 공용 어휘가 됨
- Pre-retrieval(인덱싱·쿼리 최적화), Retrieval, Post-retrieval(리랭킹·압축) 단계별 최적화 기법을 분류
- Iterative · Recursive · Adaptive retrieval 등 "검색을 언제, 몇 번 할지"에 대한 프로세스 패턴 정리
- RAG vs Fine-tuning vs Prompt Engineering 비교, 그리고 평가 관점(Context Relevance, Faithfulness, Answer Relevance 등) 정리

### 이 논문이 중요한 이유
RAG 파이프라인을 설계할 때 "어디서 품질이 새는가?"를 진단하려면 전체 구성 요소의 지도가 먼저 필요합니다. 이 서베이는 그 지도 역할을 하며, LangChain/LlamaIndex의 컴포넌트 구조와도 거의 1:1로 대응됩니다. 실무 RAG 개선 회의에서 "우리는 지금 Advanced RAG의 post-retrieval 단계가 약하다"처럼 문제를 구조적으로 말할 수 있게 해줍니다.

### 사전 지식
- 원조 RAG(Lewis et al., 2020)의 retriever + generator 구조
- Dense/Sparse retrieval(BM25, DPR)과 임베딩 검색 개념
- LLM 프롬프팅과 컨텍스트 윈도우 개념

### 관련 논문
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable Frameworks (Gao et al., 2024)](https://arxiv.org/abs/2407.21059)
- [Searching for Best Practices in Retrieval-Augmented Generation (Wang et al., 2024)](https://arxiv.org/abs/2407.01219)

### 실무 적용
사내 RAG 챗봇 품질 개선 시 체크리스트로 바로 쓸 수 있습니다. 예: (1) 청킹 전략/메타데이터 인덱싱 점검 → (2) 쿼리 재작성·HyDE 도입 → (3) 리랭커 추가 → (4) 컨텍스트 압축 → (5) RAGAS류 지표로 평가. 각 단계를 독립 모듈로 두고 A/B 테스트하는 "Modular RAG" 운영 방식의 근거가 됩니다.

---

## Paper 2 (Classic): Demonstrate-Search-Predict: Composing retrieval and language models for knowledge-intensive NLP
- **Authors:** Omar Khattab, Keshav Santhanam, Xiang Lisa Li, David Hall, Percy Liang, Christopher Potts, Matei Zaharia
- **Year:** 2022 (v2: 2023)
- **arXiv:** https://arxiv.org/abs/2212.14024
- **PDF:** [./demonstrate-search-predict-khattab-2022.pdf](./demonstrate-search-predict-khattab-2022.pdf)
- **Citation Count:** ~400+ (approximate)

### 요약
"retrieve-then-read" 단일 파이프라인을 넘어, 고정된 LM과 RM(retrieval model)을 **프로그램처럼 조합**하는 DSP 프레임워크를 제안합니다. Demonstrate(약지도 방식으로 데모 예시 자동 생성) → Search(질문을 홉 단위로 분해해 다단계 검색) → Predict(검색 근거 기반 답 생성)의 3단계로 구성되며, 오픈도메인·멀티홉 QA에서 vanilla GPT-3.5, 표준 retrieve-then-read, self-ask 파이프라인 대비 큰 개선을 보였습니다.

### 핵심 기여
- RAG를 "모델 + 검색기의 단일 호출"이 아닌 **조합 가능한 파이프라인 프로그램**으로 재정의
- 사람이 라벨링하지 않아도 파이프라인 중간 단계의 데모를 자동 부트스트래핑하는 Demonstrate 단계
- 멀티홉 질문을 위한 반복적 쿼리 생성 + 검색(Search) 구조
- 이후 DSPy(프롬프트/파이프라인 컴파일러)로 이어진 설계 사상의 출발점

### 이 논문이 중요한 이유
현대 RAG 최적화의 큰 흐름은 "프롬프트를 손으로 깎는 것"에서 "파이프라인을 선언하고 자동 최적화하는 것"으로 이동하고 있습니다. DSP는 그 전환점이며, DSPy를 이해하려면 반드시 거쳐야 하는 논문입니다. 또한 Agentic RAG(검색을 여러 번 계획적으로 수행)의 초기 형태를 보여줍니다.

### 사전 지식
- In-context learning / few-shot 프롬프팅
- ColBERT 등 retriever 기본 개념
- 멀티홉 QA(HotPotQA) 문제 특성

### 관련 논문
- [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines (Khattab et al., 2023)](https://arxiv.org/abs/2310.03714)
- [Measuring and Narrowing the Compositionality Gap in Language Models / Self-Ask (Press et al., 2022)](https://arxiv.org/abs/2210.03350)
- [Interleaving Retrieval with Chain-of-Thought Reasoning (IRCoT) (Trivedi et al., 2022)](https://arxiv.org/abs/2212.10509)

### 실무 적용
"질문 하나에 검색 한 번"으로 답이 안 나오는 업무 질의(예: "A 고객사의 작년 계약 조건과 올해 변경 사항 비교")에 적합합니다. 질문 분해 → 단계별 검색 → 근거 종합 구조를 LangGraph나 DSPy로 구현하고, 소량의 정답 예시로 파이프라인 프롬프트를 자동 최적화하는 방식으로 운영할 수 있습니다.

---

## Paper 3 (Recent): RAFT: Adapting Language Model to Domain Specific RAG
- **Authors:** Tianjun Zhang, Shishir G. Patil, Naman Jain, Sheng Shen, Matei Zaharia, Ion Stoica, Joseph E. Gonzalez
- **Year:** 2024
- **arXiv:** https://arxiv.org/abs/2403.10131
- **PDF:** [./raft-zhang-2024.pdf](./raft-zhang-2024.pdf)
- **Citation Count:** ~500+ (approximate)

### 요약
도메인 특화 RAG에서 "검색은 잘 되는데 모델이 방해 문서(distractor)에 휘둘린다"는 문제를 **학습 단계에서** 해결하는 레시피입니다. 질문 + 정답 문서(oracle) + 방해 문서를 함께 넣고, 모델이 관련 문서의 구절을 그대로 인용하며 Chain-of-Thought 형태로 답하도록 파인튜닝합니다. 일부 샘플은 정답 문서를 빼고 학습시켜 문서 암기와 근거 활용을 균형 있게 익히게 합니다. PubMed, HotpotQA, Gorilla 데이터셋에서 일관된 성능 향상을 보였습니다.

### 핵심 기여
- "Open-book exam" 비유: RAG용 파인튜닝은 검색 결과가 있는 상태를 가정하고 학습해야 한다는 관점 제시
- Distractor 문서를 섞은 학습 데이터 구성법과 oracle 문서 제외 비율(P%) 설계
- 근거 구절 인용(##begin_quote## ... ##end_quote##) + CoT 답변 포맷으로 추론력·신뢰성 개선
- 도메인 SFT vs RAG vs SFT+RAG vs RAFT 비교 실험으로 "RAG와 파인튜닝은 대체재가 아닌 보완재"임을 실증

### 이 논문이 중요한 이유
RAG 최적화를 retriever 쪽(청킹·리랭킹)만 보는 경우가 많지만, 실제 병목은 종종 **generator가 노이즈 컨텍스트를 다루는 능력**입니다. RAFT는 generator 쪽 최적화의 대표 레시피로, "RAG냐 파인튜닝이냐"라는 흔한 질문에 "둘 다, 이렇게"라는 구체적 답을 줍니다.

### 사전 지식
- SFT(지도 미세조정)와 LoRA 등 경량 파인튜닝
- Chain-of-Thought 프롬프팅
- RAG에서 top-k 검색 결과에 노이즈가 섞이는 현상(Lost in the Middle 등)

### 관련 논문
- [Making Retrieval-Augmented Language Models Robust to Irrelevant Context (Yoran et al., 2023)](https://arxiv.org/abs/2310.01558)
- [RA-DIT: Retrieval-Augmented Dual Instruction Tuning (Lin et al., 2023)](https://arxiv.org/abs/2310.01352)
- [Gorilla: Large Language Model Connected with Massive APIs (Patil et al., 2023)](https://arxiv.org/abs/2305.15334)

### 실무 적용
법률·의료·사내 문서처럼 도메인이 고정된 RAG 서비스에서, 오픈 모델(Llama/Qwen 등)을 RAFT 방식으로 LoRA 파인튜닝하면 검색 품질이 완벽하지 않아도 답변 정확도와 근거 인용 신뢰성을 높일 수 있습니다. 학습 데이터는 기존 문서 코퍼스에서 LLM으로 질문·CoT 답변을 합성해 만들 수 있어 비용 대비 효과가 큽니다.

---

## 추천 읽기 순서
1. **Gao et al. (2023) RAG Survey** — 전체 지도를 먼저 머리에 넣기 (Section II~IV 중심)
2. **DSP (2022)** — retrieval 쪽을 "파이프라인 프로그램"으로 최적화하는 관점
3. **RAFT (2024)** — generator 쪽을 학습으로 최적화하는 관점

## 핵심 테이크어웨이
- RAG 최적화는 **Pre-retrieval / Retrieval / Post-retrieval / Generation** 각 단계의 문제로 나눠서 진단해야 한다.
- 복잡한 질의는 단일 검색이 아니라 **분해 → 다단계 검색 → 종합**의 파이프라인으로 다뤄야 하며, 이 파이프라인 자체를 자동 최적화(DSP→DSPy)할 수 있다.
- RAG와 파인튜닝은 경쟁 관계가 아니다. **방해 문서가 섞인 상황을 가정한 파인튜닝(RAFT)**이 도메인 RAG의 실전 성능을 끌어올린다.
- 질문해볼 것: "우리 RAG의 오답은 검색 실패 때문인가, 생성 단계의 근거 활용 실패 때문인가?" — 이 구분이 개선 방향을 결정한다.

## 다음 토픽과의 연결
다음 토픽은 **Advanced RAG: Self-RAG · Corrective RAG**입니다. 오늘 본 Modular RAG 구조와 DSP의 다단계 검색은, 모델이 스스로 "검색이 필요한가? 검색 결과가 믿을 만한가?"를 판단하는 Self-RAG·CRAG로 자연스럽게 확장됩니다. RAFT가 학습으로 노이즈 내성을 키웠다면, Self-RAG는 reflection 토큰으로 검색·생성을 스스로 비평하는 방향입니다.
