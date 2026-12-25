# Daily AI Paper Recommendations

> **Date:** 2026-12-26
> **Module:** Module 9: RAG (Retrieval-Augmented Generation)
> **Topic:** RAG Architecture and Optimization

---

## Paper 1 (Classic): Reading Wikipedia to Answer Open-Domain Questions (DrQA)
- **Authors:** Danqi Chen, Adam Fisch, Jason Weston, Antoine Bordes
- **Year:** 2017 (ACL 2017)
- **arXiv:** https://arxiv.org/abs/1704.00051
- **PDF:** [./drqa-reading-wikipedia-chen-2017.pdf](./drqa-reading-wikipedia-chen-2017.pdf)
- **Citation Count:** 약 2,500회 이상 (approximate)

### 요약
위키피디아 전체를 유일한 지식 소스로 삼아 오픈 도메인 질문에 답하는 "Machine Reading at Scale" 문제를 정의한 논문입니다. bigram 해싱 + TF-IDF 기반 Document Retriever로 관련 문서를 찾고, 다층 RNN 기반 Document Reader가 문단에서 정답 span을 추출하는 2단계 파이프라인(DrQA)을 제안했습니다. 오늘날 RAG의 "Retrieve → Read(Generate)" 구조의 직계 조상입니다.

### 핵심 기여
- **Retriever-Reader 2단계 아키텍처**를 오픈 도메인 QA의 표준 구조로 정립
- 학습 없이 동작하는 sparse 검색(TF-IDF + bigram hashing)이 당시 위키 검색 API보다 강한 baseline임을 실증
- **Distant supervision + 멀티태스크 학습**으로 SQuAD 외 여러 QA 데이터셋에 일반화하는 방법 제시
- "문단이 주어진 독해"와 "문서를 직접 찾아야 하는 QA" 사이의 큰 성능 격차를 수치로 드러내, 검색이 병목임을 보여줌

### 이 논문이 중요한 이유
RAG 파이프라인을 디버깅할 때 가장 먼저 던지는 질문 — "검색이 틀렸나, 읽기(생성)가 틀렸나?" — 가 이 논문에서 처음 체계적으로 분리되었습니다. DPR, FiD, RAG, REALM 모두 DrQA의 Retriever 또는 Reader 중 하나를 교체·개선하는 흐름으로 이해할 수 있어, RAG 아키텍처 계보의 출발점으로 읽을 가치가 있습니다.

### 사전 지식
- TF-IDF, BM25 등 sparse 검색의 기본 개념
- LSTM/RNN과 attention 기반 독해 모델 (SQuAD 과제)
- Extractive QA(정답 span 추출)와 Exact Match / F1 지표

### 관련 논문
- [Dense Passage Retrieval for Open-Domain Question Answering (Karpukhin et al., 2020)](https://arxiv.org/abs/2004.04906)
- [Latent Retrieval for Weakly Supervised Open Domain Question Answering / ORQA (Lee et al., 2019)](https://arxiv.org/abs/1906.00300)
- [SQuAD: 100,000+ Questions for Machine Comprehension of Text (Rajpurkar et al., 2016)](https://arxiv.org/abs/1606.05250)

### 실무 적용
사내 문서 QA나 고객지원 챗봇을 만들 때, 임베딩 모델부터 도입하기 전에 BM25 + LLM 조합을 baseline으로 세우는 관행이 DrQA에서 왔습니다. 또한 "검색 정확도(Recall@k)"와 "최종 답변 정확도"를 따로 측정하는 평가 설계는 지금도 RAG 품질 관리의 기본입니다.

---

## Paper 2 (Classic): KILT: a Benchmark for Knowledge Intensive Language Tasks
- **Authors:** Fabio Petroni, Aleksandra Piktus, Angela Fan, Patrick Lewis, Majid Yazdani, Nicola De Cao, James Thorne, Yacine Jernite, Vladimir Karpukhin, Jean Maillard, Vassilis Plachouras, Tim Rocktäschel, Sebastian Riedel
- **Year:** 2020 (NAACL 2021)
- **arXiv:** https://arxiv.org/abs/2009.02252
- **PDF:** [./kilt-benchmark-petroni-2020.pdf](./kilt-benchmark-petroni-2020.pdf)
- **Citation Count:** 약 700회 이상 (approximate)

### 요약
오픈 도메인 QA, 팩트체킹, 슬롯 필링, 엔티티 링킹, 대화 등 지식 집약적 과제 11개 데이터셋을 **하나의 위키피디아 스냅샷**에 정렬시킨 통합 벤치마크입니다. 답변의 정확도뿐 아니라 "어떤 문서를 근거로 삼았는가(provenance)"까지 함께 평가합니다. 공유 dense 인덱스 + seq2seq 모델(RAG) 조합이 과제별 전용 모델을 넘는 강력한 범용 baseline임을 보였습니다.

### 핵심 기여
- 5개 과제군·11개 데이터셋을 동일한 지식 소스에 매핑해 **인덱스와 컴포넌트를 재사용**할 수 있게 함
- 답변 품질과 근거 검색 품질을 결합한 **KILT 점수**(근거가 맞을 때만 답변 점수를 인정) 제안
- 범용 RAG 구조가 과제 특화 파이프라인과 경쟁 가능함을 실증 → "하나의 검색 메모리, 여러 과제" 방향 제시

### 이 논문이 중요한 이유
RAG를 "최적화"하려면 먼저 무엇을 측정할지 정해야 합니다. KILT는 **정답을 맞혔는가**와 **올바른 근거로 맞혔는가**를 분리해 보는 평가 관점을 정착시켰고, 이는 이후 RAGAS의 faithfulness·context precision 같은 지표, 인용(citation) 정확도 평가로 이어집니다. RAG 원 논문 저자들이 직접 만든 벤치마크라는 점에서 RAG(Lewis et al., 2020)의 자연스러운 후속 읽기입니다.

### 사전 지식
- RAG 원 논문(Lewis et al., 2020)과 DPR의 기본 구조
- Retrieval 지표: R-Precision, Recall@k
- 생성 지표: Exact Match, F1, ROUGE-L

### 관련 논문
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models (Thakur et al., 2021)](https://arxiv.org/abs/2104.08663)
- [Autoregressive Entity Retrieval / GENRE (De Cao et al., 2020)](https://arxiv.org/abs/2010.00904)

### 실무 적용
프로덕션 RAG의 평가셋을 설계할 때 "질문–정답" 쌍만 만들지 말고 "질문–정답–근거 문서 ID"를 함께 라벨링하면, 회귀 테스트에서 검색 단계와 생성 단계의 품질 저하를 따로 잡아낼 수 있습니다. 답은 맞았지만 근거가 틀린 케이스(우연히 맞힌 답)를 걸러내는 것이 신뢰성 있는 B2B RAG 제품의 핵심입니다.

---

## Paper 3 (Recent): The Power of Noise: Redefining Retrieval for RAG Systems
- **Authors:** Florin Cuconasu, Giovanni Trappolini, Federico Siciliano, Simone Filice, Cesare Campagnano, Yoelle Maarek, Nicola Tonellotto, Fabrizio Silvestri
- **Year:** 2024 (SIGIR 2024)
- **arXiv:** https://arxiv.org/abs/2401.14887
- **PDF:** [./power-of-noise-cuconasu-2024.pdf](./power-of-noise-cuconasu-2024.pdf)
- **Citation Count:** 약 400회 이상 (approximate)

### 요약
RAG에서 "검색기가 어떤 문서를 가져와야 LLM이 잘 답하는가"를 문서의 관련성·위치·개수 측면에서 체계적으로 실험한 논문입니다. 검색 점수는 높지만 정답을 담고 있지 않은 문서(distractor)가 LLM 정확도를 크게 떨어뜨린다는 점을 보였습니다. 더 놀랍게도 질문과 무관한 랜덤 문서를 섞었을 때 정확도가 최대 35%까지 오르는 반직관적 결과를 보고했습니다.

### 핵심 기여
- 프롬프트에 들어가는 문서를 **gold / relevant-but-wrong(distractor) / random** 으로 나누어 영향을 분리 측정
- "의미적으로 가깝지만 답이 없는 문서"가 완전한 노이즈보다 더 해롭다는 점을 실증
- gold 문서의 **위치**(질문 가까이 둘수록 유리)와 문서 **개수**의 영향을 정량화
- 검색기의 목표를 "관련도 최대화"가 아닌 "LLM의 답변 품질 최대화"로 재정의해야 한다는 문제 제기

### 이 논문이 중요한 이유
"top-k를 늘리면 좋아진다", "유사도가 높은 문서가 좋은 문서다"라는 흔한 가정을 실험으로 흔듭니다. RAG 최적화의 대상이 Recall@k가 아니라 **LLM이 실제로 받는 컨텍스트의 구성**이라는 관점을 주며, reranking·컨텍스트 필터링·압축이 왜 필요한지에 대한 근거가 됩니다. 단, 랜덤 문서 효과는 특정 모델·데이터셋(NQ, 오픈 가중치 LLM) 조건의 결과이므로 우리 시스템에서 재현되는지는 직접 검증해야 할 가설로 다루는 것이 좋습니다.

### 사전 지식
- Dense/Sparse 검색과 top-k 컨텍스트 구성 방식
- Lost in the Middle 현상(컨텍스트 내 위치 효과)
- Natural Questions 등 오픈 도메인 QA 평가 방식

### 관련 논문
- [Lost in the Middle: How Language Models Use Long Contexts (Liu et al., 2023)](https://arxiv.org/abs/2307.03172)
- [Making Retrieval-Augmented Language Models Robust to Irrelevant Context (Yoran et al., 2023)](https://arxiv.org/abs/2310.01558)
- [Long-Context LLMs Meet RAG: Overcoming Challenges for Long Inputs in RAG (Jin et al., 2024)](https://arxiv.org/abs/2410.05983)

### 실무 적용
RAG 서비스에서 오답 로그를 분석할 때 "검색된 문서 중 정답이 없는 고유사도 문서가 몇 개였는가"를 지표로 추가하면 hallucination의 원인을 더 정확히 짚을 수 있습니다. top-k를 무작정 키우기보다 reranker의 임계값으로 distractor를 잘라내고, 가장 신뢰도 높은 문서를 질문 바로 앞에 배치하는 프롬프트 구성이 비용 대비 효과가 큰 최적화입니다.

---

## 추천 읽기 순서
1. **DrQA (2017)** — Retriever-Reader 구조의 원형과 "검색이 병목"이라는 문제의식 파악
2. **KILT (2020)** — 그 구조를 무엇으로 평가할 것인가: 답변 + 근거(provenance)
3. **The Power of Noise (2024)** — LLM 시대에 "좋은 검색 결과"의 정의가 어떻게 달라지는가

## 핵심 테이크어웨이
- RAG 아키텍처는 DrQA 이후 줄곧 **Retriever와 Reader(Generator)의 분업** 위에서 발전했다. 어느 쪽이 병목인지 분리해 측정하는 것이 최적화의 출발점이다.
- 평가는 **정답 여부 + 근거의 정확성**을 함께 봐야 한다. 근거 없이 맞힌 답은 제품 신뢰도 관점에서 오답과 다르지 않다.
- 검색 품질의 기준은 사람 눈의 "관련성"이 아니라 **LLM의 최종 답변 품질**이다. 유사하지만 답이 없는 문서는 가장 위험한 입력이다.
- 질문해볼 것: "우리 RAG에서 top-k를 5 → 10으로 늘렸을 때 늘어난 문서는 gold인가, distractor인가?" — 이 가설을 로그로 검증해 보면 다음 개선 방향이 정해진다.

## 다음 토픽과의 연결
다음 토픽은 **Advanced RAG: Self-RAG · Corrective RAG**입니다. 오늘 확인한 "distractor 문서가 답변을 망친다"는 문제에 대해, Self-RAG는 모델이 스스로 검색 필요성과 문서 관련성을 판단하게 하고, CRAG는 검색 결과의 품질을 평가해 교정하는 방식으로 답합니다. KILT의 provenance 평가 관점은 이들 방법이 "근거에 기반해 답했는가"를 검증하는 기준으로 그대로 이어집니다.
