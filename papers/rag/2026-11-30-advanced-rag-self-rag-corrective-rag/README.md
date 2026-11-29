# Daily AI Paper Recommendations

> **Date:** 2026-11-30
> **Module:** Module 9: RAG (Retrieval-Augmented Generation)
> **Topic:** Advanced RAG Self-RAG Corrective RAG

> 이번 사이클에서는 이전에 다룬 Self-RAG·FLARE·CRAG·HyDE·IRCoT·RAPTOR·REPLUG·Chain-of-Note·RECOMP 등과 겹치지 않도록, **"언제·얼마나 검색할 것인가"**와 **"검색 결과를 어떻게 구조화할 것인가"**라는 두 질문에 답하는 논문을 골랐습니다.

---

## Paper 1 (Classic): Enhancing Retrieval-Augmented Large Language Models with Iterative Retrieval-Generation Synergy (Iter-RetGen)
- **Authors:** Zhihong Shao, Yeyun Gong, Yelong Shen, Minlie Huang, Nan Duan, Weizhu Chen
- **Year:** 2023 (Findings of EMNLP 2023)
- **arXiv:** https://arxiv.org/abs/2305.15294
- **PDF:** [./iter-retgen-shao-2023.pdf](./iter-retgen-shao-2023.pdf)
- **Citation Count:** ~400+

### 요약
한 번 검색하고 끝내는 RAG는 질문만으로는 필요한 정보를 다 끌어오지 못합니다. Iter-RetGen은 "검색 → 생성 → (생성 결과를 질의에 붙여) 재검색 → 재생성"을 반복해, 모델이 1차로 쓴 답안이 "아직 무엇이 필요한지"를 드러내게 하고 그것으로 다음 검색을 이끕니다. 멀티홉 QA, 팩트 검증, 상식 추론에서 IRCoT 같은 interleaving 방식과 비슷하거나 더 좋은 성능을 더 적은 오버헤드로 달성했습니다.

### 핵심 기여
- 생성 결과 전체를 다음 검색 질의로 쓰는 단순한 반복 구조 제시 — 문장 단위로 검색을 끼워 넣는 방식보다 구현과 비용이 단순
- 생성 결과로 보강된 질의가 검색 relevance를 높인다는 점을 실험으로 보임 (generation-augmented retrieval)
- 검색기 자체를 생성 결과로 distillation하는 retrieval adaptation 방법까지 제안

### 이 논문이 중요한 이유
Self-RAG·FLARE가 "능동적 검색"의 대표라면, Iter-RetGen은 그 아이디어를 **가장 적은 구조로** 구현한 베이스라인입니다. 프로덕션에서 복잡한 reflection token 학습 없이도 "2~3회 반복 검색"만으로 멀티홉 질문 품질을 끌어올릴 수 있다는 실용적 근거가 됩니다.

### 사전 지식
- 기본 RAG 파이프라인 (Lewis et al., 2020)과 dense retrieval 개념
- Chain-of-Thought 프롬프팅, 멀티홉 QA 데이터셋(HotpotQA, 2WikiMultiHopQA)

### 관련 논문
- [Interleaving Retrieval with Chain-of-Thought Reasoning / IRCoT (Trivedi et al., 2022)](https://arxiv.org/abs/2212.10509)
- [Active Retrieval Augmented Generation / FLARE (Jiang et al., 2023)](https://arxiv.org/abs/2305.06983)
- [Generation-Augmented Retrieval for Open-domain QA / GAR (Mao et al., 2020)](https://arxiv.org/abs/2009.08553)

### 실무 적용
사내 문서 Q&A 에이전트에서 "A 프로젝트 담당자가 작년에 쓴 정책 문서" 같은 2단계 질문은 1회 검색으로 실패하기 쉽습니다. 1차 답안 초안을 질의에 붙여 재검색하는 루프를 LangGraph 노드 2~3개로 구성하면, 별도 모델 학습 없이 정답률을 개선할 수 있습니다. 반복 횟수는 지연시간·비용과의 트레이드오프이므로 A/B 테스트로 결정하는 것이 좋습니다.

---

## Paper 2 (Classic): Self-Knowledge Guided Retrieval Augmentation for Large Language Models (SKR)
- **Authors:** Yile Wang, Peng Li, Maosong Sun, Yang Liu
- **Year:** 2023 (Findings of EMNLP 2023)
- **arXiv:** https://arxiv.org/abs/2310.05002
- **PDF:** [./self-knowledge-guided-retrieval-wang-2023.pdf](./self-knowledge-guided-retrieval-wang-2023.pdf)
- **Citation Count:** ~150+

### 요약
검색은 항상 도움이 될까요? SKR은 검색된 문서가 오히려 모델이 원래 맞히던 답을 틀리게 만드는 경우가 있다는 점에서 출발합니다. 모델이 "이 질문은 내가 아는 것인가"라는 **자기 지식(self-knowledge)**을 판단하도록 하고, 모를 때만 검색기를 호출합니다. 과거 질문들에서 검색 유무에 따른 정답 여부를 모아 두고, 새 질문과 유사한 사례를 참고해 검색 여부를 결정합니다.

### 핵심 기여
- "검색이 해가 되는 경우"를 체계적으로 관찰하고, 적응적 검색(adaptive retrieval)의 필요성을 실증
- 프롬프팅, in-context learning, 분류기, kNN 등 여러 방식으로 self-knowledge를 도출하는 방법 비교
- InstructGPT/ChatGPT에서 CoT 단독 대비 약 4%, 항상 검색하는 방식 대비 약 3~4% 성능 향상

### 이 논문이 중요한 이유
Self-RAG의 `[Retrieve]` 토큰, Adaptive-RAG의 복잡도 분류기와 같은 계열의 문제("언제 검색할까")를 **학습 없이 블랙박스 API 모델로** 풀었다는 점이 핵심입니다. 상용 LLM API를 쓰는 대부분의 팀이 바로 적용할 수 있는 접근입니다.

### 사전 지식
- 모델 calibration과 "모델이 무엇을 아는지" 연구 (Kadavath et al., 2022)
- kNN 기반 retrieval, 임베딩 유사도

### 관련 논문
- [Language Models (Mostly) Know What They Know (Kadavath et al., 2022)](https://arxiv.org/abs/2207.05221)
- [When Not to Trust Language Models / Adaptive Retrieval (Mallen et al., 2022)](https://arxiv.org/abs/2212.10511)
- [Adaptive-RAG (Jeong et al., 2024)](https://arxiv.org/abs/2403.14403)

### 실무 적용
모든 요청에 검색을 거는 RAG는 지연시간과 토큰 비용이 큽니다. 로그에서 "검색 없이도 정답이었던 질문" 패턴을 모아 경량 라우터(분류기 또는 kNN)를 만들면, 일반 상식·인사·간단한 변환 요청은 검색을 생략하고 사내 지식 질문만 검색으로 보낼 수 있습니다. 비용 절감과 품질을 동시에 노리는 **retrieval router**의 원형입니다.

---

## Paper 3 (Recent): HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models
- **Authors:** Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Michihiro Yasunaga, Yu Su
- **Year:** 2024 (NeurIPS 2024)
- **arXiv:** https://arxiv.org/abs/2405.14831
- **PDF:** [./hipporag-gutierrez-2024.pdf](./hipporag-gutierrez-2024.pdf)
- **Citation Count:** ~300+

### 요약
사람의 해마(hippocampus) 기억 색인 이론에서 영감을 받아, LLM으로 문서에서 개체·관계를 추출해 지식 그래프(인공 "해마 색인")를 만들고, 질의 개체에서 **Personalized PageRank**를 돌려 연관 문서를 한 번에 찾습니다. 반복 검색(IRCoT 등) 없이 단일 단계로 멀티홉 연결을 찾아내, 멀티홉 QA에서 기존 방법 대비 최대 약 20% 향상과 함께 IRCoT보다 10~30배 저렴하고 6~13배 빠른 검색을 보고했습니다.

### 핵심 기여
- 신경과학의 hippocampal indexing theory를 RAG 설계로 옮긴 새로운 프레임워크
- 오프라인 그래프 색인 + 온라인 PPR로 "단일 단계 멀티홉 검색" 실현
- IRCoT와 결합하면 추가 향상 — 반복 검색과 보완 관계임을 확인

### 이 논문이 중요한 이유
Paper 1(반복 검색)과 Paper 2(적응적 검색)가 **검색 시점**의 문제라면, HippoRAG는 **색인 구조**로 같은 문제를 푸는 관점 전환입니다. GraphRAG·LightRAG와 함께 Graph RAG 흐름의 핵심 논문이며, 에이전트의 장기 기억(memory) 설계와도 직접 연결됩니다. 후속작 HippoRAG 2(2025)도 함께 보면 좋습니다.

### 사전 지식
- 지식 그래프, Open Information Extraction(OpenIE) 기본 개념
- PageRank / Personalized PageRank 알고리즘
- IRCoT 등 멀티홉 반복 검색 방식

### 관련 논문
- [From Local to Global: A Graph RAG Approach (Edge et al., 2024)](https://arxiv.org/abs/2404.16130)
- [LightRAG: Simple and Fast Retrieval-Augmented Generation (Guo et al., 2024)](https://arxiv.org/abs/2410.05779)
- [From RAG to Memory: Non-Parametric Continual Learning for LLMs / HippoRAG 2 (Gutiérrez et al., 2025)](https://arxiv.org/abs/2502.14802)

### 실무 적용
고객사·담당자·제품·계약처럼 **개체 간 연결이 핵심인 도메인**(CRM, 법무, 연구 문헌)에서는 청크 임베딩만으로는 "X와 Y를 둘 다 다룬 문서"를 찾기 어렵습니다. 색인 시점에 LLM으로 트리플을 추출해 그래프를 만들어 두면, 질의 시점에는 가벼운 그래프 탐색만으로 멀티홉 검색이 가능해 지연시간을 크게 줄일 수 있습니다. 단, 색인 비용(LLM 추출)과 그래프 갱신 전략은 미리 설계해야 합니다.

---

## 추천 읽기 순서
1. **SKR** — "검색이 언제 필요한가"라는 가장 근본적인 질문부터 정리 (짧고 직관적)
2. **Iter-RetGen** — 한 번의 검색으로 부족할 때 "반복"으로 푸는 가장 단순한 해법
3. **HippoRAG** — 반복 대신 "색인 구조"로 멀티홉을 푸는 관점 전환

## 핵심 테이크어웨이
- **질문 1: 검색은 항상 좋은가?** → 아니다. 모델이 이미 아는 질문에 검색을 붙이면 오히려 틀릴 수 있다(SKR). 검색 라우팅은 품질과 비용 모두의 문제다.
- **질문 2: 한 번의 검색으로 부족하면?** → 생성 결과를 다음 질의로 재사용하는 반복 루프가 가장 싸고 효과적인 첫 수다(Iter-RetGen).
- **질문 3: 반복이 너무 느리고 비싸다면?** → 색인 시점에 관계 구조를 미리 만들어 두면 질의 시점의 반복을 줄일 수 있다(HippoRAG).
- Advanced RAG의 설계 축은 결국 **When(언제) × How many(몇 번) × Structure(어떤 색인)** 세 가지로 정리된다.

## 다음 토픽과의 연결
다음 토픽 **Vector Databases and Indexing**에서는 이 세 논문이 전제하는 검색 인프라를 다룹니다. Iter-RetGen처럼 검색 횟수가 늘수록 ANN 인덱스의 지연시간이 중요해지고, HippoRAG처럼 그래프와 벡터를 함께 쓰는 하이브리드 구조는 벡터 DB의 메타데이터 필터링·하이브리드 검색 기능과 맞물립니다.
