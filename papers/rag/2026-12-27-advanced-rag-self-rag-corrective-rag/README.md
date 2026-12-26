# Daily AI Paper Recommendations

> **Date:** 2026-12-27
> **Module:** Module 9: RAG (Retrieval-Augmented Generation)
> **Topic:** Advanced RAG Self-RAG Corrective RAG

> 이번 사이클에서는 이전에 다룬 Self-RAG·FLARE·CRAG·HyDE·IRCoT·RAPTOR·REPLUG·Chain-of-Note·RECOMP·Iter-RetGen·SKR 등과 겹치지 않도록, **"검색 전에 질문을 어떻게 쪼갤 것인가"**, **"생성 후에 답을 어떻게 고칠 것인가"**, **"검색 결과와 모델 지식이 충돌하면 누구를 믿을 것인가"**라는 세 질문에 답하는 논문을 골랐습니다.

---

## Paper 1 (Classic): Measuring and Narrowing the Compositionality Gap in Language Models (Self-Ask)
- **Authors:** Ofir Press, Muru Zhang, Sewon Min, Ludwig Schmidt, Noah A. Smith, Mike Lewis
- **Year:** 2022 (Findings of EMNLP 2023)
- **arXiv:** https://arxiv.org/abs/2210.03350
- **PDF:** [./self-ask-compositionality-gap-press-2022.pdf](./self-ask-compositionality-gap-press-2022.pdf)
- **Citation Count:** ~1,000+ (approximate)

### 요약
모델이 "A의 출생 연도"와 "그 해의 우승팀"을 각각은 맞히면서도, 둘을 합친 2-hop 질문은 틀리는 비율을 **compositionality gap**이라고 정의하고 측정한 논문입니다. GPT-3 계열에서 모델이 커져도 이 격차는 줄지 않았고, 저자들은 모델이 스스로 후속 질문(follow-up)을 던지고 답한 뒤 최종 답을 내는 **self-ask** 프롬프트로 격차를 좁혔습니다. 후속 질문 자리에 검색 엔진을 그대로 꽂을 수 있다는 점이 핵심입니다.

### 핵심 기여
- compositionality gap이라는 지표와 이를 재는 데이터셋(Compositional Celebrities, Bamboogle) 제시
- "Follow up: … / Intermediate answer: …" 형식의 self-ask 프롬프트 제안 — Chain-of-Thought보다 구조가 명시적
- 구조화된 후속 질문을 검색 엔진에 위임하는 self-ask + search 구성으로 정확도 추가 향상 (모델 학습·파인튜닝 없음)

### 이 논문이 중요한 이유
오늘날 에이전트형 RAG의 "질문 분해(query decomposition) → 하위 질문별 검색 → 종합" 패턴의 원형입니다. Self-RAG·FLARE가 "언제 검색할지"를 다뤘다면, Self-Ask는 **"무엇을 검색할지"를 모델이 스스로 만들게 하는** 가장 단순한 방법을 보여 줍니다. LangChain 초기부터 `self-ask-with-search` 에이전트로 구현되어 실무 영향도 큽니다.

### 사전 지식
- Few-shot 프롬프팅과 Chain-of-Thought (Wei et al., 2022)
- 멀티홉 QA 과제(HotpotQA, 2WikiMultiHopQA)의 개념

### 관련 논문
- [ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al., 2022)](https://arxiv.org/abs/2210.03629)
- [Interleaving Retrieval with Chain-of-Thought Reasoning / IRCoT (Trivedi et al., 2022)](https://arxiv.org/abs/2212.10509)
- [Decomposed Prompting: A Modular Approach for Solving Complex Tasks (Khot et al., 2022)](https://arxiv.org/abs/2210.02406)

### 실무 적용
"작년에 가장 많이 팔린 요금제를 만든 팀의 현재 리더는?" 같은 복합 질문은 한 번의 벡터 검색으로는 거의 실패합니다. 하위 질문을 먼저 생성하게 하고 각 하위 질문마다 검색을 호출하면, 검색 질의가 짧고 명확해져 recall이 올라갑니다. 다만 하위 질문 수만큼 LLM·검색 호출이 늘어나므로, 단순 질문은 분해 없이 통과시키는 라우팅과 함께 쓰는 것이 좋습니다.

---

## Paper 2 (Classic): RARR: Researching and Revising What Language Models Say, Using Language Models
- **Authors:** Luyu Gao, Zhuyun Dai, Panupong Pasupat, Anthony Chen, Arun Tejasvi Chaganty, Yicheng Fan, Vincent Y. Zhao, Ni Lao, Hongrae Lee, Da-Cheng Juan, Kelvin Guu
- **Year:** 2022 (ACL 2023)
- **arXiv:** https://arxiv.org/abs/2210.08726
- **PDF:** [./rarr-researching-and-revising-gao-2022.pdf](./rarr-researching-and-revising-gao-2022.pdf)
- **Citation Count:** ~500+ (approximate)

### 요약
RARR(Retrofit Attribution using Research and Revision)은 "먼저 생성하고, 나중에 근거를 찾아 고친다"는 사후 교정(post-hoc) 방식입니다. 어떤 모델이 쓴 글이든 입력으로 받아 (1) 검증 질문을 만들고 웹 검색으로 근거를 찾는 **Research** 단계와 (2) 근거와 어긋나는 부분만 최소한으로 고치는 **Revision** 단계를 거쳐, 수정된 글과 출처 목록(attribution report)을 함께 돌려줍니다.

### 핵심 기여
- 생성 모델을 건드리지 않고 출력에 근거를 "사후 장착"하는 Research-and-Revise 파이프라인 제안
- **Attribution(근거가 뒷받침하는 정도)**과 **Preservation(원문 보존 정도)** 두 축으로 평가하는 틀 제시 — 고치되 덜 망가뜨리는 것이 목표
- 소수의 few-shot 예시, LLM, 일반 웹 검색만으로 구현 가능함을 여러 생성 모델·과제에서 검증

### 이 논문이 중요한 이유
Corrective RAG 계열은 대부분 "검색 결과를 교정"하지만, RARR은 **"생성 결과를 교정"**하는 반대 방향의 대표 논문입니다. 이미 운영 중인 LLM 기능 뒤에 검증·수정 단계를 덧붙이는 구조라서, 기존 파이프라인을 갈아엎지 않고 환각을 줄이고 출처를 붙일 수 있습니다. 오늘날 "답변 후 팩트체크·인용 달기" 기능의 설계 근거가 됩니다.

### 사전 지식
- 기본 RAG 파이프라인과 환각(hallucination) 문제
- NLI(자연어 추론) 기반 사실 일치 판정, few-shot 프롬프팅

### 관련 논문
- [Verify-and-Edit: A Knowledge-Enhanced Chain-of-Thought Framework (Zhao et al., 2023)](https://arxiv.org/abs/2305.03268)
- [Enabling Large Language Models to Generate Text with Citations / ALCE (Gao et al., 2023)](https://arxiv.org/abs/2305.14627)
- [Corrective Retrieval Augmented Generation / CRAG (Yan et al., 2024)](https://arxiv.org/abs/2401.15884)

### 실무 적용
마케팅 문구, 리포트 초안, 상담 답변처럼 "이미 생성된 글"에 출처를 달아야 할 때 유용합니다. 문장별로 검증 질문을 만들어 사내 문서·웹을 검색하고, 불일치 문장만 고친 뒤 출처 링크를 붙이는 후처리 노드를 추가하면 됩니다. 문장 수만큼 검색·판정 호출이 생기므로, 숫자·고유명사·날짜가 들어간 문장만 골라 검증하는 식으로 비용을 관리합니다.

---

## Paper 3 (Recent): Astute RAG: Overcoming Imperfect Retrieval Augmentation and Knowledge Conflicts for Large Language Models
- **Authors:** Fei Wang, Xingchen Wan, Ruoxi Sun, Jiefeng Chen, Sercan Ö. Arık
- **Year:** 2024 (ACL 2025)
- **arXiv:** https://arxiv.org/abs/2410.07176
- **PDF:** [./astute-rag-wang-2024.pdf](./astute-rag-wang-2024.pdf)
- **Citation Count:** ~100+ (approximate)

### 요약
실제 검색 엔진을 쓰더라도 검색된 문단의 상당수(논문 분석에서 약 70%)는 정답을 직접 담고 있지 않으며, 이런 불완전한 검색은 모델이 원래 알던 답까지 틀리게 만듭니다. Astute RAG는 (1) 모델 내부 지식을 먼저 꺼내 적게 하고, (2) 출처를 구분한 채 내부·외부 지식을 반복적으로 통합해 일치·충돌·무관 정보를 가려낸 뒤, (3) 신뢰도가 높은 쪽으로 최종 답을 정합니다. 학습 없이 프롬프트만으로 동작합니다.

### 핵심 기여
- 현실 조건에서 불완전 검색의 빈도와 "내부 지식 vs 검색 결과" 충돌이 성능에 미치는 영향을 정량 분석
- 내부 지식 생성 → 출처 인지(source-aware) 통합 → 신뢰도 기반 답변 확정의 3단계, 학습이 필요 없는 블랙박스 LLM용 방법 제안
- 검색 결과가 전부 도움이 안 되는 최악의 경우에도 RAG 없는 LLM 수준 이상을 유지함을 Gemini·Claude 실험으로 보임

### 이 논문이 중요한 이유
"RAG를 붙였더니 오히려 틀린다"는 현장의 흔한 불만에 직접 답합니다. CRAG가 별도 평가기로 검색 결과를 걸러 낸다면, Astute RAG는 **모델이 이미 아는 것을 하나의 독립된 출처로 취급**해 검색 결과와 대등하게 비교합니다. 파인튜닝이 불가능한 API 모델 위에서 바로 쓸 수 있어 적용 장벽이 낮습니다.

### 사전 지식
- Self-RAG·CRAG 등 검색 품질 평가 기반 RAG의 개념
- Knowledge conflict(파라메트릭 지식과 컨텍스트의 충돌) 개념

### 관련 논문
- [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection (Asai et al., 2023)](https://arxiv.org/abs/2310.11511)
- [InstructRAG: Instructing Retrieval-Augmented Generation via Self-Synthesized Rationales (Wei et al., 2024)](https://arxiv.org/abs/2406.13629)
- [Knowledge Conflicts for LLMs: A Survey (Xu et al., 2024)](https://arxiv.org/abs/2403.08319)

### 실무 적용
웹 검색이나 품질이 고르지 않은 사내 위키를 붙인 챗봇에서, 오래되었거나 잘못된 문서가 정답을 덮어쓰는 문제를 줄일 수 있습니다. "모델이 아는 내용"을 별도 문단으로 먼저 생성해 검색 문단과 함께 넣고, 출처별로 묶어 충돌 여부를 정리하게 한 뒤 답하게 하는 프롬프트 체인으로 구현합니다. 다만 최신 정보처럼 모델 지식이 낡은 영역에서는 외부 출처에 가중치를 더 주도록 규칙을 따로 두어야 합니다.

---

## 추천 읽기 순서
1. **Self-Ask** — 짧고 직관적. "질문을 쪼개 검색한다"는 가장 기본적인 패턴부터 이해
2. **RARR** — 검색 전이 아니라 생성 후에 고치는 반대 방향의 설계를 비교
3. **Astute RAG** — 앞의 두 방법이 전제한 "검색 결과는 믿을 만하다"는 가정을 의심하는 최신 관점

## 핵심 테이크어웨이
- **질문 1: 복합 질문은 왜 한 번의 검색으로 안 풀리는가?** → 모델은 개별 사실은 알아도 조합에서 실패한다. 하위 질문을 명시적으로 만들게 하면 검색 질의도 좋아진다(Self-Ask).
- **질문 2: 이미 생성된 답은 어떻게 믿을 수 있게 만드는가?** → 생성 모델을 바꾸지 않고 사후에 근거를 찾아 최소한으로 고친다. 이때 "근거 확보"와 "원문 보존"을 함께 측정해야 한다(RARR).
- **질문 3: 검색 결과가 틀렸다면?** → 검색을 무조건 신뢰하지 말고, 모델 내부 지식을 또 하나의 출처로 놓고 출처별 신뢰도를 비교한다(Astute RAG).
- Advanced RAG의 교정 지점은 **검색 전(질문 분해) · 검색 후(결과 검증·통합) · 생성 후(답변 수정)** 세 곳이며, 제품의 실패 유형에 따라 어느 지점에 투자할지 달라진다.

## 다음 토픽과의 연결
다음 토픽 **Vector Databases and Indexing**에서는 이 논문들이 전제하는 검색 인프라를 다룹니다. Self-Ask처럼 질문을 쪼개면 검색 호출 수가 늘어 ANN 인덱스의 지연시간이 곧 사용자 체감 속도가 되고, RARR처럼 문장마다 검증 검색을 돌리려면 처리량(QPS)이 중요해집니다. Astute RAG가 지적한 "불완전한 검색"의 상당 부분도 인덱스 품질과 하이브리드 검색 설계에서 출발합니다.
