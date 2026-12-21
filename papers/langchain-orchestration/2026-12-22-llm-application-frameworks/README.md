# Daily AI Paper Recommendations

> **Date:** 2026-12-22
> **Module:** Module 8: LangChain and LLM Orchestration
> **Topic:** LLM Application Frameworks and Orchestration

> 이번 사이클에서는 이전 사이클들에서 이미 다룬 Toolformer, MRKL, Gorilla, AutoGen, DSPy, ReWOO, MetaGPT, PAL, Language Model Cascades, LLMCompiler, Chameleon, ART, TALM, LMQL과 겹치지 않도록, "외부 API를 대규모로 다루는 도구 사용(ToolLLM)"과 "브라우저를 도구로 쓰는 초기 에이전틱 패턴(WebGPT)"이라는 두 축의 고전을 골랐습니다. 최신 논문은 RAG·에이전트·멀티모달·오케스트레이션을 하나의 틀로 묶어낸 2025년 컴파운드 AI 시스템 서베이입니다.

---

## Paper 1 (Classic): ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs
- **Authors:** Yujia Qin, Shihao Liang, Yining Ye, Kunlun Zhu, Lan Yan, Yaxi Lu, Yankai Lin, Xin Cong, Xiangru Tang, Bill Qian, Sihan Zhao, Lauren Hong, Runchu Tian, Ruobing Xie, Jie Zhou, Mark Gerstein, Dahai Li, Zhiyuan Liu, Maosong Sun
- **Year:** 2023 (ICLR 2024)
- **arXiv:** https://arxiv.org/abs/2307.16789
- **PDF:** [./toolllm-qin-2023.pdf](./toolllm-qin-2023.pdf)
- **Citation Count:** ~800+ (approx., Semantic Scholar 기준 추정치)

### 요약
ToolLLM은 RapidAPI에서 수집한 16,000개 이상의 실제 API를 LLM이 다룰 수 있도록 학습 데이터(ToolBench)와 평가 체계(ToolEval)를 함께 제시한 연구입니다. 저자들은 단순 few-shot 프롬프팅으로는 수많은 API 중 올바른 것을 고르고 다단계로 호출하는 일이 어렵다는 문제를 지적하고, DFS 기반 의사결정 트리(DFSDT) 탐색으로 복잡한 API 호출 궤적을 생성해 LLaMA를 파인튜닝합니다.

### 핵심 기여
- 실제 서비스 중인 16,000+ REST API를 49개 카테고리로 묶어 instruction-API 매핑 데이터셋(ToolBench)을 구축
- 단일 경로 탐색(CoT/ReAct)의 한계를 넘어서는 DFS 기반 의사결정 트리 탐색(DFSDT)으로 백트래킹 가능한 다단계 API 호출 학습
- ToolEval이라는 자동화된 비교 평가 체계를 제시해, 파인튜닝된 7B 모델이 도구 사용에서 GPT-3.5 및 일부 GPT-4 세팅과 견줄 성능을 보임을 입증

### 이 논문이 중요한 이유
LangChain·LangGraph·LlamaIndex가 다루는 "에이전트가 수백~수천 개의 도구 중 적합한 것을 고르고 체이닝한다"는 문제를 가장 큰 규모(16,000+ API)에서 실증적으로 다룬 논문입니다. 오늘날 상용 에이전트 프레임워크의 도구 레지스트리·라우팅·재시도(backtracking) 설계가 왜 필요한지 보여주는 근거 자료로 쓰기 좋습니다.

### 사전 지식
- Function Calling / Tool Use의 기본 개념 (Toolformer, ReAct)
- Instruction tuning과 LoRA 파인튜닝의 기본 원리
- 트리 탐색(DFS/BFS)에 대한 기초 이해

### 관련 논문
- [Toolformer: Language Models Can Teach Themselves to Use Tools (Schick et al., 2023)](https://arxiv.org/abs/2302.04761)
- [Gorilla: Large Language Model Connected with Massive APIs (Patil et al., 2023)](https://arxiv.org/abs/2305.15334)

### 실무 적용
멀티 도구 에이전트 서비스(고객 지원 자동화, 워크플로우 자동화 SaaS)에서 도구 수가 수십~수백 개로 늘어날 때 "도구 선택 정확도"가 핵심 병목이 됩니다. ToolLLM의 DFSDT식 백트래킹 아이디어는 LangGraph의 조건부 분기(conditional edge)나 재시도 서브그래프 설계에 그대로 참고할 수 있습니다.

---

## Paper 2 (Classic): WebGPT: Browser-assisted question-answering with human feedback
- **Authors:** Reiichiro Nakano, Jacob Hilton, Suchir Balaji, Jie Wu, Long Ouyang, Christina Kim, Christopher Hesse, Shantanu Jain, Vineet Kosaraju, William Saunders, Xu Jiang, Karl Cobbe, Tyna Eloundou, Gretchen Krueger, Kevin Button, Matthew Knight, Benjamin Chess, John Schulman
- **Year:** 2021
- **arXiv:** https://arxiv.org/abs/2112.09332
- **PDF:** [./webgpt-nakano-2021.pdf](./webgpt-nakano-2021.pdf)
- **Citation Count:** ~1,500+ (approx., Google Scholar 기준 추정치)

### 요약
WebGPT는 GPT-3를 텍스트 기반 브라우저 환경에서 직접 검색·클릭·스크롤·인용하도록 파인튜닝하여, 사람이 실제로 웹을 검색해 답을 찾는 과정을 모사하게 만든 초기 연구입니다. 사람이 남긴 비교 피드백으로 보상 모델을 학습시키고, 이를 이용해 답변의 사실성과 인용 품질을 강화학습으로 개선했습니다.

### 핵심 기여
- "검색 → 탐색 → 인용 포함 답변 작성"을 하나의 액션 공간으로 정의한 브라우징 에이전트 프레임워크 제시
- 사람의 비교 피드백 기반 보상 모델(RM)과 best-of-n 샘플링으로 장문 질의응답의 사실성을 향상
- ELI5와 TruthfulQA 류 벤치마크에서 사람이 작성한 답변과 비슷하거나 더 선호되는 응답을 생성함을 입증

### 이 논문이 중요한 이유
지금의 RAG·웹 검색 도구·브라우저 에이전트(Operator류, 리서치 에이전트의 웹 검색/브라우저 도구 등)가 공통으로 따르는 "검색 행동을 명시적 액션으로 쪼개고, 그 결과를 다시 컨텍스트에 누적한다"는 패턴의 원형입니다. 오케스트레이션 프레임워크에서 "도구 호출 루프 + 인용 추적"을 설계할 때 참고할 가장 이른 사례 중 하나입니다.

### 사전 지식
- 강화학습의 보상 모델(Reward Model) 개념
- RLHF의 기본 파이프라인(SFT → RM → PPO)
- 정보 검색(Information Retrieval)의 기초

### 관련 논문
- [Self-RAG: Learning to Retrieve, Generate, and Critique (Asai et al., 2023)](https://arxiv.org/abs/2310.11511)
- [ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al., 2022)](https://arxiv.org/abs/2210.03629)

### 실무 적용
리서치 에이전트, 쇼핑 비교 에이전트처럼 "웹을 돌아다니며 근거를 모아 답을 구성"해야 하는 제품에서는 WebGPT의 액션 분해(검색어 생성 → 결과 클릭 → 발췌 인용)를 그대로 상태 머신으로 옮겨 LangGraph 노드로 구현할 수 있습니다. 인용 추적 설계는 사용자 신뢰도를 높이는 핵심 UX 요소이기도 합니다.

---

## Paper 3 (Recent): From Standalone LLMs to Integrated Intelligence: A Survey of Compound AI Systems
- **Authors:** Jiayi Chen, Junyi Ye, Guiling Wang
- **Year:** 2025
- **arXiv:** https://arxiv.org/abs/2506.04565
- **PDF:** [./compound-ai-systems-survey-chen-2025.pdf](./compound-ai-systems-survey-chen-2025.pdf)
- **Citation Count:** 집계 초기 단계 (2025년 발표된 최신 서베이)

### 요약
이 서베이는 단일 LLM 호출의 한계를 넘어, 검색기·에이전트·도구·오케스트레이터를 조합한 "컴파운드 AI 시스템(CAIS)"을 다차원 분류 체계로 정리합니다. RAG, LLM 에이전트, 멀티모달 LLM, 오케스트레이션이라는 네 가지 패러다임을 축으로 각 접근의 구조와 한계를 비교합니다.

### 핵심 기여
- LangChain/LangGraph/LlamaIndex 같은 실제 프레임워크들이 구현하는 패턴을 네 가지 패러다임(RAG·Agent·Multimodal·Orchestration)으로 추상화한 분류 체계 제안
- 확장성, 상호운용성, 벤치마킹, 컴포넌트 간 조율(coordination)이라는 컴파운드 시스템 공통의 도전 과제를 정리
- 2023~2025년 사이 쏟아진 개별 프레임워크 논문들을 하나의 지형도로 묶어, 각 접근의 트레이드오프를 비교 가능하게 제시

### 이 논문이 중요한 이유
Toolformer·ToolLLM·WebGPT 같은 개별 논문들이 "하나의 모델에 도구를 붙이는 법"을 다뤘다면, 이 서베이는 그 결과물들이 실제 프로덕션에서 어떻게 조합되는지(오케스트레이션 레이어)에 초점을 맞춥니다. AI 엔지니어가 "어떤 프레임워크를, 어떤 패러다임 조합으로 쓸지" 결정할 때 참고할 최신 지도 역할을 합니다.

### 사전 지식
- RAG, 멀티 에이전트 시스템, 도구 호출의 개별 개념에 대한 기본 이해
- 오늘 함께 읽은 ToolLLM, WebGPT 같은 개별 프레임워크 사례

### 관련 논문
- [A Survey on Large Language Model based Autonomous Agents (Wang et al., 2023)](https://arxiv.org/abs/2308.11432)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)

### 실무 적용
팀 내에서 "RAG냐 에이전트냐"를 둘러싼 논쟁이 있다면, 이 서베이의 분류 체계로 정리해 어떤 패러다임 조합이 지금 문제에 맞는지 가설을 세우기 쉬워집니다. 신규 AI 제품의 아키텍처 결정 문서(ADR)에 이 서베이의 패러다임 분류를 레퍼런스로 인용하는 것도 좋은 활용법입니다.

---

## 추천 읽기 순서
1. **ToolLLM** — 대규모 도구 사용이라는 문제의 규모감을 먼저 체감합니다.
2. **WebGPT** — 도구 사용의 가장 이른 형태 중 하나인 "브라우징 에이전트" 원형을 확인합니다.
3. **Compound AI Systems Survey** — 위 두 사례를 포함해 현재 프레임워크 생태계 전체를 조망합니다.

## 핵심 테이크어웨이
- 도구 사용(Tool Use)은 Toolformer류의 "텍스트 포맷 호출"에서 ToolLLM류의 "대규모 API 레지스트리 + 탐색"으로 확장되어 왔습니다.
- WebGPT는 "검색 → 인용 → 답변"이라는, 지금의 리서치/브라우저 에이전트가 여전히 따르는 루프의 원형입니다.
- 2025년 현재는 개별 프레임워크 간 경쟁을 넘어, RAG·Agent·Multimodal·Orchestration을 어떻게 조합할지가 핵심 설계 질문이 되었습니다.

## 다음 토픽과의 연결
다음 Day(AI Agents and Tool Use)에서는 이 프레임워크들 위에서 실제로 "자율적으로 행동하는 에이전트"가 어떻게 설계되는지를 다룹니다. 오늘 배운 도구 레지스트리·오케스트레이션 패턴이 에이전트의 "행동 선택" 문제와 어떻게 연결되는지 이어서 살펴보세요.
