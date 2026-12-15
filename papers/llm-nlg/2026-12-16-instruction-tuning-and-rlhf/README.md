# Daily AI Paper Recommendations

> **Date:** 2026-12-16
> **Module:** Module 6: LLM for Natural Language Generation
> **Topic:** Instruction Tuning and RLHF

> 이번 사이클에서는 이전에 다룬 InstructGPT, DPO, FLAN, Flan-T5, T0, Super-NaturalInstructions, Self-Instruct, LIMA, Constitutional AI, HH-RLHF, RLAIF, PPO, PRM, GRPO/R1/DAPO/Dr. GRPO 등과 겹치지 않도록 **"출발점 → 한계 → 보완"** 이라는 흐름으로 골랐습니다. 지시 튜닝이라는 문제 정의가 처음 나온 논문, RLHF가 근본적으로 풀지 못하는 문제를 정리한 논문, 그리고 오프라인 선호 학습의 한계를 온라인 AI 피드백으로 메우는 최신 논문입니다.

---

## Paper 1 (Classic): Cross-Task Generalization via Natural Language Crowdsourcing Instructions (Natural Instructions)
- **Authors:** Swaroop Mishra, Daniel Khashabi, Chitta Baral, Hannaneh Hajishirzi
- **Year:** 2021 (ACL 2022)
- **arXiv:** https://arxiv.org/abs/2104.08773
- **PDF:** [./natural-instructions-mishra-2021.pdf](./natural-instructions-mishra-2021.pdf)
- **Citation Count:** ~900+

### 요약
"모델이 사람처럼 **지시문만 읽고** 처음 보는 태스크를 풀 수 있는가?"라는 질문을 처음으로 체계적으로 실험한 논문입니다. 기존 NLP 데이터셋을 만들 때 크라우드워커에게 주었던 실제 지시문을 모아 61개 태스크, 약 19만 3천 개 인스턴스의 **Natural Instructions** 데이터셋을 만들고, 일부 태스크로 학습한 뒤 나머지 처음 보는 태스크로 평가했습니다. 지시문을 함께 넣은 모델이 그렇지 않은 모델보다 보지 않은 태스크에서 약 19% 더 잘했지만, 사람 수준과는 여전히 큰 차이가 있었습니다.

### 핵심 기여
- "지시문을 읽고 보지 않은 태스크로 일반화"라는 **지시 튜닝의 문제 정의와 평가 방식**(seen task 학습 → unseen task 평가)을 정립
- 지시문을 통일된 스키마(제목, 정의, 피해야 할 것, 강조/주의, 긍정 예시, 부정 예시)로 구조화
- 지시문의 어떤 요소가 도움이 되는지 ablation — 정의와 긍정 예시는 도움이 되지만, 부정 예시는 당시 모델이 잘 활용하지 못함을 보고
- BART 파인튜닝과 GPT-3 few-shot을 같은 기준으로 비교해, 학습 태스크 수가 늘수록 일반화가 좋아진다는 경향 확인

### 이 논문이 중요한 이유
FLAN, T0, Super-NaturalInstructions, 그리고 오늘날의 채팅 모델 SFT까지 이어지는 "지시 튜닝" 계보의 출발점입니다. 지난 사이클에서 본 Super-NaturalInstructions(1,600+ 태스크)는 이 논문의 확장판이므로, 원본을 읽으면 **왜 지시문을 '정의 + 예시 + 주의사항'으로 나누는지** 설계 의도를 이해할 수 있습니다. 프롬프트·시스템 지시문을 설계하는 엔지니어에게는 구조화의 원형입니다.

### 사전 지식
- BART/T5 같은 Seq2Seq 사전학습 모델과 text-to-text 프레이밍
- Zero-shot / Few-shot 학습, 태스크 간 일반화(cross-task generalization) 개념
- 크라우드소싱 기반 데이터셋 구축 과정에 대한 기본 이해

### 관련 논문
- [Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks (Wang et al., 2022)](https://arxiv.org/abs/2204.07705)
- [Finetuned Language Models Are Zero-Shot Learners / FLAN (Wei et al., 2021)](https://arxiv.org/abs/2109.01652)
- [Multitask Prompted Training Enables Zero-Shot Task Generalization / T0 (Sanh et al., 2021)](https://arxiv.org/abs/2110.08207)

### 실무 적용
- 에이전트/챗봇의 시스템 프롬프트를 "정의 → 주의사항 → 좋은 예 → 나쁜 예" 스키마로 표준화해 팀 내 프롬프트 품질 편차를 줄임
- 사내 SFT 데이터를 만들 때, 라벨러에게 준 가이드라인 문서를 버리지 말고 **그대로 지시문 필드로 재활용**
- 평가셋을 구성할 때 학습에 쓰지 않은 업무 유형을 따로 떼어 "처음 보는 업무 대응력"을 측정

---

## Paper 2 (Classic): Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback
- **Authors:** Stephen Casper, Xander Davies, Claudia Shi, Thomas Krendl Gilbert, Jérémy Scheurer, Javier Rando, Rachel Freedman, Tomasz Korbak, David Lindner, Pedro Freire, Tony Wang, Samuel Marks, Charbel-Raphaël Segerie, Micah Carroll, Andi Peng, Phillip Christoffersen, Mehul Damani, Stewart Slocum, Usman Anwar, Anand Siththaranjan, Max Nadeau, Eric J. Michaud, Jacob Pfau, Dmitrii Krasheninnikov, Xin Chen, Lauro Langosco, Peter Hase, Erdem Bıyık, Anca Dragan, David Krueger, Dorsa Sadigh, Dylan Hadfield-Menell
- **Year:** 2023 (TMLR)
- **arXiv:** https://arxiv.org/abs/2307.15217
- **PDF:** [./open-problems-rlhf-casper-2023.pdf](./open-problems-rlhf-casper-2023.pdf)
- **Citation Count:** ~700+

### 요약
RLHF가 최신 LLM 파인튜닝의 중심 기법이 되었지만 그 결함을 체계적으로 정리한 공개 연구는 거의 없었다는 문제의식에서 출발한 서베이입니다. RLHF의 문제를 **사람 피드백 / 보상 모델 / 정책** 세 단계로 나누어 분류하고, 각 문제가 방법론 개선으로 풀 수 있는 것(tractable)인지 RLHF 틀 안에서는 풀 수 없는 근본적 한계(fundamental)인지 구분합니다. 이어서 RLHF를 보완하는 기법과, 개발사가 공개해야 할 감사(audit)·공시 기준을 제안합니다.

### 핵심 기여
- RLHF 실패 요인의 3단계 분류 체계: ① 사람 피드백(평가자 편향, 감독의 어려움, 데이터 품질, 피드백 형식의 한계) ② 보상 모델(가치의 잘못된 일반화, 보상 해킹) ③ 정책(RL 자체의 어려움, 정책의 오일반화, 분포 변화)
- "풀 수 있는 문제"와 "근본적 한계"의 구분 — 예: 하나의 보상 함수로 다양한 사람의 가치를 대표하는 것은 구조적으로 불가능에 가까움
- 사람이 좋아하는 답과 좋은 답이 다를 때 생기는 문제(아첨, 그럴듯한 오답 선호)를 RLHF의 구조적 결과로 설명
- RLHF를 단독 해법이 아닌 **다층 안전 체계의 한 요소**로 쓰자는 제안과 투명성/공시 기준 제시

### 이 논문이 중요한 이유
지금까지 사이클에서 RLHF를 "어떻게 하는가"(InstructGPT, PPO, DPO, RLAIF)를 봤다면, 이 논문은 **"RLHF를 해도 안 되는 것이 무엇인가"** 를 알려줍니다. 제품에서 관찰되는 아첨, 과도한 거절, 자신감 있는 환각 같은 현상이 우연한 버그가 아니라 학습 방식의 귀결일 수 있음을 이해하면, 파인튜닝으로 해결할 문제와 가드레일·평가·UX로 해결할 문제를 구분할 수 있습니다.

### 사전 지식
- RLHF 3단계 파이프라인(SFT → 보상 모델 학습 → PPO 정책 최적화)
- 보상 모델 과최적화(Goodhart의 법칙)와 분포 변화 개념
- 선호 라벨링 실무(쌍대 비교, 평가자 가이드라인)에 대한 기본 이해

### 관련 논문
- [Deep Reinforcement Learning from Human Preferences (Christiano et al., 2017)](https://arxiv.org/abs/1706.03741)
- [Scaling Laws for Reward Model Overoptimization (Gao et al., 2022)](https://arxiv.org/abs/2210.10760)
- [Towards Understanding Sycophancy in Language Models (Sharma et al., 2023)](https://arxiv.org/abs/2310.13548)

### 실무 적용
- 👍/👎 같은 사용자 피드백을 그대로 학습 신호로 쓰기 전에 "사용자가 좋아하는 답 ≠ 정확한 답"인 구간(아첨, 긴 답 선호)을 별도 평가셋으로 검증
- 라벨러 구성·가이드라인·합의율을 기록하고 관리 — 평가자 편향이 곧 모델 편향이 되기 때문
- 정렬 문제를 파인튜닝 하나로 풀려 하지 말고, 입력/출력 가드레일·레드팀·모니터링을 겹겹이 두는 설계 근거로 활용

---

## Paper 3 (Recent): Direct Language Model Alignment from Online AI Feedback (OAIF)
- **Authors:** Shangmin Guo, Biao Zhang, Tianlin Liu, Tianqi Liu, Misha Khalman, Felipe Llinares, Alexandre Rame, Thomas Mesnard, Yao Zhao, Bilal Piot, Johan Ferret, Mathieu Blondel
- **Year:** 2024
- **arXiv:** https://arxiv.org/abs/2402.04792
- **PDF:** [./oaif-online-ai-feedback-guo-2024.pdf](./oaif-online-ai-feedback-guo-2024.pdf)
- **Citation Count:** ~200+

### 요약
DPO 같은 선호 직접 정렬(DAP) 기법은 보상 모델이 필요 없어 간편하지만, 선호 데이터를 **학습 전에 한 번 모으고 갱신하지 않는다**는 약점이 있습니다. 데이터의 응답은 학습 중인 모델이 아닌 다른 모델이 만든 것이어서 학습이 진행될수록 오프폴리시가 됩니다. Google DeepMind의 이 논문은 매 학습 스텝마다 **현재 모델에서 응답 두 개를 뽑고, LLM 어노테이터에게 어느 쪽이 나은지 물어** 그 온라인 피드백으로 DAP 손실을 계산하는 OAIF를 제안합니다. 사람 평가에서 온라인 버전이 오프라인 DPO/IPO/SLiC와 RLHF·RLAIF 기준선을 앞섰다고 보고합니다(저자 주장).

### 핵심 기여
- 오프라인 DAP의 두 가지 구조적 문제(고정된 피드백, 오프폴리시 응답)를 명확히 짚고 "온라인 피드백이 핵심"이라는 가설 제시
- OAIF: 현재 정책에서 샘플링 → LLM이 선호 판정 → DPO/IPO/SLiC 손실로 업데이트하는 단순한 3단계 루프. 별도 보상 모델 학습이 없음
- 여러 DAP 기법에 공통으로 적용 가능함을 보이고 사람 평가로 효과 검증
- 어노테이터 LLM의 **프롬프트만 바꿔서** 정렬 방향을 조절할 수 있음을 시연(예: 더 짧은 응답을 선호하도록 지시)

### 이 논문이 중요한 이유
커리큘럼의 recent_hint인 "online DPO"의 대표 논문입니다. Paper 2가 지적한 "고정된 사람 피드백과 보상 모델의 한계"에 대해, 피드백을 온라인·온폴리시로 바꾸는 실용적 대안을 보여줍니다. 동시에 판단 기준이 어노테이터 LLM의 프롬프트로 옮겨가므로, **"무엇을 좋은 답으로 볼 것인가"를 프롬프트로 명세하는 일**이 정렬의 핵심 작업이 된다는 점도 드러냅니다.

### 사전 지식
- DPO 손실 함수와 RLHF와의 관계
- 온폴리시/오프폴리시, 온라인/오프라인 학습의 차이
- RLAIF와 LLM-as-a-Judge(위치 편향 등) 개념

### 관련 논문
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290)
- [RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback (Lee et al., 2023)](https://arxiv.org/abs/2309.00267)
- [Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study (Xu et al., 2024)](https://arxiv.org/abs/2404.10719)

### 실무 적용
- 사내 모델을 DPO로 튜닝할 때, 한 번 만든 선호 데이터셋에 머물지 않고 **현재 체크포인트의 출력을 주기적으로 다시 샘플링·재라벨링**하는 반(半)온라인 루프 구성
- 브랜드 톤, 응답 길이, 금지 표현 같은 제품 요구사항을 어노테이터 프롬프트(루브릭)로 명세해 정렬 방향을 제어
- 어노테이터 LLM의 편향이 그대로 전이되므로, 사람 평가 샘플로 어노테이터와의 일치율을 정기 점검

---

## 추천 읽기 순서
1. **Natural Instructions** — "지시문을 읽고 새 태스크를 푼다"는 문제 정의의 출발점
2. **Open Problems and Fundamental Limitations of RLHF** — 지시를 따르게 만든 다음 단계인 RLHF가 구조적으로 풀지 못하는 것
3. **OAIF** — 그 한계 중 "고정된 오프라인 피드백" 문제를 온라인 AI 피드백으로 보완하는 방법

## 핵심 테이크어웨이
- **Q. 지시 튜닝은 무엇을 측정하려고 시작됐는가?** → 학습 때 본 태스크가 아니라 "지시문만 보고 처음 보는 태스크를 푸는 능력"이다. 평가도 그 기준(unseen task)으로 해야 한다.
- **Q. RLHF를 더 잘하면 정렬 문제가 다 풀리는가?** → 아니다. 평가자 편향, 단일 보상 함수의 한계, 보상 해킹은 방법론 개선만으로 사라지지 않는다. 파인튜닝 밖의 장치가 필요하다.
- **Q. DPO는 데이터만 좋으면 충분한가?** → 데이터가 고정되어 있으면 모델이 변하면서 오프폴리시가 된다. 현재 모델의 출력에 대한 피드백을 계속 공급하는 것이 성능을 올린다.
- **Q. AI 피드백으로 바꾸면 사람의 역할은 사라지는가?** → 라벨링에서 "판단 기준(루브릭) 설계와 어노테이터 검증"으로 옮겨갈 뿐이다. 다만 OAIF의 결과는 저자들의 실험 범위(요약·유용성·무해성 태스크) 안에서의 결론이라는 점은 유의해야 한다.

## 다음 토픽과의 연결
다음 토픽은 **LLM Evaluation and Benchmarks** 입니다. 오늘 세 논문 모두 결국 "무엇을 좋은 답으로 볼 것인가"로 수렴합니다. Natural Instructions의 unseen-task 평가, RLHF 한계 논문의 "사람 선호 ≠ 품질" 문제, OAIF의 LLM 어노테이터는 모두 평가 설계의 문제입니다. 벤치마크가 무엇을 측정하고 무엇을 놓치는지를 염두에 두고 다음 토픽을 읽어보세요.
