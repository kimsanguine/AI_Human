# Daily AI Paper Recommendations

> **Date:** 2026-12-15
> **Module:** Module 6: LLM for Natural Language Generation
> **Topic:** GPT Architecture and Scaling Laws

---

## Paper 1 (Classic): On Layer Normalization in the Transformer Architecture
- **Authors:** Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, Tie-Yan Liu
- **Year:** 2020 (ICML 2020)
- **arXiv:** https://arxiv.org/abs/2002.04745
- **PDF:** [./pre-ln-transformer-xiong-2020.pdf](./pre-ln-transformer-xiong-2020.pdf)
- **Citation Count:** ~1,500+

### 요약
원조 Transformer(Post-LN)는 왜 learning-rate warm-up 없이는 학습이 불안정한가? 이 논문은 mean field theory로 Post-LN 구조에서 초기화 시점에 출력층 근처 파라미터의 gradient가 지나치게 크다는 것을 보이고, LayerNorm을 residual 블록 안쪽(입력 쪽)으로 옮긴 Pre-LN 구조가 gradient를 안정시켜 warm-up 없이도 학습된다는 것을 이론·실험으로 증명합니다.

### 핵심 기여
- Post-LN vs Pre-LN의 gradient 스케일 차이를 이론적으로 분석 (warm-up이 필요한 "이유"를 설명)
- Pre-LN Transformer는 warm-up 없이 더 큰 learning rate로 안정적 학습 가능함을 입증
- BERT·번역 실험에서 동일 성능에 도달하는 학습 시간과 하이퍼파라미터 튜닝 비용을 크게 절감

### 이 논문이 중요한 이유
GPT-2 이후 거의 모든 대형 decoder-only LLM(GPT-3, LLaMA, Qwen, Gemma 등)은 Pre-LN(또는 Pre-RMSNorm) 구조를 씁니다. "왜 LLM 블록은 `x + Attn(Norm(x))` 형태인가?"라는 질문에 대한 가장 직접적인 답이 이 논문입니다. 스케일링이 가능하려면 먼저 "깊게 쌓아도 터지지 않는 구조"가 필요했고, 그 기반이 바로 Pre-LN입니다.

### 사전 지식
- Transformer 블록 구조 (Self-Attention, FFN, Residual connection)
- Layer Normalization의 동작 원리
- Learning rate warm-up / Adam 옵티마이저의 기본 개념

### 관련 논문
- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)](https://arxiv.org/abs/1910.07467)
- [Understanding the Difficulty of Training Transformers / Admin (Liu et al., 2020)](https://arxiv.org/abs/2004.08249)
- [DeepNet: Scaling Transformers to 1,000 Layers (Wang et al., 2022)](https://arxiv.org/abs/2203.00555)

### 실무 적용
자체 모델을 pre-training하거나 continual pre-training할 때 loss spike·발산이 나면 가장 먼저 의심해야 할 지점이 normalization 위치와 warm-up 스케줄입니다. 최근 Gemma 2/3처럼 Pre-norm + Post-norm을 함께 쓰는 "sandwich norm"도 이 논문의 연장선에서 이해할 수 있습니다.

---

## Paper 2 (Classic): Scaling Language Models: Methods, Analysis & Insights from Training Gopher
- **Authors:** Jack W. Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, et al. (DeepMind, 80 authors)
- **Year:** 2021
- **arXiv:** https://arxiv.org/abs/2112.11446
- **PDF:** [./gopher-scaling-language-models-rae-2021.pdf](./gopher-scaling-language-models-rae-2021.pdf)
- **Citation Count:** ~1,500+

### 요약
DeepMind가 44M부터 280B 파라미터까지 6개 모델을 MassiveText 데이터셋으로 학습시키고 152개 태스크로 평가한 120페이지 분량의 대규모 스케일링 리포트입니다. 스케일이 커질수록 독해·사실 확인·독성 탐지 성능은 크게 오르지만, 논리·수학 추론은 상대적으로 덜 오른다는 "스케일의 비대칭성"을 정량적으로 보여줍니다.

### 핵심 기여
- 280B Gopher 모델로 당시 다수 벤치마크에서 SOTA 달성
- "스케일로 해결되는 능력 vs 스케일만으로는 부족한 능력"을 태스크 카테고리별로 분석
- MassiveText 데이터 구성·품질 필터링, 편향/독성 분석, 학습 인프라 노하우까지 공개

### 이 논문이 중요한 이유
Kaplan Scaling Laws(2020)가 "크게 만들면 좋아진다"를 보였다면, Gopher는 "크게 만들었을 때 실제로 무엇이 좋아지고 무엇이 안 좋아지는가"를 처음으로 상세히 해부했습니다. 그리고 바로 이 Gopher가 과소학습(undertrained)되었다는 반성이 Chinchilla(2022)로 이어집니다. 즉 Kaplan → Gopher → Chinchilla로 이어지는 스케일링 담론의 중간 고리입니다.

### 사전 지식
- GPT-3의 few-shot 평가 방식
- Scaling Laws (Kaplan et al., 2020)의 기본 개념 (파라미터·데이터·컴퓨트 관계)
- MMLU 등 주요 LLM 벤치마크의 성격

### 관련 논문
- [Scaling Laws for Neural Language Models (Kaplan et al., 2020)](https://arxiv.org/abs/2001.08361)
- [Training Compute-Optimal Large Language Models / Chinchilla (Hoffmann et al., 2022)](https://arxiv.org/abs/2203.15556)
- [Improving language models by retrieving from trillions of tokens / RETRO (Borgeaud et al., 2021)](https://arxiv.org/abs/2112.04426)
- [Ethical and social risks of harm from Language Models (Weidinger et al., 2021)](https://arxiv.org/abs/2112.04359)

### 실무 적용
"더 큰 모델로 바꾸면 해결될까?"라는 제품 의사결정에 바로 쓰이는 관점을 줍니다. 지식·독해형 기능은 모델 크기 업그레이드의 효과가 크지만, 수학·다단계 추론형 기능은 모델 크기보다 CoT, 도구 사용, RL 기반 reasoning 모델 등 다른 레버가 필요하다는 판단 근거가 됩니다.

---

## Paper 3 (Recent): Gemma 3 Technical Report
- **Authors:** Gemma Team, Google DeepMind (Aishwarya Kamath et al.)
- **Year:** 2025
- **arXiv:** https://arxiv.org/abs/2503.19786
- **PDF:** [./gemma-3-technical-report-kamath-2025.pdf](./gemma-3-technical-report-kamath-2025.pdf)
- **Citation Count:** ~수백 회 (2025년 발표, 빠르게 증가 중)

### 요약
Gemma 3는 1B~27B 규모의 오픈 웨이트 멀티모달 모델 패밀리입니다. local:global attention을 5:1로 섞어 128K 컨텍스트에서도 KV cache 메모리를 크게 줄였고, SigLIP 기반 비전 인코더를 붙였으며, 모든 모델을 knowledge distillation으로 학습해 작은 크기에서도 높은 성능을 냅니다.

### 핵심 기여
- 5:1 local(sliding window):global attention 교차 배치 + global 레이어의 RoPE base 상향으로 긴 컨텍스트(128K) 효율화
- SigLIP 비전 인코더 + Pan & Scan으로 이미지 입력 지원 (soft token 방식)
- 2T~14T 토큰 규모의 distillation 기반 pre-training과 개선된 post-training으로 Gemma 2 대비 큰 폭의 성능 향상

### 이 논문이 중요한 이유
"GPT 아키텍처"가 2025년에 실제로 어떻게 진화했는지를 보여주는 대표 사례입니다. 오늘의 클래식(Pre-LN, Gopher)과 비교하면 Norm 위치(QK-norm, pre+post norm), attention 패턴(local/global 혼합), 스케일링 전략(크기보다 distillation·토큰 수)이 어떻게 바뀌었는지 한눈에 볼 수 있습니다. 특히 "온디바이스·단일 GPU에서 돌아가는 모델"을 만드는 설계 판단이 잘 정리되어 있습니다.

### 사전 지식
- Decoder-only Transformer, RoPE, GQA
- Sliding window attention과 KV cache 메모리 구조
- Knowledge distillation의 기본 개념

### 관련 논문
- [Gemma 2: Improving Open Language Models at a Practical Size (Gemma Team, 2024)](https://arxiv.org/abs/2408.00118)
- [Sigmoid Loss for Language Image Pre-Training / SigLIP (Zhai et al., 2023)](https://arxiv.org/abs/2303.15343)
- [Longformer: The Long-Document Transformer (Beltagy et al., 2020)](https://arxiv.org/abs/2004.05150)
- [Distilling the Knowledge in a Neural Network (Hinton et al., 2015)](https://arxiv.org/abs/1503.02531)

### 실무 적용
사내 서버나 단일 GPU, 엣지 디바이스에 멀티모달 LLM을 올려야 하는 B2B/B2C 서비스에서 Gemma 3는 1순위 후보군입니다. 긴 문서 요약·이미지 포함 고객지원·온프레미스 RAG처럼 "비용·지연·데이터 보안"이 중요한 제품에서 모델 크기별(1B/4B/12B/27B) trade-off를 판단하는 기준표로 이 리포트를 활용할 수 있습니다.

---

## 추천 읽기 순서
1. **Pre-LN (Xiong et al., 2020)** — 6페이지 분량. 현대 LLM 블록 구조의 "왜"를 먼저 이해합니다.
2. **Gopher (Rae et al., 2021)** — 전체를 읽기보다 Section 1~4(모델·데이터·결과)와 태스크별 스케일링 그래프 위주로 읽습니다.
3. **Gemma 3 (2025)** — 앞의 두 논문과 비교하며 아키텍처(Section 2)와 distillation 학습 전략을 중심으로 읽습니다.

## 핵심 테이크어웨이
- **안정성이 먼저, 스케일은 그다음:** Pre-LN 같은 구조적 안정화가 없었다면 수백 B 규모 학습은 불가능했습니다.
- **스케일은 만능이 아니다:** Gopher는 지식형 태스크와 추론형 태스크의 스케일링 효율이 다르다는 것을 데이터로 보여줬습니다.
- **2025년의 스케일링은 "효율"이다:** Gemma 3는 파라미터 확장 대신 local/global attention, distillation, 긴 컨텍스트 최적화로 작은 모델의 성능을 끌어올립니다.
- **질문으로 정리해 보기:** "우리 제품의 핵심 기능은 스케일로 풀리는 문제인가, 구조·학습 방식으로 풀어야 하는 문제인가?"

## 다음 토픽과의 연결
다음 토픽은 **Instruction Tuning and RLHF**입니다. 오늘 본 사전학습 모델(Gopher, Gemma 3 base)은 "다음 토큰 예측기"일 뿐이며, 사람이 원하는 방식으로 대답하는 어시스턴트가 되려면 instruction tuning과 선호 학습(RLHF/DPO 등)이 필요합니다. Gemma 3 리포트의 post-training 섹션이 다음 토픽으로 넘어가는 좋은 다리 역할을 합니다.
