# Daily AI Paper Recommendations

> **Date:** 2026-12-09
> **Module:** Module 4: NLP and Speech Data
> **Topic:** Attention Mechanism and Transformer

---

## Paper 1 (Classic): Efficient Memory Management for Large Language Model Serving with PagedAttention
- **Authors:** Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica
- **Year:** 2023 (SOSP 2023)
- **arXiv:** https://arxiv.org/abs/2309.06180
- **PDF:** [./paged-attention-kwon-2023.pdf](./paged-attention-kwon-2023.pdf)
- **Citation Count:** ~2,500+

### 요약
LLM 서빙의 처리량(throughput)을 결정하는 것은 연산량이 아니라 KV 캐시 메모리라는 점을 정면으로 다룬 논문이다. 기존 시스템은 요청마다 최대 시퀀스 길이만큼 연속된(contiguous) 메모리를 미리 잡아두기 때문에 실제 사용률이 20~40%에 그치는 심각한 단편화가 발생했다. 저자들은 운영체제의 가상 메모리와 페이징 개념을 어텐션에 이식해 KV 캐시를 고정 크기 블록으로 쪼개고 블록 테이블로 관리하는 PagedAttention을 제안했고, 이를 구현한 vLLM은 동일 하드웨어에서 기존 시스템 대비 2~4배의 처리량을 달성했다.

### 핵심 기여
- KV 캐시를 고정 크기 블록(page) 단위로 관리해 단편화를 제거하고, 블록이 물리적으로 흩어져 있어도 어텐션을 계산할 수 있는 PagedAttention 커널 설계
- 블록 테이블 기반 copy-on-write 공유로 beam search, parallel sampling, 공통 시스템 프롬프트에서 KV 캐시를 요청 간 재사용 (최대 55% 메모리 절감)
- 연속 배칭(continuous batching)과 결합해 메모리 사용률을 96% 이상으로 끌어올린 vLLM 서빙 엔진을 오픈소스로 공개 — 사실상 업계 표준 추론 스택이 됨

### 이 논문이 중요한 이유
LLM을 "모델"이 아니라 "서비스"로 다루는 순간 가장 먼저 부딪히는 벽이 이 논문의 주제다. vLLM, SGLang, TensorRT-LLM, TGI 등 현재 쓰이는 거의 모든 추론 엔진의 메모리 모델이 여기서 출발했고, prefix caching·멀티테넌시·동시 요청 수 산정 같은 실무 의사결정의 어휘가 전부 이 논문에서 나온다. 또한 "모델 품질을 건드리지 않고 시스템 설계만으로 2~4배를 얻는다"는 사고방식 자체가, 아키텍처 변경에만 집중하기 쉬운 엔지니어에게 중요한 교정점이 된다.

### 사전 지식
- Transformer 디코더의 자기회귀 생성 과정과 KV 캐시가 필요한 이유
- 운영체제의 가상 메모리, 페이지 테이블, 단편화(fragmentation), copy-on-write 개념
- 추론 지표 구분: TTFT(첫 토큰 지연), TPOT(토큰당 지연), throughput, 그리고 prefill과 decode 단계의 서로 다른 병목

### 관련 논문
- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)](https://arxiv.org/abs/2205.14135)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models (Yu et al., 2022)](https://www.usenix.org/conference/osdi22/presentation/yu)
- [SGLang: Efficient Execution of Structured Language Model Programs (Zheng et al., 2023)](https://arxiv.org/abs/2312.07104)

### 실무 적용
챗봇·RAG API의 동시 처리량 산정이 바로 이 논문의 적용 사례다. vLLM의 `gpu_memory_utilization`, `max_num_seqs`, `block_size`, `enable_prefix_caching` 같은 파라미터는 모두 이 논문의 개념과 1:1로 대응하므로, 논문을 읽고 나면 "GPU를 늘릴 것인가, 설정을 바꿀 것인가"를 추측이 아니라 계산으로 판단할 수 있다. 특히 긴 시스템 프롬프트를 공유하는 B2B 멀티테넌트 서비스에서는 prefix caching만으로 단가가 크게 떨어지므로, 비용 구조 가설을 세울 때 가장 먼저 검증해야 할 레버다.

---

## Paper 2 (Classic): Efficient Streaming Language Models with Attention Sinks
- **Authors:** Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis
- **Year:** 2023 (ICLR 2024)
- **arXiv:** https://arxiv.org/abs/2309.17453
- **PDF:** [./streaming-llm-xiao-2023.pdf](./streaming-llm-xiao-2023.pdf)
- **Citation Count:** ~1,200+

### 요약
학습 길이를 넘어 대화를 끝없이 이어갈 때 KV 캐시에서 무엇을 버릴 것인가를 다룬 논문이다. 최근 토큰만 남기는 윈도우 어텐션은 초반 토큰이 캐시에서 빠지는 순간 perplexity가 폭발하는데, 저자들은 그 원인이 어텐션 싱크(attention sink) 현상임을 밝혔다. 소프트맥스가 확률 합을 1로 맞춰야 하기 때문에 모델이 의미 없는 초기 토큰(특히 첫 토큰)에 잉여 어텐션을 쏟아붓고 있었고, 이 몇 개의 싱크 토큰만 캐시에 고정해 두면 윈도우 어텐션으로도 400만 토큰 이상을 안정적으로 생성할 수 있다. 추가 학습 없이 적용 가능하며 슬라이딩 윈도우 재계산 방식보다 최대 22.2배 빠르다.

### 핵심 기여
- 소프트맥스 구조에서 비롯되는 어텐션 싱크 현상을 규명하고, 윈도우 어텐션이 무너지는 이유를 "문맥 손실"이 아니라 "정규화 앵커 손실"로 재해석
- 싱크 토큰 + 슬라이딩 윈도우만으로 무한 길이 스트리밍 추론을 가능하게 하는 StreamingLLM 제안 (파인튜닝 불필요, 기존 체크포인트에 즉시 적용)
- 사전학습 시 학습 가능한 전용 싱크 토큰을 하나 추가하면 스트리밍 성능이 더 좋아진다는 것을 보여, 이후 모델 설계에 영향을 미침

### 이 논문이 중요한 이유
"컨텍스트 윈도우를 넘기면 무슨 일이 일어나는가"라는, 모든 LLM 서비스가 반드시 마주치는 질문에 대한 가장 명료한 답이다. 동시에 좋은 디버깅의 교본이기도 하다 — 성능 저하라는 증상에서 출발해 어텐션 분포를 직접 들여다보고, 원인을 아키텍처의 정규화 제약에서 찾아내고, 아주 작은 수정으로 해결한다. 어텐션 싱크는 이후 양자화의 outlier 문제, KV 캐시 압축, long-context 연구 전반에서 반복 등장하는 핵심 개념이 되었다.

### 사전 지식
- 소프트맥스 어텐션의 정규화 성질과 위치 인코딩(절대/상대, RoPE)의 차이
- KV 캐시 동작 방식과 윈도우/슬라이딩 윈도우 어텐션 (Longformer, Mistral의 SWA)
- 컨텍스트 길이 외삽(length extrapolation)이 어려운 이유에 대한 감각 (ALiBi, Transformer-XL)

### 관련 논문
- [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (Press et al., 2021)](https://arxiv.org/abs/2108.12409)
- [Longformer: The Long-Document Transformer (Beltagy et al., 2020)](https://arxiv.org/abs/2004.05150)
- [H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models (Zhang et al., 2023)](https://arxiv.org/abs/2306.14048)
- [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free (Qiu et al., 2025)](https://arxiv.org/abs/2505.06708)

### 실무 적용
장시간 운영되는 음성 에이전트, 실시간 자막·통역, 멀티턴 상담 봇처럼 세션이 끝나지 않는 서비스에서 바로 쓰인다. 현장에서는 "대화가 길어지면 품질이 떨어진다"는 CS 이슈로 먼저 나타나는데, 이 논문을 알면 원인을 캐시 정책에서 찾고 요약·절단 대신 싱크 유지 전략으로 접근할 수 있다. 더 넓게는 KV 캐시 압축·축출(eviction) 정책을 설계할 때 "무엇을 버려도 되고 무엇은 절대 버리면 안 되는가"의 기준선을 제공한다.

---

## Paper 3 (Recent): Kimi Linear: An Expressive, Efficient Attention Architecture
- **Authors:** Kimi Team (Yu Zhang, Zongyu Lin, Xingcheng Yao, et al. — 40명 이상)
- **Year:** 2025 (arXiv, 2025-10-30)
- **arXiv:** https://arxiv.org/abs/2510.26692
- **PDF:** [./kimi-linear-kimi-team-2025.pdf](./kimi-linear-kimi-team-2025.pdf)
- **Citation Count:** 공개 2개월 미만, 인용 집계 초기 단계

### 요약
선형 어텐션이 "빠르지만 품질을 양보하는 타협안"이라는 통념을 뒤집으려는 시도다. 핵심 모듈인 KDA(Kimi Delta Attention)는 Gated DeltaNet을 더 세밀한 채널 단위 게이팅으로 확장해, 고정 크기 상태(state)에 무엇을 남기고 무엇을 잊을지를 훨씬 정밀하게 제어한다. 저자들은 KDA와 MLA(Multi-Head Latent Attention)를 3:1로 섞은 하이브리드 구조로 총 48B·활성 3B 파라미터 모델을 사전학습했고, 동일 조건의 풀 어텐션(MLA) 대비 품질이 더 좋으면서 KV 캐시는 최대 75% 적고 1M 컨텍스트 디코딩 처리량은 최대 6배라고 보고한다.

### 핵심 기여
- 세밀한 게이팅을 도입한 선형 어텐션 변형 KDA를 제안하고, 전용 chunkwise 커널로 실제 하드웨어에서의 속도 이점까지 확보
- 선형 어텐션과 풀 어텐션을 섞은 하이브리드 레이어 배치(3:1)가 공정한 비교 조건에서 풀 어텐션을 능가할 수 있음을 대규모 사전학습으로 실증
- KDA 커널과 vLLM 구현, 모델 체크포인트를 오픈소스로 공개해 재현과 실무 적용 경로를 열어둠

### 이 논문이 중요한 이유
이 토픽에서 지금까지 추적해 온 질문은 줄곧 "풀 어텐션을 어떻게 더 싸게 모방할까"였다. 이 논문은 그 흐름의 현재 도착점으로, 선형 어텐션이 더 이상 품질을 희생하는 선택이 아닐 수 있다는 증거를 대규모 학습으로 제시한다. Paper 1·2가 "주어진 모델의 KV 캐시를 어떻게 잘 관리할까"를 다룬다면, 이 논문은 "KV 캐시 자체를 구조적으로 줄일 수 있을까"를 묻는다. 같은 문제를 시스템 레이어에서 풀 것인가 아키텍처 레이어에서 풀 것인가 — 엔지니어는 두 선택지를 동시에 쥐고 있어야 한다.

### 사전 지식
- 선형 어텐션의 기본 아이디어와 RNN적 재해석 (Transformers are RNNs, DeltaNet/Gated DeltaNet 계열)
- MLA(Multi-head Latent Attention)의 KV 압축 방식 (DeepSeek-V2)
- MoE 구조와 "활성 파라미터 vs 총 파라미터"의 구분, 그리고 공정한 비교(fair comparison) 설계의 어려움

### 관련 논문
- [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention (Katharopoulos et al., 2020)](https://arxiv.org/abs/2006.16236)
- [Gated Delta Networks: Improving Mamba2 with Delta Rule (Yang et al., 2024)](https://arxiv.org/abs/2412.06464)
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (DeepSeek-AI, 2024)](https://arxiv.org/abs/2405.04434)
- [MiniMax-01: Scaling Foundation Models with Lightning Attention (MiniMax, 2025)](https://arxiv.org/abs/2501.08313)

### 실무 적용
긴 문서를 통째로 넣는 RAG, 코드베이스 분석, 장시간 에이전트 루프처럼 컨텍스트가 수십만 토큰으로 가는 제품에서 비용 구조를 바꿀 수 있는 선택지다. 다만 실무에서는 바로 교체하기보다 "우리 트래픽의 컨텍스트 길이 분포에서 KV 캐시가 실제 병목인가"를 먼저 측정하고, 하이브리드 아키텍처 모델을 후보로 벤치마킹하는 순서가 안전하다. 아키텍처 교체는 평가 체계를 다시 세워야 하는 비용을 수반하므로, Paper 1의 시스템 최적화를 먼저 소진한 뒤 검토하는 것이 합리적이다.

---

## 추천 읽기 순서

1. **Paper 1 (PagedAttention)** — 먼저 읽는다. KV 캐시가 왜 서빙의 주인공인지 이해하게 되고, 이후 두 논문의 문제의식이 자연스럽게 깔린다. 메모리 낭비를 분석한 그림 하나만으로도 절반은 얻는다.
2. **Paper 2 (StreamingLLM)** — 다음으로 읽는다. 같은 KV 캐시를 "무엇을 버릴까"의 관점에서 본다. 어텐션 싱크를 발견하는 과정을 따라가며 읽는 것이 핵심이다.
3. **Paper 3 (Kimi Linear)** — 마지막이다. 앞의 두 논문이 주어진 아키텍처를 전제로 했다면, 이 논문은 아키텍처 자체를 바꾼다. 1·2를 읽은 뒤에야 "KV 캐시 75% 절감"이라는 수치의 무게가 느껴진다.

읽는 동안 들고 갈 질문: **이 문제를 시스템으로 풀 것인가, 아키텍처로 풀 것인가, 아니면 운영 정책으로 풀 것인가?**

## 핵심 테이크어웨이

- **어텐션의 비용은 추론 시점에 메모리로 청구된다.** 학습 관점의 FLOPs 계산은 서빙 비용을 설명하지 못한다. 동시 처리량은 KV 캐시 용량이 결정한다.
- **좋은 해법은 종종 다른 분야에서 온다.** PagedAttention은 새로운 수학이 아니라 운영체제 가상 메모리 아이디어의 이식이다. 문제를 제대로 정의하면 해법은 이미 존재할 때가 많다.
- **증상이 아니라 메커니즘을 봐야 한다.** 윈도우 어텐션의 붕괴는 "문맥이 사라져서"가 아니라 "소프트맥스의 앵커가 사라져서"였다. 어텐션 분포를 직접 들여다본 사람만 찾을 수 있는 답이다.
- **최적화에는 순서가 있다.** 운영 정책(캐시·축출) → 시스템(페이징·prefix caching) → 아키텍처(선형/하이브리드 어텐션). 뒤에서부터 손대면 평가와 운영 비용이 함께 커진다.
- **"공정한 비교"가 주장의 핵심이다.** Kimi Linear의 기여는 숫자 자체보다 동일 조건 비교 설계에 있다. 벤치마크를 읽을 때 조건을 먼저 보는 습관이 중요하다.

## 다음 토픽과의 연결

다음 토픽 **BERT and Pre-trained Language Models**로 넘어가면 대비가 선명해진다. 오늘 다룬 KV 캐시 문제는 전부 디코더 기반 자기회귀 생성에서 발생하는 것이고, 인코더 모델은 양방향으로 한 번에 처리하므로 KV 캐시도, 어텐션 싱크도, 무한 스트리밍 문제도 없다. 같은 어텐션 연산이 인코더냐 디코더냐라는 구조적 선택에 따라 전혀 다른 공학적 문제를 만든다는 관점을 들고 다음 논문으로 넘어가면, "왜 분류·검색에는 아직 BERT 계열을 쓰는가"라는 실무 질문에 스스로 답할 수 있게 된다.
