# Daily AI Paper Recommendations

> **Date:** 2026-12-12
> **Module:** Module 5: TTS and STT Model Development
> **Topic:** Modern Speech-to-Text Whisper and Beyond

---

## Paper 1 (Classic): w2v-BERT: Combining Contrastive Learning and Masked Language Modeling for Self-Supervised Speech Pre-Training
- **Authors:** Yu-An Chung, Yu Zhang, Wei Han, Chung-Cheng Chiu, James Qin, Ruoming Pang, Yonghui Wu
- **Year:** 2021 (ASRU 2021)
- **arXiv:** https://arxiv.org/abs/2108.06209
- **PDF:** [./w2v-bert-chung-2021.pdf](./w2v-bert-chung-2021.pdf)
- **Citation Count:** ~800+

### 요약
wav2vec 2.0의 대조 학습(contrastive)과 BERT식 마스크 예측(MLM)을 하나의 모델에서 동시에 최적화하는 자기지도 음성 사전학습 프레임워크입니다. 대조 학습 모듈이 음성을 이산 토큰으로 바꾸고, 그 토큰을 MLM 모듈의 예측 타깃으로 사용해 end-to-end로 학습합니다. LibriSpeech에서 wav2vec 2.0·HuBERT 대비 5~10% 상대 WER 감소, Google Voice Search에서는 30% 이상 개선을 보였습니다.

### 핵심 기여
- 대조 손실 + 마스크 예측 손실을 **동시에** 학습하는 end-to-end 구조 (HuBERT처럼 오프라인 클러스터링 반복이 필요 없음)
- 대조 학습이 코드북 붕괴(codebook collapse)를 막아 MLM 학습을 안정화한다는 점을 실증
- Conformer 기반 대형 모델(최대 1B)로 LibriSpeech SOTA 수준 달성, 이후 Google USM·Meta Seamless의 음성 인코더 기반이 됨

### 이 논문이 중요한 이유
Whisper가 "대규모 약지도(weak supervision)" 노선이라면, w2v-BERT는 "라벨 없는 음성으로 표현을 먼저 배우는" 자기지도 노선의 정점입니다. Google USM, Meta SeamlessM4T의 w2v-BERT 2.0 인코더가 모두 이 구조에서 출발했기 때문에, 저자원 언어·도메인 특화 ASR을 설계하는 엔지니어라면 반드시 알아야 할 설계 패턴입니다.

### 사전 지식
- wav2vec 2.0의 양자화(quantization)·대조 학습 개념
- BERT의 Masked Language Modeling
- Conformer 인코더 구조 (Self-attention + Convolution)

### 관련 논문
- [wav2vec 2.0 (Baevski et al., 2020)](https://arxiv.org/abs/2006.11477)
- [HuBERT (Hsu et al., 2021)](https://arxiv.org/abs/2106.07447)
- [Google USM (Zhang et al., 2023)](https://arxiv.org/abs/2303.01037)
- [SeamlessM4T (Seamless Communication et al., 2023)](https://arxiv.org/abs/2308.11596)

### 실무 적용
- 라벨이 적은 한국어 방언·콜센터·의료 음성에서 w2v-BERT 2.0 체크포인트(Hugging Face `facebook/w2v-bert-2.0`)를 인코더로 쓰고 CTC 헤드만 파인튜닝하는 방식이 비용 대비 효과가 높음
- AI 더빙/아바타 파이프라인에서 화자·감정·언어 식별용 범용 음성 임베딩으로 재사용 가능

---

## Paper 2 (Classic): Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition
- **Authors:** Dima Rekesh, Nithin Rao Koluguri, Samuel Kriman, Somshubra Majumdar, Vahid Noroozi, He Huang, Oleksii Hrinchuk, Krishna Puvvada, Ankur Kumar, Jagadeesh Balam, Boris Ginsburg
- **Year:** 2023 (ASRU 2023)
- **arXiv:** https://arxiv.org/abs/2305.05084
- **PDF:** [./fast-conformer-rekesh-2023.pdf](./fast-conformer-rekesh-2023.pdf)
- **Citation Count:** ~200+

### 요약
Conformer의 다운샘플링 구조를 재설계(8배 depthwise-separable conv subsampling)해 추론 속도를 약 2.8배 높이고 연산량을 2.9배 줄인 인코더입니다. 학습 후 전역 어텐션을 제한 컨텍스트 어텐션 + 글로벌 토큰으로 바꿔, 최대 수 시간 길이의 오디오를 한 번에 전사할 수 있게 했습니다.

### 핵심 기여
- 8x 서브샘플링 + 경량 컨볼루션으로 정확도 손실 없이 속도·메모리 대폭 개선
- 학습 후(post-training) Longformer식 limited-context attention 전환으로 선형 확장성 확보 → 장시간 오디오 처리
- CTC, RNN-T, AED 등 다양한 디코더와 결합 가능하며 NVIDIA NeMo로 오픈소스화

### 이 논문이 중요한 이유
Open ASR Leaderboard 상위권을 장기간 차지한 NVIDIA **Parakeet·Canary** 모델의 공통 인코더가 바로 Fast Conformer입니다. "Whisper 이후" 프로덕션 ASR이 왜 Whisper보다 빠르고 정확한 경우가 많은지 이해하려면 이 아키텍처를 알아야 합니다. 비용(RTF)과 정확도(WER)의 트레이드오프를 아키텍처 수준에서 푸는 교과서적 사례입니다.

### 사전 지식
- Conformer (Gulati et al., 2020) 구조
- CTC / RNN-Transducer 디코딩 개념
- Sparse/Local attention (Longformer)

### 관련 논문
- [Conformer (Gulati et al., 2020)](https://arxiv.org/abs/2005.08100)
- [Longformer (Beltagy et al., 2020)](https://arxiv.org/abs/2004.05150)
- [Less is More: Canary (Puvvada et al., 2024)](https://arxiv.org/abs/2406.19674)
- [Squeezeformer (Kim et al., 2022)](https://arxiv.org/abs/2206.00888)

### 실무 적용
- 회의록·강의·팟캐스트처럼 1시간 이상 오디오를 청크 분할 없이 처리 → 경계 오류·타임스탬프 어긋남 감소
- GPU당 처리량이 높아 대량 배치 전사(콘텐츠 자막 생성, 더빙 전처리) 단가 절감
- 스트리밍 버전(cache-aware)으로 실시간 음성 에이전트의 STT 레이어에 활용

---

## Paper 3 (Recent): FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration
- **Authors:** Kai-Tuo Xu, Feng-Long Xie, Xu Tang, Yao Hu
- **Year:** 2025
- **arXiv:** https://arxiv.org/abs/2501.14350
- **PDF:** [./fireredasr-xu-2025.pdf](./fireredasr-xu-2025.pdf)
- **Citation Count:** ~50+ (GitHub 1k+ stars)

### 요약
샤오홍슈(Xiaohongshu)가 공개한 산업용 ASR 모델 패밀리로, AED 구조의 FireRedASR-AED(1.1B)와 Encoder-Adapter-LLM 구조의 FireRedASR-LLM(8.3B) 두 가지를 제공합니다. 공개 중국어 벤치마크에서 평균 CER 3.05%(LLM)/3.18%(AED)로 당시 SOTA를 넘었고, 방언·영어·노래 가사 인식에서도 강한 성능을 보였습니다. Apache-2.0으로 모델과 추론 코드를 공개했습니다.

### 핵심 기여
- 동일 인코더 기반으로 "전통 AED"와 "LLM 결합형" 두 노선을 나란히 비교·공개 → 설계 선택의 실증 자료
- Encoder–Adapter–LLM 구조에서 인코더 사전학습 + LoRA 기반 LLM 적응의 실전 레시피 제시
- 노래 가사·방언 등 Whisper가 약한 롱테일 도메인에서의 성능 개선 사례

### 이 논문이 중요한 이유
2025년 ASR의 가장 큰 흐름은 "음성 인코더 + LLM 디코더" 결합(Seed-ASR, Qwen-Audio, Voxtral 등)입니다. FireRedASR는 이 구조를 **완전 오픈소스**로, 그리고 경량 AED와의 비용·정확도 비교까지 함께 공개해 "언제 LLM-ASR을 써야 하는가"라는 실무 질문에 데이터로 답합니다.

### 사전 지식
- Attention-based Encoder-Decoder (LAS) 구조
- LLM 파인튜닝(LoRA), 모달리티 어댑터(projector) 개념
- CER/WER 평가 지표

### 관련 논문
- [Seed-ASR (Bai et al., 2024)](https://arxiv.org/abs/2407.04675)
- [Qwen2-Audio Technical Report (Chu et al., 2024)](https://arxiv.org/abs/2407.10759)
- [FunAudioLLM / SenseVoice (An et al., 2024)](https://arxiv.org/abs/2407.04051)
- [FireRedASR2S (FireRed Team, 2026)](https://arxiv.org/abs/2603.10420)

### 실무 적용
- 지연시간·비용이 중요한 실시간 서비스는 AED, 문맥 이해·고유명사·롱테일 정확도가 중요한 오프라인 전사는 LLM 변형을 쓰는 **티어드(tiered) STT 아키텍처** 설계에 참고
- 한국어 서비스라도 "인코더 사전학습 → 어댑터 → LLM LoRA" 레시피를 그대로 이식해 도메인 용어(제품명·인명) 인식률 개선 가능

---

## 추천 읽기 순서
1. **w2v-BERT** — 라벨 없이 음성 표현을 배우는 자기지도 인코더의 원리를 먼저 이해
2. **Fast Conformer** — 그 인코더를 프로덕션 속도·길이로 확장하는 아키텍처 엔지니어링
3. **FireRedASR** — 강한 인코더에 LLM을 붙였을 때 무엇이 좋아지고 비용은 얼마나 드는지 확인

## 핵심 테이크어웨이
- **질문 1: Whisper 이후 ASR의 경쟁 축은 무엇인가?** → (1) 인코더 표현력(자기지도 사전학습), (2) 추론 효율(Fast Conformer), (3) LLM 결합을 통한 문맥 이해, 세 축으로 나뉩니다.
- **질문 2: 우리 서비스에 LLM-ASR이 꼭 필요한가?** → FireRedASR 결과처럼 AED와 LLM 변형의 CER 차이는 작을 수 있습니다. 차이가 비용(8.3B vs 1.1B)을 정당화하는지 도메인 데이터로 먼저 검증하세요.
- **질문 3: 라벨 데이터가 부족하면?** → w2v-BERT 계열 사전학습 인코더 + 소량 파인튜닝이 가장 현실적인 출발점입니다.

## 다음 토픽과의 연결
다음 토픽은 **Neural Text-to-Speech**입니다. 오늘 본 "음성 → 이산 토큰/표현 → 언어 모델" 구조는 방향만 뒤집으면 codec 기반 TTS(텍스트 → LLM → 음성 토큰 → 파형)가 됩니다. STT 인코더의 토큰화 개념을 기억해 두면 CosyVoice·F5-TTS 같은 최신 TTS 구조가 훨씬 쉽게 읽힙니다.
