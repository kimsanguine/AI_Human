# Daily AI Paper Recommendations

> **Date:** 2026-12-11
> **Module:** Module 4: NLP and Speech Data
> **Topic:** Speech Recognition Fundamentals

> 이번 사이클에서는 기존에 다룬 CTC/LAS/RNN-T/Conformer/Jasper 등과 겹치지 않도록, **"작고 빠른 CNN 기반 ASR 인코더"의 계보(QuartzNet → ContextNet)**와 **"ASR 모델을 어떻게 공정하게 비교할 것인가(Open ASR Leaderboard)"**라는 질문을 중심으로 골랐습니다.

---

## Paper 1 (Classic): QuartzNet: Deep Automatic Speech Recognition with 1D Time-Channel Separable Convolutions
- **Authors:** Samuel Kriman, Stanislav Beliaev, Boris Ginsburg, Jocelyn Huang, Oleksii Kuchaiev, Vitaly Lavrukhin, Ryan Leary, Jason Li, Yang Zhang
- **Year:** 2019 (ICASSP 2020)
- **arXiv:** https://arxiv.org/abs/1910.10261
- **PDF:** [./quartznet-kriman-2019.pdf](./quartznet-kriman-2019.pdf)
- **Citation Count:** ~900+

### 요약
QuartzNet은 Jasper 계열의 CNN + CTC 음향 모델에서 일반 1D 합성곱을 **1D time-channel separable convolution**(시간축 depthwise + 채널축 pointwise)으로 바꾼 모델입니다. 그 결과 파라미터 수를 2천만 개 미만으로 줄이면서도 LibriSpeech와 WSJ에서 당시 SOTA에 근접한 WER을 달성했습니다. 사전학습 모델을 NVIDIA NeMo로 공개해, 작은 모델을 새 도메인에 파인튜닝하는 실무 흐름을 대중화했습니다.

### 핵심 기여
- 합성곱의 시간 방향과 채널 방향 연산을 완전히 분리해 파라미터를 `k×c² → k×c + c²` 수준으로 줄임
- 100M+ 파라미터가 일반적이던 E2E ASR에서 **19M 파라미터로 near-SOTA** 성능을 입증
- 사전학습 → 소량 데이터 파인튜닝이 효과적임을 보이고 NeMo로 코드/체크포인트 공개

### 이 논문이 중요한 이유
"정확도 vs. 모델 크기·지연시간"의 트레이드오프는 음성 제품에서 가장 먼저 부딪히는 문제입니다. QuartzNet은 MobileNet식 경량화 아이디어를 음성에 그대로 이식해, 온디바이스·저비용 ASR이 가능하다는 것을 보여준 기준점입니다. 오늘날 NVIDIA Parakeet/Canary 계열의 FastConformer도 이 계보 위에 있습니다.

### 사전 지식
- CTC 손실과 greedy/beam 디코딩 (CTC 논문, Graves 2006)
- Depthwise separable convolution 개념 (MobileNet, Xception)
- Mel-spectrogram 특징 추출, WER 지표

### 관련 논문
- [Jasper: An End-to-End Convolutional Neural Acoustic Model (Li et al., 2019)](https://arxiv.org/abs/1904.03288)
- [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications (Howard et al., 2017)](https://arxiv.org/abs/1704.04861)
- [Fast Conformer with Linearly Scalable Attention (Rekesh et al., 2023)](https://arxiv.org/abs/2305.05084)

### 실무 적용
콜센터 녹취, 키오스크, 차량용 음성 명령처럼 GPU 예산이 적거나 엣지에서 돌려야 하는 서비스에서 "작은 CTC 모델 + 도메인 파인튜닝"은 여전히 유효한 출발점입니다. AI 더빙 파이프라인에서도 대량 오프라인 전사를 싸게 돌리는 1차 ASR로 CTC 계열 경량 모델을 쓰고, 어려운 구간만 큰 모델로 재처리하는 계층형 구조를 설계할 수 있습니다.

---

## Paper 2 (Classic): ContextNet: Improving Convolutional Neural Networks for Automatic Speech Recognition with Global Context
- **Authors:** Wei Han, Zhengdong Zhang, Yu Zhang, Jiahui Yu, Chung-Cheng Chiu, James Qin, Anmol Gulati, Ruoming Pang, Yonghui Wu
- **Year:** 2020 (Interspeech 2020)
- **arXiv:** https://arxiv.org/abs/2005.03191
- **PDF:** [./contextnet-han-2020.pdf](./contextnet-han-2020.pdf)
- **Citation Count:** ~500+

### 요약
CNN 인코더의 약점은 수용 영역(receptive field)이 국소적이어서 발화 전체 맥락을 보기 어렵다는 점입니다. ContextNet은 QuartzNet식 depthwise separable 1D conv에 **Squeeze-and-Excitation(SE) 모듈**을 넣어 전역 맥락을 주입하고, RNN-Transducer 디코더와 결합했습니다. 또한 채널 폭을 조절하는 progressive downsampling·width scaling으로 정확도와 연산량을 함께 조절할 수 있게 했고, LibriSpeech test-clean/test-other 1.9%/4.1% WER을 달성했습니다.

### 핵심 기여
- SE 모듈로 CNN 인코더에 **전역 맥락(global context)** 을 저비용으로 주입
- 8배 progressive downsampling으로 연산량 절감 + width multiplier로 모델 크기 스케일링
- CNN 인코더 + RNN-T 조합이 당시 Transformer/LSTM 기반 모델과 대등하거나 우수함을 입증

### 이 논문이 중요한 이유
"CNN은 국소, Attention은 전역"이라는 구분을 놓고, 둘의 장점을 어떻게 섞을지에 대한 직접적인 전 단계 연구입니다. 같은 Google 팀이 몇 달 뒤 Conformer를 발표했는데, ContextNet을 읽으면 Conformer가 왜 "Convolution + Self-Attention" 구조가 되었는지 설계 동기가 선명해집니다.

### 사전 지식
- RNN-Transducer(RNN-T) 구조 (Graves 2012)
- Squeeze-and-Excitation Networks의 채널 어텐션 개념
- QuartzNet(Paper 1)의 separable convolution

### 관련 논문
- [Squeeze-and-Excitation Networks (Hu et al., 2017)](https://arxiv.org/abs/1709.01507)
- [Conformer: Convolution-augmented Transformer for Speech Recognition (Gulati et al., 2020)](https://arxiv.org/abs/2005.08100)
- [Sequence Transduction with Recurrent Neural Networks (Graves, 2012)](https://arxiv.org/abs/1211.3711)

### 실무 적용
스트리밍 음성 인식(실시간 자막, 음성 비서)에서는 RNN-T 디코더와 다운샘플링된 인코더 조합이 지연시간을 크게 줄여줍니다. 제품 관점에서는 width multiplier처럼 "하나의 아키텍처로 S/M/L 모델 라인업을 만드는 방법"이 핵심이며, 요금제·디바이스별로 다른 모델을 배포하는 SaaS 전략과 그대로 연결됩니다.

---

## Paper 3 (Recent): Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation
- **Authors:** Vaibhav Srivastav, Steven Zheng, Eric Bezzam, Eustache Le Bihan, Adel Moumen, Sanchit Gandhi
- **Year:** 2025
- **arXiv:** https://arxiv.org/abs/2510.06961
- **PDF:** [./open-asr-leaderboard-srivastav-2025.pdf](./open-asr-leaderboard-srivastav-2025.pdf)
- **Citation Count:** 신규 논문 (Hugging Face 리더보드는 업계 표준 참조점으로 널리 사용)

### 요약
Hugging Face 팀이 운영하는 Open ASR Leaderboard의 평가 방법론을 정리한 논문입니다. 오픈소스·상용 ASR 시스템 60~86개를 여러 데이터셋에서 **동일한 텍스트 정규화와 동일한 측정 방식(WER + RTFx 처리속도)** 으로 비교하며, 영어 단문·장문(30초 초과) 트랙과 다국어(독·불·이·스·포) 트랙을 제공합니다. 주요 발견은 Conformer 인코더 + LLM 디코더 조합이 영어 평균 WER이 가장 낮지만 느리고, CTC/TDT 디코더는 처리속도(RTFx)가 훨씬 높아 장문·오프라인 작업에 유리하다는 점입니다.

### 핵심 기여
- 텍스트 정규화·데이터 로더·추론 스크립트를 공개해 **재현 가능한 ASR 비교 기준**을 제시
- 정확도(WER)와 효율(RTFx)을 함께 보고해 **속도-정확도 파레토 프런티어**를 가시화
- 장문(long-form) 트랙을 분리해 청킹(chunking) 방식이 품질에 미치는 영향을 드러냄

### 이 논문이 중요한 이유
논문마다 정규화 규칙과 테스트셋이 달라 WER 숫자를 그대로 비교하면 틀린 결론을 내리기 쉽습니다. 이 논문은 "모델 선택은 평가 설계에서 시작된다"는 점을 보여주며, Paper 1·2에서 본 CTC vs. Transducer vs. Attention 디코더의 트레이드오프가 2025년 현재 어떤 모습인지 데이터로 확인시켜 줍니다.

### 사전 지식
- WER 계산 방식(삽입/삭제/치환)과 텍스트 정규화의 영향
- RTF/RTFx(실시간 대비 처리 속도) 개념
- CTC, RNN-T/TDT, Attention Encoder-Decoder 디코더 방식의 차이

### 관련 논문
- [Robust Speech Recognition via Large-Scale Weak Supervision / Whisper (Radford et al., 2022)](https://arxiv.org/abs/2212.04356)
- [ESB: A Benchmark For Multi-Domain End-to-End Speech Recognition (Gandhi et al., 2022)](https://arxiv.org/abs/2210.13352)
- [Efficient Sequence Transduction by Jointly Predicting Tokens and Durations / TDT (Xu et al., 2023)](https://arxiv.org/abs/2304.06795)

### 실무 적용
ASR 벤더나 오픈 모델을 고를 때, 리더보드 수치를 출발점으로 삼되 **자사 도메인 데이터 + 동일 정규화 규칙**으로 내부 평가셋을 만들어 재측정하는 것이 정석입니다. 특히 비용 모델(GPU 시간당 처리량)을 RTFx로 환산하면 "WER 0.5%p 개선이 처리비용 3배를 정당화하는가?" 같은 제품 의사결정을 정량적으로 내릴 수 있습니다.

---

## 추천 읽기 순서
1. **QuartzNet** — 가장 짧고(5쪽) 구조가 단순해 CTC 기반 CNN 인코더의 기본기를 잡기 좋습니다.
2. **ContextNet** — QuartzNet의 한계(국소 맥락)를 SE 모듈과 RNN-T로 어떻게 보완했는지 비교하며 읽습니다.
3. **Open ASR Leaderboard** — 앞의 두 논문에서 다룬 설계 선택(CTC vs. Transducer, 크기 vs. 정확도)이 현재 모델 생태계에서 어떤 결과로 나타나는지 확인합니다.

## 핵심 테이크어웨이
- **질문 1: ASR 모델을 작게 만들면 무엇을 잃는가?** → QuartzNet은 separable conv로 파라미터를 5배 이상 줄여도 정확도 손실이 작다는 것을 보였습니다. 크기 자체보다 "연산을 어디에 쓰는가"가 중요합니다.
- **질문 2: CNN에 전역 맥락이 필요한가?** → ContextNet은 필요하다고 답하고, 저렴한 방법(SE)을 제시했습니다. 이 질문의 다음 답이 Conformer의 self-attention입니다.
- **질문 3: 어떤 모델이 "가장 좋은가"?** → Open ASR Leaderboard는 정답이 하나가 아니라 **WER-속도 파레토 위의 선택**임을 보여줍니다. 실시간·장문·다국어 등 사용 맥락에 따라 최적 모델이 달라집니다.
- **가설 제안:** 자사 서비스의 음성 데이터에서 "어려운 구간"의 비율이 낮다면, 경량 CTC/TDT 모델 + 선택적 대형 모델 재처리 구조가 단일 대형 모델보다 비용 대비 품질이 높을 것입니다 — 내부 평가셋으로 검증해 볼 만합니다.

## 다음 토픽과의 연결
다음 모듈(Module 5: TTS and STT Model Development)에서는 **Whisper와 wav2vec 2.0**으로 넘어갑니다. 오늘 본 모델들이 "라벨링된 데이터로 학습한 전용 아키텍처"였다면, 다음 토픽은 **대규모 약지도·자기지도 학습으로 범용 음성 표현을 얻는 방식**입니다. Open ASR Leaderboard의 Whisper 계열 결과를 미리 살펴두면, 대규모 사전학습이 정확도와 속도에 어떤 대가를 치르는지 비교하며 읽을 수 있습니다.
