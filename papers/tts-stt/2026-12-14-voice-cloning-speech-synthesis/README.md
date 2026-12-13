# Daily AI Paper Recommendations

> **Date:** 2026-12-14
> **Module:** Module 5: TTS and STT Model Development
> **Topic:** Voice Cloning and Speech Synthesis

---

## Paper 1 (Classic): Speak, Read and Prompt: High-Fidelity Text-to-Speech with Minimal Supervision (SPEAR-TTS)
- **Authors:** Eugene Kharitonov, Damien Vincent, Zalán Borsos, Raphaël Marinier, Sertan Girgin, Olivier Pietquin, Matt Sharifi, Marco Tagliasacchi, Neil Zeghidour
- **Year:** 2023 (TACL 2023)
- **arXiv:** https://arxiv.org/abs/2302.03540
- **PDF:** [./spear-tts-kharitonov-2023.pdf](./spear-tts-kharitonov-2023.pdf)
- **Citation Count:** ~300+

### 요약
TTS를 "읽기(text → semantic token)"와 "말하기(semantic token → acoustic token)" 두 단계의 시퀀스-투-시퀀스 문제로 분해한 Google의 다중 화자 TTS입니다. 말하기 단계는 텍스트 없이 오디오만으로 학습할 수 있어, 단 15분 분량의 병렬(text-audio) 데이터만으로도 고품질 합성이 가능합니다. 3초짜리 프롬프트 음성만으로 화자 라벨 없이 새로운 목소리를 재현합니다.

### 핵심 기여
- AudioLM의 semantic/acoustic 토큰 계층 구조에 텍스트 조건을 결합해, 지도 데이터 요구량을 극단적으로 줄임
- Back-translation과 BART 스타일 사전학습을 통해 "읽기" 단계를 소량 데이터로 학습
- 명시적 speaker embedding 없이 오디오 프롬프팅만으로 zero-shot 음성 복제 구현 (LibriSpeech test-clean CER 1.92%)

### 이 논문이 중요한 이유
VALL-E와 같은 시기에 나온 "토큰 기반 LM으로 TTS를 푼다"는 패러다임의 대표 논문입니다. 특히 "라벨링된 데이터가 부족한 언어/도메인에서 어떻게 음성 복제를 할 것인가"라는 실무적 질문에 대한 구조적 해답(semantic token을 중간 표현으로 사용)을 제시합니다. 이후 CosyVoice, Seed-TTS 등의 2단계 구조로 이어지는 설계 사상의 원형입니다.

### 사전 지식
- AudioLM의 semantic token(w2v-BERT) / acoustic token(SoundStream) 개념
- Transformer 기반 seq2seq와 autoregressive decoding
- Back-translation(기계번역의 데이터 증강 기법)

### 관련 논문
- [AudioLM: a Language Modeling Approach to Audio Generation (Borsos et al., 2022)](https://arxiv.org/abs/2209.03143)
- [SoundStream: An End-to-End Neural Audio Codec (Zeghidour et al., 2021)](https://arxiv.org/abs/2107.03312)
- [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers / VALL-E (Wang et al., 2023)](https://arxiv.org/abs/2301.02111)

### 실무 적용
한국어 외 저자원 언어(동남아, 중동 등)로 AI 더빙을 확장할 때, 대량의 오디오만 확보하고 전사 데이터는 소량으로 시작하는 전략의 근거가 됩니다. "semantic token 레이어를 고정하고 acoustic 레이어만 도메인별로 학습"하는 식의 모듈형 파이프라인 설계에도 직접 응용됩니다.

---

## Paper 2 (Classic): FreeVC: Towards High-Quality Text-Free One-Shot Voice Conversion
- **Authors:** Jingyi Li, Weiping Tu, Li Xiao
- **Year:** 2022 (ICASSP 2023)
- **arXiv:** https://arxiv.org/abs/2210.15418
- **PDF:** [./freevc-li-2022.pdf](./freevc-li-2022.pdf)
- **Citation Count:** ~150+

### 요약
텍스트 전사 없이 학습하는 one-shot 음성 변환(Voice Conversion) 모델입니다. VITS의 end-to-end 구조를 채택해 파형을 직접 복원하고, WavLM 특징에 information bottleneck을 걸어 "내용(content)"과 "화자(speaker)"를 분리합니다. Spectrogram-resize 데이터 증강으로 화자 정보가 섞이지 않은 깨끗한 content 표현을 얻습니다.

### 핵심 기여
- 자기지도 음성 표현(WavLM) + bottleneck으로 텍스트 라벨 없이 content/speaker disentanglement 달성
- Spectrogram-resize(SR) 증강: 화자 음색을 인위적으로 왜곡해 content 인코더가 화자 정보를 버리도록 유도
- VITS 기반 단일 단계 구조로 보코더 분리 학습 없이 고품질 파형 생성, 텍스트 주석 데이터로 학습한 기존 VC 모델 대비 우수한 성능

### 이 논문이 중요한 이유
"Voice cloning"은 TTS(텍스트 → 목소리)만이 아니라 VC(목소리 → 다른 목소리) 경로로도 구현됩니다. FreeVC는 오픈소스 커뮤니티에서 가장 널리 쓰인 VC 베이스라인 중 하나로, 이후 RVC, OpenVoice의 tone color converter 등 실무 도구의 설계 감각을 이해하는 데 필수적입니다. Disentanglement라는 음성 AI의 핵심 문제를 가장 간결하게 보여줍니다.

### 사전 지식
- VITS(Conditional VAE + Normalizing Flow + GAN) 구조
- WavLM/HuBERT 등 자기지도 음성 표현
- Information bottleneck과 disentangled representation 개념

### 관련 논문
- [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech / VITS (Kim et al., 2021)](https://arxiv.org/abs/2106.06103)
- [WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing (Chen et al., 2021)](https://arxiv.org/abs/2110.13900)
- [AutoVC: Zero-Shot Voice Style Transfer with Only Autoencoder Loss (Qian et al., 2019)](https://arxiv.org/abs/1905.05879)
- [Voice Conversion With Just Nearest Neighbors / kNN-VC (Baas et al., 2023)](https://arxiv.org/abs/2305.18975)

### 실무 적용
AI 더빙에서 "원 배우의 감정·억양(prosody)은 유지하고 음색만 바꾸는" speech-to-speech 파이프라인의 핵심 모듈입니다. 번역 TTS 결과물에 원 화자 음색을 입히는 후처리, 버추얼 아바타의 캐릭터 보이스 생성, 실시간 음성 변조 서비스 등에 쓰입니다. 동시에 딥페이크 음성 악용 위험이 큰 기술이므로 동의 기반 화자 등록·워터마킹 설계를 함께 고려해야 합니다.

---

## Paper 3 (Recent): Fish-Speech: Leveraging Large Language Models for Advanced Multilingual Text-to-Speech Synthesis
- **Authors:** Shijia Liao, Yuxuan Wang, Tianyu Li, Yifan Cheng, Ruoyi Zhang, Rongzhi Zhou, Yijin Xing
- **Year:** 2024
- **arXiv:** https://arxiv.org/abs/2411.01156
- **PDF:** [./fish-speech-liao-2024.pdf](./fish-speech-liao-2024.pdf)
- **Citation Count:** ~50+ (오픈소스 GitHub 스타 수 기준으로는 매우 높은 채택도)

### 요약
LLM을 TTS의 언어 특징 추출기로 사용해 전통적인 G2P(grapheme-to-phoneme) 변환을 제거한 다국어 zero-shot TTS 프레임워크입니다. "느린 AR(의미) + 빠른 AR(코드북)"으로 구성된 직렬 Dual-AR 구조로 GFSQ 기반 음성 코덱 토큰을 생성하며, 약 72만 시간의 다국어 데이터로 학습했습니다. 짧은 참조 음성만으로 음성 복제가 가능하고 코드와 가중치가 공개되어 있습니다.

### 핵심 기여
- G2P 없는 LLM 기반 텍스트 처리로 다국어·다음자(polyphonic) 문제를 단순화
- Serial fast-slow Dual-AR 아키텍처로 다중 코드북 생성의 안정성과 속도 개선
- Firefly-GAN 보코더와 GFSQ(Grouped Finite Scalar Vector Quantization)로 코드북 활용률을 높이고 실시간 추론 지원

### 이 논문이 중요한 이유
2024~2025년 음성 복제 분야의 흐름은 "LLM 백본 + 코덱 토큰 + 오픈 가중치"로 수렴하고 있으며, Fish-Speech는 이 흐름을 실제 프로덕션 수준으로 오픈소스화한 대표 사례입니다. 다국어 서비스에서 언어별 G2P를 관리하는 운영 부담을 제거한다는 점은 엔지니어링 관점에서 큰 의미가 있습니다.

### 사전 지식
- 신경 오디오 코덱(EnCodec, SoundStream)과 RVQ/FSQ 양자화
- Decoder-only LLM과 autoregressive 토큰 생성
- VALL-E 계열 코덱 언어모델 TTS의 기본 구조

### 관련 논문
- [CosyVoice 2: Scalable Streaming Speech Synthesis with Large Language Models (Du et al., 2024)](https://arxiv.org/abs/2412.10117)
- [Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis (Ye et al., 2025)](https://arxiv.org/abs/2502.04128)
- [Finite Scalar Quantization: VQ-VAE Made Simple (Mentzer et al., 2023)](https://arxiv.org/abs/2309.15505)

### 실무 적용
다국어 AI 더빙·아바타 서비스의 셀프호스팅 TTS 엔진 후보로 바로 검토할 수 있습니다. 외부 API 의존 없이 원가를 통제하고, 고객사 음성 데이터를 내부에서 처리해야 하는 B2B 환경(보안 요구)에 적합합니다. 도입 시에는 라이선스(가중치 사용 조건), 한국어 품질, 스트리밍 지연시간을 PoC로 먼저 검증하는 것이 좋습니다.

---

## 추천 읽기 순서
1. **FreeVC** — 가장 짧고 구조가 명확합니다. "음성 = content + speaker"라는 disentanglement 관점을 먼저 잡습니다.
2. **SPEAR-TTS** — 토큰 계층(semantic/acoustic)과 "읽기/말하기" 분리를 통해 LM 기반 음성 복제의 설계 원리를 이해합니다.
3. **Fish-Speech** — 위 두 개념이 2024년 프로덕션 오픈소스에서 LLM 백본과 어떻게 결합되는지 확인합니다.

## 핵심 테이크어웨이
- **Q. 음성 복제의 본질은?** → 음성에서 "무엇을 말하는가(content)"와 "누가 말하는가(speaker)"를 분리하고 재조합하는 문제입니다. FreeVC는 bottleneck으로, SPEAR-TTS는 토큰 계층으로, Fish-Speech는 LLM+코덱으로 이 문제를 풉니다.
- **Q. 데이터가 부족하면?** → SPEAR-TTS처럼 텍스트가 필요 없는 단계를 최대한 분리해 오디오-only 데이터를 활용하는 것이 핵심 전략입니다.
- **Q. 2024년 이후 트렌드는?** → G2P·화자 임베딩 같은 수작업 모듈이 사라지고, LLM 백본 + 코덱 토큰 + 프롬프트 기반 zero-shot으로 단순화되고 있습니다.
- **Q. 제품 관점 리스크는?** → 음성 복제 품질이 사람 수준에 근접할수록 동의(consent), 워터마킹, 사칭 방지 설계가 기능만큼 중요한 요구사항이 됩니다.

## 다음 토픽과의 연결
다음 주제는 **Module 6: GPT Architecture and Scaling Laws**입니다. Fish-Speech·SPEAR-TTS에서 본 것처럼 최신 음성 합성은 결국 "토큰을 예측하는 언어모델" 위에서 동작합니다. 다음 단계에서는 그 백본인 GPT 아키텍처와, 모델·데이터 규모를 키울 때 성능이 어떻게 변하는지(Scaling Laws)를 살펴보며 Llasa 같은 음성 LLM 스케일링 논의의 기반을 다집니다.
