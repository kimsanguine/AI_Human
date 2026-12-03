# Daily AI Paper Recommendations (Alternate Run)

> **Note:** 이 파일은 같은 날(2026-12-04) 중복 실행된 추천 런의 결과입니다. 정식 README는 [./README.md](./README.md)이며(ResNet-v2 / ResNeXt + SAM 3), 이 런은 다른 고전 논문 2편(ZFNet / MAE)을 다룹니다. SAM 3 PDF는 정식 README의 파일을 공유합니다.

> **Date:** 2026-12-04
> **Module:** Module 3: Machine Learning and Deep Learning
> **Topic:** CNN Architectures and Computer Vision

---

## Paper 1 (Classic): Visualizing and Understanding Convolutional Networks
- **Authors:** Matthew D. Zeiler, Rob Fergus
- **Year:** 2013 (ECCV 2014)
- **arXiv:** https://arxiv.org/abs/1311.2901
- **PDF:** [./visualizing-understanding-convnets-zeiler-2013.pdf](./visualizing-understanding-convnets-zeiler-2013.pdf)
- **Citation Count:** ~25,000+

### 요약
CNN이 왜 잘 작동하는지를 "블랙박스"로 남겨두지 않고, Deconvolutional Network를 이용해 중간 레이어의 활성값을 입력 픽셀 공간으로 되돌려 시각화한 논문이다. 저자들은 이 시각화를 진단 도구로 삼아 AlexNet의 첫 레이어 필터가 지나치게 크고(11x11, stride 4) 죽은 필터와 에일리어싱이 많다는 것을 발견했고, 이를 7x7/stride 2로 수정해 ImageNet 성능을 끌어올렸다(ZFNet). 즉 "시각화 → 구조적 결함 발견 → 아키텍처 수정"이라는 경험적 설계 루프를 처음으로 보여준 작업이다.

### 핵심 기여
- Deconvnet(unpooling + rectify + transposed filtering)을 이용한 레이어별 특징 시각화 기법 제안
- 시각화 기반 진단으로 AlexNet의 하이퍼파라미터 결함을 찾아내고 개선한 ZFNet 아키텍처 제시
- Occlusion sensitivity 실험으로 모델이 "실제로 객체를 보고 있는지"를 검증 (레이블 유출/배경 편향 진단)
- Ablation을 통해 깊이가 성능에 기여하는 방식과, ImageNet 사전학습 특징이 Caltech/PASCAL로 전이된다는 것을 실증

### 이 논문이 중요한 이유
AI 엔지니어의 일은 모델을 "돌리는 것"이 아니라 왜 틀리는지를 설명하고 고치는 것이다. 이 논문은 성능 숫자 하나에 의존하지 않고 모델 내부를 들여다보는 디버깅 문화를 만든 출발점이다. 오늘날 Grad-CAM, feature attribution, 어텐션 맵 시각화, 그리고 "모델이 배경 단서로 치팅하는지" 확인하는 모든 실무 관행이 여기서 파생된다. 또한 전이학습이 왜 가능한지(하위 레이어는 범용 에지/텍스처, 상위 레이어는 과제 특화)를 시각적으로 납득시킨 첫 논문이기도 하다.

### 사전 지식
- Convolution, pooling, stride, ReLU의 동작과 feature map 개념
- AlexNet 구조와 ImageNet(ILSVRC) 벤치마크의 기본 설정
- Transposed convolution(= deconvolution)과 unpooling의 직관
- 전이학습(feature extraction vs fine-tuning)의 기본 구분

### 관련 논문
- [ImageNet Classification with Deep Convolutional Neural Networks (Krizhevsky et al., 2012)](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks)
- [Striving for Simplicity: The All Convolutional Net (Springenberg et al., 2014)](https://arxiv.org/abs/1412.6806)
- [Grad-CAM: Visual Explanations from Deep Networks (Selvaraju et al., 2016)](https://arxiv.org/abs/1610.02391)
- [Understanding Deep Image Representations by Inverting Them (Mahendran & Vedaldi, 2014)](https://arxiv.org/abs/1412.0035)

### 실무 적용
비전 모델을 제품에 올릴 때 가장 흔한 사고는 "테스트 정확도는 높은데 현장에서 무너지는" 경우인데, 원인은 대개 데이터 편향이다. Occlusion/attribution 맵을 돌려보면 모델이 제품이 아니라 촬영 배경, 워터마크, 조명 패턴을 보고 분류하고 있다는 사실이 드러난다. 실무에서는 (1) 학습 직후 레이어별 필터 시각화로 죽은 채널/에일리어싱 점검, (2) 오분류 샘플에 대한 attribution 리뷰를 QA 체크리스트에 넣는 방식으로 활용한다. 모델 카드나 고객 설명 자료에 "왜 이렇게 판단했는지"를 붙일 때도 이 계열 기법이 그대로 쓰인다.

---

## Paper 2 (Classic): Masked Autoencoders Are Scalable Vision Learners
- **Authors:** Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick
- **Year:** 2021 (CVPR 2022)
- **arXiv:** https://arxiv.org/abs/2111.06377
- **PDF:** [./masked-autoencoders-he-2021.pdf](./masked-autoencoders-he-2021.pdf)
- **Citation Count:** ~13,000+

### 요약
이미지 패치의 75%를 가리고 남은 25%만으로 원본 픽셀을 복원하도록 학습하는, 아주 단순한 자기지도학습(self-supervised) 레시피를 제안한다. 핵심은 비대칭 구조다. 무거운 ViT 인코더는 보이는 패치만 처리하고, 가벼운 디코더가 마스크 토큰과 함께 복원을 담당한다. 그 결과 사전학습 연산량이 3배 이상 줄면서도 ViT-Huge가 ImageNet-1K만으로 87.8%라는 당시 최고 성능에 도달했고, 라벨 없이도 대규모 비전 모델을 안정적으로 키울 수 있음을 보였다.

### 핵심 기여
- 높은 마스킹 비율(75%)이 언어와 달리 비전에서 필수적이라는 통찰 — 이미지의 공간적 중복성 때문에 낮은 비율은 보간 문제로 전락
- 인코더-디코더 비대칭 설계로 사전학습 속도와 메모리를 획기적으로 절감
- 라벨 없는 ImageNet-1K 사전학습만으로 지도학습 사전학습을 능가하는 전이 성능(검출/분할/분류) 달성
- 모델을 키울수록 성능이 포화되지 않는 확장성(scaling behavior)을 비전 영역에서 실증

### 이 논문이 중요한 이유
현재 쓰이는 비전 파운데이션 모델의 사전학습 레시피는 대부분 MAE 계열의 masked image modeling에서 갈라져 나왔다. AI 엔지니어 입장에서 더 중요한 함의는 경제성이다. 라벨링 예산이 모델 품질의 상한을 결정하던 구조를 깨고, "라벨 없는 자사 데이터로 도메인 특화 인코더를 만든 뒤 소량 라벨로 파인튜닝한다"는 현실적인 전략을 열었다. 또한 BERT의 마스킹 아이디어가 비전으로 옮겨올 때 무엇을 바꿔야 하는지(마스킹 비율, 디코더 역할)를 명확히 보여주는 모달리티 간 전이 사례다.

### 사전 지식
- Vision Transformer(ViT)의 패치 임베딩과 포지션 임베딩 구조
- BERT의 Masked Language Modeling과 자기지도학습의 기본 개념
- Autoencoder, 재구성 손실(MSE), normalized pixel target의 의미
- Linear probing vs fine-tuning 평가 프로토콜의 차이

### 관련 논문
- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Dosovitskiy et al., 2020)](https://arxiv.org/abs/2010.11929)
- [BEiT: BERT Pre-Training of Image Transformers (Bao et al., 2021)](https://arxiv.org/abs/2106.08254)
- [Emerging Properties in Self-Supervised Vision Transformers / DINO (Caron et al., 2021)](https://arxiv.org/abs/2104.14294)
- [SimMIM: A Simple Framework for Masked Image Modeling (Xie et al., 2021)](https://arxiv.org/abs/2111.09886)

### 실무 적용
제조 결함 검사, 의료 영상, 위성/드론 영상처럼 이미지는 넘치지만 라벨은 비싼 도메인에서 MAE 사전학습은 표준 전처리 단계가 되었다. 실무 패턴은 라벨 없는 자사 이미지 수십만~수백만 장으로 ViT 인코더를 MAE 사전학습한 뒤, 수백~수천 장 라벨로 검출/분할 헤드만 파인튜닝하는 것이다. 라벨링 비용 대비 성능 곡선이 크게 꺾이기 때문에 PM 관점에서는 "데이터 라벨링 예산을 얼마나 줄일 수 있는가"를 근거로 투자 판단을 할 수 있다. 다만 MAE 사전학습 가중치는 linear probing 성능이 상대적으로 약하므로, 파인튜닝 예산을 전제로 설계해야 한다.

---

## Paper 3 (Recent): SAM 3: Segment Anything with Concepts
- **Authors:** Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, et al. (Meta Superintelligence Labs)
- **Year:** 2025 (arXiv v1 2025-11-20, ICLR 2026)
- **arXiv:** https://arxiv.org/abs/2511.16719
- **PDF:** [./sam3-segment-anything-concepts-carion-2025.pdf](./sam3-segment-anything-concepts-carion-2025.pdf)
- **Citation Count:** 신규 논문 (2025-11 공개, 빠르게 인용 증가 중)

### 요약
SAM 1/2가 "이 점을 클릭한 객체를 분할해줘"였다면, SAM 3는 "노란 스쿨버스를 전부 찾아줘"처럼 개념(concept)으로 프롬프트하는 Promptable Concept Segmentation(PCS)을 제안한다. 짧은 명사구, 예시 이미지, 또는 둘의 조합을 입력받아 이미지와 영상에서 해당 개념에 해당하는 모든 인스턴스의 마스크와 고유 ID를 반환한다. 약 400만 개의 고유 개념 라벨을 만든 데이터 엔진, 하나의 백본을 공유하는 이미지 검출기 + 메모리 기반 비디오 트래커, 그리고 "존재 여부 인식"과 "위치 추정"을 분리한 presence head가 핵심이며, 기존 시스템 대비 PCS 정확도를 약 2배로 끌어올렸다.

### 핵심 기여
- 개방 어휘(open-vocabulary) 명사구와 예시 이미지를 동일한 인터페이스로 받는 PCS 태스크 정식화
- 하드 네거티브를 포함한 약 400만 개념 규모의 데이터 엔진 — 모델이 "없는 것을 없다고 말하는" 능력의 근거
- Presence head로 인식(recognition)과 국소화(localization) 책임을 분리해 오검출을 구조적으로 억제
- 이미지 검출과 비디오 트래킹을 하나의 백본으로 통합하고, SA-Co 벤치마크와 모델을 오픈소스로 공개

### 이 논문이 중요한 이유
오늘의 두 고전(ZFNet, MAE)이 "CNN은 무엇을 보는가", "라벨 없이 어떻게 배우는가"를 다뤘다면, SAM 3는 그 축적이 제품 인터페이스로 수렴한 지점을 보여준다. 엔지니어가 클래스 목록을 고정하고 데이터를 모아 재학습하던 파이프라인이, 자연어 개념을 넘기면 되는 호출로 바뀌는 흐름이다. 특히 presence head처럼 "모델이 과하게 찾아내는 문제"를 아키텍처 수준에서 분리해 푼 방식은, 정밀도가 곧 신뢰인 실제 서비스 설계에서 그대로 참고할 만한 패턴이다.

### 사전 지식
- SAM 1/2의 promptable segmentation과 메모리 기반 비디오 분할 구조
- Open-vocabulary detection과 CLIP류 비전-언어 정렬의 기본 개념
- 인스턴스 분할 평가지표(mask AP)와 비디오 객체 추적의 ID 일관성 문제
- 하드 네거티브 샘플링이 정밀도에 미치는 영향

### 관련 논문
- [Segment Anything (Kirillov et al., 2023)](https://arxiv.org/abs/2304.02643)
- [SAM 2: Segment Anything in Images and Videos (Ravi et al., 2024)](https://arxiv.org/abs/2408.00714)
- [Grounding DINO: Marrying DINO with Grounded Pre-Training (Liu et al., 2023)](https://arxiv.org/abs/2303.05499)
- [Learning Transferable Visual Models From Natural Language Supervision / CLIP (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)

### 실무 적용
리테일 선반 모니터링, 영상 콘텐츠 모더레이션, 물류 파손 검사처럼 "찾아야 할 대상이 자주 바뀌는" 문제에서 가장 큰 비용은 클래스가 추가될 때마다 데이터를 모아 재학습하는 사이클이다. SAM 3 계열은 이 사이클을 프롬프트 수정으로 대체할 수 있어, 신규 요구사항의 리드타임을 주 단위에서 시간 단위로 줄인다. 다만 개방 어휘 모델은 애매한 개념("손상된 포장")에서 정밀도가 흔들리므로, 실무에서는 핵심 개념에 대한 자체 평가셋을 먼저 만들고 presence 점수 임계값을 비즈니스 손익(오검출 비용 vs 미검출 비용)에 맞춰 튜닝하는 것이 먼저다.

---

## 추천 읽기 순서
1. **ZFNet (Paper 1)** — 먼저 "CNN이 무엇을 보고 있는가"에 대한 직관을 만든다. 시각화 그림만 훑어도 이후 두 논문을 읽는 눈이 달라진다.
2. **MAE (Paper 2)** — 그 특징을 라벨 없이 학습하는 방법으로 넘어간다. 마스킹 비율 ablation(Table 1, Figure 5)을 중심으로 읽으면 핵심이 빨리 잡힌다.
3. **SAM 3 (Paper 3)** — 축적된 표현 학습이 "개념으로 호출하는 제품"이 되는 지점을 본다. 데이터 엔진과 presence head 섹션이 가장 실무적이다.

## 핵심 테이크어웨이
- **모델 개선은 시각화에서 시작된다.** ZFNet의 성능 향상은 새로운 수식이 아니라 "필터를 들여다본 결과"에서 나왔다. 진단 도구 없이 하이퍼파라미터를 흔드는 것은 비용만 쓰는 일이다.
- **라벨은 병목이지 상한이 아니다.** MAE는 75% 마스킹이라는 단순한 설계로 라벨 없는 데이터를 성능으로 환산했다. 도메인 데이터가 쌓여 있다면 그 자체가 자산이다.
- **정밀도는 아키텍처로도 설계할 수 있다.** SAM 3의 presence head는 "있는지 판단"과 "어디인지 판단"을 분리해 오검출을 줄인다. 후처리 임계값으로만 막던 문제를 구조로 푸는 사례다.
- **인터페이스가 곧 제품 경쟁력이다.** 클릭 → 개념 프롬프트로의 전환은 모델 품질 이상으로 사용자가 체감하는 변화다. 비전 기능을 기획할 때 "무엇을 입력으로 받을 것인가"를 먼저 정의할 가치가 있다.

## 다음 토픽과의 연결
다음 토픽은 **RNN, LSTM and Sequence Models**다. 오늘 본 세 논문이 "공간(space)" 축의 표현 학습이었다면, 다음은 "시간(time)" 축이다. 특히 SAM 3가 비디오에서 객체 ID를 유지하기 위해 메모리 모듈을 쓰는 방식은, 시퀀스 모델이 왜 상태(state)를 들고 다녀야 하는지에 대한 좋은 예고편이다. MAE의 마스킹-복원 아이디어가 시퀀스 영역에서 어떤 형태(autoregressive vs masked)로 나타나는지 비교하며 읽으면 두 모듈이 자연스럽게 이어진다.
