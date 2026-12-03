# Daily AI Paper Recommendations

> **Date:** 2026-12-04
> **Module:** Module 3: Machine Learning and Deep Learning
> **Topic:** CNN Architectures and Computer Vision

---

## Paper 1 (Classic): Identity Mappings in Deep Residual Networks
- **Authors:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
- **Year:** 2016 (ECCV 2016)
- **arXiv:** https://arxiv.org/abs/1603.05027
- **PDF:** [./identity-mappings-resnet-he-2016.pdf](./identity-mappings-resnet-he-2016.pdf)
- **Citation Count:** ~12,000+

### 요약
ResNet 원 논문의 후속작으로, residual block 안에서 skip connection과 활성화 함수의 위치가 왜 중요한지를 수식과 실험으로 분석합니다. skip connection을 "순수한 항등 함수(identity)"로 유지하고 BN·ReLU를 가중치 층 앞에 두는 **pre-activation** 구조를 제안해, 1000층 이상의 네트워크도 안정적으로 학습시켰습니다.

### 핵심 기여
- 항등 skip connection이면 어떤 층의 신호든 순전파·역전파 모두에서 다른 층으로 "직접" 전달된다는 것을 수식으로 증명
- shortcut에 scaling, gating, 1x1 conv 등을 넣으면 오히려 최적화가 어려워진다는 것을 체계적 ablation으로 입증
- BN → ReLU → Conv 순서의 pre-activation ResNet 제안, ResNet-1001로 CIFAR-10 4.62% 오류율 달성

### 이 논문이 중요한 이유
오늘날 Transformer의 **Pre-LN(LayerNorm을 attention/FFN 앞에 두는 구조)** 이 바로 이 논문의 아이디어를 계승한 것입니다. "잔차 경로를 깨끗하게 유지하라"는 원칙은 GPT·Llama 같은 LLM의 학습 안정성 설계까지 이어지므로, 딥러닝 아키텍처를 설계·디버깅하는 엔지니어에게 필수적인 직관을 줍니다.

### 사전 지식
ResNet 원 논문(Deep Residual Learning), Batch Normalization, 역전파와 gradient vanishing 개념

### 관련 논문
- [Deep Residual Learning for Image Recognition (He et al., 2015)](https://arxiv.org/abs/1512.03385)
- [Highway Networks (Srivastava et al., 2015)](https://arxiv.org/abs/1505.00387)
- [On Layer Normalization in the Transformer Architecture (Xiong et al., 2020)](https://arxiv.org/abs/2002.04745)

### 실무 적용
깊은 모델 학습이 발산하거나 loss가 튈 때 "정규화 위치(pre vs post)"와 "잔차 경로에 불필요한 연산이 있는지"를 먼저 점검하는 기준이 됩니다. 커스텀 백본이나 LLM 블록을 설계할 때도 pre-norm 구조가 기본 선택지입니다.

---

## Paper 2 (Classic): Aggregated Residual Transformations for Deep Neural Networks (ResNeXt)
- **Authors:** Saining Xie, Ross Girshick, Piotr Dollár, Zhuowen Tu, Kaiming He
- **Year:** 2017 (CVPR 2017)
- **arXiv:** https://arxiv.org/abs/1611.05431
- **PDF:** [./resnext-aggregated-residual-xie-2017.pdf](./resnext-aggregated-residual-xie-2017.pdf)
- **Citation Count:** ~13,000+

### 요약
네트워크를 더 깊게(depth)·더 넓게(width) 만드는 것 외에 **"cardinality(병렬 변환 경로의 개수)"** 라는 새로운 차원을 제시합니다. 동일한 구조의 경로를 여러 개 병렬로 두고 합치는 단순한 블록(grouped convolution으로 구현)을 반복해, 같은 연산량에서 ResNet보다 높은 정확도를 얻었습니다.

### 핵심 기여
- 모델 용량의 세 번째 축으로 cardinality 개념 정의 및 실험적으로 depth/width보다 효율적임을 입증
- split-transform-merge 구조를 grouped convolution 하나로 동등하게 구현해 단순하고 확장 가능한 설계 제시
- ILSVRC 2016 분류 2위, 이후 Mask R-CNN 등 검출 모델의 표준 백본으로 채택

### 이 논문이 중요한 이유
Inception처럼 손으로 복잡하게 설계하지 않고 "같은 블록 반복 + 하나의 하이퍼파라미터"로 성능을 올리는 설계 철학을 보여줍니다. grouped/depthwise convolution, Transformer의 multi-head attention, MoE의 "여러 전문가 병렬 경로" 아이디어와도 개념적으로 맞닿아 있습니다.

### 사전 지식
ResNet bottleneck 블록, grouped convolution, Inception 모듈의 split-transform-merge 개념

### 관련 논문
- [Going Deeper with Convolutions / Inception (Szegedy et al., 2014)](https://arxiv.org/abs/1409.4842)
- [Xception: Deep Learning with Depthwise Separable Convolutions (Chollet, 2016)](https://arxiv.org/abs/1610.02357)
- [A ConvNet for the 2020s / ConvNeXt (Liu et al., 2022)](https://arxiv.org/abs/2201.03545)

### 실무 적용
torchvision·timm의 `resnext50_32x4d` 등은 지금도 검출·분할·분류 파인튜닝의 대표 백본입니다. 연산 예산이 고정된 상황에서 "층을 늘릴지, 채널을 늘릴지, 경로를 늘릴지"를 판단하는 설계 프레임워크로 활용할 수 있습니다.

---

## Paper 3 (Recent): SAM 3: Segment Anything with Concepts
- **Authors:** Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, et al. (Meta)
- **Year:** 2025 (ICLR 2026)
- **arXiv:** https://arxiv.org/abs/2511.16719
- **PDF:** [./sam3-segment-anything-concepts-carion-2025.pdf](./sam3-segment-anything-concepts-carion-2025.pdf)
- **Citation Count:** 신규 논문 (빠르게 증가 중)

### 요약
SAM/SAM 2가 "점·박스로 지정한 물체 하나"를 분할했다면, SAM 3는 "노란 스쿨버스", "줄무늬 고양이" 같은 **짧은 명사구나 예시 이미지(개념 프롬프트)** 를 받아 이미지·영상 속 해당 개념의 **모든 인스턴스**를 찾아 분할하고 추적합니다. 이를 Promptable Concept Segmentation(PCS)이라는 새 과제로 정의했습니다.

### 핵심 기여
- PCS 과제와 SA-Co 벤치마크 제안, 400만 개의 고유 개념 라벨(hard negative 포함)을 만드는 데이터 엔진 구축
- 이미지 단위 검출기와 메모리 기반 영상 트래커가 하나의 백본을 공유하는 848M 파라미터 구조, 인식과 위치를 분리하는 presence head 도입
- LVIS 제로샷 mask AP 48.8(기존 최고 38.5), SA-Co에서 기존 대비 2배 이상 성능, 체크포인트·코드 공개

### 이 논문이 중요한 이유
CNN에서 시작한 비전 모델이 "고정 클래스 분류"에서 "오픈 보캐뷸러리 + 프롬프트 기반 파운데이션 모델"로 진화한 현재 지점을 보여줍니다. 복잡한 문장은 MLLM과 결합해 처리하는 "SAM 3 Agent" 구성도 제시해, 비전 모델을 에이전트의 도구로 쓰는 흐름을 이해하는 데 좋습니다.

### 사전 지식
SAM/SAM 2, DETR 계열 검출기, CLIP 등 비전-언어 정렬, 인스턴스 분할 평가지표(mAP)

### 관련 논문
- [Segment Anything (Kirillov et al., 2023)](https://arxiv.org/abs/2304.02643)
- [SAM 2: Segment Anything in Images and Videos (Ravi et al., 2024)](https://arxiv.org/abs/2408.00714)
- [Grounding DINO (Liu et al., 2023)](https://arxiv.org/abs/2303.05499)

### 실무 적용
라벨링 자동화(텍스트로 지정한 객체 일괄 마스킹), 영상 편집·이커머스 상품 누끼, 리테일/물류의 객체 카운팅, AI 아바타·더빙 영상에서 특정 인물/객체 트래킹 등에 바로 활용할 수 있습니다. 클래스별 모델을 따로 학습하던 파이프라인을 프롬프트 하나로 대체하는 PoC에 적합합니다.

---

## 추천 읽기 순서
1. **Identity Mappings (2016)** — ResNet이 "왜" 잘 되는지 수식으로 이해 (잔차 경로의 원리)
2. **ResNeXt (2017)** — 그 원리 위에서 블록을 "어떻게" 확장하는지 설계 관점 학습
3. **SAM 3 (2025)** — 백본 설계가 파운데이션 모델·개념 프롬프트 시대로 어떻게 이어지는지 확인

## 핵심 테이크어웨이
- **잔차 경로는 깨끗하게:** 항등 shortcut + pre-norm은 CNN에서 LLM까지 이어지는 학습 안정성의 핵심 원칙입니다.
- **용량의 축은 여러 개:** depth·width 외에 cardinality(병렬 경로)라는 축이 있고, 이는 multi-head·MoE 사고방식과 연결됩니다.
- **비전은 프롬프트 기반으로:** 고정 클래스 → 오픈 개념 프롬프트로 넘어가면서, 데이터 엔진(사람+모델 협업 라벨링)이 모델 구조만큼 중요해졌습니다.

## 다음 토픽과의 연결
다음 주제는 **RNN, LSTM과 시퀀스 모델**입니다. 오늘 본 "잔차/게이트로 신호를 깊은 층까지 보존한다"는 아이디어는 시간 축에서 기울기를 보존하려는 LSTM의 게이트 구조와 같은 문제의식에서 출발합니다. 또한 SAM 3의 메모리 기반 영상 트래커는 시퀀스 모델링이 비전에서 어떻게 쓰이는지 보여주는 예시로 이어서 볼 수 있습니다.
