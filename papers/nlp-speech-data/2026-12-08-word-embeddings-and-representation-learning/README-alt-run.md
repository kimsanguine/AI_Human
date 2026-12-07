# Daily AI Paper Recommendations

> **Date:** 2026-12-08
> **Module:** Module 4: NLP and Speech Data
> **Topic:** Word Embeddings and Representation Learning

> 이번 회차는 앞선 사이클에서 다룬 Word2Vec·GloVe·fastText·ELMo 등과 겹치지 않도록, **"단어를 어떤 단위로 쪼갤 것인가(서브워드)"**와 **"문맥을 담은 임베딩은 어디서 시작됐는가(CoVe)"**라는 두 질문을 축으로 고전 논문을 골랐습니다.

---

## Paper 1 (Classic): Neural Machine Translation of Rare Words with Subword Units
- **Authors:** Rico Sennrich, Barry Haddow, Alexandra Birch
- **Year:** 2016 (ACL 2016; arXiv 2015)
- **arXiv:** https://arxiv.org/abs/1508.07909
- **PDF:** [./subword-units-bpe-sennrich-2016.pdf](./subword-units-bpe-sennrich-2016.pdf)
- **Citation Count:** ~9,000+

### 요약
고정 어휘(vocabulary)를 쓰는 신경망 번역은 희귀어·미등록어(OOV)를 처리하지 못한다는 한계가 있었습니다. 이 논문은 데이터 압축 알고리즘인 Byte Pair Encoding(BPE)을 응용해, 자주 함께 등장하는 문자 쌍을 반복적으로 병합하는 방식으로 **서브워드 어휘**를 만듭니다. 그 결과 개방형 어휘(open vocabulary) 번역이 가능해졌고, WMT 15 영-독/영-러 번역에서 BLEU가 개선됐습니다.

### 핵심 기여
- BPE 기반 서브워드 분할을 NLP에 도입 — 단어 단위와 문자 단위의 장점을 절충
- 희귀어·합성어·고유명사를 "알려진 조각의 조합"으로 표현해 OOV 문제를 구조적으로 해결
- 소스·타깃 언어를 함께 학습하는 Joint BPE로 음역(transliteration) 일관성 확보

### 이 논문이 중요한 이유
GPT 계열의 BPE, BERT의 WordPiece, T5/Llama의 SentencePiece까지 — 오늘날 모든 LLM 토크나이저의 출발점입니다. "임베딩이 무엇을 표현하는가"를 이해하려면 먼저 "무엇을 하나의 토큰으로 보는가"를 이해해야 합니다. 토큰 비용, 다국어(특히 한국어) 효율, 프롬프트 길이 제한 같은 실무 문제가 전부 이 설계 선택에서 비롯됩니다.

### 사전 지식
- Seq2seq 인코더-디코더 및 어텐션 기반 번역의 기본 구조
- 어휘(vocabulary), OOV, 형태소 개념
- Word2Vec 등 단어 단위 임베딩의 한계

### 관련 논문
- [SentencePiece: A simple and language independent subword tokenizer (Kudo & Richardson, 2018)](https://arxiv.org/abs/1808.06226)
- [Subword Regularization (Kudo, 2018)](https://arxiv.org/abs/1804.10959)
- [Enriching Word Vectors with Subword Information / fastText (Bojanowski et al., 2017)](https://arxiv.org/abs/1607.04606)
- [Google's Neural Machine Translation System / WordPiece (Wu et al., 2016)](https://arxiv.org/abs/1609.08144)

### 실무 적용
- LLM API 비용 추정: 한국어는 영어 대비 토큰 수가 많아지는 경우가 많아, 토크나이저 특성이 곧 단가가 됩니다.
- 도메인 특화 모델(의료·법률·코드) 학습 시 토크나이저 재학습/어휘 확장 여부 결정
- RAG 청킹 기준을 문자 수가 아닌 토큰 수로 설계할 때의 근거

---

## Paper 2 (Classic): Learned in Translation: Contextualized Word Vectors (CoVe)
- **Authors:** Bryan McCann, James Bradbury, Caiming Xiong, Richard Socher
- **Year:** 2017 (NeurIPS 2017)
- **arXiv:** https://arxiv.org/abs/1708.00107
- **PDF:** [./cove-learned-in-translation-mccann-2017.pdf](./cove-learned-in-translation-mccann-2017.pdf)
- **Citation Count:** ~1,000+

### 요약
GloVe 같은 정적 임베딩은 문맥과 무관하게 한 단어에 하나의 벡터만 줍니다. CoVe는 영-독 기계번역으로 학습한 LSTM 인코더의 출력을 "문맥화된 단어 벡터"로 재사용해, 감성 분류·질의응답·자연어 추론 등 다운스트림 과제에 GloVe와 결합해 넣었고 일관된 성능 향상을 보였습니다.

### 핵심 기여
- "사전학습된 인코더의 은닉 상태를 임베딩으로 전이한다"는 아이디어를 실증 — 문맥 임베딩의 초기 사례
- 번역(MT)이라는 지도학습 과제가 범용 표현을 학습하는 사전학습 과제가 될 수 있음을 보임
- 사전학습 데이터 양이 늘수록 다운스트림 성능이 오른다는 관찰 → 이후 스케일링 사고의 전조

### 이 논문이 중요한 이유
CoVe → ELMo(언어모델로 사전학습) → BERT/GPT(트랜스포머 + 대규모 비지도)로 이어지는 "사전학습-전이" 패러다임의 연결고리입니다. "왜 ELMo가 번역 대신 언어모델을 택했는가?"라는 질문을 던지면, 사전학습 목적함수 선택이 데이터 확장성과 직결된다는 핵심 교훈을 얻을 수 있습니다.

### 사전 지식
- GloVe/Word2Vec 정적 임베딩
- 양방향 LSTM, 어텐션 기반 Seq2seq
- 전이학습(Transfer Learning)의 기본 개념

### 관련 논문
- [Deep contextualized word representations / ELMo (Peters et al., 2018)](https://arxiv.org/abs/1802.05365)
- [Semi-supervised Sequence Learning (Dai & Le, 2015)](https://arxiv.org/abs/1511.01432)
- [Universal Language Model Fine-tuning / ULMFiT (Howard & Ruder, 2018)](https://arxiv.org/abs/1801.06146)
- [BERT (Devlin et al., 2018)](https://arxiv.org/abs/1810.04805)

### 실무 적용
- "같은 단어, 다른 의미"(예: '배' — 과일/선박/신체) 문제를 다루는 검색·분류 시스템에서 정적 임베딩 대신 문맥 임베딩을 써야 하는 이유
- 라벨 데이터가 적은 사내 과제에서 "다른 과제로 학습된 인코더를 재사용"하는 전이 전략의 원형

---

## Paper 3 (Recent): mGTE: Generalized Long-Context Text Representation and Reranking Models for Multilingual Text Retrieval
- **Authors:** Xin Zhang, Yanzhao Zhang, Dingkun Long, Wen Xie, Ziqi Dai, Jialong Tang, Huan Lin, Baosong Yang, Pengjun Xie, Fei Huang, Meishan Zhang, Wenjie Li, Min Zhang
- **Year:** 2024 (EMNLP 2024 Industry Track)
- **arXiv:** https://arxiv.org/abs/2407.19669
- **PDF:** [./mgte-multilingual-long-context-zhang-2024.pdf](./mgte-multilingual-long-context-zhang-2024.pdf)
- **Citation Count:** ~150+ (모델 `gte-multilingual-base`는 Hugging Face에서 널리 사용)

### 요약
RoPE와 unpadding을 적용한 BERT 스타일 인코더를 8,192 토큰 네이티브 컨텍스트로 처음부터 사전학습하고, 이를 기반으로 텍스트 임베딩 모델(TRM)과 리랭커를 만들었습니다. 같은 크기의 XLM-R보다 우수하며, MIRACL·MLDR에서 더 큰 BGE-M3 수준의 성능을 내고 장문 검색에서는 더 좋은 결과를 보였습니다.

### 핵심 기여
- 다국어 + 장문(8K) 인코더를 2단계 커리큘럼 MLM으로 처음부터 학습
- 하나의 모델에서 dense 임베딩과 sparse(어휘 가중치) 표현을 함께 제공, Matryoshka식 차원 축소 지원
- base 크기로 large급 성능 — 추론 비용 대비 효율을 강조한 산업 지향 설계

### 이 논문이 중요한 이유
Paper 1(서브워드 토큰)과 Paper 2(문맥 임베딩)의 아이디어가 2024년에 어떻게 "다국어·장문·검색용 임베딩"으로 진화했는지 보여줍니다. 한국어를 포함한 다국어 RAG를 만드는 엔지니어에게 "인코더 백본을 바꾸는 것만으로 무엇이 좋아지는가"를 보여주는 실무형 레퍼런스입니다.

### 사전 지식
- BERT 사전학습(MLM)과 RoPE 위치 인코딩
- 대조학습(contrastive learning) 기반 문장 임베딩 (예: SimCSE, E5)
- Bi-encoder vs Cross-encoder(리랭커) 구조 차이

### 관련 논문
- [BGE M3-Embedding (Chen et al., 2024)](https://arxiv.org/abs/2402.03216)
- [Towards General Text Embeddings with Multi-stage Contrastive Learning / GTE (Li et al., 2023)](https://arxiv.org/abs/2308.03281)
- [Unsupervised Cross-lingual Representation Learning at Scale / XLM-R (Conneau et al., 2019)](https://arxiv.org/abs/1911.02116)
- [Smarter, Better, Faster, Longer / ModernBERT (Warner et al., 2024)](https://arxiv.org/abs/2412.13663)

### 실무 적용
- 한국어·영어 혼합 문서 RAG에서 임베딩 + 리랭커를 같은 계열로 구성하는 2단계 검색 파이프라인
- 긴 계약서·매뉴얼을 잘게 쪼개지 않고 8K 단위로 임베딩해 청킹 손실 줄이기
- base 크기 모델로 온프레미스/저비용 배포가 필요한 B2B SaaS 환경

---

## 추천 읽기 순서
1. **Sennrich et al. (BPE)** — 짧고 명확합니다. "토큰이란 무엇인가"부터 잡습니다.
2. **McCann et al. (CoVe)** — 정적 임베딩에서 문맥 임베딩으로 넘어가는 사고 전환을 경험합니다.
3. **Zhang et al. (mGTE)** — 위 두 아이디어가 현대 다국어 검색 임베딩에서 어떻게 결합되는지 확인합니다.

## 핵심 테이크어웨이
- **Q. 임베딩 품질은 어디서부터 결정되는가?** → 모델 이전에 토크나이저(서브워드 단위)에서 이미 결정되기 시작합니다.
- **Q. 왜 한 단어에 하나의 벡터로는 부족한가?** → 의미는 문맥에서 결정되며, 사전학습 인코더의 은닉 상태가 그 문맥을 담습니다(CoVe → ELMo → BERT).
- **Q. 2024년 이후 임베딩의 경쟁 축은?** → 다국어, 장문 컨텍스트, dense+sparse 하이브리드, 그리고 크기 대비 효율입니다.

## 다음 토픽과의 연결
다음 토픽 **"Attention Mechanism and Transformer"**에서는 CoVe가 사용한 LSTM 인코더를 대체한 셀프 어텐션 구조를 다룹니다. mGTE가 채택한 RoPE와 장문 처리 기법도 결국 트랜스포머 어텐션의 확장이므로, 오늘 읽은 내용을 "왜 LSTM에서 트랜스포머로 넘어갔는가?"라는 질문과 연결해 보세요.
