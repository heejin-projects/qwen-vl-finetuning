# version3.ipynb 실행 및 결과 안내

작성일: 2026-09-22. 현재 `C:/work/ai_cha/version3.ipynb`의 코드 기준입니다. 문서 작성 과정에서는 노트북을 수정하거나 학습을 실행하지 않았습니다.

## 1. 어떤 코드인가?

이미지, 질문, a/b/c/d 선지를 입력받아 정답 한 글자를 예측하는 객관식 시각 질의응답 코드입니다. 로컬 Qwen3-VL-4B-Instruct 사전학습 모델에 새 LoRA를 학습하고, 검증 성능이 가장 좋은 모델로 test를 추론해 `submission.csv`를 생성합니다.

원본 모델 전체를 처음부터 학습하는 방식은 아닙니다. 양자화한 원본 모델의 가중치를 동결하고 언어 모델의 일부 선형층에 추가한 LoRA를 학습합니다. API 호출이나 자동 모델 다운로드는 없습니다.

## 2. 실행 전에 필요한 파일과 환경

프로젝트 루트인 `C:/work/ai_cha`를 작업 경로로 사용합니다. 노트북의 경로 설정은 상대 경로이므로 다른 위치에서 실행하면 모델·데이터를 찾지 못할 수 있습니다.

```text
C:/work/ai_cha/
├─ version3.ipynb
├─ downloads/
│  └─ models/
│     └─ Qwen3-VL-4B-Instruct/  # 원본 모델 전체 스냅샷
└─ data/
   ├─ train.csv
   ├─ test.csv
   ├─ sample_submission.csv
   └─ ...                    # CSV의 path가 가리키는 이미지
```

- train.csv: `id`, `path`, `question`, `a`, `b`, `c`, `d`, `answer`가 필요합니다.
- test.csv: `id`, `path`, `question`, `a`, `b`, `c`, `d`가 필요합니다.
- sample_submission.csv: `id`, `answer`가 필요합니다.
- 이미지 경로는 data 폴더 내부를 가리켜야 합니다.
- CUDA 및 BF16 지원 GPU와 torch, transformers, peft, bitsandbytes 등 설치된 패키지가 필요합니다.
- 코드의 transformers 버전 검사는 `4.57.0 이상, 5 미만`이며, 코드에는 4.57.6이 권장되어 있습니다. 패키지 설치 셀은 실제 설치 대신 기존 환경을 확인합니다.

## 3. 주요 설정

| 항목 | 설정 |
|---|---|
| 원본 모델 | Qwen3-VL-4B-Instruct |
| 양자화 | 4bit NF4 + double quantization |
| 연산 자료형 | BF16 |
| seed | 42 |
| 학습 데이터 제한 | `TRAIN_SAMPLES=None`: train.csv 전체를 분할에 사용 |
| 검증 비율 | 이미지 그룹 수 기준 약 10% |
| 최소 이미지 픽셀 예산 | `256 * 32 * 32` |
| 최대 이미지 픽셀 예산 | `512 * 32 * 32` |
| 최대 입력 길이 | 4096 토큰 |
| batch size | 1 |
| gradient accumulation | 8 |
| epoch | 2 |
| 학습률 | `5e-5` |
| optimizer | AdamW, weight decay 0.01 |
| scheduler | 선형 감소, warmup 비율 0.05 |
| gradient clipping | 최대 norm 1.0 |
| LoRA | rank 16, alpha 32, dropout 0.05 |
| LoRA 대상 | 언어 모델의 q/k/v/o/gate/up/down projection |
| 추론 출력 | a/b/c/d 중 한 토큰, `do_sample=False` |

픽셀 예산의 512는 이미지 한 변의 길이 512를 뜻하지 않습니다. 전체 픽셀 수 상한을 나타내는 식의 일부입니다. 선지 순서 증강, 다중 모델 앙상블, 추론 시 투표 기능은 없습니다.

## 4. 새로 학습해서 제출 파일 만드는 순서

현재 파일에는 나중에 저장 모델을 다시 불러오기 위한 별도 코드 셀이 포함되어 있습니다. 따라서 모든 셀을 무조건 실행하기보다 아래 순서로 실행해야 합니다.

1. 환경·경로·파라미터·데이터 준비 셀을 실행합니다.
2. 모델과 processor 생성 셀을 실행합니다. 원본 모델에 새 LoRA를 초기화합니다.
3. 프롬프트, Dataset, Collator 셀을 실행합니다.
4. DataLoader 셀을 실행합니다. train에서 학습·검증 데이터를 나눕니다.
5. fine-tuning 셀을 실행합니다. 학습 전과 각 epoch를 검증하고 최적 LoRA를 저장·복원합니다.
6. **`# 오늘 저장된 최적 LoRA 위치`로 시작하는 별도 재로드 셀은 건너뜁니다.**
7. `# 데이터 파서`로 시작하는 추론 셀을 실행합니다.
8. 마지막 결과 출력 셀을 실행합니다.

별도 재로드 셀의 `SAVED_RUN_DIR`에는 현재 `오늘_학습한_실행_ID`라는 예시 경로가 들어 있습니다. 실제 경로로 바꾸지 않고 실행하면 파일을 찾지 못해 중단됩니다. 새 학습 직후에는 fine-tuning 셀이 이미 이번 실행의 최적 모델을 복원했으므로 별도 재로드가 필요하지 않습니다.

## 5. 학습·검증·추론에서 하는 일

### 데이터 분할

EXIF 방향 보정 후 RGB 이미지의 크기와 픽셀 내용으로 해시를 만듭니다. 동일 해시 이미지는 같은 그룹에 넣고, 학습과 검증에 동시에 들어가지 않게 나눕니다. 재압축·리사이즈·연속 촬영으로 생긴 유사 이미지까지 검출하는 기능은 아닙니다. 그룹 크기에 따라 검증 행 수가 전체의 정확히 10%가 아닐 수 있습니다.

### 학습

이미지와 질문, 선지를 프롬프트로 입력하고 정답 한 토큰에 대해서만 loss를 계산합니다. 질문·이미지 등 나머지 위치의 labels는 `-100`으로 마스킹합니다. 샘플 8개마다 gradient를 모아 optimizer를 업데이트하며, 마지막 누적 묶음은 실제 크기로 나눕니다.

### 최적 모델 선택

학습 전 상태를 epoch 0으로 검증·저장한 뒤 각 epoch가 끝날 때 다시 평가합니다. 검증 정확도가 높으면 교체하고, 정확도가 같으면 검증 loss가 더 낮을 때 교체합니다. 따라서 최종 선택은 epoch 0, 1, 2 중 하나가 될 수 있습니다. 조기 종료 기능은 없고 기본 설정에서는 2 epoch를 모두 실행합니다.

검증 배치에는 loss 계산용 정답 토큰이 붙지만, 정답 예측은 그 직전 위치의 logits를 사용합니다. causal attention으로 해당 위치에서는 뒤의 정답 토큰을 볼 수 없습니다.

### test 사용과 제출 추론

현재 version3는 초기 데이터 준비 단계에서 test.csv를 읽고 필수 컬럼 및 이미지 파일 존재 여부를 검사합니다. test를 학습·검증 분할에 넣거나 test 정답으로 학습하는 코드는 없습니다. dev 데이터는 사용하지 않습니다.

추론에서는 test를 한 행씩 입력해 a/b/c/d 토큰만 생성하도록 제한합니다. 입력 프롬프트를 제외한 새 출력만 디코딩하며, 한 글자 정답이 아니면 임의로 a를 넣지 않고 오류로 중단합니다. 최종 예측은 sample_submission.csv의 ID 순서에 맞춰 저장합니다.

## 6. 생성되는 파일 구조

학습과 제출 추론을 정상 완료했을 때의 구조입니다. 실행마다 날짜·시간과 고유번호를 사용한 새 결과 폴더를 만듭니다. 저장 API의 파일 구성은 설치된 패키지 버전에 따라 일부 달라질 수 있으며, 아래 모델 폴더 목록은 현재 기존 저장 결과에서 확인한 구성입니다.

```text
C:/work/ai_cha/output/version3/
└─ <날짜_시간_고유번호>/
   ├─ parameters.json
   ├─ split.csv
   ├─ history.csv
   ├─ best_metrics.json
   ├─ submission.csv
   └─ qwen3_vl_4b_lora/
      ├─ adapter_model.safetensors
      ├─ adapter_config.json
      ├─ preprocessor_config.json
      ├─ video_preprocessor_config.json
      ├─ chat_template.jinja
      ├─ tokenizer.json
      ├─ tokenizer_config.json
      ├─ special_tokens_map.json
      ├─ added_tokens.json
      ├─ vocab.json
      ├─ merges.txt
      └─ README.md
```

| 파일 | 생성 시점과 용도 |
|---|---|
| `parameters.json` | 사전 검사 후 생성. 학습률, epoch, 경로 등 실행 설정 기록 |
| `split.csv` | 데이터 분할 후 생성. ID, 이미지 경로, 정답, 이미지 해시 그룹, train/valid 구분 기록 |
| `history.csv` | 학습 전 및 각 epoch 후 갱신. 검증 loss·정확도와 학습 loss·업데이트 수 기록. epoch 0의 학습 값은 없음 |
| `best_metrics.json` | 최적 모델 저장 시 갱신. 선택 epoch, 검증 loss·정확도·검증 데이터 수 기록 |
| `submission.csv` | test 추론 완료 후 생성. Kaggle 제출용 `id`, `answer` |
| `adapter_model.safetensors` | 선택된 LoRA 가중치. 원본 모델 전체 가중치는 아님 |
| `adapter_config.json` | LoRA 구조와 원본 모델 관련 설정 |
| processor·tokenizer 파일 | 이미지 처리, 토큰 변환, 대화 템플릿 복원용 설정 |
| `README.md` | 모델 저장 과정에서 생성되는 설명 파일 |

모든 epoch의 모델을 각각 보관하는 구조가 아닙니다. 같은 실행 폴더 안에서 최적 모델이 바뀔 때 어댑터 파일을 갱신합니다. optimizer·scheduler 상태를 저장하는 학습 재개용 체크포인트는 생성하지 않습니다.

기존 결과 폴더의 `validation_check_...`, `resolution_768_...`, 루트 `readme.md`는 별도 분석 과정에서 추가된 결과입니다. version3 기본 실행은 검증 오답 CSV나 오답 이미지 모음을 자동 생성하지 않습니다.

## 7. 나중에 저장 모델로 추론만 할 때

필요한 것은 원본 Qwen3-VL-4B 모델, 해당 실행의 `parameters.json`과 `qwen3_vl_4b_lora` 폴더, test 이미지·CSV와 sample_submission.csv입니다. LoRA 파일만으로는 추론할 수 없습니다.

초기 환경·라이브러리·데이터 준비와 프롬프트·Dataset·Collator 정의를 실행한 뒤, 실제 저장 경로를 지정한 별도 재로드 셀을 사용합니다. 새 모델/LoRA 생성 셀, DataLoader 셀, fine-tuning 셀은 건너뛰고 추론 셀로 진행합니다.

현재 재로드 흐름에는 다음 특징이 있습니다.

- 초기 준비 셀을 실행하면 새로운 `OUTPUT_DIR`가 생깁니다. 재로드 셀은 `SAVED_RUN_DIR`에서 모델을 읽지만 `OUTPUT_DIR`를 바꾸지 않으므로, 제출 파일은 새 결과 폴더에 저장됩니다.
- fresh kernel에서 학습을 건너뛰면 `best_epoch`, `best_acc`, `best_loss`가 정의되지 않습니다. 마지막 요약 출력 셀은 이 변수를 사용하므로 오류가 날 수 있습니다. 추론 셀의 제출 파일 저장과는 별개입니다.
- 재로드 셀은 저장된 processor 설정과 `MAX_SEQUENCE_LENGTH`를 복원합니다. 다른 전역 파라미터를 전부 자동 복원하는 코드는 아닙니다.

이 절은 현재 코드의 동작 설명이며, 재로드 셀이나 다른 코드를 수정한 것은 아닙니다.

## 8. 화면 출력과 점수 해석

화면에는 패키지 버전, GPU 정보, 학습 가능한 파라미터 수, 데이터 분할 수, 학습·검증 진행률, loss, 검증 정확도, 선택 epoch, 제출 파일 경로가 출력됩니다.

검증 정확도는 train에서 떼어 둔 내부 검증 데이터의 점수입니다. Kaggle 점수는 노트북이 자동 계산하지 않으며, submission.csv를 제출한 뒤 확인해야 합니다.

**version3의 Kaggle 제출 점수: [0.93148](https://www.kaggle.com/competitions/ssafy-16-2-ai-9-21-9-28/submissions#)** — 2026-09-23 사용자가 알려준 제출 결과입니다. 내부 검증 점수와는 별개이며, 새로운 실행에서도 같은 점수가 나온다고 보장할 수는 없습니다.
