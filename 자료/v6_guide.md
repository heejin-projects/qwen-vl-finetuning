# version6.ipynb 실행 및 결과 안내

작성일: 2026-09-27. 현재 `version6.ipynb`, `version6/runtime.py`, `version6/build_notebook.py`와 사용자 제공 결과 기준입니다. 문서 작성 과정에서는 학습·추론 코드를 수정하거나 실행하지 않았습니다.

## 1. Kaggle 제출 결과

**version6 Kaggle 제출 점수: 0.95889**

2026-09-27 사용자가 알려준 결과입니다. Kaggle 제출 페이지나 해당 제출의 실행 폴더를 별도로 조회한 값은 아닙니다.

| 버전 | 사용자 제공 Kaggle 점수 | 이전 표기 버전 대비 변화 |
|---|---:|---:|
| version3 | 0.93148 | — |
| version5 | 0.94072 | +0.00924 |
| **version6** | **0.95889** | **+0.01817** |

version5 대비 점수 차이는 0.01817이며, 점수를 백분율로 나타내면 1.817%p 차이입니다. 내부 검증 정확도와 Kaggle 점수는 별개입니다. 모델·학습률·epoch·추론 방식이 함께 바뀌었으므로 개별 변경의 기여도를 이 점수만으로 확정할 수 없습니다.

현재 코드의 기본값은 **1 epoch**입니다. 실제 제출의 선택 epoch, 검증 loss·정확도, 선지 앙상블 사용 여부는 실행 파일을 확인하지 않았습니다. 이 값들은 해당 실행의 `history.json`, `best_metrics.json`, `inference_policy.json`에서 확인해야 합니다.

## 2. 어떤 코드인가?

이미지·질문·a/b/c/d 선지를 입력받아 답안 한 글자를 예측합니다. **Qwen/Qwen3.8-27B** 원본 모델에 새 LoRA를 학습하며, version5의 4B 어댑터를 이어받지 않습니다.

- 4bit NF4와 Double Quantization으로 원본 모델을 로드하는 QLoRA 구성입니다.
- BF16 연산과 gradient checkpointing을 사용합니다. 동결된 입력 임베딩과 출력 head도 BF16으로 조정합니다.
- 언어 모델의 attention·MLP·hybrid attention projection에 LoRA를 적용하며 시각 인코더와 원본 가중치는 동결합니다.
- `enable_thinking=False`이며 긴 reasoning을 생성하지 않습니다.
- OpenAI 등 외부 모델의 추론·학습 API를 사용하지 않고 Colab GPU에서 직접 계산합니다.
- 패키지 설치, 공개 모델 파일 다운로드, Drive 연결에는 네트워크가 필요합니다. 완전한 오프라인 실행 구성은 아닙니다.

모델 revision은 `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`으로 고정되어 있습니다. 모델을 받은 이후 processor와 모델은 `local_files_only=True`로 로드합니다.

## 3. 환경과 데이터 준비

Colab에는 [version6.ipynb](../version6.ipynb) **한 파일만 업로드**합니다. 실행 코드가 노트북에 포함되어 있으므로 `runtime.py`를 별도로 올릴 필요는 없습니다.

현재 코드는 BF16 지원 여부와 실제 VRAM을 검사하며, **A100 40GB급 이상**을 기준으로 VRAM 38GiB 미만이면 중단합니다. 높은 시스템 RAM을 권장합니다. Colab Pro 구독 이름만으로 GPU 메모리가 충분하다고 가정하지 않습니다.

데이터 로드는 `baseline/baseline_colab.ipynb`의 Drive 마운트와 ZIP 해제 방식을 따릅니다.

```text
Google Drive 내 드라이브/
└─ ssafy-16-2-ai.zip

Colab 압축 해제 위치 /content/version6_data/
├─ train.csv
├─ test.csv
├─ sample_submission.csv
├─ train/
└─ test/
```

`ZIP_PATH` 기본값은 `/content/drive/MyDrive/ssafy-16-2-ai.zip`입니다. 비밀번호는 숨김 입력으로 받습니다. ZIP 안에 상위 폴더가 있다면 실제 CSV가 있는 위치에 맞게 `DATA_ROOT`를 조정합니다.

train 필수 컬럼은 `id`, `path`, `question`, `a`, `b`, `c`, `d`, `answer`입니다. test는 정답을 제외한 입력 컬럼을 사용하며, sample_submission의 ID를 기준으로 제출 순서를 맞춥니다.

### 설치와 재시작

| 패키지 | 노트북 지정 버전 |
|---|---|
| transformers / peft | 5.17.0 / 0.21.0 |
| accelerate / bitsandbytes | 1.15.0 / 0.50.2 |
| NumPy / SciPy | 2.2.6 / 1.15.3 |
| scikit-learn / pandas | 1.7.2 / 2.2.3 |
| Pillow | 11.3.0 |

Colab의 CUDA용 torch는 교체하지 않습니다. NumPy·SciPy 등을 설치한 뒤 **반드시 세션을 다시 시작**하고, 설치 셀은 건너뛴 채 `1-1 환경 검사`부터 실행합니다. 환경 검사는 실제 SciPy 연산과 `AutoProcessor` import를 확인합니다. 이전 실행에서 보고된 NumPy/SciPy import 오류에 대응한 절차입니다.

## 4. 현재 주요 설정

| 항목 | 설정 |
|---|---|
| 원본 모델 | Qwen/Qwen3.8-27B |
| 전체 학습 epoch / 학습률 | **1 / 1e-5** |
| 한 번에 처리하는 문항 / gradient accumulation | 1 / 8 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| optimizer / weight decay | AdamW / 0.01 |
| scheduler / warmup | 선형 감소 / 전체 업데이트의 약 5% |
| gradient clipping | 최대 norm 1.0 |
| 최소 / 최대 이미지 픽셀 예산 | `256*32*32` / `768*32*32` |
| 최대 입력 길이 | 4096토큰, 초과 시 중단 |
| 검증 비율 / seed | 이미지 그룹 기준 약 10% / 42 |
| 학습 선지 증강 | 50% 확률로 1~3칸 순환 이동 및 정답 위치 재매핑 |
| 학습 체크포인트 | 전체 업데이트의 1/3, 2/3, 마지막에서 총 3회 |
| 추론 방식 비교 | 일반 1회와 4회 선지 순환 확률 평균 비교 활성화 |
| SMOKE_ONLY | 기본 False. True이면 학습 8개·검증 4개, 1 epoch, 제출 생략 |

픽셀 예산은 전체 픽셀 수 범위이며 768×768 고정 리사이즈를 뜻하지 않습니다. 최대 예산 786,432픽셀은 version5와 같습니다.

## 5. 데이터 분리와 학습 목적

전체 train 이미지를 EXIF 보정 후 RGB 크기·픽셀 내용으로 해시하여 같은 내용의 이미지를 한 그룹으로 묶습니다. 그룹을 seed 42로 섞어 학습·검증으로 분리합니다. 재압축·크기 변경된 유사 이미지까지 모두 검출하는 것은 아닙니다.

기존 데이터와 보고된 분할 기준으로 전체 6,714문항 중 학습 6,043개, 검증 671개입니다. 데이터가 바뀌면 분할 수와 저장 지점도 다시 계산합니다. 검증 671개는 학습에 넣지 않습니다.

모델에 질문·이미지·선지를 넣고 마지막 프롬프트 위치의 logits만 `logits_to_keep=1`로 계산합니다. 정답 한 토큰을 대상으로 **전체 어휘에 대한 cross entropy**를 직접 계산합니다. a/b/c/d 4개만으로 학습 loss를 계산하는 분류 head는 아닙니다.

학습 진행 표시의 `756`은 문항 수가 아닌 optimizer 업데이트 수입니다.

```text
ceil(6,043문항 / 8문항 누적) = 756번 업데이트 = 1 epoch
```

마지막 남은 묶음도 실제 문항 수로 loss를 나누어 업데이트합니다.

## 6. 처음부터 실행하는 순서

1. A100급 GPU를 선택하고 `version6.ipynb`를 업로드합니다.
2. 1번 설치 셀을 실행하고 **세션을 다시 시작**합니다.
3. 설치 셀을 다시 실행하지 않고 1-1 환경 검사부터 진행합니다.
4. 2번에서 Drive 연결, ZIP 경로, RUN_NAME, SMOKE_ONLY를 설정합니다.
5. 3번에서 자원을 확인하고 ZIP을 풉니다.
6. 4번에서 Colab 임시 디스크로 원본 모델을 다운로드합니다.
7. 5번 실행 코드 셀, 6번 `Experiment` 생성 셀을 실행합니다.
8. 7번에서 학습 전 검증, 1 epoch 학습, 학습 후 검증을 수행합니다.
9. 8번에서 최적 모델을 복원하고 추론 방식을 비교합니다.
10. 9번에서 test 추론 후 `submission.csv`를 생성합니다.

기본 RUN_NAME은 `qwen38_27b_pro_1epoch_run01`입니다. 소량 점검은 `_smoke`, 전체 실행은 `_full` 폴더로 분리됩니다. 새 실험은 RUN_NAME을 바꾸고, 중단한 실행의 재개는 같은 이름과 설정을 유지합니다.

## 7. 학습 전 검증과 8번·9번 셀의 차이

`epoch-00-<가중치 해시>`는 학습 전 검증입니다. `epoch 1 / 재개 0`이 실제 첫 epoch 학습이며, `epoch-01-<해시>`는 학습 후 검증입니다.

학습 전과 학습 후 모델을 **검증 정확도 우선, 동점이면 loss가 낮은 순서**로 선택합니다. 따라서 1 epoch를 학습해도 최종 선택 모델이 반드시 epoch 1인 것은 아닙니다.

**8번**은 선택된 모델로 다음 두 방식을 검증합니다.

- 원래 선지 순서로 1회 계산
- 0·1·2·3칸 순환한 네 선지 순서로 계산한 확률을 원래 답안 위치에 되돌린 뒤 평균

정확도가 더 높은 방식을 선택하며 동점이면 빠른 일반 1회를 선택합니다. 단일 모델의 선지 순서 앙상블이며 version5와 version6 모델을 섞는 앙상블은 아닙니다. 같은 검증셋을 모델과 추론 방식 선택에 사용하므로 검증 점수의 낙관적 편향 가능성은 있습니다.

**9번**은 선택된 방식으로 test 입력을 읽어 제출 답안을 만듭니다. `generate()`로 긴 문장을 만든 뒤 파싱하지 않고 a/b/c/d 토큰 확률 중 최댓값을 선택합니다. test 정답은 학습·검증·선택에 사용하지 않으며, dev 데이터는 사용하지 않습니다. 준비 셀의 test 파일 존재 확인과 제출 단계의 실제 test 입력 읽기는 구분해야 합니다.

## 8. 체크포인트와 중단 후 재개

현재 기본 설정에서 큰 학습 재개 체크포인트 저장 지점은 **252·504·756번째 업데이트**입니다. 예전의 5-update/10분 주기 저장은 현재 기본 동작이 아닙니다.

체크포인트에는 LoRA, optimizer, scheduler, Python/NumPy/Torch/CUDA RNG, epoch, 다음 문항 위치 등이 들어갑니다. gradient accumulation이 끝난 경계에서 저장하므로 미완료 누적 gradient는 복원하지 않습니다.

- 학습 전과 검증 완료 시 큰 체크포인트를 별도로 추가 저장하지 않습니다.
- 최근 정상 체크포인트 2개를 유지하며 SHA-256과 완료 마커를 검사합니다.
- 저장 중 끊긴 미완료 파일은 건너뛰고, 최신 정상본을 복원합니다.
- 첫 저장 전 중단되면 학습 처음부터 다시 계산합니다. 이후 미저장 구간도 재계산합니다.
- 검증 완료 상태는 `epoch_states/`의 작은 JSON에 저장합니다.
- 검증·추론 예측은 문항마다 JSON으로 저장합니다. 4회 순환 도중 중단되면 해당 문항은 다시 계산합니다.

### 학습 완료 후 컴퓨터를 껐다면

같은 노트북·RUN_NAME·설정으로 재연결합니다. 새 런타임이면 설치 → 세션 재시작 → 1-1부터 순서대로 실행합니다. **7번도 반드시 실행**해야 체크포인트와 완료 상태를 복원합니다. 학습과 검증이 완료된 상태이면 학습을 건너뛰고, 검증이 미완료이면 남은 검증을 수행합니다. 이후 8번과 9번을 실행합니다.

최종 체크포인트가 없거나 손상되어 이전 정상본만 남아 있으면 그 지점 이후의 학습을 다시 계산합니다. 원본 모델·데이터를 임시 디스크에 다시 준비하는 작업과 학습을 처음부터 다시 하는 것은 다릅니다.

설정·데이터·환경·코드 차이는 기본적으로 기존 실행과 혼합되지 않도록 검사합니다. 직전 5-update/10분 저장 버전에서 저장 주기만 바꾼 경우는 명시적인 호환 처리가 있습니다. 3 epoch를 1 epoch로 변경하는 등의 학습 설정 변경은 이 예외에 포함되지 않습니다.

## 9. 저장 위치와 8GB Drive 관리

| 대상 | 위치 |
|---|---|
| 원본 모델 약 55GB | Colab `/content/model_cache` |
| 압축 해제된 데이터 | Colab `/content/version6_data` |
| 원본 데이터 ZIP | Drive의 ZIP_PATH |
| 체크포인트·LoRA·예측 결과 | Drive의 RUN_ROOT |

양자화는 모델을 GPU에 로드할 때 적용합니다. 원본 다운로드 파일의 크기까지 4비트 크기로 줄이는 것은 아닙니다. 추론에는 같은 원본과 LoRA를 함께 사용하므로 별도의 원본 55GB 한 벌을 추가로 받지 않습니다. 임시 디스크가 삭제됐을 때만 원본을 다시 받습니다.

사용자는 체크포인트 `.pt` 하나가 **약 1.31GB**라고 보고했습니다. 같은 크기가 유지된다면 최근 2개는 약 2.62GB, 새 파일 저장 순간 3개는 약 3.93GB입니다. LoRA·프로세서·데이터 ZIP·휴지통·기타 파일 용량은 별도입니다. LoRA의 실제 크기는 여기서 측정하지 않았습니다.

**Drive에 8GB가 남아 있어도 전체 저장 성공을 보장하는 용량 제한 코드는 없습니다.** 저장 횟수 축소는 파일 크기 축소가 아닙니다. 오래된 체크포인트 삭제가 Drive 휴지통으로 반영되면 영구 삭제 전까지 용량을 사용할 수 있습니다. 기존 다운로드 캐시, 이전 실행, 휴지통은 현재 필요 여부를 확인해 정리해야 합니다.

현재 노트북의 재접속 경로는 체크포인트를 읽습니다. 학습이 끝났다는 이유만으로 현재 실행의 `checkpoints/`, `adapters/`, `epoch_states/`를 삭제하지 마세요. 같은 폴더를 두 세션에서 동시에 사용하지 마세요.

## 10. 결과 파일 구조

```text
/content/drive/MyDrive/AI_Challenge/version6/
└─ qwen38_27b_pro_1epoch_run01_full/
   ├─ manifest.json
   ├─ split.json
   ├─ lora_targets.json
   ├─ history.json
   ├─ best_metrics.json
   ├─ inference_policy.json
   ├─ validation_predictions.csv
   ├─ validation_wrong.csv
   ├─ submission.csv
   ├─ checkpoints/      # 재개용 .pt 및 체크섬 .json
   ├─ adapters/         # 최적 기록 갱신 시 별도 LoRA 폴더와 complete.json
   ├─ epoch_states/     # 검증 완료/다음 단계 상태
   └─ predictions/      # epoch별 검증, 추론 방식 비교, test 문항별 결과
```

`history.json`은 epoch·검증 loss·정확도·업데이트 수를 기록하며, version5의 `history.csv`와 같은 학습 loss 열을 내보내는 파일은 아닙니다. `best_metrics.json`에는 선택된 어댑터 폴더와 무결성 정보가 포함됩니다. 최적 모델이 갱신돼도 이전 `adapters/` 폴더를 자동 삭제하지 않습니다.

`submission.csv`는 test 전체 추론이 끝난 뒤 sample_submission의 ID 순서로 저장됩니다. `RUN_NAME`을 바꿨다면 해당 이름의 `_full` 폴더를 확인합니다.

## 11. 확인 범위

Kaggle 0.95889와 체크포인트 약 1.31GB는 사용자 제공 결과입니다. 현재 구현의 로컬 테스트 8개는 저장 손상·재개, 저장 일정, 이전 저장 주기와의 제한적 호환, 노트북 내장 코드 일치 등을 검사한 것입니다. 이를 Colab GPU 전체 실행을 재현한 테스트로 해석하면 안 됩니다. 실제 v6 실행의 검증 수치, 총 실행 시간, 최종 선택 모델·추론 방식은 별도 실행 기록 확인이 필요합니다.

관련 문서: [v5와 v6 비교](v5_vs_v6.md), [전체 발전 과정](summary.md), [v5 가이드](v5_guide.md).
