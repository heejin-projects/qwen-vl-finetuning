# version6 — Colab Pro / Qwen3.8-27B

Colab에 [version6.ipynb](../version6.ipynb)를 업로드하고 위부터 실행합니다. 노트북에 실행 코드가 모두 포함되어 있습니다. `version5`는 수정하지 않았습니다.

## 실행

1. Colab Pro에서 A100 40GB 이상 GPU와 높은 RAM 런타임을 선택합니다. Pro라고 특정 GPU가 보장되지는 않습니다. 다운로드 전에 GPU VRAM/시스템 RAM/로컬 디스크를 표시하고, 부족한 GPU에서는 중단합니다. 실제 피크 메모리는 smoke 실행으로 확인해야 합니다.
2. 설치 셀 실행 후 **반드시 세션을 다시 시작**합니다. 설치 셀은 다시 실행하지 않고 **1-1 환경 검사**부터 진행합니다. NumPy 2.2.6 / SciPy 1.15.3 / scikit-learn 1.7.2 / pandas 2.2.3을 함께 설치하며 실제 연산과 AutoProcessor import를 다운로드 전에 검사합니다.
3. `ZIP_PATH`를 지정합니다. 기본값은 baseline_colab과 같은 `/content/drive/MyDrive/ssafy-16-2-ai.zip`입니다. 비밀번호는 숨김 입력으로 받습니다.
4. 처음에는 `SMOKE_ONLY=True`로 점검한 뒤 `False`로 전체 학습합니다. 저장 경로가 `_smoke`/`_full`로 분리됩니다.
5. 재연결하면 **동일한 RUN_NAME/설정으로 위부터 실행**합니다. 학습이 끝난 실행은 완료 상태를 복원하고 추론으로 넘어갑니다.
6. 제출 파일: `/content/drive/MyDrive/AI_Challenge/version6/<RUN_NAME>_full/submission.csv`.

모델은 **Qwen/Qwen3.8-27B**, 고정 revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`입니다.
4bit NF4로 Colab GPU에서 직접 실행하며 외부 추론·학습 API는 없습니다. 설치/공개 가중치 다운로드/Drive 연결은 인터넷을 사용합니다.

## 저장 공간

| 대상 | 저장 위치 |
|---|---|
| 원본 모델 약 55GB | Colab 임시 디스크 `/content/model_cache` |
| 압축 해제된 이미지/CSV | Colab 임시 디스크 `/content/version6_data` |
| 원본 데이터 ZIP | Google Drive의 ZIP_PATH |
| LoRA/optimizer/RNG 체크포인트, 검증·추론 결과, 제출 CSV | Google Drive의 RUN_ROOT |

다운로드 직전에 Colab 디스크 전체/사용/남은 용량을 표시합니다. Colab 디스크에 모델과 압축 해제된 데이터를 담을 여유가 있어야 합니다. Drive가 8GB라면 데이터 ZIP과 체크포인트가 그 안에 들어가는지도 확인하세요. 원본 모델 다운로드 크기 자체가 줄어든 것은 아닙니다.

런타임이 삭제되어 임시 디스크가 초기화되면 모델을 다시 다운로드합니다. Drive 체크포인트가 남아 있으므로 같은 RUN_NAME/설정으로 학습과 추론을 이어갈 수 있습니다. 캐시 경로만 바꾼 이번 수정은 학습 설정과 runtime.py를 변경하지 않습니다.

이전 코드가 Drive에 받은 `AI_Challenge/version6/model_cache`는 자동으로 삭제하지 않습니다. 공간 확보가 필요하면 그 모델 캐시 폴더만 직접 삭제하고 데이터 ZIP/실행 결과 폴더는 유지하세요.

## version5 대비

- 4B → 27B. 이미지 그룹 분리, 정답 토큰만 학습하는 목적함수, 선지 순환 증강을 유지합니다.
- Qwen3.8의 hybrid attention projection도 LoRA 대상에 포함합니다. 시각 인코더는 동결합니다.
- 학습률 1e-5, **1 epoch**. 긴 reasoning은 생성하지 않으며 `enable_thinking=False`로 답안 토큰 확률을 구합니다.
- `logits_to_keep=1`로 마지막 위치만 어휘 projection하여 메모리 사용량을 줄입니다.
- 학습 전 epoch 0도 최적 모델 후보입니다. 학습이 성능을 떨어뜨리면 학습 전 모델을 선택할 수 있습니다.
- 최적 모델에 대해 일반 추론과 4회 선지 순환 확률 평균을 검증셋에서 비교합니다. 정확도가 높을 때만 앙상블을 사용합니다. test 답안이나 dev는 사용하지 않습니다.
- Kaggle 0.94072 초과는 아직 실측하지 않았으며 보장하지 않습니다.

## 복구 범위

| 중단 시점 | 복구 |
|---|---|
| 학습 중 | 마지막 정상 LoRA/optimizer/scheduler/RNG/epoch/샘플 위치 복원 |
| gradient 누적 중 | 저장된 optimizer 경계 이후 누적 구간 재계산 |
| 체크포인트 저장 중 | 완료 마커가 없는 파일 제외. 손상된 최신 파일은 이전 정상본으로 복구 |
| 검증 중 | 해당 epoch 모델 복원 후 완료 문항 건너뜀 |
| test 추론 중 | 동일한 최적 모델/설정의 완료 문항 건너뜀 |
| 4회 선지 추론 중 | 미완료 문항만 4회 재계산 |
| 제출 CSV 쓰기 중 | 재실행 시 저장된 예측으로 CSV 재구성 |

학습 체크포인트는 **전체 학습 진행의 1/3, 2/3, 마지막 지점에서 총 3회** 저장합니다. 기본 `checkpoint_count=3`이며 756 업데이트 학습에서는 **252·504·756**번째에 저장합니다. 시간 기준 및 학습 전/검증 완료 추가 체크포인트 저장은 없습니다. 검증 완료 상태는 `epoch_states/`의 작은 JSON으로 보관하며 최적 LoRA와 문항별 검증·추론 결과 저장은 유지합니다. 업데이트가 3회 미만인 smoke 실행은 서로 다른 업데이트마다 저장합니다.

첫 저장 전에 끊기면 학습 처음부터 재계산합니다. 이후에는 마지막 정상 저장 지점부터 재개하며, 756 업데이트 학습은 최대 약 252 업데이트 분량을 재계산할 수 있습니다. 최근 정상 체크포인트 2개 유지 정책은 그대로여서 삭제된 과거 파일이 Drive 휴지통에 남을 가능성은 있습니다. 저장 빈도를 줄인 것이며 저장 파일의 크기를 줄이거나 영구 삭제로 변경한 것은 아닙니다.

직전 5-update/10분 저장 버전은 저장 주기만 변경한 경우 같은 RUN_NAME으로 기존 체크포인트에서 이어갈 수 있습니다. 모델·학습률·epoch·데이터·환경 등은 같아야 합니다. 실행 중인 셀에는 로컬 수정이 반영되지 않으므로 중지/세션 재시작 후 새 노트북을 실행하세요. 기존 실행에서 이미 생성된 파일은 그대로 두며, 지나간 저장 지점을 다시 저장하지 않습니다.

1 epoch 새 학습의 기본 RUN_NAME은 `qwen38_27b_pro_1epoch_run01`입니다. 기존 3 epoch 실행과 별도 폴더에서 처음부터 학습하며 기존 체크포인트는 삭제하지 않습니다. 같은 Colab 런타임의 원본 모델 다운로드 캐시는 재사용합니다. 이전 실행을 재개하려면 원래 설정의 노트북을 사용하세요. Pro+ 백그라운드 실행이나 일정한 최대 세션 시간을 가정하지 않습니다. [Colab 공식 FAQ](https://research.google.com/colaboratory/intl/en-GB/faq.html)

Drive에 영구 저장하고 flush/fsync, 체크섬, 완료 마커로 검사하지만 Drive 원격 동기화 전 장애까지 보장하지 않습니다. 같은 실행을 여러 세션에서 동시에 실행하지 마세요. 설정·데이터·패키지·코드 변경은 새 RUN_NAME으로 실행합니다. CUDA 커널이나 GPU가 달라지면 결과가 비트 단위로 같지는 않을 수 있습니다.

## 검증과 개발

`runtime.py`를 수정하면 `python version6/build_notebook.py`로 노트북을 재생성합니다.
`python -m unittest discover -s version6 -p test_resume.py -v`는 저장 중단/손상 복구, 문항별 캐시 재개, RNG·optimizer 모의 복구, 설정 충돌, 노트북 구문 및 내장 코드 일치를 검사합니다.
**27B GPU 학습·Colab Drive 동기화·Kaggle 제출은 이 로컬 환경에서 실행하지 않았습니다.**

공식 근거: [모델 카드](https://huggingface.co/Qwen/Qwen3.8-27B), [고정 설정](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json).
