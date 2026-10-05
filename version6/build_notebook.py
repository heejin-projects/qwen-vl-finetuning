"""Build the self-contained Colab notebook from the reviewed runtime."""
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parent
cells = []


def add(kind, source):
    source = textwrap.dedent(source).strip() + '\n'
    cell = {'cell_type': kind, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add('markdown', '''
# version6 — Qwen3.8-27B / Colab Pro / 중단 후 재개

`version5`의 Kaggle 0.94072보다 높은 점수를 목표로 하는 실험입니다. 점수 상승은 아직 검증되지 않았습니다.
**공식 `Qwen/Qwen3.8-27B` 가중치를 Colab GPU에 직접 로드합니다. 외부 모델 API는 사용하지 않습니다.**
패키지/공개 가중치 다운로드와 Google Drive 연결에는 인터넷이 필요합니다.

- Colab **Pro의 A100 40GB 이상 + 높은 RAM** 기준입니다. Pro 가입 여부로 GPU 메모리를 가정하지 않고 실제 GPU를 검사합니다. T4/L4로 27B 학습을 보장할 수 없어 이 구성에서는 다운로드 전에 중단합니다.
- 4bit NF4 QLoRA, BF16, gradient checkpointing. 전체 학습은 **1 epoch**이며 학습 전/후 모델을 검증합니다.
- `baseline/baseline_colab.ipynb`처럼 Drive 마운트 → 비밀번호 ZIP 해제 → CSV/이미지 로드.
- 결과·체크포인트·완료한 문항은 모두 **Drive**에 기록합니다. `/content`는 영구 저장소가 아닙니다.
- 큰 원본 모델은 **Colab 임시 디스크 `/content/model_cache`**에 저장합니다. 런타임이 삭제되면 모델을 다시 다운로드하고 Drive 체크포인트로 학습을 이어갑니다.
- **재연결 후 같은 설정과 RUN_NAME으로 위부터 실행**하면 자동 복원합니다. 별도 복원 셀은 없습니다.
- 학습은 마지막 정상 체크포인트부터, 검증·추론은 마지막 저장 완료 문항 다음부터 재개합니다.
  저장 전 학습 구간과 계산 중이던 문항은 재계산합니다. 전원이 꺼진 바로 그 연산까지 복원하는 것은 아닙니다.

처음에는 `SMOKE_ONLY=True`로 학습 8개/검증 4개를 점검하세요. 전체 학습은 `False`로 변경합니다.
두 실행의 저장 폴더는 자동으로 분리됩니다. 한 RUN_NAME을 두 세션에서 동시에 실행하지 마세요.
''')
add('markdown', '## 1. 고정 버전 설치\n새 Colab 런타임에서 먼저 실행합니다. 설치가 끝나면 **반드시 런타임 → 세션 다시 시작**을 선택하세요. 그 다음 설치 셀은 건너뛰고 바로 아래 **1-1 환경 검사**부터 실행합니다. NumPy뿐 아니라 SciPy/scikit-learn도 함께 맞춥니다. Colab의 CUDA용 torch는 교체하지 않습니다.')
add('code', '''
import os, sys, subprocess
_V6_INSTALL_PID = os.getpid()
subprocess.run([
    sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
    '--force-reinstall', '--no-cache-dir', '--only-binary=:all:',
    'numpy==2.2.6', 'scipy==1.15.3', 'scikit-learn==1.7.2', 'pandas==2.2.3',
], check=True)
subprocess.run([
    sys.executable, '-m', 'pip', 'install', '-q',
    'transformers==5.17.0', 'peft==0.21.0', 'accelerate==1.15.0',
    'bitsandbytes==0.50.2', 'pillow==11.3.0', 'numpy==2.2.6',
    'scipy==1.15.3', 'scikit-learn==1.7.2', 'pandas==2.2.3',
    'huggingface_hub>=1.0,<2', 'tqdm', 'safetensors',
], check=True)
print('설치 완료. 반드시 런타임 → 세션 다시 시작 후, 설치 셀을 건너뛰고 1-1부터 실행하세요.')
''')
add('markdown', '### 1-1. 재시작 후 환경 검사\n모델 다운로드 전에 실제 NumPy/SciPy 연산과 AutoProcessor import를 검사합니다. 오류가 나면 아래 학습 셀을 실행하지 마세요. 일반 세션 재시작은 Drive 파일을 삭제하지 않습니다.')
add('code', '''
import os
if globals().get('_V6_INSTALL_PID') == os.getpid():
    raise RuntimeError('패키지 설치 직후입니다. 런타임 → 세션 다시 시작 후 이 셀부터 실행하세요.')
import sys
import numpy as np
import scipy
import scipy.linalg
import sklearn
import pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText
assert np.__version__ == '2.2.6' and scipy.__version__ == '1.15.3', '설치 셀을 실행하고 세션을 다시 시작하세요.'
assert sklearn.__version__ == '1.7.2' and pd.__version__ == '2.2.3', '설치 셀을 실행하고 세션을 다시 시작하세요.'
assert np.allclose(scipy.linalg.solve(np.eye(2), np.ones(2)), np.ones(2))
print('Python:', sys.version.split()[0])
print('NumPy:', np.__version__, 'SciPy:', scipy.__version__, 'scikit-learn:', sklearn.__version__)
print('환경 검사 및 AutoProcessor import 완료. 2번부터 계속 실행하세요.')
''')
add('markdown', '## 2. Drive와 실행 설정\nZIP 경로/비밀번호만 데이터에 맞추세요. 학습 설정을 바꾸는 새 실험은 RUN_NAME도 바꿉니다. 원본 모델 약 55GB는 Colab 임시 디스크에 저장합니다. Drive에는 데이터 ZIP과 LoRA/학습 체크포인트/추론 결과를 보관하므로 이 파일들을 위한 여유 공간은 필요합니다. 기존 Drive의 model_cache는 자동으로 삭제하지 않습니다.')
add('code', '''
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
RUN_NAME = 'qwen38_27b_pro_1epoch_run01'
SMOKE_ONLY = False
ZIP_PATH = Path('/content/drive/MyDrive/ssafy-16-2-ai.zip')
DATA_ROOT = Path('/content/version6_data')
DRIVE_ROOT = Path('/content/drive/MyDrive/AI_Challenge/version6')
MODEL_CACHE = Path('/content/model_cache')  # 큰 원본 모델: Colab 임시 디스크
RUN_ROOT = DRIVE_ROOT / (RUN_NAME + ('_smoke' if SMOKE_ONLY else '_full'))
MODEL_ID = 'Qwen/Qwen3.8-27B'
MODEL_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
CFG = dict(
    model_id=MODEL_ID, model_revision=MODEL_REVISION,
    seed=42, smoke_only=SMOKE_ONLY, valid_ratio=0.10,
    min_pixels=256*32*32, max_pixels=768*32*32, max_length=4096,
    epochs=1, learning_rate=1e-5, grad_accum=8,
    lora_r=16, lora_alpha=32, augment_probability=0.5,
    checkpoint_count=3,  # 전체 학습의 1/3, 2/3, 마지막 업데이트
    compare_option_ensemble=True,
)
assert RUN_NAME and Path(RUN_NAME).name == RUN_NAME
assert 0 < CFG['min_pixels'] <= CFG['max_pixels']
assert CFG['checkpoint_count'] >= 1 and CFG['grad_accum'] >= 1 and CFG['epochs'] >= 1
assert 0 < CFG['valid_ratio'] < 1
assert 0 <= CFG['augment_probability'] <= 1
print('영구 저장 위치:', RUN_ROOT)
print('원본 모델 임시 저장 위치:', MODEL_CACHE)
''')
add('markdown', '## 3. GPU 검사와 데이터 압축 해제\n기본 ZIP 구조는 baseline과 같은 `train.csv`, `test.csv`, `sample_submission.csv`, `train/`, `test/`입니다. ZIP 안에 상위 폴더가 있으면 DATA_ROOT를 해당 폴더로 지정하세요. 재연결 시 로컬 데이터만 다시 풉니다.')
add('code', '''
import os, shutil, subprocess, getpass
import torch
assert torch.cuda.is_available(), 'Colab 런타임을 GPU로 설정하세요.'
vram_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
import psutil
ram_gib = psutil.virtual_memory().total / 2**30
print('Colab Pro 하드웨어 검사')
print('GPU:', torch.cuda.get_device_name(0), '| VRAM GiB:', round(vram_gib, 1))
print('시스템 RAM GiB:', round(ram_gib, 1))
print('로컬 디스크 여유 GiB:', round(shutil.disk_usage('/content').free / 2**30, 1))
print('주의: 시스템 RAM/로컬 디스크는 GPU VRAM 및 Google Drive 용량과 별개입니다.')
if vram_gib < 38 or not torch.cuda.is_bf16_supported():
    raise RuntimeError(
        'Colab Pro도 특정 GPU를 보장하지 않습니다. 현재 GPU로 이 Qwen3.8-27B 학습 구성을 '
        '진행하지 않습니다. 런타임 유형 변경에서 A100을 선택하세요. '
        'A100을 배정받을 수 없다면 이 세션에서는 멈추고 나중에 다시 연결하세요. '
        '다른 모델로 자동 교체하지 않으며 CPU offload로 학습을 강행하지 않습니다.'
    )
if ram_gib < 40:
    print('높은 RAM 런타임을 권장합니다. 실제 CPU 메모리 여유는 모델 로드 시 확인해야 합니다.')
print('학습 체크포인트: 전체 진행의 1/3, 2/3, 마지막 지점에서 총 3회. 문항별 추론 저장은 유지됩니다.')
assert ZIP_PATH.is_file(), f'ZIP 경로를 확인하세요: {ZIP_PATH}'
if not shutil.which('7z'):
    subprocess.run(['apt-get', '-qq', 'update'], check=True)
    subprocess.run(['apt-get', '-qq', 'install', '-y', 'p7zip-full'], check=True)
DATA_ROOT.mkdir(parents=True, exist_ok=True)
archive_identity = f'{ZIP_PATH}:{ZIP_PATH.stat().st_size}:{ZIP_PATH.stat().st_mtime_ns}'
extracted = DATA_ROOT / '.version6_extracted'
if not extracted.exists() or extracted.read_text() != archive_identity:
    password = getpass.getpass('ZIP 비밀번호 (없으면 Enter): ')
    args = ['7z', 'x', '-y', '-o' + str(DATA_ROOT), str(ZIP_PATH), '-p' + password]
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    del args, password
    if result.returncode:
        raise RuntimeError('압축 해제 실패: ZIP 비밀번호, 파일, 저장 공간을 확인하세요.')
    extracted.write_text(archive_identity)
for name in ['train.csv', 'test.csv', 'sample_submission.csv']:
    assert (DATA_ROOT / name).is_file(), f'{name} 없음: ZIP 내부 폴더와 DATA_ROOT를 확인하세요.'
print('데이터 준비 완료:', DATA_ROOT)
''')
add('markdown', '## 4. 공개 가중치 다운로드/재사용\n원본 모델을 Google Drive가 아닌 Colab 임시 디스크에 다운로드합니다. 같은 런타임에 남아 있는 캐시는 재사용합니다. 새 런타임에서는 원본 모델을 다시 받아야 하지만 Drive의 학습 상태와 완료 문항은 유지됩니다. 추론 요청을 외부 서비스에 보내지 않습니다. 모델 리비전을 고정하고, 다운로드가 끝나면 이후 모델/프로세서는 로컬 파일만 읽습니다.')
add('code', '''
import os, json, shutil
MODEL_CACHE.mkdir(parents=True, exist_ok=True)
disk = shutil.disk_usage(MODEL_CACHE)
print('모델 저장 위치:', MODEL_CACHE)
print(f'Colab 디스크: 전체 {disk.total / 2**30:.1f} GiB / '
      f'사용 {disk.used / 2**30:.1f} GiB / 남음 {disk.free / 2**30:.1f} GiB')
print('첫 다운로드에는 원본 모델 약 55GB와 추가 여유 공간이 필요합니다. 기존 캐시가 있으면 재사용합니다.')
for key in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE']:
    os.environ.pop(key, None)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['DO_NOT_TRACK'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from huggingface_hub import snapshot_download
MODEL_PATH = snapshot_download(
    repo_id=MODEL_ID, revision=MODEL_REVISION, cache_dir=str(MODEL_CACHE),
    allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model', '*.tiktoken'],
)
model_config = json.loads((Path(MODEL_PATH) / 'config.json').read_text())
assert 'vision_config' in model_config, '이미지를 지원하는 모델이어야 합니다.'
print('모델:', MODEL_ID, 'architecture:', model_config.get('architectures'))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
''')
add('markdown', '## 5. 재개 가능한 실행 코드\n아래 셀에 실행 코드가 포함되어 있습니다. 이 노트북만 Colab에 올리면 되며 별도 runtime.py 업로드는 필요하지 않습니다.')
add('code', '%%writefile /content/version6_runtime.py\n' + (ROOT / 'runtime.py').read_text(encoding='utf-8'))
add('markdown', '## 6. 모델 및 동일 이미지 그룹 검증 분리\n이미지 내용 해시와 CSV, 패키지, 코드, 모델 리비전, 설정이 달라지면 기존 실행과 섞지 않고 중단합니다. dev 데이터는 사용하지 않습니다.')
add('code', '''
import importlib, sys
if '/content' not in sys.path:
    sys.path.insert(0, '/content')
import version6_runtime
importlib.reload(version6_runtime)
experiment = version6_runtime.Experiment(CFG, DATA_ROOT, RUN_ROOT, MODEL_PATH)
''')
add('markdown', '''
## 7. 학습 또는 자동 복원
LoRA + optimizer + scheduler + Python/NumPy/Torch/CUDA RNG + epoch/샘플 위치를 저장합니다.
gradient accumulation이 끝나는 optimizer 경계에서 저장하므로 불완전한 gradient를 복원하지 않습니다.
학습 체크포인트는 전체 optimizer 업데이트의 **1/3, 2/3, 마지막 지점에서 총 3회** 저장합니다.
예: 1 epoch가 756 업데이트라면 **252, 504, 756**에서 저장합니다. 시간 기준 저장은 없습니다.
학습 전/검증 완료 시 큰 체크포인트를 추가로 저장하지 않습니다. 검증 완료 상태는 작은 JSON으로 기록합니다.
소량 점검처럼 업데이트가 3회 미만이면 서로 다른 업데이트마다 저장합니다.
첫 저장 전 끊기면 학습 처음부터, 이후에는 마지막 정상 저장 지점부터 다시 계산합니다.
Drive 저장 완료 시 epoch/update/다음 위치를 출력합니다.
최근 정상 체크포인트 2개를 유지하고, SHA-256과 완료 마커를 검사합니다.
검증 중 종료돼도 해당 epoch의 가중치와 완료 문항이 남습니다.
학습이 이미 끝났으면 완료 상태를 복원하여 학습을 건너뜁니다.
''')
add('code', 'experiment.run_training()')
add('markdown', '''
## 8. 최적 모델 복원 및 추론 방식 검증
학습 전(epoch 0)을 포함해 정확도 우선, 동점이면 loss가 낮은 모델을 선택합니다.
일반 1회 추론과 선지 4회 순환 확률 평균을 비교해 검증 정확도가 더 높은 방식을 선택합니다.
동점이면 빠른 1회 추론을 사용합니다. 검증에 사용한 설정 선택은 검증 점수에 낙관적 편향을 줄 수 있습니다.
`compare_option_ensemble=False`면 4회 비교를 생략합니다(첫 실행 전 설정).
정답 다음 토큰 확률만 계산하며 thinking 모드는 끕니다. 이는 긴 reasoning 생성 실험이 아닙니다.
''')
add('code', 'experiment.select_inference()')
add('markdown', '## 9. test 추론과 Kaggle 제출 파일\n완료 문항은 매번 Drive에 저장합니다. 선지 4회 추론 도중 끊기면 그 문항만 처음부터 다시 계산합니다. sample_submission의 ID 순서대로 저장하고 전체 문항 완료 전에는 제출 파일을 만들지 않습니다.')
add('code', 'experiment.submit()')
add('markdown', '''
## 재접속 / 변경 / 제한
- 새 런타임 → GPU 다시 선택 → 설치 셀 실행 → 세션 재시작 → 1-1부터 실행. 설치 후 단순 세션 재시작은 설치 셀을 건너뜁니다.
- 임시 디스크가 초기화되면 ZIP 재해제/원본 모델 재다운로드/GPU 로딩이 필요합니다. 같은 RUN_NAME/설정의 Drive 체크포인트와 완료 문항으로 재개합니다.
- 기존 Drive에 받은 model_cache 폴더는 이번 코드가 읽거나 삭제하지 않습니다. 용량을 확보할 때 원본 모델 캐시인지 확인하고 해당 폴더만 직접 삭제하세요. 데이터 ZIP과 실행 결과 폴더는 유지하세요.
- Pro의 GPU/사용 가능 시간은 자원 상황과 컴퓨팅 단위 잔액에 따라 달라집니다. Pro+의 백그라운드 실행을 가정하지 않습니다. 브라우저를 닫은 뒤 계속 학습될 것으로 기대하지 마세요.
- 이전 수정본으로 이미 학습했다면 원래 노트북으로 이어가세요. 이번 Pro 수정본은 코드/설정이 달라 기본 RUN_NAME도 별도로 지정했습니다.
- RUN_NAME을 바꾸면 새 학습입니다. 기존 Drive 폴더를 지우지 마세요. 동시에 같은 실행 폴더를 쓰지 마세요.
- 직전 5-update/10분 저장 버전과는 저장 주기만 변경한 경우 기존 체크포인트 재개가 가능합니다. 같은 RUN_NAME과 나머지 설정을 유지하세요. 실행 중인 객체에는 새 코드가 반영되지 않으므로 학습을 중지하고 세션을 다시 시작한 뒤 갱신된 노트북을 실행하세요. 이미 지난 저장 지점은 추가 저장하지 않습니다.
- OOM이면 런타임을 재시작하세요. 픽셀/길이/LoRA 설정을 바꾸려면 RUN_NAME도 바꿉니다.
- 재개는 동일한 학습 순서와 RNG를 복원하지만 CUDA 커널/하드웨어에 따라 비트 단위 일치까지 보장하지 않습니다.
- Drive 서버 반영 전 연결이 끊기면 최근 저장분이 손실될 수 있습니다. 이 코드는 쓰기 완료·체크섬·이전 정상본을 확인하지만 원격 서비스의 내구성을 보장하지 않습니다.
- 체크포인트는 본인이 생성한 파일만 사용하세요 (`torch.load`는 optimizer/RNG 복원에 사용).
- 이 노트북은 GPU에서 end-to-end 실행 검증되지 않았습니다. 먼저 smoke 실행과 강제 재접속을 점검하세요.

공식 참고: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
[고정 모델 설정](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json).
[Colab Pro 자원 안내](https://research.google.com/colaboratory/intl/en-GB/faq.html).
''')
notebook = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'name': 'version6.ipynb'},
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'}}, 'nbformat': 4, 'nbformat_minor': 5}
for i, cell in enumerate(cells):
    cell['id'] = f'version6-{i:02d}'
(ROOT.parent / 'version6.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
print('Built:', ROOT.parent / 'version6.ipynb')
