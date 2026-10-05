"""Embedded into version6.ipynb. No hosted inference or training API."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import uuid

SCHEMA = 1
CHOICES = 'abcd'


def checkpoint_steps(total_updates, count=3):
    if total_updates < 1 or count < 1:
        raise ValueError('업데이트 수와 저장 횟수는 양수여야 합니다.')
    return sorted({(total_updates * i + count - 1) // count for i in range(1, count + 1)})


def resume_manifest(saved, current):
    # Explicit compatibility for the immediately previous scheduling implementation.
    # Keep the original signature so existing checkpoints and prediction caches work.
    previous_code = '1576fd22b6d33f8656272ba5b5b0447f6fdeff472fa8d50dae9ce861824bd901'
    schedule_keys = {'save_every_updates', 'save_every_seconds', 'checkpoint_count'}
    def training_identity(manifest):
        return {**{k: v for k, v in manifest.items() if k not in {'code', 'cfg'}},
                'cfg': {k: v for k, v in manifest['cfg'].items() if k not in schedule_keys}}
    if (saved['code'] not in {previous_code, current['code']}
            or training_identity(saved) != training_identity(current)):
        raise RuntimeError('학습 설정/데이터/환경/코드 변경 감지. 새 RUN_NAME을 사용하세요.')
    return saved


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with open(temp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def write_json(path, value):
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, indent=2,
                                  allow_nan=False).encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def bind_manifest(path, value):
    if Path(path).exists():
        if read_json(path) != value:
            raise RuntimeError(f'설정/데이터/환경 변경 감지: {path}. 새 RUN_NAME을 사용하세요.')
    else:
        write_json(path, value)


class RowCache:
    """One committed record per item; corrupt/incomplete rows are recomputed."""
    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        bind_manifest(self.root / 'manifest.json', identity)
        self.signature = digest(identity)

    def get(self, index, item_id):
        path = self.root / f'{index:08d}.json'
        try:
            box = read_json(path)
            value = box['value']
            if (box['sha256'] == digest(value) and value['signature'] == self.signature
                    and value['id'] == str(item_id)):
                return value['result']
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def put(self, index, item_id, result):
        value = {'signature': self.signature, 'id': str(item_id), 'result': result}
        write_json(self.root / f'{index:08d}.json', {'value': value, 'sha256': digest(value)})


class Checkpoints:
    """Immutable generations + checksum/commit marker. Retain two good generations."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def candidates(self):
        return sorted(self.root.glob('checkpoint-*.json'), reverse=True)

    def verified(self, marker):
        meta = read_json(marker)
        path = self.root / meta['file']
        if path.parent != self.root or not path.is_file():
            raise ValueError('Invalid checkpoint path')
        if file_hash(path) != meta['sha256']:
            raise ValueError('Checkpoint checksum mismatch')
        return path

    def load(self, load_fn):
        markers = self.candidates()
        for marker in markers:
            try:
                path = self.verified(marker)
                state = load_fn(path)
                print('체크포인트 복원:', path.name)
                return state
            except (OSError, ValueError, RuntimeError, EOFError, KeyError) as error:
                print('손상/미완료 체크포인트 제외:', marker.name, type(error).__name__)
        if markers:
            raise RuntimeError('정상 체크포인트가 없습니다. 자동으로 처음부터 덮어쓰지 않습니다.')
        return None

    def save(self, state, save_fn):
        serial = max([int(p.stem.split('-')[1]) for p in self.candidates()] + [0]) + 1
        name = f'checkpoint-{serial:08d}-{uuid.uuid4().hex[:8]}'
        path = self.root / (name + '.pt')
        temp = self.root / (name + '.tmp')
        with open(temp, 'wb') as f:
            save_fn(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        checksum = file_hash(path)
        write_json(self.root / (name + '.json'), {'file': path.name, 'sha256': checksum})
        # Read back before pruning. Never remove the previous good generation first.
        self.verified(self.root / (name + '.json'))
        good = 0
        for marker in self.candidates():
            try:
                old = self.verified(marker)
            except (OSError, ValueError, KeyError):
                continue
            good += 1
            if good > 2:
                marker.unlink()
                old.unlink()


def resolve_image(root, value):
    root = Path(root).resolve()
    path = (root / str(value).replace('\\', '/')).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'이미지 경로 오류: {value}')
    return str(path)


def load_frame(root, filename, labeled=False):
    import pandas as pd
    frame = pd.read_csv(Path(root) / filename, dtype={'id': str})
    columns = ['id', 'path', 'question', *CHOICES] + (['answer'] if labeled else [])
    if not set(columns) <= set(frame.columns):
        raise ValueError(f'{filename}: 필수 컬럼 누락')
    frame = frame[columns].copy()
    if frame.empty or not frame.id.is_unique or frame.isna().any().any():
        raise ValueError(f'{filename}: 빈 데이터/중복 ID/결측값')
    if any(frame[c].astype(str).str.strip().eq('').any() for c in columns):
        raise ValueError(f'{filename}: 빈 문자열')
    if labeled:
        frame['answer'] = frame.answer.str.strip().str.lower()
        if not frame.answer.isin(list(CHOICES)).all():
            raise ValueError('answer는 a/b/c/d여야 합니다.')
    frame['_image_path'] = frame.path.map(lambda p: resolve_image(root, p))
    return frame


def image_groups(frame):
    from PIL import Image, ImageOps
    from tqdm.auto import tqdm
    hashes = {}
    for path in tqdm(frame._image_path.unique(), desc='이미지 무결성/그룹 확인'):
        with Image.open(path) as raw:
            img = ImageOps.exif_transpose(raw).convert('RGB')
            h = hashlib.sha256(str(img.size).encode())
            h.update(img.tobytes())
            hashes[path] = h.hexdigest()
    return frame._image_path.map(hashes)


def option_order(seed, epoch, index, probability):
    rng = random.Random(seed + epoch * 1000000007 + index)
    order = list(range(4))
    if rng.random() < probability:
        shift = rng.randint(1, 3)
        order = order[shift:] + order[:shift]
    return order


class Experiment:
    def __init__(self, cfg, data_root, run_root, model_path):
        import numpy as np
        import torch
        import importlib.metadata as metadata
        self.np, self.torch = np, torch
        self.cfg = dict(cfg)
        self.root, self.data_root = Path(run_root), Path(data_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.checkpoints = Checkpoints(self.root / 'checkpoints')
        self.train_df = load_frame(data_root, 'train.csv', labeled=True)
        self.train_df['_group'] = image_groups(self.train_df)
        identity = self.train_df.drop(columns='_image_path').to_dict('records')
        packages = ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'numpy', 'pandas', 'pillow']
        manifest = {'schema': SCHEMA, 'code': file_hash(__file__), 'cfg': cfg, 'train': digest(identity),
                    'packages': {p: metadata.version(p) for p in packages}}
        manifest_path = self.root / 'manifest.json'
        if manifest_path.exists():
            manifest = resume_manifest(read_json(manifest_path), manifest)
        else:
            bind_manifest(manifest_path, manifest)
        self.signature = digest(manifest)
        groups = np.asarray(self.train_df['_group'].unique(), dtype=object).copy()
        if len(groups) < 2:
            raise ValueError('학습/검증 이미지 그룹이 2개 이상 필요합니다.')
        np.random.default_rng(cfg['seed']).shuffle(groups)
        n = min(len(groups)-1, max(1, round(len(groups)*cfg['valid_ratio'])))
        mask = self.train_df['_group'].isin(groups[:n])
        self.train = self.train_df.loc[~mask].reset_index(drop=True)
        self.valid = self.train_df.loc[mask].reset_index(drop=True)
        if cfg['smoke_only']:
            self.train, self.valid = self.train.head(8), self.valid.head(4)
        split = {'train': self.train.id.tolist(), 'valid': self.valid.id.tolist()}
        bind_manifest(self.root / 'split.json', split)
        random.seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
        self.load_model(model_path)
        self.state = {'signature': self.signature, 'epoch': 0, 'cursor': 0, 'step': 0,
                      'phase': 'eval', 'best': None, 'history': [], 'loss_sum': 0.0}
        print('학습 / 검증:', len(self.train), len(self.valid))

    def load_model(self, path):
        from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        torch, cfg = self.torch, self.cfg
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        ip = self.processor.image_processor
        ip.size = {'shortest_edge': cfg['min_pixels'], 'longest_edge': cfg['max_pixels']}
        ip.min_pixels, ip.max_pixels = cfg['min_pixels'], cfg['max_pixels']
        self.processor.tokenizer.padding_side = 'left'
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        ids = [self.processor.tokenizer.encode(c, add_special_tokens=False) for c in CHOICES]
        if any(len(x) != 1 for x in ids):
            raise ValueError('선지 문자는 각각 한 토큰이어야 합니다.')
        self.choice_ids = [x[0] for x in ids]
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        base = AutoModelForImageTextToText.from_pretrained(path, local_files_only=True,
                    trust_remote_code=False, quantization_config=quant, dtype=torch.bfloat16,
                    device_map={'': 0}, attn_implementation='sdpa')
        base.config.use_cache = False
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                               gradient_checkpointing_kwargs={'use_reentrant': False})
        # PEFT upcasts frozen embeddings/head to fp32; the 248k vocabulary is large.
        # Keep these frozen matrices in bf16 while CE and LoRA remain full precision.
        base.get_input_embeddings().to(dtype=torch.bfloat16)
        base.get_output_embeddings().to(dtype=torch.bfloat16)
        projections = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj',
                       'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj'}
        targets = [name for name, module in base.named_modules()
                   if 'language_model' in name.split('.') and name.rsplit('.', 1)[-1] in projections
                   and hasattr(module, 'in_features')]
        if not targets:
            raise RuntimeError('언어 모델의 LoRA 대상 모듈을 찾지 못했습니다.')
        lora = LoraConfig(r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'], lora_dropout=0.05,
                          bias='none', task_type='CAUSAL_LM', target_modules=targets)
        self.model = get_peft_model(base, lora)
        self.model.print_trainable_parameters()
        self.choice_tensor = torch.tensor(self.choice_ids, device='cuda')
        bind_manifest(self.root / 'lora_targets.json', targets)

    def encode(self, row, order):
        from PIL import Image, ImageOps
        cfg = self.cfg
        text = str(row['question']) + '\n' + '\n'.join(
            f'({CHOICES[i]}) {row[CHOICES[j]]}' for i, j in enumerate(order))
        text += '\n정답을 반드시 a, b, c, d 중 하나의 소문자 한 글자로만 출력하세요.'
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text':
                'You are a helpful visual question answering assistant. Answer using exactly one letter among a, b, c, or d. No explanation.'}]},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False,
                         add_generation_prompt=True, enable_thinking=False)
        with Image.open(row['_image_path']) as raw:
            img = ImageOps.exif_transpose(raw).convert('RGB')
        enc = self.processor(text=[prompt], images=[img], add_special_tokens=False, return_tensors='pt')
        if enc['input_ids'].shape[1] > cfg['max_length']:
            raise ValueError(f'{row["id"]}: 입력 길이 초과. 새 실행에서 설정을 조정하세요.')
        return {k: v.to('cuda') for k, v in enc.items()}

    def forward(self, row, order):
        # Only the final prompt position is projected to the large vocabulary.
        # CE against the gold next token is the same answer-only objective as v5.
        inputs = self.encode(row, order)
        with self.torch.autocast('cuda', dtype=self.torch.bfloat16):
            out = self.model(**inputs, use_cache=False, logits_to_keep=1)
        return out.logits[:, -1, :].float()

    def cpu_adapter(self):
        from peft import get_peft_model_state_dict
        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model).items()}

    def set_adapter(self, weights):
        from peft import set_peft_model_state_dict
        result = set_peft_model_state_dict(self.model, weights)
        if result.unexpected_keys:
            raise ValueError(f'Unexpected adapter keys: {result.unexpected_keys}')

    def adapter_fingerprint(self):
        h = hashlib.sha256()
        for name, tensor in sorted(self.cpu_adapter().items()):
            h.update(name.encode())
            h.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            h.update(tensor.contiguous().view(self.torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def rng_state(self):
        return {'python': random.getstate(), 'numpy': self.np.random.get_state(),
                'torch': self.torch.get_rng_state(), 'cuda': self.torch.cuda.get_rng_state_all()}

    def restore_rng(self, state):
        random.setstate(state['python'])
        self.np.random.set_state(state['numpy'])
        self.torch.set_rng_state(state['torch'])
        self.torch.cuda.set_rng_state_all(state['cuda'])

    def save(self):
        payload = {'state': self.state, 'adapter': self.cpu_adapter(), 'rng': self.rng_state(),
                   'optimizer': self.optimizer.state_dict(), 'scheduler': self.scheduler.state_dict()}
        self.checkpoints.save(payload, self.torch.save)
        print(f'Drive 저장 완료: epoch={self.state["epoch"]}, '
              f'update={self.state["step"]}, 다음 위치={self.state["cursor"]}')

    def row_predictions(self, frame, tag, model_tag, shifts=(0,)):
        from tqdm.auto import tqdm
        rows = frame.drop(columns='_image_path').to_dict('records')
        cache = RowCache(self.root / 'predictions' / tag,
                         {'run': self.signature, 'model': model_tag, 'rows': digest(rows), 'shifts': list(shifts)})
        self.model.eval()
        results = []
        for i in tqdm(range(len(frame)), desc=tag):
            row = frame.iloc[i]
            saved = cache.get(i, row['id'])
            if saved is None:
                probabilities = self.np.zeros(4, dtype=float)
                loss = None
                with self.torch.inference_mode():
                    for shift in shifts:
                        order = list(range(4))[shift:] + list(range(4))[:shift]
                        logits = self.forward(row, order)
                        p = logits[0, self.choice_tensor].softmax(-1).cpu().numpy()
                        for pos, original in enumerate(order):
                            probabilities[original] += float(p[pos]) / len(shifts)
                        if 'answer' in row and shift == 0:
                            gold = self.torch.tensor([self.choice_ids[CHOICES.index(row['answer'])]], device='cuda')
                            loss = float(self.torch.nn.functional.cross_entropy(logits, gold))
                saved = {'prediction': CHOICES[int(probabilities.argmax())],
                         'probabilities': probabilities.tolist(), 'loss': loss}
                cache.put(i, row['id'], saved)
            results.append(saved)
        return results

    def evaluate_epoch(self):
        epoch = self.state['epoch']
        weights_hash = self.adapter_fingerprint()
        results = self.row_predictions(self.valid, f'epoch-{epoch:02d}-{weights_hash[:16]}', weights_hash)
        loss = sum(r['loss'] for r in results) / len(results)
        acc = sum(r['prediction'] == a for r, a in zip(results, self.valid.answer)) / len(results)
        if not math.isfinite(loss):
            raise FloatingPointError('검증 loss가 유한하지 않습니다.')
        metrics = {'epoch': epoch, 'valid_loss': loss, 'valid_accuracy': acc, 'step': self.state['step']}
        best = self.state['best']
        if best is None or (acc, -loss) > (best['valid_accuracy'], -best['valid_loss']):
            # Immutable best adapter generations; pointer only committed in checkpoint.
            name = f'best-epoch-{epoch:02d}-{uuid.uuid4().hex[:8]}'
            folder = self.root / 'adapters' / name
            self.model.save_pretrained(folder, safe_serialization=True)
            self.processor.save_pretrained(folder)
            files = {p.name: file_hash(p) for p in folder.iterdir() if p.is_file()}
            write_json(folder / 'complete.json', files)
            self.state['best'] = {**metrics, 'folder': name, 'files': files}
        self.state['history'].append(metrics)
        print(metrics)

    def run_training(self):
        from transformers import get_linear_schedule_with_warmup
        from tqdm.auto import tqdm
        torch, cfg = self.torch, self.cfg
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        epochs = 1 if cfg['smoke_only'] else cfg['epochs']
        updates = epochs * math.ceil(len(self.train) / cfg['grad_accum'])
        save_steps = checkpoint_steps(updates, cfg['checkpoint_count'])
        print('전체 학습 체크포인트 저장 업데이트:', save_steps)
        self.optimizer = torch.optim.AdamW(trainable, lr=cfg['learning_rate'], weight_decay=0.01)
        self.scheduler = get_linear_schedule_with_warmup(self.optimizer,
                                 min(updates-1, max(1, round(updates*0.05))), updates)
        restored = self.checkpoints.load(lambda p: torch.load(p, map_location='cpu', weights_only=False))
        if restored is not None:
            if restored['state']['signature'] != self.signature:
                raise RuntimeError('체크포인트 설정 불일치')
            self.state = restored['state']
            self.set_adapter(restored['adapter'])
            self.optimizer.load_state_dict(restored['optimizer'])
            self.scheduler.load_state_dict(restored['scheduler'])
            self.restore_rng(restored['rng'])
            del restored
        print('앞으로 남은 저장 업데이트:', [s for s in save_steps if s > self.state['step']])
        while self.state['phase'] != 'done':
            if self.state['phase'] == 'eval':
                # Validation completion is small JSON, not another large checkpoint.
                # Key by exact model weights so rollback cannot reuse another model's state.
                weights_hash = self.adapter_fingerprint()
                eval_cache = RowCache(self.root / 'epoch_states' / weights_hash,
                                     {'run': self.signature, 'weights': weights_hash})
                eval_id = f'epoch-{self.state["epoch"]}-step-{self.state["step"]}'
                finished = eval_cache.get(self.state['epoch'], eval_id)
                if finished is not None:
                    self.state = finished
                else:
                    epoch = self.state['epoch']
                    rng = self.rng_state()
                    self.evaluate_epoch()
                    self.restore_rng(rng)
                    if epoch >= epochs:
                        self.state['phase'] = 'done'
                    else:
                        self.state.update(epoch=epoch+1, cursor=0, phase='train', loss_sum=0.0)
                    eval_cache.put(epoch, eval_id, self.state)
                write_json(self.root / 'history.json', self.state['history'])
                continue
            epoch = self.state['epoch']
            order = self.np.random.default_rng(cfg['seed']+epoch).permutation(len(self.train))
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            start = self.state['cursor']
            for cursor in tqdm(range(start, len(order), cfg['grad_accum']), desc=f'epoch {epoch} / 재개 {start}'):
                end = min(cursor + cfg['grad_accum'], len(order))
                for pos in range(cursor, end):
                    index = int(order[pos])
                    row = self.train.iloc[index]
                    permutation = option_order(cfg['seed'], epoch, index, cfg['augment_probability'])
                    gold_letter = permutation.index(CHOICES.index(row['answer']))
                    gold = torch.tensor([self.choice_ids[gold_letter]], device='cuda')
                    logits = self.forward(row, permutation)
                    loss = torch.nn.functional.cross_entropy(logits, gold)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('NaN/Inf loss. 마지막 정상 체크포인트부터 재실행하세요.')
                    (loss / (end-cursor)).backward()
                    self.state['loss_sum'] += float(loss.detach())
                    del logits, loss
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.state['cursor'] = end
                self.state['step'] += 1
                if end == len(order):
                    self.state['phase'] = 'eval'
                if self.state['step'] in save_steps:
                    self.save()
        write_json(self.root / 'history.json', self.state['history'])
        write_json(self.root / 'best_metrics.json', self.state['best'])
        del self.optimizer, self.scheduler
        torch.cuda.empty_cache()

    def restore_best(self):
        from peft.utils.save_and_load import load_peft_weights
        best = self.state['best']
        if best is None or self.state['phase'] != 'done':
            raise RuntimeError('학습 완료 및 최적 모델 선택이 먼저 필요합니다.')
        folder = self.root / 'adapters' / best['folder']
        for name, checksum in best['files'].items():
            if file_hash(folder / name) != checksum:
                raise RuntimeError('최적 어댑터 무결성 검사 실패')
        self.set_adapter(load_peft_weights(str(folder), device='cpu'))
        self.model.eval()
        self.model.gradient_checkpointing_disable()
        self.best_tag = digest(best)
        print('최적 모델:', best['folder'], best['valid_accuracy'])

    def select_inference(self):
        import pandas as pd
        self.restore_best()
        settings = [(0,)]
        if self.cfg['compare_option_ensemble']:
            settings.append((0, 1, 2, 3))
        scores = []
        reports = []
        for shifts in settings:
            results = self.row_predictions(self.valid, 'best-valid-' + str(len(shifts)), self.best_tag, shifts)
            report = self.valid[['id', 'path', 'question', *CHOICES, 'answer']].copy()
            report['prediction'] = [r['prediction'] for r in results]
            report['correct'] = report.prediction == report.answer
            scores.append(float(report.correct.mean()))
            reports.append(report)
        # Ties prefer the cheaper single view. No test labels are consulted.
        selected = max(range(len(scores)), key=lambda i: scores[i])
        self.shifts = settings[selected]
        self.inference_policy = {'shifts': list(self.shifts), 'valid_accuracies': scores, 'model': self.best_tag}
        write_json(self.root / 'inference_policy.json', self.inference_policy)
        report = reports[selected]
        atomic_bytes(self.root / 'validation_predictions.csv', report.to_csv(index=False).encode('utf-8-sig'))
        atomic_bytes(self.root / 'validation_wrong.csv', report.loc[~report.correct].to_csv(index=False).encode('utf-8-sig'))
        print('검증 기준 추론 방식:', self.inference_policy)

    def submit(self):
        import pandas as pd
        if self.cfg['smoke_only']:
            print('SMOKE_ONLY: 제출 파일 생성 생략')
            return
        frame = load_frame(self.data_root, 'test.csv')
        frame['_group'] = image_groups(frame)  # Invalidates cache if test image contents change.
        results = self.row_predictions(frame, 'test-' + str(len(self.shifts)), self.best_tag, self.shifts)
        predicted = dict(zip(frame.id, [r['prediction'] for r in results]))
        submission = pd.read_csv(self.data_root / 'sample_submission.csv', dtype={'id': str})
        if (not {'id', 'answer'} <= set(submission.columns) or not submission.id.is_unique
                or set(submission.id) != set(frame.id)):
            raise ValueError('sample_submission ID 불일치')
        submission['answer'] = submission.id.map(predicted)
        if not submission.answer.isin(list(CHOICES)).all():
            raise ValueError('잘못된 제출 답안')
        atomic_bytes(self.root / 'submission.csv', submission.to_csv(index=False).encode())
        print('제출 파일:', self.root / 'submission.csv')
