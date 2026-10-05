"""Offline persistence/fault tests; no model download required."""
import json
from pathlib import Path
import pickle
import random
import tempfile
import unittest

from runtime import Checkpoints, RowCache, bind_manifest, checkpoint_steps, option_order, read_json, resume_manifest


class ResumeTests(unittest.TestCase):
    def test_three_checkpoints_across_all_epochs(self):
        self.assertEqual(checkpoint_steps(756), [252, 504, 756])
        self.assertEqual(checkpoint_steps(2268), [756, 1512, 2268])
        self.assertEqual(checkpoint_steps(10), [4, 7, 10])
        self.assertEqual(checkpoint_steps(1), [1])
        self.assertEqual(checkpoint_steps(2), [1, 2])
        self.assertEqual([s for s in checkpoint_steps(756) if s > 300], [504, 756])
        self.assertEqual([s for s in checkpoint_steps(756) if s > 756], [])
        with self.assertRaises(ValueError):
            checkpoint_steps(0)

    def test_only_schedule_change_can_resume_previous_code(self):
        previous = '1576fd22b6d33f8656272ba5b5b0447f6fdeff472fa8d50dae9ce861824bd901'
        saved = {'code': previous, 'schema': 1, 'train': 'same-data', 'packages': {'torch': 'same'},
                 'cfg': {'epochs': 1, 'lr': 1e-5, 'save_every_updates': 5, 'save_every_seconds': 600}}
        current = {**saved, 'code': 'current', 'cfg': {'epochs': 1, 'lr': 1e-5, 'checkpoint_count': 3}}
        self.assertEqual(resume_manifest(saved, current), saved)
        for changed in ({**current, 'train': 'different'},
                        {**current, 'cfg': {**current['cfg'], 'epochs': 3}},
                        {**current, 'packages': {'torch': 'changed'}}):
            with self.assertRaises(RuntimeError):
                resume_manifest(saved, changed)
        with self.assertRaises(RuntimeError):
            resume_manifest({**saved, 'code': 'unknown-code'}, current)

    def test_validation_completion_state_avoids_extra_large_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = Checkpoints(Path(tmp) / 'checkpoints')
            for step in checkpoint_steps(756):
                cp.save({'step': step, 'phase': 'eval' if step == 756 else 'train'}, pickle.dump)
            markers = cp.candidates()
            cache = RowCache(Path(tmp) / 'epoch_states', {'weights': 'final-adapter', 'run': 'same-run'})
            done = {'epoch': 1, 'step': 756, 'phase': 'done', 'best': {'folder': 'best-1'}}
            cache.put(1, 'epoch-1-step-756', done)
            self.assertEqual(cache.get(1, 'epoch-1-step-756'), done)
            self.assertIsNone(cache.get(1, 'epoch-1-step-504'))
            self.assertEqual(markers, cp.candidates())

    def test_checkpoint_interruption_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = Checkpoints(tmp)
            for step in (1, 2, 3):
                cp.save({'step': step, 'optimizer': {'momentum': step / 10}}, pickle.dump)
            self.assertEqual(len(cp.candidates()), 2)
            def load(p):
                with open(p, 'rb') as f:
                    return pickle.load(f)
            self.assertEqual(cp.load(load)['step'], 3)
            # Death while writing produces no committed marker; old state survives.
            def fail(value, f):
                f.write(b'partial')
                raise RuntimeError('simulated disconnect')
            with self.assertRaises(RuntimeError):
                cp.save({'step': 4}, fail)
            self.assertEqual(cp.load(load)['step'], 3)
            latest = cp.candidates()[0]
            (Path(tmp) / read_json(latest)['file']).write_bytes(b'corrupt')
            self.assertEqual(cp.load(load)['step'], 2)

    def test_rows_resume_and_invalidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = RowCache(tmp, {'model': 'a', 'dataset': 'v1'})
            calls = []
            def infer(cache, limit):
                for i in range(limit):
                    if cache.get(i, f'id-{i}') is None:
                        calls.append(i)
                        cache.put(i, f'id-{i}', {'prediction': 'abcd'[i % 4]})
            infer(cache, 3)
            infer(RowCache(tmp, {'model': 'a', 'dataset': 'v1'}), 5)
            self.assertEqual(calls, list(range(5)))
            (Path(tmp) / '00000002.json').write_text('{broken')
            infer(cache, 5)
            self.assertEqual(calls, [0, 1, 2, 3, 4, 2])
            self.assertIsNone(cache.get(1, 'wrong-id'))
            with self.assertRaises(RuntimeError):
                RowCache(tmp, {'model': 'b', 'dataset': 'v1'})

    def test_rng_cursor_and_optimizer_resume_matches_uninterrupted(self):
        # Simulate dropout-like randomness and momentum at optimizer boundaries.
        def advance(state, stop):
            random.setstate(state['rng'])
            for i in range(state['cursor'], stop):
                gradient = (i + 1) * random.random()
                state['momentum'] = 0.9 * state['momentum'] + gradient
                state['weight'] -= 0.01 * state['momentum']
                state['cursor'] = i + 1
            state['rng'] = random.getstate()
            return state
        random.seed(42)
        initial = dict(cursor=0, weight=1.0, momentum=0.0, rng=random.getstate())
        full = advance(initial.copy(), 20)
        with tempfile.TemporaryDirectory() as tmp:
            cp = Checkpoints(tmp)
            cp.save(advance(initial.copy(), 7), pickle.dump)
            def load(p):
                with open(p, 'rb') as f:
                    return pickle.load(f)
            resumed = advance(cp.load(load), 20)
            self.assertEqual(full, resumed)

    def test_permutation_mapping_and_config_guard(self):
        for epoch in range(3):
            for i in range(30):
                a = option_order(42, epoch, i, 0.5)
                self.assertEqual(a, option_order(42, epoch, i, 0.5))
                self.assertEqual(sorted(a), [0, 1, 2, 3])
                for original in range(4):
                    self.assertEqual(a[a.index(original)], original)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'manifest.json'
            bind_manifest(p, {'lr': 1e-5})
            bind_manifest(p, {'lr': 1e-5})
            with self.assertRaises(RuntimeError):
                bind_manifest(p, {'lr': 2e-5})

    def test_notebook_embeds_exact_runtime_and_compiles(self):
        root = Path(__file__).resolve().parent
        nb = json.loads((root.parent / 'version6.ipynb').read_text(encoding='utf-8'))
        found = False
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            src = ''.join(cell['source'])
            if src.startswith('%%writefile'):
                src = src.split('\n', 1)[1]
                self.assertEqual(src, (root / 'runtime.py').read_text(encoding='utf-8'))
                found = True
            if src.startswith('%pip'):
                continue
            compile(src, '<notebook-cell>', 'exec')
        self.assertTrue(found)


if __name__ == '__main__':
    unittest.main()
