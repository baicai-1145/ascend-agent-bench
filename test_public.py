import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

import bench
import session


class PilotTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parent / '.tmp'
        base.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.work = self.out / 'work'
        self.work.mkdir()
        (self.work / 'solution.py').write_text('pass')

    def rpc(self, script, budget=4, checkpoints=()):
        preamble = """import json,sys
send=lambda kind, **k: print(json.dumps(dict(type=kind, **k)), flush=True)
assert json.loads(input())['message']=='task'
"""
        return session.run([sys.executable, '-I', '-u', '-c', preamble + script], {}, self.work,
                           self.out, 'task', budget, idle_limit=1, checkpoints=checkpoints)

    def test_retry_compaction_not_a_stop(self):
        result = self.rpc("""
send('message_end', message={'role':'assistant','stopReason':'error'})
send('agent_end',willRetry=True)
send('auto_retry_start')
send('auto_retry_end',success=True)
send('auto_compaction_start')
send('auto_compaction_end')
send('message_end',message={'role':'assistant','stopReason':'stop','usage':{'output':7}})
send('agent_settled',aborted=False)
""")
        self.assertEqual(result['continues'], 0)
        self.assertEqual(result['usage'], {'output': 7})
        self.assertEqual(result['reason'], 'unchanged_submission')
        self.assertEqual(len(list((self.out / 'snapshots').glob('*.py'))), 1)

    def test_aborted_not_continued(self):
        with self.assertRaisesRegex(RuntimeError, 'abnormal'):
            self.rpc("send('agent_settled',aborted=True)")
        ledger = json.loads((self.out / 'session.json').read_text())
        self.assertEqual((ledger['reason'], ledger['continues']), ('error', 0))

    def test_budget_even_with_partial_line(self):
        result = self.rpc("print('{',end='',flush=True); input()", .4, (.1, .2))
        self.assertEqual(result['reason'], 'budget')
        self.assertEqual([s['label'] for s in result['snapshots']], ['initial', '0.1s', '0.2s', 'final'])
        self.assertLess(result['wall_s'], 3)

    def test_reject_links_fifo_and_oversize(self):
        path = self.work / 'other'
        path.symlink_to(self.work / 'solution.py')
        with self.assertRaises(OSError):
            session.read_regular(self.work, path.name, 10)
        path.unlink()
        os.mkfifo(path)
        with self.assertRaises(ValueError):
            session.read_regular(self.work, path.name, 10)
        path.unlink()
        os.link(self.work / 'solution.py', path)
        with self.assertRaises(ValueError):
            session.read_regular(self.work, path.name, 10)
        path.unlink()
        with self.assertRaises(ValueError):
            session.read_regular(self.work, 'solution.py', 2)

    def test_correctness_gates_latency(self):
        from example import solution, starter
        good = bench.measure(solution.forward, (17, 256), 109, 'cpu', 2)
        self.assertTrue(good['passed'])
        self.assertGreater(good['median_us'], 0)
        bad = bench.measure(starter.forward, (17, 256), 109, 'cpu', 2)
        self.assertFalse(bad['passed'])
        self.assertGreater(bad['bad_residuals'], 0)
        self.assertNotIn('median_us', bad)

    def test_nonfinite_never_passes(self):
        def invalid(x, residual, weight, eps):
            return torch.full_like(x, float('nan')), residual
        self.assertEqual(bench.measure(invalid, (3, 32), 5, 'cpu', 1)['error'], 'non-finite output')


if __name__ == '__main__':
    unittest.main()
