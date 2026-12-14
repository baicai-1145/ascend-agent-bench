"""Public residual RMSNorm calibration. Only execute trusted submissions."""
import argparse
import json
import runpy
import statistics
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SHAPES = ((17, 256), (511, 1024), (2048, 4096))


def inputs(m, d, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, d, generator=g).bfloat16()
    residual = torch.randn(m, d, generator=g)
    weight = torch.randn(d, generator=g).bfloat16()
    # Keep one low-variance row so the epsilon term affects the answer.
    residual[0] = -x[0].float() + 1e-4
    return x, residual, weight, 1e-6


def reference(x, residual, weight, eps):
    r = (x.double() + residual.double()).float()
    scale = (r.double().square().mean(-1, keepdim=True) + eps).sqrt()
    return ((r.double() / scale) * weight.double()).bfloat16(), r


@torch.no_grad()
def measure(forward, shape, seed, device, repeats):
    host = inputs(*shape, seed)
    expected = reference(*host)
    args = [t.to(device, copy=True) for t in host[:3]] + [host[3]]
    got = forward(*args)
    row = {'shape': shape, 'seed': seed, 'passed': False}
    if not isinstance(got, (list, tuple)) or len(got) != 2:
        return dict(row, error='expected two outputs')
    for result, target in zip(got, expected):
        if (not isinstance(result, torch.Tensor) or result.shape != target.shape or
                result.dtype != target.dtype or result.device != args[0].device):
            return dict(row, error='shape, dtype or device mismatch')
    if any(not torch.equal(a.cpu(), b) for a, b in zip(args[:3], host[:3])):
        return dict(row, error='input mutation')
    y, r = (t.cpu() for t in got)
    if not (torch.isfinite(y).all() and torch.isfinite(r).all()):
        return dict(row, error='non-finite output')
    row['bad_residuals'] = int((r != expected[1]).sum())
    row['bad_outputs'] = int((~torch.isclose(y.float(), expected[0].float(), rtol=.008, atol=1e-5)).sum())
    if row['bad_residuals'] or row['bad_outputs']:
        return row
    row['passed'] = True
    sync = torch.npu.synchronize if device == 'npu' else lambda: None
    for _ in range(3):
        forward(*args)
    sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        forward(*args)
        sync()
        times.append((time.perf_counter_ns() - start) / 1000)
    row['median_us'] = round(statistics.median(times), 3)
    return row


def evaluate(solution, device, seed=109, repeats=11):
    if device == 'npu':
        import torch_npu
        hardware = torch.npu.get_device_name()
        version = torch_npu.__version__
    else:
        hardware, version = 'CPU', None
    forward = runpy.run_path(str(solution))['forward']
    rows = [measure(forward, shape, seed, device, repeats) for shape in SHAPES]
    return {'task': 'demo-residual-rmsnorm', 'hardware': hardware, 'torch': torch.__version__,
            'torch_npu': version, 'repeats': repeats, 'passed': all(r['passed'] for r in rows), 'cases': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'npu'), default='cpu')
    parser.add_argument('--solution', type=Path, default=HERE / 'example/solution.py')
    parser.add_argument('--seed', type=int, default=109)
    parser.add_argument('--report', type=Path, help='write clean JSON separately from runtime logs')
    args = parser.parse_args()
    report = evaluate(args.solution, args.device, args.seed)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(payload + '\n')
    print(payload)
    raise SystemExit(0 if report['passed'] else 1)
