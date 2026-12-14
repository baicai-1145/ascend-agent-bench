"""Run each probe in a fresh interpreter, including kernel execution on real inputs."""
import statistics
import sys
import time

import torch
import torch_npu  # registers the NPU backend


def base():
    x = torch.ones(128, 128, device='npu', dtype=torch.bfloat16, requires_grad=True)
    y = x @ x.T
    y.float().sum().backward()
    if not (y.cpu() == 128).all() or not (x.grad.cpu() == 256).all():
        raise RuntimeError('BF16 forward/backward mismatch')
    print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name())


def triton_add(a, b):
    import triton
    import triton.language as tl

    @triton.jit
    def add(x, y, z, block: tl.constexpr):
        idx = tl.program_id(0) * block + tl.arange(0, block)
        tl.store(z + idx, tl.load(x + idx) + tl.load(y + idx))

    out = torch.empty_like(a)
    add[(a.numel() // 1024,)](a, b, out, 1024)
    return out


def tilelang_add(a, b):
    import tilelang
    import tilelang.ascend.language as T

    n = a.numel()
    tile = 4096

    @T.prim_func
    def add(x: T.Tensor((n,), 'float32'), y: T.Tensor((n,), 'float32'),
            out: T.Tensor((n,), 'float32')):
        with T.Kernel(n // tile) as block:
            u = T.alloc_shared((tile,), 'float32')
            v = T.alloc_shared((tile,), 'float32')
            z = T.alloc_shared((tile,), 'float32')
            start = block * tile
            T.copy(x[start:start + tile], u)
            T.copy(y[start:start + tile], v)
            with T.SimtVF(threads=1024):
                for i in T.Parallel(tile):
                    z[i] = u[i] + v[i]
            T.copy(z, out[start:start + tile])

    kernel = tilelang.compile(add, target='ascend', out_idx=-1)
    return kernel(a.flatten(), b.flatten()).view_as(a)


def calibrate():
    def measure(name, fn, work):
        samples = []
        for _ in range(8):
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                fn()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) / 10)
        print(name, round(work / statistics.median(samples[1:]) / 1e12, 3))

    x = torch.randn(16384, 32768, dtype=torch.bfloat16, device='npu')
    y = torch.empty_like(x)
    measure('copy_TB/s', lambda: y.copy_(x), 2 * x.nbytes)
    a = x[:512].view(4096, 4096)
    b = y[:512].view(4096, 4096)
    measure('BF16_4096_TFLOPS', lambda: a @ b.T, 2 * 4096**3)


if __name__ == '__main__':
    probe = sys.argv[1]
    if probe == 'base':
        base()
    elif probe == 'calibrate':
        calibrate()
    else:
        torch.manual_seed(42)
        a, b = torch.randn(2, 1024, 256).unbind()
        kernel = {'triton': triton_add, 'tilelang': tilelang_add}[probe]
        torch.testing.assert_close(kernel(a.npu(), b.npu()).cpu(), a + b)
    print('PASS', probe)
