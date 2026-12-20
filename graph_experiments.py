"""Produce actual FX/Inductor graphs, TorchScript for Netron, and CPU memory measurements."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / 'artifacts' / 'graph'
os.environ.setdefault('TORCH_COMPILE_DEBUG', '1')
os.environ.setdefault('TORCH_COMPILE_DEBUG_DIR', str(ARTIFACTS))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(ROOT / '.cache' / 'inductor'))
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
# Regenerate inspectable IR even when a previous compilation is cached.
os.environ['TORCHINDUCTOR_FORCE_DISABLE_CACHES'] = '1'
import torch
from graph import Graph


def profile_memory(model, inputs, manual, name):
    # Inputs, parameters and profiler overhead are excluded. Count live tensor
    # allocations from raw allocator events, NOT a sum of per-op memory totals.
    model.zero_grad(set_to_none=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True) as prof:
        if manual:
            result = model.your_forward_backward(*inputs)
        else:
            result = model(*inputs)
            result.sum().backward()
    trace = ARTIFACTS / f'{name}_memory.json'
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())['traceEvents']
    events = sorted((e for e in events if e.get('name') == '[memory]'),
                    key=lambda e: e['ts'])
    live = peak = allocated = 0
    for event in events:
        size = event['args']['Bytes']
        live += size
        peak = max(peak, live)
        allocated += max(size, 0)
    del result
    return {'peak_additional_tensor_bytes': peak,
            'total_allocated_bytes': allocated, 'allocator_events': len(events)}


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = Graph()
    inputs = tuple(torch.tensor(v) for v in (0.2, 0.4, 0.6))
    traced = torch.fx.symbolic_trace(model)
    (ARTIFACTS / 'fx_graph.txt').write_text(str(traced.graph))
    (ARTIFACTS / 'fx_code.py').write_text(traced.code)
    compiled = torch.compile(model, fullgraph=True)
    actual = compiled(*inputs)
    expected = model(*inputs)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    compiled_grad = model.w.grad.clone()
    model.zero_grad()
    expected.backward()
    torch.testing.assert_close(compiled_grad, model.w.grad)
    print('torch.compile forward and backward agree with eager PyTorch')
    torch.jit.trace(model, inputs).save(str(ARTIFACTS / 'variant4.pt'))
    # Warm up before profiling; gradients are reset for every measurement.
    model.your_forward_backward(*inputs)
    model.zero_grad()
    model(*inputs).backward()
    results = {}
    for size in (1, 262144):
        data = tuple(torch.rand(size) for _ in range(3))
        results[str(size)] = {
            'autograd': profile_memory(model, data, False, f'autograd_{size}'),
            'manual': profile_memory(model, data, True, f'manual_{size}'),
        }
    (ARTIFACTS / 'memory_summary.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
