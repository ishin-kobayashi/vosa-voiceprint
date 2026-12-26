"""Validate with two 128-lane PyTorch fixture sets or benchmark synthetic requests."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from predict import Stream

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("--refs", type=Path, nargs=2)
parser.add_argument("--windows", type=int, default=1000)
args = parser.parse_args()
m = Stream(args.model)
b = m.batch
abi = json.loads(Path(__file__).with_name("abi.json").read_text())
assert 128 < b <= 160 and args.windows > 0


def check(pred, gold):
    x = pred.astype(float).reshape(b, -1)
    y = gold.astype(float).reshape(b, -1)
    mse = ((x-y)**2).mean(1).max()
    cos = ((x*y).sum(1)/np.maximum(1e-30, np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1))).min()
    assert mse < 1e-5 and cos > .99999, (mse, cos)
    return float(mse), float(cos)


def read(roots, step, name, width):
    return [np.memmap((root / str(step) if step else root) / (name+".bin"),
                      mode="r", dtype="<f4", shape=(count, width))
            for root, count in zip(roots, (128, b-128))]


def validate(roots):
    m.reset()
    inputs = []
    for step in range(3):
        x = np.concatenate(read(roots, step, "x", 4352))
        frames = [x[:, i*1056:(i+1)*1056].reshape(b, 2, 2, 264)[..., :257].copy()
                  for i in range(4)] + [x[:, -128:].reshape(b, 128, 1, 1).copy()]
        inputs.append(frames)
        audio = m.predict(*frames)
        tensors = list(m.model.get_inputs()) + list(m.model.get_outputs())
        assert len(tensors) == 112
        for tensor, (name, dims) in zip(tensors, abi):
            assert tensor.shape == [b, *dims] and tensor.name == name, (name, tensor.name)
        score = check(audio, np.concatenate(read(roots, step, "y", 1024)))
        states = read(roots, step, "next", 664608)
        offset = 0
        scores = []
        for t in m.states[0]:
            n = int(np.prod(t.shape[1:]))
            y = np.concatenate([part[:, offset:offset+n] for part in states])
            offset += 264 if n == 257 else n
            if n == 24576:
                y = y.reshape(b, 512, 48).transpose(0, 2, 1)
            scores.append(check(t.get_data_to_numpy(), y))
        assert offset == 664608 and len(scores) == 53
        print(step, "audio", score, "states", max(v[0] for v in scores), min(v[1] for v in scores))
    return inputs


if args.refs:
    validate(args.refs[::-1])
    inputs = validate(args.refs)
else:
    rng = np.random.default_rng(42)
    inputs = [[rng.standard_normal(t.shape, dtype=np.float32) for t in m.frames] for _ in range(3)]

requests = [list(zip(*frames)) for frames in inputs]
stage = [np.empty_like(a) for a in inputs[0]]
m.reset()
times = []
for j in range(args.windows + 16):
    batch = requests[j % 3]
    start = perf_counter_ns()
    for dst, parts in zip(stage, zip(*batch)):
        np.concatenate(parts, axis=0, out=dst.reshape(-1, *dst.shape[2:]))
    result = list(m.predict(*stage))
    elapsed = (perf_counter_ns()-start)/1e6
    if j >= 16:
        times.append(elapsed)
assert len(result) == b and np.isfinite(result).all()
print("B", b, "P50/P99/max ms", np.percentile(times, [50, 99, 100]),
      "pass", sum(t <= 19.5 for t in times), "/", len(times))
