"""Run from this directory: python smoke.py models/vosa128.mindir"""
import json
import sys
from pathlib import Path
import numpy as np
from predict import Stream

abi = json.loads(Path(__file__).with_name("abi.json").read_text())
stream = Stream(sys.argv[1])
batch = stream.batch
inputs = stream.model.get_inputs()
outputs = stream.model.get_outputs()
assert (len(inputs), len(outputs)) == (58, 54)
for t, (name, dims) in zip(inputs + list(outputs), abi):
    assert t.shape == [batch, *dims], (name, t.shape, dims)
rng = np.random.default_rng(42)
emb = rng.standard_normal((batch, 128, 1, 1), dtype=np.float32)
for step in range(3):
    frames = [rng.standard_normal((batch, 2, 2, 257), dtype=np.float32) for _ in range(4)]
    audio = stream.predict(*frames, emb)
    assert np.isfinite(audio).all()
    print(step, audio.shape, float(np.linalg.norm(audio)))
    if step == 0:
        initial = frames, audio
stream.reset()
np.testing.assert_allclose(stream.predict(*initial[0], emb), initial[1], rtol=0, atol=1e-6)
print("reset OK")
