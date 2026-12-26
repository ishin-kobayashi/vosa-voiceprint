"""Generate two three-step FP32 fixture sets using the original checkpoint loader."""
import importlib
import os
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn.functional import pad
from export import ENTRY

root = Path(sys.argv[1]).resolve(strict=True)
output = Path(sys.argv[2]).resolve()
os.chdir(root)
sys.path[:0] = [str(root / "genonnx_infer"), str(root)]
source = importlib.import_module(ENTRY)
os.environ["VOICE_ENTRY"] = source.__file__
from pack import gold


def physical(x):
    if x.shape[-1] == 257:
        return pad(x, (0, 7))
    return x.permute(0, 2, 3, 1) if x.ndim == 4 else x


with tempfile.TemporaryDirectory() as tmp:
    checkpoint = Path(tmp) / "net.pt"
    torch.save(source.build_hfdual_model().eval().state_dict(), checkpoint)
    model = gold.make_model(checkpoint)

for name, seed, threads in (("real128", 42, 4), ("hold128", 90210, 2)):
    torch.set_num_threads(threads)
    for offset in range(0, 128, 8):
        first = seed + offset * 1000
        args = gold.inputs(8, first)
        for step in range(3):
            folder = output / name
            if step:
                folder = folder / str(step)
            folder.mkdir(parents=True, exist_ok=True)
            y = model(*args)
            x = torch.cat([pad(a, (0, 7)).flatten(1) for a in args[:4]] +
                          [args[4].flatten(1)], dim=1)
            states = torch.cat([physical(a).flatten(1) for a in y[1:]], dim=1)
            for key, value in (("x", x), ("y", y[0]), ("next", states)):
                with (folder / (key + ".bin")).open("ab" if offset else "wb") as f:
                    value.contiguous().numpy().tofile(f)
            args = gold.inputs(8, first + step + 1)[:4] + args[4:5] + tuple(y[1:])
