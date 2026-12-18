"""Use the supplied model loader for both ordinary and CANN exports."""
import argparse
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper
import torch

HERE = Path(__file__).resolve().parent
ENTRY = "SpatialnetMaskProj_merged_without_net2_clean_v1"


def weights(net, entry):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ckpt = root / "net.pt"
        torch.save(net.state_dict(), ckpt)
        env = dict(os.environ, VOICE_CKPT=str(ckpt), VOICE_ENTRY=str(entry),
                   TORCH_DEVICE_BACKEND_AUTOLOAD="0", OPENBLAS_NUM_THREADS="1")
        def run(script, *args):
            subprocess.run([sys.executable, HERE / "pack" / script, *args],
                           cwd=root, env=env, check=True)
        run("pack.py", "1", root)
        run("lower.py", root, root / "plan")
        (root / "w.bin").rename(root / "raw.bin")
        run("fold35.py", root / "plan/w.bin", root / "folded.bin")
        run("pack95.py")
        plan = np.fromfile(root / "w.bin", dtype="<i4")
    if plan.size != 3475472 or hashlib.sha256(plan[:2232].tobytes()).hexdigest() != (
            "d94a8aac0df41ece4c1800970b83fe390aa8d85e751b081df5c660e7017b3604"):
        raise ValueError("Unexpected SpatialNet weight layout")
    return numpy_helper.from_array(plan, "plan")


def export_mega(net, entry, batch, path):
    def io(name, width):
        return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [batch, width])
    node = h.make_node("VosaReal95", ["frames", "history", "plan"],
                       ["audio", "updated"], name="SpatialNetMega", domain="vosa")
    graph = h.make_graph([node], "SpatialNet",
                         [io("frames", 4352), io("history", 799776)],
                         [io("audio", 1024), io("updated", 799776)],
                         [weights(net, entry)])
    model = h.make_model(graph, ir_version=9,
                         opset_imports=[h.make_opsetid("", 17), h.make_opsetid("vosa", 1)])
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_root", type=Path)
    parser.add_argument("--mega-kernel", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    batch = args.batch_size
    if not 1 <= batch <= 128:
        parser.error("batch must be in [1,128]")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = args.model_root.resolve(strict=True)
    os.chdir(root)
    sys.path[:0] = [str(root / "genonnx_infer"), str(root)]
    source = importlib.import_module(ENTRY)
    if args.mega_kernel:
        export_mega(source.build_hfdual_model().eval(), Path(source.__file__),
                    batch, out / f"vosa{batch}.onnx")
    else:
        source.export_multibatch_onnx(batch, str(out) + "/", "all_fp32")
