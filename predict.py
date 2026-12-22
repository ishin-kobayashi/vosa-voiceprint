"""Streaming FP32 SpatialNet inference using only NumPy and MindSpore Lite."""
import numpy as np
import mindspore_lite as lite


class Stream:
    def __init__(self, path):
        ctx = lite.Context()
        ctx.target = ["ascend"]
        ctx.ascend.device_id = 0
        self.model = lite.Model()
        self.model.build_from_file(str(path), lite.ModelType.MINDIR, ctx)
        inputs = self.model.get_inputs()
        if len(inputs) != 58:
            raise ValueError("Expected the 58-input SpatialNet MindIR")
        self.batch = inputs[0].shape[0]
        self.frames = inputs[:5]
        self.audio = self.allocate([self.batch, 2, 2, 256])
        self.states = [[self.allocate(t.shape) for t in inputs[5:]] for _ in range(2)]
        self.reset()

    @staticmethod
    def allocate(shape):
        return lite.Tensor(shape=shape, dtype=lite.DataType.FLOAT32, device="ascend:0")

    def reset(self):
        for i, t in enumerate(self.states[0], 5):
            x = np.zeros(t.shape, np.float32)
            if 27 <= i <= 30:
                x[...] = np.linspace(.001, .0001, 257)
            t.set_data_from_numpy(x)

    def predict(self, x_his12, x_his8, x_his4, x_cur, emb):
        for t, x in zip(self.frames, (x_his12, x_his8, x_his4, x_cur, emb)):
            if list(x.shape) != t.shape:
                raise ValueError(f"{t.name} expects {t.shape}, got {x.shape}")
            t.set_data_from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        result = self.model.predict(self.frames + self.states[0], [self.audio] + self.states[1])
        self.states.reverse()
        return result[0].get_data_to_numpy().copy()
