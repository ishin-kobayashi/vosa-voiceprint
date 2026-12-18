"""Two-frame FP32 streaming inference with the standard Lite Python API."""
import numpy as np
import mindspore_lite as lite


def pack(a, b, c, d, speaker):
    batch = a.shape[0]
    data = np.zeros((batch, 4352), np.float32)
    for i, spec in enumerate((a, b, c, d)):
        data[:, i*1056:(i+1)*1056].reshape(batch, 4, 264)[:, :, :257] = spec.reshape(batch, 4, 257)
    data[:, -128:] = speaker.reshape(batch, 128)
    return data


class Stream:
    def __init__(self, path):
        ctx = lite.Context()
        ctx.target = ["ascend"]
        ctx.ascend.device_id = 0
        self.model = lite.Model()
        self.model.build_from_file(str(path), lite.ModelType.MINDIR, ctx)
        self.frames, history = self.model.get_inputs()
        self.batch = self.frames.shape[0]
        self.audio = lite.Tensor(shape=[self.batch, 1024], dtype=lite.DataType.FLOAT32, device="ascend:0")
        self.state = [lite.Tensor(shape=history.shape, dtype=history.dtype, device="ascend:0")
                      for _ in range(2)]
        self.reset()

    def reset(self):
        init = np.zeros((self.batch, 799776), np.float32)
        norm = init[:, 294912:295968].reshape(self.batch, 4, 264)
        norm[:, :, :257] = np.linspace(.001, .0001, 257)
        self.state[0].set_data_from_numpy(init)

    def predict(self, frames):
        self.frames.set_data_from_numpy(np.ascontiguousarray(frames, dtype=np.float32))
        out, _ = self.model.predict([self.frames, self.state[0]], [self.audio, self.state[1]])
        self.state.reverse()
        return out.get_data_to_numpy().reshape(self.batch, 2, 2, 256).copy()
