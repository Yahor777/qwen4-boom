"""llama.cpp worker for layer_kd, isolated from PyTorch's OpenMP runtime."""
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "A"))
from capture import Engine, VOCAB

FIELDS = {"logits": ((256, VOCAB), np.float32), "result_norm": ((256, 2048), np.float32),
          "l_last-39": ((256, 4, 2048), np.float32)}
for layer in range(40):
    FIELDS[f"hc_combine-{layer}"] = ((256, 4, 2048), np.float32)
    FIELDS[f"ffn_out-{layer}"] = ((256, 2048), np.float32)
    FIELDS[f"ffn_moe_topk-{layer}"] = ((256, 8), np.int32)
BUFFER_SIZE = sum(int(np.prod(shape)) * np.dtype(dtype).itemsize for shape, dtype in FIELDS.values())


def arrays(buffer):
    views = {}
    offset = 0
    for key, (shape, dtype) in FIELDS.items():
        views[key] = np.ndarray(shape, dtype, buffer=buffer, offset=offset)
        offset += views[key].nbytes
    return views


class Student(Engine):
    def observe(self, tensor, ask, user):
        if ask:
            return self.name(tensor).decode() in FIELDS
        return super().observe(tensor, ask, user)


if __name__ == "__main__":
    model = Student(Path(sys.argv[1]), False, 256)
    shared = SharedMemory(name=sys.argv[2])
    dest = arrays(shared.buf)
    while block := sys.stdin.buffer.read(256 * 4):
        if len(block) != 1024:
            raise ValueError("Incomplete token block")
        logits = model.forward(np.frombuffer(block, np.int32))
        for key, view in dest.items():
            value = logits if key == "logits" else model.tensors[key]
            if value.shape != view.shape or value.dtype != view.dtype:
                raise ValueError((key, value.shape, value.dtype))
            view[:] = value
        sys.stdout.buffer.write(b"ready\n")
        sys.stdout.buffer.flush()
    shared.close()
