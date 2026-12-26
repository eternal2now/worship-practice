"""homr 가 쓰는 onnxruntime 기능만 브라우저용으로 대신하는 모듈."""
import json, struct, numpy as np
from js import ortCall
from pyodide.ffi import to_js
def _rpc(meta, bufs=()):
    raw = ortCall(json.dumps(meta), to_js(b"".join(bufs))).to_bytes()
    n = struct.unpack_from("<I", raw)[0]; head = json.loads(raw[4:4 + n])
    if isinstance(head, dict) and "error" in head: raise RuntimeError(head["error"])
    return head, memoryview(raw)[4 + n:]
class OrtValue:
    def __init__(self, arr=None, h=None): self.arr, self.h = arr, h
    @staticmethod
    def ortvalue_from_numpy(a, *_): return OrtValue(a)
    def numpy(self): return self.arr
class _Binding:
    def __init__(self): self.inp, self.out, self.res = {}, [], []
    def bind_cpu_input(self, n, a): self.inp[n] = OrtValue(np.asarray(a))
    def bind_ortvalue_input(self, n, v): self.inp[n] = v
    def bind_output(self, n, *_):
        if n not in self.out: self.out.append(n)
    def get_outputs(self): return self.res
class InferenceSession:
    def __init__(self, path, *_, providers=None, **__):
        self.path = str(path); self.ep = _rpc({"op": "load", "path": self.path})[0]["ep"]
    def get_providers(self): return ["CPUExecutionProvider"]
    def io_binding(self): return _Binding()
    def _run(self, inp, outs):
        feeds, bufs, off = [], [], 0
        for n, v in inp.items():
            if v.h is not None: feeds.append({"name": n, "h": v.h}); continue
            b = np.ascontiguousarray(v.arr).tobytes()
            feeds.append({"name": n, "dtype": str(v.arr.dtype), "dims": list(v.arr.shape), "off": off, "len": len(b)}); bufs.append(b); off += len(b)
        head, data = _rpc({"op": "run", "path": self.path, "feeds": feeds, "outs": outs}, bufs)
        return [OrtValue(h=o["h"]) if "h" in o else OrtValue(np.frombuffer(data[o["off"]:o["off"] + o["len"]], dtype=o["dtype"]).reshape(o["dims"])) for o in head["outs"]]
    def run_with_iobinding(self, iobinding): iobinding.res = self._run(iobinding.inp, iobinding.out)
    def run(self, outs, inp, *_): return [v.arr for v in self._run({k: OrtValue(np.asarray(a)) for k, a in inp.items()}, outs)]
def get_available_providers(): return ["CPUExecutionProvider"]
