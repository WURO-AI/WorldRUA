"""Tiny localhost RPC used by the toolkit model servers (stdlib + numpy only, so any Python env can be the client).

Wire format, both directions:  one JSON line (the header) + the raw bytes of the numpy arrays it lists.
  header["arrays"] = [[name, dtype, shape], ...]   in the order the raw buffers follow.
Client:   hdr, arrays = rpc.call("127.0.0.1", port, {"op": "ping"}, {"rgb": rgb})
          hdr["ok"] is False (and hdr["error"] holds the message) if the server-side handler raised.
"""
import json, socket, socketserver, traceback
import numpy as np


def send_msg(f, header, arrays=None):
    arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
    header = dict(header)
    header["arrays"] = [[k, v.dtype.str, list(v.shape)] for k, v in arrays.items()]
    f.write((json.dumps(header) + "\n").encode())
    for v in arrays.values():
        f.write(v.tobytes())
    f.flush()


def recv_msg(f):
    line = f.readline()
    if not line:
        return None, None
    header = json.loads(line)
    arrays = {}
    for k, dt, shape in header.pop("arrays", []):
        n = int(np.prod(shape, dtype=np.int64)) * np.dtype(dt).itemsize
        buf = f.read(n)
        if len(buf) != n:
            raise ConnectionError("short read")
        arrays[k] = np.frombuffer(buf, dtype=dt).reshape(shape).copy()
    return header, arrays


def call(host, port, header, arrays=None, timeout=300):
    with socket.create_connection((host, port), timeout=timeout) as s:
        f = s.makefile("rwb")
        send_msg(f, header, arrays)
        return recv_msg(f)


def serve(port, handler, host="127.0.0.1"):
    """handler(header, arrays) -> (reply_header, reply_arrays).  One request at a time (the model owns the GPU).
    {"op": "ping"} and {"op": "shutdown"} are answered here."""
    state = {"stop": False}

    class H(socketserver.StreamRequestHandler):
        def handle(self):
            while not state["stop"]:
                try:
                    hdr, arr = recv_msg(self.rfile)
                except Exception:
                    break
                if hdr is None:
                    break
                if hdr.get("op") == "shutdown":
                    state["stop"] = True
                    send_msg(self.wfile, {"ok": True}); break
                try:
                    rh, ra = ({"pong": True}, {}) if hdr.get("op") == "ping" else handler(hdr, arr)
                    rh = {"ok": True, **rh}
                except Exception as e:
                    traceback.print_exc()
                    rh, ra = {"ok": False, "error": f"{type(e).__name__}: {e}"}, {}
                send_msg(self.wfile, rh, ra)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((host, port), H) as srv:
        srv.timeout = 1.0
        print(f"[rpc] serving on {host}:{port}", flush=True)
        while not state["stop"]:
            srv.handle_request()
    print("[rpc] stopped", flush=True)
