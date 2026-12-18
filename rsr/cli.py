"""Thin client for rsrd. Import-light on purpose: it starts in well under 100 ms.

  python -m rsr.cli info
  python -m rsr.cli look head left_wrist
  python -m rsr.cli describe e3 --name mug
  python -m rsr.cli name e2 rack
  python -m rsr.cli view
  python -m rsr.cli run program.py            # rehearse in the twin only
  python -m rsr.cli run program.py --commit   # rehearse, then run the certified steps for real
  python -m rsr.cli done                      # ask the judge
Program text may also come from stdin with `run -`.

Every request carries the harness's token (rsr/base/access.py): this client reads the operator token of the port
from the owner's token file, or takes RSR_TOKEN. `--as-agent` before the command sends the agent's token instead,
which gives only the commands above (what an agent on another machine uses through bin/rsr_cli.sh).
"""
import json
import os
import socket
import struct
import sys

from rsr.base import access


def call(req, port=None, timeout=None):
    port = port or int(os.environ.get("RSR_PORT", "5757"))
    if "token" not in req:
        req = dict(req, token=access.operator_token(port))
    if timeout is None:     # a program can take long on a simulator slower than real time: wait for its reply
        timeout = float(os.environ.get("RSR_CLI_TIMEOUT", "7200"))
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    data = json.dumps(req).encode()
    s.sendall(struct.pack("!I", len(data)) + data)
    hdr = b""
    while len(hdr) < 4:
        c = s.recv(4 - len(hdr))
        if not c:
            raise ConnectionError("rsrd closed the connection")
        hdr += c
    n = struct.unpack("!I", hdr)[0]
    buf = bytearray()
    while len(buf) < n:
        c = s.recv(min(1 << 20, n - len(buf)))
        if not c:
            raise ConnectionError("rsrd closed the connection")
        buf += c
    s.close()
    return json.loads(buf.decode())


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    as_agent = argv[0] == "--as-agent"
    if as_agent:
        argv = argv[1:]
        if not argv:
            print(__doc__)
            return 2
    cmd, rest = argv[0], argv[1:]
    req = {"cmd": cmd}
    if as_agent:
        req["token"] = access.agent_token(access.operator_token(int(os.environ.get("RSR_PORT", "5757"))))
    if cmd == "look":
        req["cams"] = rest
    elif cmd == "describe":
        req["entity"] = rest[0]
        if "--name" in rest:
            req["name"] = rest[rest.index("--name") + 1]
    elif cmd == "_set":
        req["key"], req["value"] = rest[0], rest[1]
        try:
            req["value"] = json.loads(rest[1])       # 1, 0, true, 0.5, "text" ...
        except ValueError:
            pass
    elif cmd == "_dump":
        if rest:
            req["dir"] = rest[0]
    elif cmd == "name":
        req["entity"], req["name"] = rest[0], rest[1]
    elif cmd == "split":
        req["entity"] = rest[0]
        if len(rest) >= 3:
            req["at"] = [float(rest[1]), float(rest[2])]
    elif cmd == "run":
        src = rest[0] if rest else "-"
        req["code"] = sys.stdin.read() if src == "-" else open(src).read()
        req["commit"] = "--commit" in rest
    try:
        res = call(req)
    except (ConnectionError, OSError) as e:
        print(json.dumps({"error": f"cannot reach rsrd: {e}"}))
        return 1
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
