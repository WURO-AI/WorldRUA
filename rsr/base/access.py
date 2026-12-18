"""Who may talk to a harness.

A harness listens on a local TCP port and its `run` command executes the program it is sent: that is its purpose.
On a machine several people use, anyone who can reach the port could therefore run code as the harness's owner, so
every request must carry a secret that only the owner's processes can read.

  operator token   the secret of one harness. The daemon makes it when it starts (or takes RSR_TOKEN from its
                   environment) and writes it to a file only its owner can read: <dir>/tokens/<host>_<port>, where
                   <dir> is RSR_TOKEN_DIR or ~/.rsr. Runners and operator tools read it from there (rsr.cli). It
                   gives every command.
  agent token      derived from the operator token; the runner puts it in the agent's folder (.token). It gives only
                   the commands of the agent's manual: no ground truth, no live changes to the harness, no shutdown.
  user secret      A machine-local key shared by processes running under the same account.

What this does and does not do: it keeps other users of the machine out. It does not confine the agent: the agent
runs as the same user with a shell, so it can read these files if it sets out to; what it must not touch is stated
in its instructions (see docs/GUIDE.md, "Security").

A harness reached through a forwarded port (simulator and runner on different machines) has no token file on the
runner's side: export the same RSR_TOKEN on both machines.

Standard library only: rsr.cli imports this and must start fast.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import socket

AGENT_COMMANDS = ("info", "look", "describe", "split", "name", "view", "run", "done")


def _dir():
    # expanduser: a value such as ~/.rsr reaches the daemon expanded by the shell that read local.env, and must name
    # the same directory for a client that got it unexpanded
    return os.path.expanduser(os.environ.get("RSR_TOKEN_DIR") or os.path.join("~", ".rsr"))


def _write_private(path, text):
    """Write a file only its owner can read, in a directory only its owner can enter."""
    os.makedirs(_dir(), mode=0o700, exist_ok=True)          # makedirs gives the mode to the last directory only
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text + "\n")
    os.replace(tmp, path)


def token_file(port):
    return os.path.join(_dir(), "tokens", f"{socket.gethostname()}_{int(port)}")


def new_token(port):
    """The daemon's side: the operator token of the harness about to listen on this port, written where the owner's
    other processes find it."""
    token = (os.environ.get("RSR_TOKEN") or "").strip() or secrets.token_hex(16)
    _write_private(token_file(port), token)
    return token


def drop_token(port):
    try:
        os.remove(token_file(port))
    except OSError:
        pass


def operator_token(port):
    """The client's side: the operator token of the harness on this port, or "" if this user has none for it."""
    token = (os.environ.get("RSR_TOKEN") or "").strip()
    if token:
        return token
    try:
        with open(token_file(port)) as f:
            return f.read().strip()
    except OSError:
        return ""


def agent_token(operator):
    """The token that gives the agent's commands only; "" when there is no operator token to derive it from."""
    return hashlib.sha256((operator + ":agent").encode("utf-8", "surrogatepass")).hexdigest()[:32] if operator else ""


def role_of(given, operator):
    """'operator', 'agent' or None for the token a request carries."""
    if not given or not isinstance(given, str) or not operator:
        return None
    given = given.encode("utf-8", "surrogatepass")          # bytes: any string a request can carry compares
    if secrets.compare_digest(given, operator.encode("utf-8", "surrogatepass")):
        return "operator"
    if secrets.compare_digest(given, agent_token(operator).encode()):
        return "agent"
    return None


def user_secret():
    """This user's own secret on this machine, made on first use."""
    import time
    path = os.path.join(_dir(), "secret")
    os.makedirs(_dir(), mode=0o700, exist_ok=True)
    try:          # whoever creates the file decides the value; everyone else reads it (two starting at once agree)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        for _ in range(50):
            with open(path) as f:
                value = f.read().strip()
            if value:
                return value
            time.sleep(0.1)          # created a moment ago by another process, not written yet
        raise RuntimeError(f"{path} is empty: remove it and start again")
    value = secrets.token_hex(32)
    with os.fdopen(fd, "w") as f:
        f.write(value + "\n")
    return value
