"""Read local deployment settings before importing modules that depend on them."""
import os


def load_env(root=None):
    """local.env (deployment settings) into os.environ, without overriding what is already set. The start scripts
    read the same file with a shell, and a value both sides use must come out the same (the token directory, for
    one). So, as in the shell: a pair of quotes around a value is dropped, $VARIABLES are expanded except in single
    quotes, and a leading ~ is the home directory when the value is not quoted."""
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = os.path.join(root, "local.env")
    if not os.path.exists(p):
        return
    with open(p) as f:
        lines = f.readlines()
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            v = v.strip()
            quote = v[0] if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'" else ""
            if quote:
                v = v[1:-1]
            if quote != "'":
                v = os.path.expandvars(v)
            if not quote:
                v = os.path.expanduser(v)
            os.environ.setdefault(k.strip(), v)
