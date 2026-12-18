#!/usr/bin/env python3
"""Which EGL device is which GPU, as lines for local.env.

    python tools/egl_devices.py

MuJoCo (LIBERO) renders through EGL and picks its card by EGL device index (MUJOCO_EGL_DEVICE_ID). On a machine with
several cards that index need not be the nvidia-smi index, and a render that lands on another card than the one the
process computes on uses memory there that nobody planned for. NVIDIA's EGL says, for each of its devices, which
CUDA device it is (EGL_NV_device_cuda); this prints that as RSR_EGL_GPU_<gpu>=<egl index> lines, which
bin/libero_python.sh reads. Nothing is rendered and no GPU memory is taken.

The GPU number printed is CUDA's ordinal. It equals the nvidia-smi index when all cards are the same model (CUDA's
default order then follows the bus order); on a machine with mixed cards, check one line by hand: start a daemon
with RSR_GPU=<n> and see in nvidia-smi which card its process appears on.

Standard library only.
"""
import ctypes
import ctypes.util
import sys

EGL_CUDA_DEVICE_NV = 0x323A
EGL_EXTENSIONS = 0x3055


def main():
    try:
        egl = ctypes.CDLL(ctypes.util.find_library("EGL") or "libEGL.so.1")
    except OSError as e:
        sys.exit(f"no EGL library on this machine: {e}")
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]

    def ext(name, restype, *argtypes):
        addr = egl.eglGetProcAddress(name.encode())
        if not addr:
            sys.exit(f"{name} is not offered by this EGL (the EGL_EXT_device_enumeration extension is missing)")
        return ctypes.CFUNCTYPE(restype, *argtypes)(addr)

    query_devices = ext("eglQueryDevicesEXT", ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(ctypes.c_int))
    query_attrib = ext("eglQueryDeviceAttribEXT", ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                       ctypes.POINTER(ctypes.c_ssize_t))
    query_string = ext("eglQueryDeviceStringEXT", ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)

    devices = (ctypes.c_void_p * 64)()
    n = ctypes.c_int(0)
    if not query_devices(64, devices, ctypes.byref(n)) or n.value == 0:
        sys.exit("EGL lists no devices")
    lines, other = [], []
    for i in range(n.value):
        device = ctypes.c_void_p(devices[i])
        names = (query_string(device, EGL_EXTENSIONS) or b"").decode()
        value = ctypes.c_ssize_t(-1)
        if "EGL_NV_device_cuda" in names and query_attrib(device, EGL_CUDA_DEVICE_NV, ctypes.byref(value)):
            lines.append((value.value, i))
        else:
            other.append(i)
    for gpu, index in sorted(lines):
        print(f"RSR_EGL_GPU_{gpu}={index}")
    if other:
        print(f"# EGL devices that are not NVIDIA cards (a software or another vendor's renderer): {other}")
    if not lines:
        sys.exit("no EGL device reports a CUDA device: NVIDIA's EGL is not the one in use (check the glvnd vendor files)")


if __name__ == "__main__":
    main()
