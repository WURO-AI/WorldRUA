#!/usr/bin/env bash
# The harness's Python for LIBERO, on one GPU. Use it as RSR_PYTHON in local.env:
#     RSR_PYTHON=<this repository>/bin/libero_python.sh        RSR_PLATFORM=libero
# and choose the card per process with RSR_GPU (nvidia-smi index, default 0):
#     RSR_GPU=2 bin/rsrd_start.sh libero_10.0 0 5757 --platform libero
#
# What it sets up, from local.env (INSTALL.md, "LIBERO", says how to get each):
#   RSR_RUNTIME_PYTHON   the Python that has torch, cuRobo and requirements.txt
#   LIBERO_PRO_ROOT      a LIBERO or LIBERO-PRO checkout; its `libero` package is imported from here
#   LIBERO_CONFIG_PATH   the directory holding LIBERO's config.yaml (LIBERO reads this variable itself)
#   LIBERO_SITE_OVERLAY  optional: a directory with LIBERO's own packages (robosuite, mujoco, bddl, gym, ...) when
#                        they are kept apart from RSR_RUNTIME_PYTHON's environment
#   CUROBO_SOURCE        optional: cuRobo's src directory when it is used from source instead of pip-installed
#   RSR_EGL_GPU_<n>      optional: the EGL device index of GPU n when it differs from n. MuJoCo renders through EGL,
#                        whose device order need not be nvidia-smi's (python tools/egl_devices.py prints these lines)
set -euo pipefail
. "$(dirname "$0")/_env.sh"
: "${RSR_RUNTIME_PYTHON:?set RSR_RUNTIME_PYTHON in local.env (the Python with torch, cuRobo and requirements.txt)}"
: "${LIBERO_PRO_ROOT:?set LIBERO_PRO_ROOT in local.env (a LIBERO or LIBERO-PRO checkout)}"
gpu=${RSR_GPU:-0}
egl_var=RSR_EGL_GPU_$gpu
export CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${!egl_var:-$gpu}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-3} MKL_NUM_THREADS=${MKL_NUM_THREADS:-3}
export RSR_PLATFORM=${RSR_PLATFORM:-libero}
# one shader and kernel cache per card: processes on different cards do not wait for each other's
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$R/.cache/gpu$gpu}
export PYTHONPATH="${LIBERO_SITE_OVERLAY:+$LIBERO_SITE_OVERLAY:}$LIBERO_PRO_ROOT${CUROBO_SOURCE:+:$CUROBO_SOURCE}:$R${PYTHONPATH:+:$PYTHONPATH}"
exec "$RSR_RUNTIME_PYTHON" "$@"
