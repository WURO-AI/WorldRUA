# Sourced by the start scripts: the repository root and the deployment settings in local.env.
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)          # this checkout, wherever it is
if [ -f "$R/local.env" ]; then
  # Keep per-run overrides when a launcher (including libero_python.sh) reloads local.env.
  _rsr_overrides=()
  for _rsr_key in RSR_K_CONF RSR_SIGMA_ROBOT_MM RSR_PEN_MM RSR_RANGE_PERCENTILE RSR_QUERY_SIGMA; do
    if declare -p "$_rsr_key" &>/dev/null; then
      _rsr_overrides+=("$_rsr_key=${!_rsr_key}")
    fi
  done
  set -a; . "$R/local.env"; set +a
  if (( ${#_rsr_overrides[@]} )); then export "${_rsr_overrides[@]}"; fi
  unset _rsr_key _rsr_overrides
fi
