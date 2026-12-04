# Source after activating your Isaac Sim / Isaac Lab 3 Python environment.
if [ -n "${ZSH_VERSION:-}" ]; then
  airvla_env_file="${(%):-%x}"
else
  airvla_env_file="${BASH_SOURCE[0]}"
fi
export AIRVLA_ROOT="$(cd -- "$(dirname -- "$airvla_env_file")/.." && pwd)"
unset airvla_env_file
export PYTHONPATH="$AIRVLA_ROOT/third_party/amg:$AIRVLA_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
# Prefer explicit configuration; adjacent wrj/acados is a convenience for this checkout.
if [ -z "${ACADOS_SOURCE_DIR:-}" ]; then
  for airvla_acados in "$AIRVLA_ROOT/third_party/acados" "$AIRVLA_ROOT/../wrj/acados"; do
    if [ -f "$airvla_acados/lib/libacados.so" ]; then
      export ACADOS_SOURCE_DIR="$(cd "$airvla_acados" && pwd)"
      break
    fi
  done
  unset airvla_acados
fi
if [ -n "${ACADOS_SOURCE_DIR:-}" ]; then
  export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export OMNI_KIT_ACCEPT_EULA=YES
