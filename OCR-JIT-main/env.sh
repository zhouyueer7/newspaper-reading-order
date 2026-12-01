# Sourced by every job script. Edit the two paths for your cluster account, nothing else.
export STARTER=${STARTER:-$HOME/cs224v-starter}        # this folder
export VENV=${VENV:-$STARTER/.venv}                    # python 3.11 venv with requirements.txt installed
cd "$STARTER"
source "$VENV/bin/activate"
export TOKENIZERS_PARALLELISM=false
# model weights and temp files on the node's local disk when it has room (> 60 GB free)
for d in /scr /tmp; do
  mkdir -p $d/${JIT_ID:-$USER}-jit 2>/dev/null || continue   # JIT_ID: own folder when several people share one account (sc)
  [ "$(df -Pk $d | awk 'NR==2{print $4}')" -gt 60000000 ] && { LOCAL=$d/${JIT_ID:-$USER}-jit; break; }
done
export SCRATCH=${SCRATCH:-/scratch/users/$USER}   # FarmShare: big files on scratch, home quota is small
[ "${HF_ON_LOCAL:-0}" = 1 ] && [ -n "${LOCAL:-}" ] && export HF_HOME=${HF_HOME:-$LOCAL/hf}   # sc: weights on the node's disk
export HF_HOME=${HF_HOME:-$SCRATCH/hf}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$SCRATCH/cache/vllm} TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SCRATCH/cache/triton}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SCRATCH/cache} UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/cache/uv} PIP_CACHE_DIR=${PIP_CACHE_DIR:-$SCRATCH/cache/pip}
export TMPDIR=$(mktemp -d ${LOCAL:-$SCRATCH/tmp}/job.${SLURM_JOB_ID:-x}.XXXX)
trap 'rm -rf "$TMPDIR"' EXIT
mkdir -p logs runs preds
