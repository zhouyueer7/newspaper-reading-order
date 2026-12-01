# Source on sc.stanford.edu before sbatch (the job inherits these): everything stays in our own folder of the TA's
# shared account, model weights go to the GPU node's local disk.
#   source /nlp/scr2/zikai/yueerz/224V-OCR-JIT/analysis/slurm/sc_profile.sh
#   cd $STARTER && sbatch -p jag-standard --account=nlp --qos=normal --constraint=48G ../analysis/slurm/geo_job.sh P3 0
# /nlp/scr2/zikai has a 1T quota shared with the TA and other students (~41G free on 2026-11-07): keep big files off it.
export JIT_ID=yueerz
export ME=/nlp/scr2/zikai/$JIT_ID
export STARTER=$ME/224V-OCR-JIT/OCR-JIT-main
export SCRATCH=$ME/scratch
export HF_ON_LOCAL=1
export UV_PYTHON_INSTALL_DIR=$SCRATCH/python UV_CACHE_DIR=$SCRATCH/cache/uv UV_LINK_MODE=hardlink
export PATH=$ME/bin:$PATH
# The kit/geo job scripts default to FarmShare model paths and offline HF; on sc the node downloads weights itself.
export HF_HUB_OFFLINE=0 M14=Qwen/Qwen2.5-14B-Instruct M32=Qwen/Qwen2.5-32B-Instruct-AWQ
