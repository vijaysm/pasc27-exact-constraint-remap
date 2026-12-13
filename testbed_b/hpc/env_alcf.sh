# Source on a Polaris or Sophia login node first (creates the venv once; login nodes can reach PyPI), then in jobs.
#   source hpc/env_alcf.sh
# Follows the ALCF user guide: conda module base environment plus a venv with --system-site-packages.
# Every run records the versions actually used in runs/<tag>/train.json; they will differ from requirements.txt.
module use /soft/modulefiles; module load conda; conda activate base
HOSTSYS=$(hostname | grep -q sophia && echo sophia || echo polaris)
VENV=${PASC27_VENV:-$HOME/venvs/pasc27_${HOSTSYS}}
if [ ! -d "$VENV" ]; then
  python -m venv "$VENV" --system-site-packages
  "$VENV/bin/python" -m pip install torch-harmonics==0.8.0 torch-geometric==2.8.1
fi
source "$VENV/bin/activate"
# compute nodes reach the internet only through the ALCF proxy (not needed for training; kept for pip on compute nodes)
export HTTP_PROXY=http://proxy.alcf.anl.gov:3128 HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
python -c "import torch, torch_harmonics, torch_geometric, numpy, scipy; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count(), 'th', torch_harmonics.__version__, 'pyg', torch_geometric.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
