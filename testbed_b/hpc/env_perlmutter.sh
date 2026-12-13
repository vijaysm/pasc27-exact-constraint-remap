# Source on a Perlmutter login or compute node:  source hpc/env_perlmutter.sh
# Creates (once) and activates a venv on top of the NERSC pytorch module. Check versions against requirements.txt;
# the GPU round records the versions actually used in every runs/<tag>/train.json.
module load pytorch                       # NERSC module (torch with CUDA); `module avail pytorch` lists versions
VENV=${PASC27_VENV:-$SCRATCH/pasc27_venv}
if [ ! -d "$VENV" ]; then
  python -m venv --system-site-packages "$VENV"
  "$VENV/bin/pip" install torch-harmonics==0.8.0 torch-geometric==2.8.1
fi
source "$VENV/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
python -c "import torch, torch_harmonics, torch_geometric, numpy, scipy; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available(), 'th', torch_harmonics.__version__, 'pyg', torch_geometric.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
