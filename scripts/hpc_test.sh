#!/usr/bin/env bash
#SBATCH --job-name=math589-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --account=math589
#SBATCH --partition=standard
#SBATCH --output=math589-test-%j.log

set -euo pipefail

module load python/3.11/3.11.4
source .venv/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p results/hpc_test

python -c 'import numpy, scipy; print(numpy.__version__, scipy.__version__)'

for workers in 1 2 4; do
    python scripts/batch.py \
        --workers "$workers" \
        --count 6 \
        --repeat 1 \
        --output "results/hpc_test/workers-${workers}.json"
done

python scripts/compare_batches.py results/hpc_test/*.json

echo "HPC test completed successfully."
