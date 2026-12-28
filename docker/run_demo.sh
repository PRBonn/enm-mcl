#!/bin/bash
# Localization experiment of the paper (Table I): 5 sequences x 5 seeds with the
# upstream run_loc.sh, then an independent check. "probe SEQ SEED TAG" does one run.
set -euo pipefail
cd /opt/enm-mcl
if [ ! -w data ] || [ ! -w results ]; then
    echo "Mount writable folders at /opt/enm-mcl/data and /opt/enm-mcl/results"
    exit 2
fi
python docker/fetch_data.py data results
python - <<'PY'
import torch
print("[demo] CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("[demo] No GPU: the released code stops while it loads the map, see docker/suggested_fixes.patch")
PY
if [ "${1:-full}" = probe ]; then
    python run_localization.py --seed "$3" --suffix "$4" \
        --config_file "configs/global_localization/loc_config_test$2.yaml"
else
    rm -rf results/ipblab
    # tqdm writes to stderr; keep it out of the log
    bash ./run_loc.sh 2> results/stderr.txt | tee results/run_loc.log
    python docker/check_results.py data results/ipblab/loc_test results/run_loc.log
fi
