#!/usr/bin/env bash
# Populate missing dependencies only. --check is offline and does not install anything.
set -euo pipefail
cd "$(dirname "$0")/../.."
case ${1:---check} in --check|--install) ;; *) echo "Use --install or --check" >&2; exit 2 ;; esac
command -v apptainer >/dev/null || module load Apptainer/1.4.5
runtime=$PWD/runtime
gemma=$runtime/gemma4-12b-runtime
image=$gemma/vllm-v0.23.0.sif
export_image=$runtime/vllm-v0.19.1.sif
envdir=$runtime/container-venv
otel=$gemma/otel-prometheus-0.61b0
transformers=$runtime/xsdpo-transformers
run=(apptainer exec --bind /scratch --bind "$PWD")
if [[ ${1:-} == --install ]]; then
    mkdir -p "$gemma"
    for sif in "$image" "$export_image"; do
        version=${sif##*/vllm-}
        [[ -s $sif ]] || apptainer pull "$sif" "docker://docker.io/vllm/vllm-openai:${version%.sif}"
    done
    # Match the container's Python and system packages, including its CUDA build.
    pip=("${run[@]}" "$image" python3 -m pip install --no-deps --no-compile)
    if [[ ! -e $envdir ]]; then
        "${run[@]}" "$image" python3 -m venv --without-pip --system-site-packages "$envdir"
        site=$envdir/lib/python3.12/site-packages
        printf '%s\n' /usr/local/lib/python3.12/dist-packages /usr/lib/python3/dist-packages /usr/lib/python3.12/dist-packages > "$site/vllm-container.pth"
        "${pip[@]}" --target "$site" -r scripts/hyperion/container-requirements.txt
    fi
    [[ -d $otel ]] || "${pip[@]}" --target "$otel" opentelemetry-exporter-prometheus==0.61b0
    [[ -d $transformers ]] || "${pip[@]}" --target "$transformers" transformers==5.12.1
fi
for file in "$image" "$export_image" "$envdir/pyvenv.cfg" "$otel/opentelemetry/exporter/prometheus/__init__.py" "$transformers/transformers/models/gemma4_unified/__init__.py"; do
    [[ -r $file ]] || { echo "Missing $file. Run scripts/hyperion/setup_runtime.sh --install" >&2; exit 1; }
done
for sif in "$image" "$export_image"; do
    path=$PWD
    if [[ $sif == "$image" ]]; then path=$otel:$path; fi
    "${run[@]}" --env "PYTHONPATH=$path" --env HF_HUB_OFFLINE=1 --env OMP_NUM_THREADS=1 "$sif" "$envdir/bin/python" -B - "$envdir" "${sif##*/}" <<'PY'
from pathlib import Path
import sys
import importlib.metadata as md
assert Path(sys.prefix) == Path(sys.argv[1]), sys.prefix
import torch, transformers, pyarrow
assert Path(pyarrow.__file__).is_relative_to(sys.prefix)
if sys.argv[2] == "vllm-v0.23.0.sif":
    import verl.trainer.main_ppo
    import opentelemetry.exporter.prometheus as exporter
    assert "otel-prometheus-0.61b0" in exporter.__file__
    assert Path(verl.__file__).resolve().parent == Path.cwd() / "verl"
else:
    import verl.model_merger.fsdp_model_merger
print(sys.argv[2], "vLLM", md.version("vllm"), "torch", torch.__version__, "transformers", transformers.__version__)
PY
done
