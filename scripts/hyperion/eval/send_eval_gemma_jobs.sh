#!/bin/bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

models=(
    "google/gemma-4-E2B-it"
    "ahmedselhady/XSDPO-Gemma-4-E2B-it-300x5-lr3e-6-kl0.001-full-ref10752-k512-frozen-en_only-alpha1.0"
    "/scratch/asalem/repos/SDPO/checkpoints/macereason-math-750x5-gemma-4-E2B-it-lr3e-6-kl0.001-full-ref10752-k100-frozen-en_only-alpha1.0/macereason-math-750x5-gemma-4-E2B-it-lr3e-6-kl0.001-full-ref10752-k100-frozen-en_only-alpha1.0-global_step_125-hf"
)

exec bash "$SCRIPT_DIR/send_eval_jobs.sh" "${models[@]}"
#"google/gemma-4-E4B-it"
#"google/gemma-4-12B-it"
