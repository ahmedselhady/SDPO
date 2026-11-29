# Shared launcher settings for mAceReason SDPO training.

macereason_model_tag() {
    local model_name="${1%/}"
    model_name="${model_name##*/}"
    local normalized_name="${model_name,,}"

    if [[ "$normalized_name" == *nemotron* ]]; then
        printf '%s\n' nemotron
    elif [[ "$normalized_name" =~ qwen[^-]*-([0-9]+([.][0-9]+)?)b([^[:alnum:]]|$) ]]; then
        printf 'qwen-%sB\n' "${BASH_REMATCH[1]}"
    else
        printf '%s\n' "$model_name"
    fi
}

set_macereason_triton_cache() {
    TRITON_CACHE_DIR="$(mktemp -d "/tmp/sdpo-triton-${SLURM_JOB_ID:-local}.XXXXXX")" || return
    export TRITON_CACHE_DIR
    export APPTAINERENV_TRITON_CACHE_DIR="$TRITON_CACHE_DIR"
}
