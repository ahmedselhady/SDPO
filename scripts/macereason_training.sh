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

set_macereason_compile_caches() {
    local cache_root
    cache_root="$(mktemp -d "/tmp/sdpo-compile-${SLURM_JOB_ID:-local}.XXXXXX")" || return
    export TRITON_CACHE_DIR="$cache_root/triton"
    export TORCHINDUCTOR_CACHE_DIR="$cache_root/torchinductor"
    mkdir -p -- "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" || return
    export APPTAINERENV_TRITON_CACHE_DIR="$TRITON_CACHE_DIR"
    export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR"
}

# Slurm can start queued scripts that still use the old helper name.
set_macereason_triton_cache() {
    set_macereason_compile_caches
}
