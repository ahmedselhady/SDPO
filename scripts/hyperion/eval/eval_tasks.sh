MACEREASON_TASKS=(
    "macereason_math_en"
    "macereason_math_bn"
    "macereason_math_de"
    "macereason_math_es"
    "macereason_math_fr"
    "macereason_math_it"
    "macereason_math_ja"
    "macereason_math_ko"
    "macereason_math_pt"
    "macereason_math_ru"
    "macereason_math_sw"
    "macereason_math_te"
    "macereason_math_th"
    "macereason_math_zh"
)

MGPQA_TASKS=(
    "mgpqa_main_native_cot_zeroshot_multi"
    # "mgpqa_main_english_cot_zeroshot_multi"
)

MMLU_PROX_TASKS=(
    "mmlu_prox_en"
    "mmlu_prox_bn"
    "mmlu_prox_de"
    "mmlu_prox_es"
    "mmlu_prox_fr"
    "mmlu_prox_it"
    "mmlu_prox_ja"
    "mmlu_prox_ko"
    "mmlu_prox_pt"
    "mmlu_prox_ru"
    "mmlu_prox_sw"
    "mmlu_prox_te"
    "mmlu_prox_th"
    "mmlu_prox_zh"
)

POLYMATH_TASKS=(
    polymath_{en,zh,ar,bn,de,es,fr,id,it,ja,ko,ms,pt,ru,sw,te,th,vi}_{low,medium,high,top}
)

EVAL_TASKS=(
    # "${MACEREASON_TASKS[@]}"
    # "${MGPQA_TASKS[@]}"
    "${POLYMATH_TASKS[@]}"
)
    # "${MMLU_PROX_TASKS[@]}"
