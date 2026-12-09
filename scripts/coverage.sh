#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

cmd="${1:-run}"
shift || true

single_host_runs() {
    export CARGO_PROFILE_TEST_OPT_LEVEL=0
    local run=(cargo llvm-cov --no-report)
    cargo llvm-cov clean --workspace
    local tier
    for tier in ${TIERS}; do
        echo "── SIMD_BACKEND=${tier}"
        SIMD_BACKEND="${tier}" "${run[@]}" --all-features
    done
    "${run[@]}" --no-default-features
}

cov_ignore() {
    if [[ -n "${COV_IGNORE}" ]]; then
        printf '%s\n' --ignore-filename-regex "${COV_IGNORE}"
    fi
}

case "${cmd}" in
    run)
        single_host_runs
        mapfile -t ignore < <(cov_ignore)
        cargo llvm-cov report --summary-only "${ignore[@]}"
        cargo llvm-cov report --fail-under-lines "${COV_MIN}" "${ignore[@]}"
        ;;
    html)
        single_host_runs
        mapfile -t ignore < <(cov_ignore)
        cargo llvm-cov report --html "${ignore[@]}"
        echo "target/llvm-cov/html/index.html"
        ;;
    *)
        printf 'coverage.sh: unknown command "%s"\n' "${cmd}" >&2
        exit 2
        ;;
esac
