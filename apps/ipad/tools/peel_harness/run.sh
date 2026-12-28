#!/bin/bash
# Notebook hint escalation ladder (Underline → Visual → Nudge → Explain): state machine, visibility invariants,
# sequencing, spatial marks and touch routing (macOS, no simulator needed).
set -euo pipefail

cd "$(dirname "$0")/../.."
build_dir="$(mktemp -d "${TMPDIR:-/tmp}/inktex-escalation-harness.XXXXXX")"
trap 'rm -rf "$build_dir"' EXIT

xcrun swiftc -O -warnings-as-errors -parse-as-library \
    tools/peel_harness/main.swift \
    InkTeX/Notebook/PeelStickyModel.swift \
    -o "$build_dir/escalation_harness"
"$build_dir/escalation_harness"
