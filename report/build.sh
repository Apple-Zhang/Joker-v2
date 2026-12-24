#!/usr/bin/env bash
set -euo pipefail

REPORT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${JOKER_REPORT_BUILD_DIR:-${TMPDIR:-/tmp}/joker-v2-report-build}"
mkdir -p "$BUILD_DIR"
rm -f "$BUILD_DIR"/main.aux "$BUILD_DIR"/main.toc "$BUILD_DIR"/main.out \
      "$BUILD_DIR"/main.lof "$BUILD_DIR"/main.lot "$BUILD_DIR"/*.log

if command -v latexmk >/dev/null 2>&1 && command -v xelatex >/dev/null 2>&1; then
    echo "[build] Using system latexmk + xelatex"
    (cd "$REPORT_DIR" && latexmk -xelatex -interaction=nonstopmode -outdir="$BUILD_DIR" main.tex)
else
    TECTONIC="${TECTONIC_BIN:-tectonic}"
    if ! command -v "$TECTONIC" >/dev/null 2>&1; then
        echo "[build] Error: tectonic not found. Add it to PATH or set TECTONIC_BIN." >&2
        exit 1
    fi
    TECTONIC="$(command -v "$TECTONIC")"
    CACHE_DIR="${TECTONIC_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/tectonic}"
    mkdir -p "$CACHE_DIR"
    export TECTONIC_CACHE_DIR="$CACHE_DIR"
    ARGS=(-o "$BUILD_DIR" --keep-logs --keep-intermediates -r 3)
    if [ "${TECTONIC_OFFLINE:-0}" = "1" ]; then
        ARGS+=(-C)
    fi
    echo "[build] Using $TECTONIC (cache: $TECTONIC_CACHE_DIR)"
    "$TECTONIC" "${ARGS[@]}" "$REPORT_DIR/main.tex"
fi

cp "$BUILD_DIR/main.pdf" "$REPORT_DIR/joker-v2-technical-report.pdf"
echo "[build] PDF written to $REPORT_DIR/joker-v2-technical-report.pdf"
if [ -f "$BUILD_DIR/main.log" ]; then
    echo "[build] Warnings summary:"
    grep -E "LaTeX Warning|Package .* Warning|Overfull \\\\hbox|Missing character" "$BUILD_DIR/main.log" | head -40 || true
fi
