#!/bin/sh
# Build the manuscript PDF in a scratch folder: build.sh [outdir]
set -e
SRC=$(cd "$(dirname "$0")" && pwd)
B=${1:-/tmp/build}
rm -rf "$B"; mkdir -p "$B"
cp "$SRC"/manuscript/*.tex "$SRC"/template_jsm/jsm.sty "$SRC"/figures/*.png "$B"/
cd "$B"
[ -f sim_text.tex ] || echo "" > sim_text.tex
[ -f tab_sim.tex ] || printf 'A & KBQR & 0 & 0 & 95 & 0 & 0 & 95 \\\\\n' > tab_sim.tex
grep -q simR numbers.tex || printf '%s\n' '\providecommand{\simR}{500}\providecommand{\atrue}{2.20}\providecommand{\btrueedu}{0}\providecommand{\btruefac}{0}\providecommand{\sdln}{0.9}' >> numbers.tex
for i in 1 2 3; do pdflatex -interaction=nonstopmode manuscript.tex > /dev/null 2>&1 || true; done
grep -E "^!|Overfull|Citation.*undefined|Reference.*undefined" manuscript.log | sort | uniq -c || true
pdfinfo manuscript.pdf | grep Pages
