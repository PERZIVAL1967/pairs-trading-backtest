#!/usr/bin/env bash
# Compile the paper and copy it to reports/ under its hand-in name. Needs: brew install tectonic
set -euo pipefail
cd "$(dirname "$0")"
tectonic main.tex
cp main.pdf "../reports/Парный_трейдинг_Толкушкин_А_М_3МЭО3.pdf"
echo "built reports/Парный_трейдинг_Толкушкин_А_М_3МЭО3.pdf"
