#!/usr/bin/env bash
# Rebuild the report's PDF and Word versions from reports/REPORT_RU.md (needs pandoc + Google Chrome).
set -euo pipefail
cd "$(dirname "$0")/../.."
pandoc reports/REPORT_RU.md -s --embed-resources --resource-path=reports \
  -c reports/build/report.css -o reports/build/REPORT_RU.html
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --no-pdf-header-footer --print-to-pdf=reports/REPORT_RU.pdf "file://$PWD/reports/build/REPORT_RU.html"
pandoc reports/REPORT_RU.md --resource-path=reports -o reports/REPORT_RU.docx
echo "built reports/REPORT_RU.pdf and reports/REPORT_RU.docx"
