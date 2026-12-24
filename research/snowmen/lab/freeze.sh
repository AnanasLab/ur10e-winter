#!/bin/bash
# Freeze the exact bytes used for the last Isaac insertion regression. Never rebuild a tested submission.
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --check runs/platform.sha256
sha256sum --check runs/wide.sha256
diff -qr versions/wide work
cmp versions/e.zip Snowmen.zip
diff -qr versions/e project
sha256sum --check Snowmen.zip.sha256
test ! -e runs/submission && test ! -e versions/f
[ "$(grep -ac '^end ' runs/transfer_f.log)" = 2 ]
[ "$(grep -ac '^insert .* OK' runs/transfer_f.log)" = 12 ]
! grep -aE '^(error |fail |Traceback|SKIP )' runs/transfer_f.log
cp -a work versions/f
cp -a work/. project/
diff -qr versions/f project
mv Snowmen.zip versions/original-e.zip
mv Snowmen.zip.sha256 versions/original-e.sha256
./pack Snowmen
sha256sum Snowmen.zip | tee Snowmen.zip.sha256
cmp versions/original-e.zip versions/e.zip
sha256sum --check runs/wide.sha256
diff -qr versions/wide work
diff -qr versions/f project
unzip -l Snowmen.zip
