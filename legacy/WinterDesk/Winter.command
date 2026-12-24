#!/bin/bash
set -eu
cd "$(dirname "$0")"
if curl -fsS --noproxy '*' http://127.0.0.1:8791/admin/ 2>/dev/null | grep -q '<title>Winter · UR10e'; then
    open http://127.0.0.1:8791/admin/
else
    exec python3 server.py --open
fi
