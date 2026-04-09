#!/usr/bin/env bash
set -euo pipefail

docker run --rm -it \
  --volume .:/home/dev/project \
  --volume train-vggt-uv-cache:/home/dev/.cache/uv \
  --volume nvim-data:/home/dev/.local/share/nvim/ \
  --volume /run/host-services/ssh-auth.sock:/ssh-agent \
  -p 8080:8080 \
  -e SSH_AUTH_SOCK=/ssh-agent \
  --workdir /home/dev/project \
  dev-python
