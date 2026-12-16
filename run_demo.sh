#!/bin/bash
# Live watchable demo (WSLg display on the PC). Extra args pass through, e.g. --rate 2
cd "$(dirname "$0")" && source .venv-screen/bin/activate && export DISPLAY=:0
exec python demo_chat.py --model checkpoints/aug_norm "$@"
