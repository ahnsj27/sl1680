#!/bin/bash
pkill -f "/home/debian/nfs/llm/web.py" 2>/dev/null
nohup /home/debian/nfs/llm/.venv/bin/python /home/debian/nfs/llm/web.py > /tmp/llm_web.log 2>&1 &
echo "Started LLM web server (PID $!)"
