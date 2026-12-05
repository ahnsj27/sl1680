#!/bin/bash
pkill -f "/home/debian/nfs/llm/web.py" && echo "Stopped LLM web server" || echo "Not running"
