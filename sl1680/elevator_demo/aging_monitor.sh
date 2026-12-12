#!/bin/bash
LOG="/mnt/storage/storage/aging_test_$(date +%Y%m%d_%H%M%S).log"
echo "timestamp,pid,rss_kb,cpu_pct,threads,fds,ffmpeg_cnt,gst_cnt,root_avail_kb,storage_avail_kb,temp_mc" > "$LOG"

while true; do
    TS=$(date "+%Y-%m-%d %H:%M:%S")
    PID=$(pgrep -f "python3.*elevator_monitor.py" | head -n 1)
    if [ -n "$PID" ]; then
        RSS=$(awk '/VmRSS/{print $2}' /proc/$PID/status 2>/dev/null || echo 0)
        TH=$(awk '/Threads/{print $2}' /proc/$PID/status 2>/dev/null || echo 0)
        FD=$(ls /proc/$PID/fd 2>/dev/null | wc -l)
        CPU=$(ps -p "$PID" -o %cpu= | tr -d ' ')
    else
        RSS=0; TH=0; FD=0; CPU=0
    fi
    FF_CNT=$(pgrep -fc ffmpeg)
    GST_CNT=$(pgrep -fc gst-launch)
    ROOT_AVAIL=$(df -k / | awk 'NR==2{print $4}')
    STOR_AVAIL=$(df -k /mnt/storage | awk 'NR==2{print $4}')
    TEMP=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0)

    echo "$TS,$PID,$RSS,$CPU,$TH,$FD,$FF_CNT,$GST_CNT,$ROOT_AVAIL,$STOR_AVAIL,$TEMP" >> "$LOG"
    sleep 10
done
