#!/bin/bash
# swap_guard.sh v3 — idle-warm MiniCPM (Qwen3VL — по требованию, свап) + занятость GPU. busy по МГНОВЕННОМУ CPU (дельта /proc), не по lifetime-среднему ps.
# Крон VM: */10 ssh ph7@BOX /home/ph7/swap_guard.sh warm ; эпизоды спрашивают "busy".
ORNI="/opt/models-extra/MiniCPM5-15B-A2.5B.IQ4_XS.gguf"  # тёплый резидент по требованию оператора 09.12 (Qwen3VL — по требованию через свап)
GATE="http://127.0.0.1:8101"
srv_pids=$(pgrep -f "llama[-]server|sd[-]server|xtts/server|chatter_server|qwen_server|piper_server|kokoru_server")
sample(){ for p in $srv_pids; do awk '{print $14+$15}' /proc/$p/stat 2>/dev/null; done; }
t1=$(sample); sleep 2; t2=$(sample)
# порог: 1 ядро*2с = 200 тиков ядра; суммарно по всем серверам
busy=0
paste <(echo "$t1") <(echo "$t2") 2>/dev/null | awk '{if ($2-$1 > 200) exit 1}' || busy=1
# гейт компрессии на GPU прямо сейчас — прогрев не лезет на карту
gate_on(){ curl -s --max-time 3 $GATE/health | grep -q '"on_gpu"[[:space:]]*:[[:space:]]*true'; }
case "$1" in
  busy)
    [ "$busy" -gt 0 ] && echo BUSY || echo IDLE ;;
  warm)
    [ "$busy" -gt 0 ] && exit 0
    gate_on && exit 0    # гейт на карте: он сам уснёт через 120 с, греем на следующем тике
    ps -eo args | grep -q "llama[-]server -m $ORNI" && exit 0
    curl -s --max-time 150 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
      -d "{\"model\":\"$ORNI\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":1,\"chat_template_kwargs\":{\"enable_thinking\":false}}" > /dev/null ;;
esac
