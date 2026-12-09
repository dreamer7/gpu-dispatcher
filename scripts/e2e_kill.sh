#!/bin/bash
# E2E-2: убийство живой генерации preemption'ом и прозрачный replay прокси
D=http://127.0.0.1:8090
M=/opt/models-extra/MiniCPM5-15B-A2.5B.IQ4_XS.gguf
echo "VRAM: $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1048576 )) MiB"
# фоновый длинный запрос (генерация ~600 токенов, ~25 c)
( curl -s -m 600 "$D/proxy/llm_pool/v1/chat/completions?kind=vision" -H "Content-Type: application/json" \
  -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":\"Напиши подробный обзорный текст про устройство рейки и питание кластера, минимум 400 слов, по пунктам\"}],\"max_tokens\":600,\"temperature\":0.3,\"chat_template_kwargs\":{\"enable_thinking\":false}}" > /tmp/kill_req.json ) &
BG=$!
sleep 10
echo "== ACQUIRE во время генерации (max_wait=8) =="
curl -s -m 120 -X POST "$D/gate/acquire" -H "Content-Type: application/json" -d '{"max_wait":8}'; echo
echo "VRAM: $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1048576 )) MiB"
sleep 4
echo "== RELEASE =="; curl -s -m 30 -X POST "$D/gate/release"; echo
echo "ждём replay+прогрев..."; wait $BG; echo "== КЛИЕНТ ПОЛУЧИЛ (после replay):"
python3 -c "import json;d=json.load(open('/tmp/kill_req.json'));u=d.get('usage',{});print('completion=',u.get('completion_tokens'),'| answer head:',d['choices'][0]['message']['content'][:80])" 2>/dev/null || head -c 200 /tmp/kill_req.json
echo; echo "== EVENTS =="
curl -s -m5 "$D/events" | python3 -c "import json,sys,datetime; [print(datetime.datetime.fromtimestamp(e['t']).strftime('%H:%M:%S'), e['msg']) for e in json.load(sys.stdin)[-14:]]"
