#!/bin/bash
# KV save -> kill -> reload -> restore -> prefill hit (MiniCPM, parallel 1)
export HSA_OVERRIDE_GFX_VERSION=10.3.0
BIN=/home/boxuser/llama.cpp/build-hip/bin/llama-server
M=/opt/models-extra/MiniCPM5-15B-A2.5B.IQ4_XS.gguf
SP=/home/boxuser/slot_saves; mkdir -p $SP; PORT=8131
launch(){ nohup $BIN -m $M --device ROCm0 -c 32768 --flash-attn on --cache-type-k q8_0 --cache-type-v q4_0 --slot-save-path $SP --parallel 1 --host 127.0.0.1 --port $PORT > /tmp/slot_srv$1.log 2>&1 & echo $! >/tmp/slot_srv$1.pid; for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && break; sleep 2; done; }
launch ""
echo "health: $(curl -s -m3 http://127.0.0.1:$PORT/health)"
python3 - > /tmp/pfx.txt <<'PY'
import random
random.seed(11)
w="сервер кластер узел питание кабель рейка аптайм нагрузка память диск ядро тред лог ошибка восстановление коммутатор порт канал база запрос транзакция индекс кэш реплика шард метрика алерт порог".split()
print(" ".join(random.choice(w) for _ in range(3000)))
PY
PFX=$(cat /tmp/pfx.txt)
ask(){ curl -s -m 300 http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$PFX$1\"}],\"max_tokens\":16,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}"; }
echo "== req1 =="; t0=$(date +%s.%N); ask " Какое первое слово префикса? Ответь одним словом." > /tmp/r1.json; t1=$(date +%s.%N)
python3 -c "import json;d=json.load(open('/tmp/r1.json'));print('prompt=',d['usage']['prompt_tokens'],'|',(d['choices'][0]['message']['content'][:50]))"
python3 -c "print('wall1=%.1f'%($t1-$t0))"
echo "== save =="; curl -s -w " [%{http_code}]" -X POST "http://127.0.0.1:$PORT/slots/0?action=save" -H "Content-Type: application/json" -d '{"filename":"mcpm_kv.bin"}'; echo
ls -l $SP/ | grep mcpm
echo "== kill + reload =="; kill $(cat /tmp/slot_srv.pid); sleep 4; launch 2
echo "health2: $(curl -s -m3 http://127.0.0.1:$PORT/health)"
echo "== restore =="; curl -s -w " [%{http_code}]" -X POST "http://127.0.0.1:$PORT/slots/0?action=restore" -H "Content-Type: application/json" -d '{"filename":"mcpm_kv.bin"}'; echo
echo "== req2 same prefix =="; t2=$(date +%s.%N); ask " Какое последнее слово префикса? Ответь одним словом." > /tmp/r2.json; t3=$(date +%s.%N)
python3 -c "import json;d=json.load(open('/tmp/r2.json'));print('prompt=',d['usage']['prompt_tokens'],'|',(d['choices'][0]['message']['content'][:50]))"
python3 -c "print('wall2=%.1f'%($t3-$t2))"
grep -E "slot n_decoded|prompt eval time" /tmp/slot_srv2.log | tail -2
kill $(cat /tmp/slot_srv2.pid); echo KVS_TEST_DONE
