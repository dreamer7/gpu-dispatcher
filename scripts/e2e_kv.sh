#!/bin/bash
# E2E: KV-preemption — acquire посреди сессии, compression, release, возврат с KV
D=http://127.0.0.1:8090
M=/opt/models-extra/MiniCPM5-15B-A2.5B.IQ4_XS.gguf
python3 - > /tmp/e2p.txt <<'PY'
import random
random.seed(7)
w="кластер узел питание кабель рейка аптайм нагрузка память диск ядро тред лог ошибка восстановление коммутатор порт канал база запрос транзакция индекс кэш реплика шард метрика алерт порог смена наряд заявка баланс клапан насос датчик обдув радиатор бэкап восстановление конфиг график агрегатор прокси балансировщик сессия токен сертификат релиз откат".split()
print(" ".join(random.choice(w) for _ in range(3200)))
PY
PFX=$(cat /tmp/e2p.txt)
chat(){ curl -s -m 400 "$D/proxy/llm_pool/v1/chat/completions?kind=vision" -H "Content-Type: application/json" \
 -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":\"$PFX$1\"}],\"max_tokens\":16,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}"; }

echo "== REQ1 (полный префилл) =="
t0=$(date +%s.%N); chat " Какое ПЕРВОЕ слово префикса? Ответь одним словом." > /tmp/e2r1.json; t1=$(date +%s.%N)
python3 -c "import json;d=json.load(open('/tmp/e2r1.json'));print('prompt=',d['usage']['prompt_tokens'],'ans=',d['choices'][0]['message']['content'][:40])" 2>/dev/null || head -c 200 /tmp/e2r1.json
python3 -c "print('WALL1=%.1f s'%($t1-$t0))"
sleep 3; echo "kv files:"; ls -la /home/boxuser/slot_saves/ | grep -i minicpm

echo; echo "== GATE ACQUIRE (preempt) =="
curl -s -m 120 -X POST "$D/gate/acquire" -H "Content-Type: application/json" -d '{"max_wait":60}'; echo
echo "VRAM после acquire: $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used) / 1048576 )) MiB"

echo; echo "== COMPRESSION через разбуженный гейт =="
python3 - <<PY > /tmp/e2comp.json
import json; print(json.dumps({"text": open("/tmp/e2p.txt").read()[:4000], "target_ratio": 0.5}))
PY
curl -s -m 60 -X POST http://127.0.0.1:8101/compress -H "Content-Type: application/json" -d @/tmp/e2comp.json | head -c 150; echo

echo; echo "== GATE RELEASE =="
curl -s -m 30 -X POST "$D/gate/release"; echo
echo "ждём прогрев+restore (до 90 с)..."; sleep 75
curl -s -m5 http://127.0.0.1:8080/running | python3 -c "import json,sys; r=json.load(sys.stdin)['running']; print('running:', [(m['model'].split('/')[-1], m['state']) for m in r])"

echo; echo "== REQ2 (тот же префикс, KV восстановлен) =="
t2=$(date +%s.%N); chat " Какое ПОСЛЕДНЕЕ слово префикса? Ответь одним словом." > /tmp/e2r2.json; t3=$(date +%s.%N)
python3 -c "import json;d=json.load(open('/tmp/e2r2.json'));print('prompt=',d['usage']['prompt_tokens'],'ans=',d['choices'][0]['message']['content'][:40])" 2>/dev/null || head -c 200 /tmp/e2r2.json
python3 -c "print('WALL2=%.1f s'%($t3-$t2))"
echo; echo "== EVENTS =="
curl -s -m5 "$D/events" | python3 -c "import json,sys,datetime; [print(datetime.datetime.fromtimestamp(e['t']).strftime('%H:%M:%S'), e['msg']) for e in json.load(sys.stdin)[-18:]]"
E2E_DONE
