#!/usr/bin/env python3
"""gpdisp — GPU-очередной диспетчер vision-бокса (MVP, stdlib-only).

Идея (как qstat/torque, только для наших карт):
  Исполнители = абстракции карт/пулов моделей:
    gate      LLMLingua-2 :8101 на RX6700 (P1 компрессия; суспенд 120 с сам, wake ~0.2 c)
    swap      llama-swap :8080  на RX6700 (пул LLM/vision/tts/sd-моделей, одна резидентна)
    qwentts   qwen-tts :8110    на RX6700 (park/wake)
    sd480     sd-server :8085   на RX480 (SDXL Lightning, резидент, без холодного старта)
  6700 — один VRAM-пул: исполнители gate/swap/qwentts КОНФЛИКТУЮТ по памяти карты,
  sd480 — независимая карта.
  Классы задач имеют приоритет, типовую длительность (EMA-калибровка по факту) и
  цену фоллбэка. Диспетчер решает: ставить в очередь или сразу уходить на фоллбэк
  (правило оператора: ждать дольше фоллбэка = не ждать).

API (порт DISP_PORT=8090):
  GET  /status                  — qstat-подобный снимок (json?pretty=1)
  POST /job  {kind,...}         — билет: {decision: queued|fallback, job_id, eta_s, pos}
  POST /job/<id>/start|done     — честный учёт начала/конца (est_ms можно в done)
  POST /gate/acquire            — P1-хук перед :8101/compress: освободить VRAM 6700 и
                                  добудиться гейта; {ok, waited_s, note}
  POST /proxy/<exec>/<path...>  — прозрачный forward + авто-учёт длительности
  GET  /events                  — ring-лог решений
"""
import json, os, re, hashlib, sqlite3, subprocess, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DISP_PORT = 8090
DISP_T0 = time.time()

# ===== единый конфиг gpdisp.json (оператор 10.12: настройки не должны слетать) =====
# Файл рядом со скриптом (или $GPDISP_CONFIG). Все ключи необязательны — дефолты в коде.
def _load_cfg():
    p = os.environ.get("GPDISP_CONFIG") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpdisp.json")
    try:
        return json.load(open(p))
    except FileNotFoundError:
        return {}
    except Exception as e:  # битый JSON — живём на дефолтах, но громко
        print(f"gpdisp: {p} не прочитан ({e}), работаю на дефолтах", flush=True)
        return {}

CFG = _load_cfg()
_EP = CFG.get("endpoints", {})
_RES = CFG.get("resident", {})
GATE = _EP.get("compress_gate", "http://127.0.0.1:8101")
SWAP = _EP.get("llm_pool", "http://127.0.0.1:8080")
QWENTTS = _EP.get("tts_qwen", "http://127.0.0.1:8110")
SD480 = _EP.get("img_480", "http://127.0.0.1:8085")
WHISPER480 = _EP.get("whisper_480", "http://127.0.0.1:8120")
ORNI = _RES.get("warm_model", "/opt/models-extra/MiniCPM5-15B-A2.5B.IQ4_XS.gguf")  # тёплый резидент (экстрактор)
DO_NOT_WARM = tuple(_RES.get("do_not_warm", ["Qwen3VL", "MiniCPM-V-4.7"]))  # на карту не греть: только свап по факту vision
CPU_SPARE_MODEL = _RES.get("cpu_spare_record", "piper-ru")  # своп на CPU-запись = выгрузка GPU-модели с 6700
PAUSE_FILE_6700 = "/tmp/sd-pause-6700"  # файл-сигнал для pause-hook в sd-server (llama-swap env SD_PAUSE_FILE)
VRAM6700 = "/sys/class/drm/card2/device/mem_info_vram_used"
VRAM6700_TOTAL = "/sys/class/drm/card2/device/mem_info_vram_total"
GPU6700_BUSY = "/sys/class/drm/card2/device/gpu_busy_percent"
GPU480_BUSY = "/sys/class/drm/card1/device/gpu_busy_percent"
VRAM480 = "/sys/class/drm/card1/device/mem_info_vram_used"
VRAM480_TOTAL = "/sys/class/drm/card1/device/mem_info_vram_total"

def _num(path):
    try: return int(open(path).read())
    except Exception: return -1

POOL_MODELS = {  # статические чипы пулов для дашборда: card -> [(pool, model)]
    "6700": [("llm_pool", "lfm3-omni"), ("llm_pool", "b25-text"), ("llm_pool", "flux-dev"),
             ("llm_pool", "flux3-klein"), ("llm_pool", "sdxl-lightning"), ("llm_pool", "sdxl-realvis-xl"),
             ("compress_gate", "llmlingua-2"), ("tts_qwen", "qwen3-tts-0.6b"),
             ("cpu_records", "piper-ru/kokoro/chatterbox")],
    "480":  [("img_480", "sdxl-lightning-4step"), ("cpu_stt", "whisper-v3-turbo")],
}

def tts_gpu_state():
    try:
        import json as _j
        h = _j.loads(http(QWENTTS + "/health", tmo=3))
        for k in ("on_gpu", "gpu_load", "loaded"):
            if k in h: return 1 if h[k] else 0
        return 0
    except Exception:
        return -1

def resident_models():
    """[(card, pool, model)] по ps — llama/sd серверы + резидент 480 (по порту 8085)."""
    res = []
    out = subprocess.run(["bash", "-c", "ps -eo args | grep -E 'llama[-]server -m |sd[-]server --diffusion-model' | grep -v grep | head -8"],
                         capture_output=True, text=True).stdout
    for ln in out.splitlines():
        ln = ln.strip()
        if not ln: continue
        try:
            if "8085" in ln:
                continue  # резидент 480 обрабатываем ниже
            if "llama-server" in ln:
                mp = ln.split("-m ", 1)[1].split()[0]; res.append(("6700", "llm_pool", os.path.basename(mp)))
            elif "sd-server" in ln:
                mp = ln.split("--diffusion-model ", 1)[1].split()[0]; res.append(("6700", "llm_pool", os.path.basename(mp)))
        except Exception: pass
    try:
        http("http://127.0.0.1:8085/sdapi/v1/options", tmo=2); res.append(("480", "img_480", "sdxl-lightning-4step"))
    except Exception: pass
    return res

def metrics_text():
    import time as _t
    now = _t.time()
    L = []
    def m(name, labels, val):
        if val is None: return
        L.append(f"{name}{{{labels}}} {val}")
    p = probe()
    u67 = p.get("vram6700_used", -1); t67 = p.get("vram6700_total", 0)
    # ВНИМАНИЕ: на этом драйвере mem_info_* отдаёт БАЙТЫ (проверено: total=10720641024) → МиБ = //1048576
    m("gpdisp_vram_used_mib", 'card="6700"', (u67 // 1048576) if u67 > 0 else -1)
    m("gpdisp_vram_total_mib", 'card="6700"', t67 // 1048576 if t67 else 10224)
    u48 = _num(VRAM480); t48 = _num(VRAM480_TOTAL)
    m("gpdisp_vram_used_mib", 'card="480"', (u48 // 1048576) if u48 > 0 else -1)
    m("gpdisp_vram_total_mib", 'card="480"', t48 // 1048576 if t48 > 0 else 8192)
    m("gpdisp_gpu_busy_percent", 'card="6700"', _num(GPU6700_BUSY))
    m("gpdisp_gpu_busy_percent", 'card="480"', _num(GPU480_BUSY))
    # состояние карт: 0=простой, 1=работает, 2=пауза (для 480 без пауз: 0/1)
    for card, pools in (("6700", ("compress_gate", "llm_pool", "tts_qwen")), ("480", ("img_480",))):
        running = any(j["ex"] in pools and j["state"] == "running" for j in STATE["jobs"].values())
        paused = card == "6700" and os.path.exists(PAUSE_FILE_6700) and running
        st = 2 if paused else (1 if running else 0)
        m("gpdisp_card_state", f'card="{card}"', st)
    m("gpdisp_gate_on_gpu", "", 1 if p.get("gate_on_gpu") else 0)
    m("gpdisp_tts_on_gpu", "", tts_gpu_state())
    for card, pool, model in resident_models():
        m("gpdisp_model_resident", f'card="{card}",pool="{pool}",model="{model}"', 1)
    # очередь: строка на задачу + оценка
    for jid, j in STATE["jobs"].items():
        if j["state"] not in ("queued", "running", "delayed"): continue
        kind = j["kind"]; ex = j["ex"]; prio = j.get("prio", KINDS[kind]["prio"])
        lab = f'job_id="{jid}",kind="{kind}",exec="{ex}",state="{j["state"]}",prio="{prio}"'
        if j["state"] == "running":
            m("gpdisp_queue_row", lab, round(now - j.get("t0", now), 1))
            m("gpdisp_job_elapsed_seconds", f'job_id="{jid}",kind="{kind}",exec="{ex}"', round(now - j.get("t0", now), 1))
            m("gpdisp_job_est_seconds", f'job_id="{jid}",kind="{kind}",exec="{ex}"', dur_of(kind, ex))
        else:
            eta = remaining(ex) + dur_of(kind, ex)
            m("gpdisp_queue_row", lab, round(eta, 1))
            m("gpdisp_queue_eta_seconds", f'job_id="{jid}",kind="{kind}",exec="{ex}"', round(eta, 1))
    # счётчики и EMA из журнала
    try:
        con = _db()
        for kind, stt, n in con.execute("SELECT kind,state,COUNT(*) FROM jobs WHERE client <> 'demo' GROUP BY kind,state"):
            m("gpdisp_jobs_total", f'kind="{kind}",state="{stt}"', n)
        con.close()
    except Exception: pass
    for key, v in STATE["ema"].items():
        kind, ex = key.split(":", 1)
        m("gpdisp_ema_seconds", f'kind="{kind}",exec="{ex}"', round(v, 1))
    m("gpdisp_events_pending", "", len(STATE["events"]))
    # info-метрики для лого-панелей дашборда (msg/err санитизируются от кавычек/скобок)
    def san(s):
        return str(s).replace("\n", " ")[:110].translate(str.maketrans({'"': "'", "\\": "", "{": "(", "}": ")"}))
    evs = STATE["events"][-40:]
    for i, e in enumerate(evs):
        ordn = len(STATE["events"]) - len(evs) + i
        tstr = time.strftime("%H:%M:%S", time.localtime(e["t"]))
        m("gpdisp_event_info", f'ord="{ordn:07d}",hhmm="{tstr}",msg="{san(e["msg"])}"', 1)
    for j in history_list(80):
        m("gpdisp_hist_info",
          f'id="{int(j["id"] or 0):07d}",kind="{j["kind"]}",exec="{j["exec"]}",prio="{j["prio"]}",state="{j["state"]}",'
          f'client="{j["client"]}",hhmm="{time.strftime("%H:%M:%S", time.localtime(j["t0"] or 0))}",dur="{j["dur_s"] or j["elapsed"] or ""}",err="{san(j["err"])}"', 1)
    return "\n".join(L) + "\n"

_QTAIL = re.compile(r"[-_](?:IQ\d+[A-Za-z0-9_]*|Q\d+[A-Za-z0-9_]*|FF16|BF16|F16|FP16|F32)$", re.I)
_EXT = re.compile(r"\.(?:gguf|safetensors|bin|onnx)$", re.I)

def _short_model(m):
    """Qwen3VL-8B-Instruct-Q4_K_M.gguf -> Qwen3VL-8B-Instruct (квант и так понятен, оператор 10.12)"""
    if not m:
        return m
    return _QTAIL.sub("", _EXT.sub("", str(m)))

def history_list(n=100):
    out = []
    try:
        con = _db()
        for r in con.execute("SELECT id,kind,ex,prio,state,client,t0,dur,err,t_start,model FROM jobs WHERE client <> 'demo' ORDER BY t0 DESC LIMIT ?", (n,)):
            out.append(dict(id=r[0], kind=r[1], exec=r[2], prio=r[3], state=r[4], client=r[5],
                            gpu=(None if r[9] is None else ("480" if EXEC_POOL.get(r[2]) == "gpu480" else "6700")),
                            t0=r[6], t_start=r[9],                            dur_s=(round(r[7], 2) if r[7] else None),
                            elapsed=(round(time.time() - r[6], 2) if r[4] == "running" and r[6] else None),
                            model=_short_model(r[10] or ""),
                            err=(r[8] or "")[:120]))
        con.close()
    except Exception: pass
    return out

SLOT_DIR = "/home/ph7/slot_saves"

def swap_child_url(model=None):
    """URL активного llama.cpp-чада свапа (порт из /running). None если чада нет."""
    import re as _re
    try:
        r = json.loads(http(SWAP + "/running", tmo=5))
        for m in r.get("running", []):
            if "llama-server" not in m.get("cmd", ""): continue
            if model and m.get("model") != model: continue
            mm = _re.search(r"--port (\d+)", m["cmd"])
            if mm: return "http://127.0.0.1:" + mm.group(1)
    except Exception: pass
    return None

def kv_file(model):
    import re as _re
    return "kv_" + _re.sub(r"[^A-Za-z0-9._-]", "_", model.split("/")[-1]) + ".bin"

def kv_save(model):
    u = swap_child_url(model)
    if not u: return False
    try:
        r = json.loads(http(u + "/slots/0?action=save", data=json.dumps({"filename": kv_file(model)}).encode(), tmo=60))
        n = r.get("n_saved", 0)
        if n:
            STATE["kv_pending"] = model
            STATE.setdefault("kv_saved_set", set()).add(model)
        return n > 0
    except Exception as e:
        ev(f"kv_save fail: {e}"); return False

def kv_restore(model):
    u = swap_child_url(model)
    if not u: return False
    try:
        r = json.loads(http(u + "/slots/0?action=restore", data=json.dumps({"filename": kv_file(model)}).encode(), tmo=60))
        if r.get("n_restored"):
            ev(f"kv_restore {model.split('/')[-1]}: {r['n_restored']} токенов, {r['timings']['restore_ms']:.0f} мс")
            return True
    except Exception as e: ev(f"kv_restore fail: {e}")
    return False

def swap_pause():
    try:
        http(SWAP + "/api/models/pause", data=b"{}", tmo=10); ev("swap: модели на паузе (запросы свапа встают в очередь)")
        return True
    except Exception as e: ev(f"swap pause fail: {e}"); return False

def swap_resume():
    try:
        http(SWAP + "/api/models/resume", data=b"{}", tmo=10); ev("swap: resume — модели снова принимают запросы")
        return True
    except Exception as e: ev(f"swap resume fail: {e}"); return False

def restore_kv_model():
    """После resume свапа: прогреть чекпойнт-модель и вернуть её KV — следующий запрос
    префиллит только хвост. Замер на MiniCPM: 6.9K префилл 16.2 с -> 1.3 с после restore."""
    if swap_gpu_busy() or any(j["state"] == "running" and j["ex"] == "llm_pool"
                              for j in STATE["jobs"].values()):
        return
    model = STATE.get("kv_pending") or ORNI
    try:
        http(SWAP + "/v1/chat/completions", data=json.dumps({"model": model,
             "messages": [{"role": "user", "content": "ok"}],
             "max_tokens": 1, "chat_template_kwargs": {"enable_thinking": False}}).encode(), tmo=300)
    except Exception as e:
        ev(f"restore_kv warm fail: {e}")
    if STATE.get("kv_pending"): kv_restore(STATE["kv_pending"])
    else: ev(f"restore_kv: {os.path.basename(model).split('.')[0]} прогрета (без чекпойнта)")

def ensure_tts_room(need=2600 * 1024 * 1024):
    """TTS-пробуждение на 8110 требует ~2.2-2.6 GiB. Если пул swap держит тяжёлую модель и
    места нет — перезапускаем llama-swap (выгружает всё), но только пока нет running llm_pool."""
    if tts_gpu_state() == 1:
        return True  # qwen-tts уже резидентом на GPU (веса загружены) — место не нужно (оператор 10.12: tts врал ожиданием при gpu_load=true)
    try:
        free = _num(VRAM6700_TOTAL) - _num(VRAM6700)
    except Exception:
        return False
    if free >= need:
        return True
    jobs = STATE.get("jobs", {})
    if any(j.get("state") == "running" and j.get("ex") == "llm_pool" for j in jobs.values()):  # ex, не exec! (баг-фикс 10.12)
        ev("tts: VRAM плотна, но llm_pool занята — не выгружаю")
        return False
    if sd_busy():
        ev("tts: на 6700 идёт диффузия — swap не трогаем (убьёт кадр), TTS пойдёт в резерв")
        return False
    last = STATE.get("llm_last")
    if last and kv_save(last):
        ev("tts: KV-чекпойнт сохранён перед выгрузкой")
    ev("tts: мало VRAM — ставлю swap на pause-выгрузку")
    if swap_pause():
        STATE["swap_paused"] = True
    else:
        try:
            subprocess.run(["sudo", "systemctl", "restart", "llama-swap"], timeout=30)
        except Exception as e:
            ev(f"tts: reload swap не удался: {e}")
            return False
    for _ in range(30):
        try:
            free = _num(VRAM6700_TOTAL) - _num(VRAM6700)
        except Exception:
            return False
        if free >= need:
            return True
        time.sleep(1.5)
    return False


_K_CFG = CFG.get("kinds", {})
def _kind(name, prio, dur, fb, ex):
    d = dict(prio=prio, dur=dur, fb=fb, ex=ex)
    ov = _K_CFG.get(name) or {}
    for k in ("prio", "dur", "fb", "ex"):
        if k in ov: d[k] = ov[k]
    return d

VRAM_GATE_FREE = int(CFG.get("gate", {}).get("vram_used_max_mib", 8200)) * 1024 * 1024
KINDS = {  # вес-приоритет (меньше = тяжелее/важнее), полосы с зазорами: можно вставить 15 между 10 и 20,
           # типовая длительность s, цена фоллбэка s (None=фоллбэка нет), исполнитель. Перекрыто gpdisp.json
    "compress":     _kind("compress", 10, 8,   240,  "compress_gate"),
    "vision":       _kind("vision", 20, 25,  60,   "llm_pool"),
    "mem0":         _kind("mem0", 25, 18,  None, "llm_pool"),   # mem0-auto + авто-эпизоды: единый класс (оператор 10.12), 2-е место после realtime-пары
    "tts":          _kind("tts", 30, 25,  30,   "tts_qwen"),
    "stt":          _kind("stt", 30, 10,  None, "img_480"),     # whisper-v3-turbo резидентом на 480 (оператор 09.12: prio 30)
    "img_quality":  _kind("img_quality", 50, 170, None, "llm_pool"),
    "img_fast":     _kind("img_fast", 50, 35,  None, "img_480"),
}
# стартовые оценки скорости по паре (kind, исполнитель); дальше — EMA по замерам
SEED_DUR = {("img_fast", "img_480"): 15, ("img_fast", "llm_pool"): 30}
for _sd in CFG.get("seed_dur", []):
    try: SEED_DUR[(_sd[0], _sd[1])] = float(_sd[2])
    except Exception: pass
# штраф за то, что на 6700 картинка обязана пропускать вперёд тяжёлые задачи (веса <50)
YIELD_PENALTY_6700 = int(CFG.get("yield_penalty_6700_s", 25))
# старые имена классов — алиасы, чтобы не ломать уже написанные вызовы
KIND_ALIAS = {**{"episode": "mem0", "episodes": "mem0", "extract": "mem0", "mem0_auto": "mem0",
                 "sd_fast": "img_fast", "sd_quality": "img_quality"},
              **CFG.get("kind_alias", {})}
# исполнитель -> пул VRAM (конфликтные исполнители делят одну карту)
EXEC_POOL = {"compress_gate": "gpu6700", "llm_pool": "gpu6700", "tts_qwen": "gpu6700", "img_480": "gpu480",
             "whisper_480": "gpu480"}
EXEC_ALIAS = {"gate": "compress_gate", "swap": "llm_pool", "qwentts": "tts_qwen", "sd480": "img_480",
              "whisper480": "whisper_480"}
ENDPOINT_BY_EXEC = {"compress_gate": GATE, "llm_pool": SWAP,
                    "tts_qwen": QWENTTS, "img_480": SD480, "whisper_480": WHISPER480}
# «запасной аэродром»: CPU-only запись llama-swap. Её запуск ВЫГРУЖАЕТ GPU-модель с 6700
# (у llama-swap нет API выгрузки) — освобождаем VRAM под гейт. TTS Piper (русские голоса).
CPU_EVICT_MODEL = CPU_SPARE_MODEL
DB = os.path.expanduser("~/gpu-dispatcher/gpdisp.db")
ACQ_LOG = os.path.expanduser("~/gpu-dispatcher/acquire_log.jsonl")
GATE_LOG = os.path.expanduser("~/gate_stats.jsonl")  # пишет gate_server.py при каждом реальном сжатии

def _read_jsonl(fp, since=0):
    out = []
    try:
        with open(fp) as f:
            for ln in f:
                try:
                    e = json.loads(ln)
                    if e.get("ts", 0) >= since:
                        out.append(e)
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return out

def comp_stats():
    """статистика компрессий за сегодня (+05): попытки acquire, реально сжатия гейта,
    процент 'гейт выполнил', средние время/рейт, последние 10 и журнал неудач (причина/действие)."""
    d0 = int((time.time() + 5 * 3600) // 86400) * 86400 - 5 * 3600
    now = time.time()
    acq = sorted(_read_jsonl(ACQ_LOG, d0), key=lambda e: e["ts"])
    gate = sorted(_read_jsonl(GATE_LOG, d0), key=lambda e: e["ts"])
    used = set(); done = []; fails = []
    for a in acq:
        if not a.get("ok"):
            fails.append({"ts": a["ts"], "src": a.get("src", "?"),
                          "reason": "acquire: " + (a.get("note") or f"отказ за {a.get('waited_s', 0)} с"),
                          "action": "ушла в фоллбэк"})
            continue
        gi = next((i for i, e in enumerate(gate) if i not in used and a["ts"] <= e["ts"] <= a["ts"] + 600), None)
        if gi is None:
            if now - a["ts"] > 600:
                fails.append({"ts": a["ts"], "src": a.get("src", "?"),
                              "reason": "гейт не вернул сжатие", "action": "ушла в фоллбэк"})
        else:
            used.add(gi); done.append({**gate[gi], "src": a.get("src") or "тест"})
    return {"date": time.strftime("%d.%m", time.gmtime(now + 5 * 3600)),
            "attempts": len(acq), "done": len(done),
            "pct": round(100 * len(done) / len(acq)) if acq else None,
            "avg_s": round(sum(e["ms"] for e in done) / len(done) / 1000.0, 1) if done else 0,
            "avg_ratio": round(sum(e["ratio"] for e in done) / len(done), 2) if done else 0,
            "chars_today": sum(e.get("chars", 0) for e in done),
            "last": [{k: e.get(k) for k in ("ts", "ratio", "ms", "chars", "out", "wake_ms", "rate", "src")}
                     for e in sorted(done, key=lambda x: x["ts"], reverse=True)[:10]],
            "fails": sorted(fails, key=lambda x: x["ts"], reverse=True)[:10]}
_GC = CFG.get("gc", {})
GC_QUEUED_S = int(_GC.get("queued_max_age_s", 600))
GC_RUNNING_S = int(_GC.get("running_max_age_s", 900))
UI_HIST_ROWS = int(CFG.get("ui", {}).get("history_rows", 12))
UI_HIST_BIG = int(CFG.get("ui", {}).get("history_expanded", 50))
# исполнители, делящие один VRAM с гейтом:
SHARES_VRAM_WITH_GATE = ("swap", "qwentts")

def free_vram_for(need_bytes=3_200_000_000):
    """Выгрузить пуловую модель llama-swap, если под TTS/vision не хватает VRAM."""
    try:
        used = int(open("/sys/class/drm/card2/device/mem_info_vram_used").read())
    except Exception:
        return
    if 10_720_641_024 - used > need_bytes: return
    prev = STATE.get("llm_last")
    if not prev: return
    try:
        kv_save(prev)  # KV-чекпойнт ДО выгрузки: иначе чado умирает и сейв ловит Errno 111 (оператор 11.12)
        http(SWAP + "/api/models/unload", data=json.dumps({"model_id": prev}).encode(), tmo=15)
        ev(f"vram: пред-выгрузка {os.path.basename(prev)} (свободно {int(10_720_641_024-used)//1048576}->{(10_720_641_024-used)//1048576}+ MiB needing {need_bytes//1048576})")
        for _ in range(20):
            if int(open("/sys/class/drm/card2/device/mem_info_vram_used").read()) < 1_500_000_000: break
            time.sleep(0.5)
    except Exception as e:
        ev(f"vram pre-unload fail: {e}")

def _db():
    con = sqlite3.connect(DB, timeout=10)
    con.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT, ex TEXT, prio INT, state TEXT, client TEXT, t0 REAL, dur REAL, err TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS events(t INT, msg TEXT)")
    try: con.execute("ALTER TABLE jobs ADD COLUMN t_start REAL")
    except Exception: pass
    try: con.execute("ALTER TABLE jobs ADD COLUMN model TEXT")
    except Exception: pass
    return con

def _journal(jid, j, err=None):
    mdl = j.get("model") or {"img_480": "SDXL-Lightning", "tts_qwen": "qwen3-tts-0.6b",
                             "compress_gate": "llmlingua-2"}.get(j["ex"], "")
    try:
        con = _db()
        con.execute("INSERT OR REPLACE INTO jobs(id,kind,ex,prio,state,client,t0,dur,err,t_start,model) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (jid, j["kind"], j["ex"], KINDS[j["kind"]]["prio"], j["state"], j.get("client",""), j["t0"], j["dur"], err, j.get("t_start"), mdl))
        con.commit(); con.close()
    except Exception as e:
        ev(f"_journal FAIL #{jid}: {e}")  # раньше глоталось молча — история и встала (10.12)

def _load_journal():
    try:
        con = _db()
        for jid, kind, ex, state, client, t0, dur in con.execute(
                "SELECT id,kind,ex,state,client,t0,dur FROM jobs WHERE state IN ('queued','running','delayed')"):
            if time.time() - t0 > 3600: continue
            STATE["jobs"][jid] = dict(kind=kind, ex=ex, dur=dur, state=state, client=client, t0=t0, est_end=time.time()+dur)
            STATE["seq"] = max(STATE["seq"], int(jid))
        # seq = max по ВСЕЙ таблице (не только незавершённые): иначе id после
        # рестарта коллидируются с историей и затирают её (10.12)
        try:
            mx = con.execute("SELECT MAX(CAST(id AS INTEGER)) FROM jobs").fetchone()[0]
            STATE["seq"] = max(STATE["seq"], int(mx or 0))
        except Exception:
            pass
        con.close()
    except Exception: pass

STATE = {"jobs": {}, "seq": 0, "events": [], "ema": {}, "acq_lock": threading.Lock(),
         "restore": None, "idem": {}, "errs": {}}
EV_LOCK = threading.Lock()

def ev(msg):
    with EV_LOCK:
        STATE["events"].append({"t": int(time.time()), "msg": msg})
        del STATE["events"][:-100]
    try:
        con = _db(); con.execute("INSERT INTO events VALUES(?,?)", (int(time.time()), msg)); con.commit(); con.close()
    except Exception: pass

def http(url, data=None, tmo=120, method=None):
    req = urllib.request.Request(url, data=data, method=method)
    if data: req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=tmo) as r:
        return r.read()

def http_retry(url, data=None, tmo=120, tries=3, pause=6):
    """upstream-вызов с ретраями на преходящие отказы свап-окна (llama-swap грузит модель:
    500/502/503, 429 у TTS-чада, connection refused сразу после unload). Длительный socket
    timeout НЕ ретраим — это рабочий запрос, а не окно свапа (оператор 11.12, кейсы #268-271)."""
    for k in range(tries):
        try:
            return http(url, data=data, tmo=tmo)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and k < tries - 1:
                ev(f"upstream {e.code} на {url.rsplit('/', 2)[-2:]} — ретрай {k+1}/{tries-1}")
                time.sleep(pause); continue
            raise
        except urllib.error.URLError as e:
            if k < tries - 1 and "timed out" not in str(e):
                ev(f"upstream недоступен ({str(e)[:60]}) — ретрай {k+1}/{tries-1}")
                time.sleep(pause); continue
            raise

# Дедуп идентичных proxy-запросов (оператор 11.12: прерванные туны регенерируют тот же
# image-запрос → повторная загрузка GPU). Ключ = blake2s тела; hitting ответ отдаём
# из кэша без билета и без GPU. TTL 1 ч, LRU-кап 200.
CACHE = {}
CACHE_TTL = 3600
def cache_get(raw):
    k = hashlib.blake2s(raw, digest_size=16).hexdigest()
    v = CACHE.get(k)
    if v and time.time() - v[0] < CACHE_TTL:
        return v[1], k, int(time.time() - v[0])
    return None, k, 0
def cache_put(k, out):
    if len(CACHE) > 200:
        for kk in sorted(CACHE, key=lambda x: CACHE[x][0])[:60]:
            CACHE.pop(kk, None)
    CACHE[k] = (time.time(), out)

def probe():
    """карта/резиденты — ground truth по ps и /sys, как в swap_guard v2."""
    st = {}
    try: st["vram6700_used"] = int(open(VRAM6700).read()); st["vram6700_total"] = int(open(VRAM6700_TOTAL).read())
    except Exception: st["vram6700_used"] = -1
    out = subprocess.run(["bash", "-c", "ps -eo args | grep -oE '(llama[-]server -m [^ ]+|sd[-]server [^ ]*--diffusion-model [^ ]+)' | grep -v '[-]\\[' | head -3"],
                         capture_output=True, text=True).stdout
    st["resident"] = out.strip() or "none"
    try: st["gate_on_gpu"] = b'"on_gpu": true' in http(GATE + "/health", tmo=3) or b'"on_gpu":true' in http(GATE + "/health", tmo=3)
    except Exception: st["gate_on_gpu"] = None
    try: st["qwentts"] = http(QWENTTS + "/health", tmo=3).decode()[:60]
    except Exception: st["qwentts"] = "down"
    return st

def swap_gpu_busy():
    """сейчас кто-то на 6700 реально пашет (LLM/SD/qwen-tts): мгновенная дельта CPU."""
    pids = subprocess.run(["bash", "-c", "pgrep -f 'llama[-]server|sd[-]server|qwen[_]server|chatter[_]server' | head -8"],
                          capture_output=True, text=True).stdout.split()
    if not pids: return False
    def t(ps):
        s = []
        for p in ps:
            try: s.append(int(subprocess.run(["awk", "{print $14+$15}", f"/proc/{p}/stat"], capture_output=True, text=True).stdout or 0))
            except Exception: s.append(0)
        return s
    a = t(pids); time.sleep(1.0); b = t(pids)
    return any(bb - aa > 100 for aa, bb in zip(a, b))  # >1 ядро*с за 1 с

def gc_running():
    """зависшие running-билеты (клиент сдох не сделав done) — гноим через 15 мин после est_end."""
    now = time.time()
    for j in STATE["jobs"].values():
        if j["state"] == "running" and now - j.get("est_end", j["t0"]) > GC_RUNNING_S:
            if j.get("t_start"): j["dur"] = round(now - j["t_start"], 2)
            j["state"] = "expired"; _journal(str([k for k, v in STATE["jobs"].items() if v is j][0]), j)
            preempt_release(str([k for k, v in STATE["jobs"].items() if v is j][0]))
            ev(f"running job {j['kind']} просрочен и снят с учёта")

def remaining(ex):
    """суммарная оставшаяся работа в очереди исполнителя; протухшие билеты GC-тся."""
    now = time.time(); tot = 0.0
    for j in list(STATE["jobs"].values()):
        if j["ex"] != ex: continue
        if j["state"] == "queued" and now - j["t0"] > GC_QUEUED_S:  # билет без start дольше GC_QUEUED_S — клиент ушёл
            j["state"] = "expired"; ev(f"job {j.get('kind')} #{[k for k,v in STATE['jobs'].items() if v is j][0]} expired (no start)")
            continue
        if j["state"] == "running": tot += max(0.0, j["est_end"] - now)
        elif j["state"] == "queued": tot += j["dur"]
    return tot

def dur_of(kind, ex):
    return STATE["ema"].get(kind + ":" + ex, SEED_DUR.get((kind, ex), KINDS[kind]["dur"]))

def _pending_lighter(ex):
    """суммарная длительность тяжёлых (вес < img) задач, стоящих в очереди пула."""
    return sum(j["dur"] for j in STATE["jobs"].values()
               if j["ex"] == ex and j["state"] == "queued" and j.get("prio", KINDS[j["kind"]]["prio"]) < 50)

def decide(kind, ex=None):
    k = KINDS[kind]; ex = ex or k["ex"]
    fb = k["fb"]
    if kind == "img_fast" and ex == k["ex"]:
        # балансир по реальной скорости: сравнить eta обеих карт, выбрать меньшую
        eta480 = remaining("img_480") + dur_of(kind, "img_480")
        penalty = YIELD_PENALTY_6700 if _pending_lighter("llm_pool") > 0 else 0
        eta67 = remaining("llm_pool") + dur_of(kind, "llm_pool") + penalty
        if eta67 < eta480:
            ex, eta = "llm_pool", eta67
            ev(f"img_fast: 480 eta={eta480:.0f}s vs 6700 eta={eta67:.0f}s (штраф пропуска {penalty}) → 6700")
        else:
            ex, eta = "img_480", eta480
            ev(f"img_fast: 480 eta={eta480:.0f}s vs 6700 eta={eta67:.0f}s (штраф пропуска {penalty}) → 480")
    else:
        eta = remaining(ex) + dur_of(kind, ex)
    if fb is not None and eta > fb:
        ev(f"{kind}: eta={eta:.0f}s > фоллбэк {fb}s → FALLBACK")
        return dict(decision="fallback", eta_s=round(eta), ex=ex, fb_s=fb)
    ev(f"{kind}: queued on {ex}, eta={eta:.0f}s")
    return dict(decision="queued", eta_s=round(eta), ex=ex)

def new_job(kind, ex, est_s=None, client="", run_after=0):
    with EV_LOCK:
        STATE["seq"] += 1; jid = str(STATE["seq"])
    dur = est_s or dur_of(kind, ex)
    st = "delayed" if run_after > 0 else "queued"
    STATE["jobs"][jid] = dict(kind=kind, ex=ex, dur=dur, state=st, client=client, t0=time.time(),
                              prio=KINDS[kind]["prio"], ready_at=time.time() + run_after)
    _journal(jid, STATE["jobs"][jid])
    return jid, dur

def mark(jid, state, est_ms=None):
    j = STATE["jobs"].get(jid)
    if not j: return False
    now = time.time()
    if state == "running":
        j["state"] = "running"; j["est_end"] = now + j["dur"]; j["t_start"] = now
        preempt_touch(jid, j)
    elif state == "done":
        if est_ms:  # EMA-калибровка типовой длительности
            real = float(est_ms) / 1000.0
            key = j["kind"] + ":" + j["ex"]
            prev = STATE["ema"].get(key)
            STATE["ema"][key] = real if prev is None else prev * 0.7 + real * 0.3
        # оператор 12.12: история/план показывали одну и ту же оценку (dur из est при приёме);
        # по done перебиваем dur замером t_start→now — колонка «время» становится реальной
        if j.get("t_start"): j["dur"] = round(now - j["t_start"], 2)
        j["state"] = "done"
        preempt_release(jid)
    _journal(jid, j)
    return True

def admit(ex, prio):
    """admission control: не пускать в пул лёгкую задачу, пока там идёт более тяжёлая (меньший prio).
    Возвращает False если так и не пустили (тяжёлая задача висит вечно — редкость)."""
    pool = EXEC_POOL[ex]; t0 = time.time()
    while time.time() - t0 < 600:
        higher = any(j["state"] == "running" and EXEC_POOL[j["ex"]] == pool
                     and j.get("prio", KINDS[j["kind"]]["prio"]) < prio for j in STATE["jobs"].values())
        if not higher: return True
        time.sleep(2)
    return False

def wake_gate():
    """явный wake гейта; True = VRAM-бюджет под гейт найден."""
    try:
        http(GATE + "/wake", data=b"{}", tmo=20)
        return True
    except Exception:
        return False

def gpu_busy_6700():
    try:
        return int(open("/sys/class/drm/card2/device/gpu_busy_percent").read()) > 60
    except Exception:
        return None

def sd_busy():
    """диффузия на 6700: running-билет img_* ИЛИ sd-server из-под swapа активен.
    ВНИМАНИЕ: standalone sd480.service живёт на card1 и в /running свапа не бывает —
    его процесс не должен считаться за диффузию на 6700 (фикс v13)."""
    ticket = any(j["state"] == "running" and j["ex"] == "llm_pool" and j["kind"].startswith("img")
                 for j in STATE["jobs"].values())
    if ticket:
        return True
    try:
        r = json.loads(http(SWAP + "/running", tmo=5))
        for m in r.get("running", []):
            if "sd-server" in m.get("cmd", "") and m.get("state") not in ("ready", "idle"):
                return True
        return False
    except Exception:
        return gpu_busy_6700() and "sd-server" in probe()["resident"] and not swap_child_url()

# --- pause-bridge (10.12, оператор): картинка встаёт на паузу по шагу перед ЛЮБЫМ
# классом тяжелее её (prio < 50), если тот влезает в headroom от --max-vram -2
# (гейт 1.5 ГБ, TTS ~2.2 ГБ). Для llm_pool-вытеснителей (episodes/vision) пауза
# ВРЕДИТ: swap сериализует модели, пока sd висит на паузе мини не встанет (ни VRAM,
# ни swap_mode) — они честно ждут кадр в очереди. Хук sd.cpp: SD_PAUSE_FILE, шаг-граница,
# авто-резюм потолок 300 с, лог /tmp/sd-pause-events.log.
HEADROOM_PREEMPTORS = ("compress_gate", "tts_qwen")
PAUSE_HOLDERS = set()

def preempt_touch(jid, j):
    try:
        if j["kind"].startswith("img") or j["ex"] not in HEADROOM_PREEMPTORS:
            return
        if j.get("prio", KINDS[j["kind"]]["prio"]) >= KINDS["img_fast"]["prio"]:
            return
        if not sd_busy():
            return
        open(PAUSE_FILE_6700, "w").write(str(int(time.time())))
        PAUSE_HOLDERS.add(jid)
        ev(f"img 6700 на паузе ради {j['kind']} #{jid}")
    except Exception as e:
        ev(f"preempt_touch fail: {e}")

def preempt_release(jid):
    if jid not in PAUSE_HOLDERS:
        return
    PAUSE_HOLDERS.discard(jid)
    if not PAUSE_HOLDERS and os.path.exists(PAUSE_FILE_6700):
        try:
            os.remove(PAUSE_FILE_6700)
            ev("диффузия 6700 возобновлена (держателей паузы нет)")
        except Exception as e:
            ev(f"preempt_release fail: {e}")

def ensure_gate_ready(max_wait=90):
    """P1: освободить VRAM 6700 и разбудить гейт.
    Диффузия на 6700 (sd-server из-под swap) — ПРИОСТАНОВЛИВАЕМ на границе шага (pause-hook),
    а не ждём конца генерации. LLM-модель сверху — прежний сценарий (своп на CPU-запись)."""
    t0 = time.time()
    paused_diffusion = False
    STATE["acq_llm_vram"] = 0
    with STATE["acq_lock"]:
        # 1) на 6700 идёт диффузия (по билету, не по CPU) → пауза на границе шага
        if sd_busy():
            open(PAUSE_FILE_6700, "w").close()
            time.sleep(2.0)  # hook поллит по файлу каждые 400 мс; шаг ≤ пары секунд
            paused_diffusion = True
            ev("acquire: диффузия поставлена на паузу на границе шага")
        # 2) LLM-модель свапа пашет (CPU-детект работает для llama.cpp) — дождаться
        if not paused_diffusion:
            while swap_gpu_busy():
                if time.time() - t0 > max_wait:
                    killed = next((k for k, v in STATE["jobs"].items()
                                   if v["state"] == "running" and v["ex"] == "llm_pool"), None)
                    if killed:
                        STATE["killed_inflight"] = killed
                        ev("acquire: LLM-генерация убивается (preemption), прокси переиграет запрос после resume")
                    break
                time.sleep(2)
        try: used = int(open(VRAM6700).read())
        except Exception: used = 0
        img6700 = any(j["state"] == "running" and j["ex"] == "llm_pool" and j["kind"].startswith("img")
                      for j in STATE["jobs"].values())
        if used > VRAM_GATE_FREE and swap_child_url() and not img6700:
            STATE["acq_llm_vram"] = used
            last = STATE.get("llm_last")
            if last and kv_save(last):
                ev(f"acquire: KV-чекпойнт {last.split('/')[-1]} сохранён")
            if swap_pause():
                STATE["swap_paused"] = True
                ev("acquire: swap на паузе (pause API), веса остаются в page cache")
            else:
                try:
                    http(SWAP + "/v1/audio/speech", data=json.dumps({"model": CPU_EVICT_MODEL, "input": "x"}).encode(), tmo=90)
                except Exception: pass
            for _ in range(15):
                if int(open(VRAM6700).read()) < VRAM_GATE_FREE: break
                time.sleep(1)
        elif used > VRAM_GATE_FREE and not swap_child_url() and not img6700:
            try:
                http(SWAP + "/v1/audio/speech", data=json.dumps({"model": CPU_EVICT_MODEL, "input": "x"}).encode(), tmo=90)
            except Exception: pass
            for _ in range(15):
                if int(open(VRAM6700).read()) < VRAM_GATE_FREE: break
                time.sleep(2)
        # 3) self-test wake
        ok = wake_gate()
        if not ok and paused_diffusion:
            # гейт не влез рядом с диффузией → снимаем паузу, старый путь
            try: os.remove(PAUSE_FILE_6700)
            except FileNotFoundError: pass
            paused_diffusion = False
            ev("acquire: гейт не влез рядом с паузой диффузии → ждём её конца")
            while swap_gpu_busy():
                if time.time() - t0 > max_wait: return dict(ok=False, note="vram squeeze", waited_s=int(time.time() - t0))
                time.sleep(2)
            ok = wake_gate()
        if ok:
            # блокируем admission пула на время сжатия: фиктивный running-билет compress
            jid, _ = new_job("compress", "compress_gate", client="acquire"); STATE["jobs"][jid]["model"] = "llmlingua-2"; mark(jid, "running")
            STATE["acq_job"] = jid
            threading.Timer(3.0, restore_warm).start()
        return dict(ok=ok, waited_s=int(time.time() - t0), paused_diffusion=paused_diffusion,
                    vram_used_mib=used >> 20, job_id=STATE.get("acq_job"))

def release_gate():
    """клиент закончил сжатие: снять паузу диффузии, снять running-билет и
    НЕМЕДЛЕННО свернуть гейт в RAM (Ivan 08.12: не ждать 120 с watchdog'а;
    wake обратно стоит 0.23 с по замерам)."""
    try: os.remove(PAUSE_FILE_6700)
    except FileNotFoundError: pass
    jid = STATE.pop("acq_job", None)
    if jid: mark(jid, "done")
    try:
        http(GATE + "/sleep", data=b"{}", tmo=20)
        ev("гейт свёрнут в RAM сразу после релиза")
    except Exception as e:
        ev(f"gate sleep failed: {e}")
    if STATE.pop("swap_paused", False):
        swap_resume()
        ev("release: swap снят с паузы")
        threading.Timer(1.0, restore_kv_model).start()
    return dict(ok=True)

def restore_warm():
    if STATE.get("swap_paused"): return
    # тяжёлую модель (на ней стоял acquire) рядом с гейтом не греть: не влезет.
    # Её вернёт restore_kv_model после релиза.
    if STATE.get("acq_llm_vram", 0) + 1600 * 1048576 > _num(VRAM6700_TOTAL):
        return
    if swap_gpu_busy() or any(j["state"] == "running" and j["ex"] == "llm_pool"
                              for j in STATE["jobs"].values()):
        return  # на 6700 идёт работа (LLM или диффузия) — свап-прогрев устроил бы войну за VRAM
    try:
        if ORNI in subprocess.run(["bash", "-c", "ps -eo args | grep -o 'llama[-]server -m [^ ]*'"], capture_output=True, text=True).stdout:
            return
    except Exception: pass
    try:
        http(SWAP + "/v1/chat/completions", data=json.dumps({"model": ORNI, "messages": [{"role": "user", "content": "ok"}],
             "max_tokens": 1, "chat_template_kwargs": {"enable_thinking": False}}).encode(), tmo=150)
        ev(f"restore_warm: {os.path.basename(ORNI).split('.')[0]} прогрета обратно")
    except Exception as e: ev(f"restore_warm fail: {e}")


def _amdgpu_fans():
    out = {}
    import glob as _g
    for h in _g.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(h + "/name").read().strip() != "amdgpu": continue
            drms = [d for d in os.listdir(os.path.join(h, "device", "drm")) if re.match(r"card\d+$", d)]
            if not drms: continue
            rpm = int(open(h + "/fan1_input").read()); mx = int(open(h + "/fan1_max").read() or 1)
            d = dict(rpm=rpm, pct=(min(100, round(100 * rpm / mx)) if mx else 0))
            try: d["temp_c"] = round(int(open(h + "/temp1_input").read()) / 1000)
            except Exception: pass
            try:
                for fn in ("power1_average", "power1_input"):
                    try: d["pow_w"] = round(int(open(h + "/" + fn).read()) / 1e6, 1); break
                    except FileNotFoundError: continue
            except Exception: pass
            out[drms[0]] = d
        except Exception: pass
    return out

def ui_status():
    now = time.time()
    t67 = _num(VRAM6700_TOTAL) or 10720641024; t48 = _num(VRAM480_TOTAL) or 8589934592
    def cur(pools):
        js = [(k, j) for k, j in STATE["jobs"].items() if j["ex"] in pools and j["state"] == "running"]
        if not js: return None
        k, j = sorted(js, key=lambda x: x[1]["t0"])[0]
        mdl = j.get("model") or {"img_480": "sdxl-lightning-4step", "tts_qwen": "qwen3-tts-0.6b",
                                 "compress_gate": "llmlingua-2"}.get(j["ex"], "")
        return dict(id=k, kind=j["kind"], model=_short_model(mdl), left=round(max(0, j["est_end"] - now)),
                    elapsed=round(now - j["t0"], 1))
    u67 = _num(VRAM6700); u48 = _num(VRAM480)
    fans = _amdgpu_fans()
    # план выполнения: для каждого исполнителя цепочка [остаток текущей | очередь по приоритету
    # с прогнозом старта от «сейчас»]; длительности — EMA измеренного, иначе дефолт класса.
    # Цепочки исполнителей независимы (gate/tts идут параллельно llm_pool, если VRAM позволяет).
    EX_CARD = {"llm_pool": "gpu0", "compress_gate": "gpu0", "tts_qwen": "gpu0", "img_480": "gpu1"}
    WINDOW_S = 120  # шкала плана: от -120 с (минувшее) до +120 с (план), оператор 10.12
    run67 = cur(("compress_gate", "llm_pool", "tts_qwen")); run48 = cur(("img_480",))
    # недавнее (минувшее окно): завершённые/фейлы/отменённые за последние WINDOW_S секунд
    past = {"gpu0": [], "gpu1": []}
    try:
        con = _db()
        for r in con.execute("SELECT kind,ex,prio,t_start,dur,state,model FROM jobs "
                             "WHERE t_start IS NOT NULL AND state<>'running' AND client<>'demo' "
                             "AND t_start>? ORDER BY t_start DESC LIMIT 15", (now - WINDOW_S - 10,)):
            cd = EX_CARD.get(r[1])
            if not cd:
                continue
            end = (r[3] + (r[4] or 0)) if r[4] else now
            if end < now - WINDOW_S:
                continue
            past[cd].append(dict(kind=r[0], ex=r[1], prio=r[2], rel=round(r[3] - now, 1),
                                 dur=round((r[4] or (now - r[3])), 2), state=r[5], model=_short_model(r[6] or "")))
        con.close()
    except Exception:
        pass
    def _guess_model(kind):  # для предсказания свап-меток у задач в очереди
        if kind == "compress": return "llmlingua-2"
        if kind == "tts": return "qwen3-tts"
        if kind == "stt": return "whisper-v3-turbo"
        if kind.startswith("img"): return "sdxl-lightning-4step"
        if kind == "vision": return "Qwen3VL-8B-Instruct"
        lm = STATE.get("llm_last")
        return _short_model(os.path.basename(str(lm))) if lm else "MiniCPM5-15B"
    # одна шкала на карту (оператор 10.12): минувшее слева, бегущее по центру, план справа;
    # метка-штрих там, где соседние сегменты идут на разных моделях (свап)
    plan = {}
    for card, exes, run in (("gpu0", ("llm_pool", "compress_gate", "tts_qwen"), run67),
                            ("gpu1", ("img_480",), run48)):
        items = []
        if run:
            jr = STATE["jobs"].get(run["id"]) or {}
            pr = jr.get("prio") or KINDS.get(run["kind"], {}).get("prio", 50)
            elapsed, left = run["elapsed"], run["left"]
            items.append(dict(id=run["id"], kind=run["kind"], prio=pr, rel=-elapsed,
                              dur=round(elapsed + left, 2), running=True, model=run.get("model")))
        q = [(k, j) for k, j in STATE["jobs"].items() if j["ex"] in exes and j["state"] in ("queued", "delayed")]
        q.sort(key=lambda x: (x[1].get("prio", KINDS[x[1]["kind"]]["prio"]), str(x[0])))
        off = run["left"] if run else 0.0
        for k, j in q[:8]:
            d = STATE["ema"].get(j["kind"] + ":" + j["ex"]) or KINDS[j["kind"]].get("dur", 15)
            items.append(dict(id=k, kind=j["kind"], prio=j.get("prio", KINDS[j["kind"]]["prio"]),
                              rel=round(off, 1), dur=round(d, 2), running=False, model=_guess_model(j["kind"])))
            off += d
        past[card].sort(key=lambda x: x["rel"])
        plan[card] = dict(items=items, past=past[card],
                          total=round(sum(x["dur"] for x in items if not x["running"]), 1))
    paused = os.path.exists(PAUSE_FILE_6700)
    # источник загрузки (оператор 10.12): счётчик amdgpu gpu_busy_percent врёт — залипает на 99 в простое
    # (проверено: не меняется даже при SIGSTOP всех владельцев рендер-нод). Когда задача идёт —
    # sysfs честный; в простое — процент по мощности (пороги в gpdisp.json busy_power).
    pw67 = fans.get("card2", {}).get("pow_w") or 0
    pw48 = fans.get("card1", {}).get("pow_w") or 0
    _bp = CFG.get("busy_power", {})
    def _pw_pct(pw, card):
        c = _bp.get(card) or {"gpu0": {"idle": 42, "peak": 200}, "gpu1": {"idle": 20, "peak": 110}}[card]
        return max(0, min(100, int(round((pw - c["idle"]) / (c["peak"] - c["idle"]) * 100))))
    busy67 = _num(GPU6700_BUSY) if run67 else _pw_pct(pw67, "gpu0")
    busy48 = _num(GPU480_BUSY) if run48 else _pw_pct(pw48, "gpu1")
    cards = [
        dict(id="gpu0", name="RX 6700", vram_used=max(0, u67) // 1048576, vram_total=t67 // 1048576,
             busy=busy67, state="paused" if (paused and run67) else ("run" if run67 else "idle"),
             cur=run67, plan=plan["gpu0"], fan=fans.get("card2", dict(rpm=0, pct=0)),
             temp_c=fans.get("card2", {}).get("temp_c"), power_w=fans.get("card2", {}).get("pow_w")),
        dict(id="gpu1", name="RX 480", vram_used=max(0, u48) // 1048576, vram_total=t48 // 1048576,
             busy=busy48, state="run" if run48 else "idle",             cur=run48, plan=plan["gpu1"], fan=fans.get("card1", dict(rpm=0, pct=0)),
             temp_c=fans.get("card1", {}).get("temp_c"), power_w=fans.get("card1", {}).get("pow_w")),
    ]
    # пул моделей 6700: swap running + гейт + tts; статусы run/wake/sleep/idle
    pool = []
    swap_models = {}
    try:
        r = json.loads(http(SWAP + "/running", tmo=4))
        for m in r.get("running", []):
            swap_models[os.path.basename(m.get("model", ""))] = m.get("state", "?")
    except Exception: pass
    all_models = {}
    try:
        r = json.loads(http(SWAP + "/v1/models", tmo=4))
        for m in r.get("data", []):
            all_models[os.path.basename(m.get("id", ""))] = ((m.get("status") or {}).get("value")) or "unloaded"
    except Exception: pass
    def _tag(nm):
        return "diff" if any(a in nm.lower() for a in ("flux", "sdxl", "realvis")) else "llm"
    for nm, stt in swap_models.items():
        st = "run" if (run67 and run67.get("model") == nm) else ("warm" if stt in ("run", "ready", "loaded") else ("wake" if stt not in ("sleep",) else "suspend"))
        pool.append(dict(nm=nm.replace(".gguf", ""), tag=_tag(nm), st=st, pool="gpu0"))
    # смёрженные из /v1/models: конфиг-полные (в т.ч. flux/flux3 в unloaded), которых нет в /running
    for nm, stv in all_models.items():
        base = nm.replace(".gguf", "")
        if any(p["nm"] == base for p in pool):
            continue
        st = {"loaded": "warm", "loading": "wake"}.get(stv, "idle")
        pool.append(dict(nm=base, tag=_tag(nm), st=st, pool="gpu0"))
    if STATE.get("kv_pending"):
        nm = os.path.basename(STATE["kv_pending"]).replace(".gguf", "")
        if all(p["nm"] != nm for p in pool):
            pool.append(dict(nm=nm.replace(".IQ4_XS", ""), tag="llm", st="suspend", pool="gpu0"))
    g = probe()
    pool.append(dict(nm="llmlingua-2", tag="gate",
                     st="run" if g.get("gate_on_gpu") else ("wake" if STATE.get("acq_job") else "suspend"), pool="gpu0"))
    tgs = tts_gpu_state()
    pool.append(dict(nm="qwen3-tts-0.6b", tag="tts", st="run" if tgs == 1 else ("suspend" if tgs == 0 else "idle"), pool="gpu0"))
    vram48 = 0
    try: vram48 = int(open("/sys/class/drm/card1/device/mem_info_vram_used").read()) // 1048576
    except Exception: pass
    pool.append(dict(nm="sdxl-lightning-4step", tag="diff", st="run" if run48 else ("warm" if vram48 > 3000 else "idle"), pool="gpu0+gpu1"))
    wps = subprocess.run(["bash", "-c", "ps -eo args | grep -oE '[w]hisper-c[l]i|[w]hisper-s[e]rver'"], capture_output=True, text=True).stdout
    pool.append(dict(nm="whisper-v3-turbo", tag="stt", st="run" if "whisper-cli" in wps else ("warm" if "whisper-server" in wps else "idle"), pool="gpu1"))
    NEED_MB = {"minicpm-v-4.7": 9700, "minicpm": 9400, "ornith": 5500, "llmlingua": 1500, "qwen3-tts": 1300,
               "sdxl-lightning": 3000, "whisper": 2000, "lfm3": 2000, "b25-text": 3500,
               "flux3-klein": 7500, "flux-dev": 7000, "realvis": 7000, "orpheus": 2500, "kokoro": 900,
               "piper": 300, "chatter": 4000}
    for _p in pool:
        _k = (_p.get("nm") or "").lower()
        _p["need_mb"] = next((mb for a, mb in NEED_MB.items() if a in _k), 2200)
    tasks = []
    for k, j in STATE["jobs"].items():
        if j["state"] not in ("running", "queued", "delayed"): continue
        ex = j["ex"]; prio = j.get("prio", KINDS[j["kind"]]["prio"])
        if j["state"] == "running":
            eta = round(max(0, j["est_end"] - now)); where = "gpu1" if ex == "img_480" else "gpu0"
        else:
            eta = round(max(0, remaining(ex) + dur_of(j["kind"], ex))); where = "queue"
        tasks.append(dict(id=k, kind=j["kind"], model=j.get("model") or
                          {"img_480": "sdxl-lightning", "tts_qwen": "qwen3-tts",
                           "compress_gate": "llmlingua-2"}.get(ex, ex),
                          prio=prio, state=j["state"], eta=eta, where=where,
                          t0=j["t0"]))
    tasks.sort(key=lambda x: (x["state"] != "running", x["prio"], x["id"]))
    n_run = sum(1 for j in STATE["jobs"].values() if j["state"] == "running")
    n_q = sum(1 for j in STATE["jobs"].values() if j["state"] in ("queued", "delayed"))
    return dict(ts=now, uptime=int(now - DISP_T0), cards=cards, pool=pool, tasks=tasks,
                events=STATE["events"][-14:], hist=history_list(UI_HIST_ROWS),
                stats=dict(queue=n_q, running=n_run, swap_paused=bool(STATE.get("swap_paused")),
                           gpu_ok=2 if (_num(VRAM6700) > 0 and _num(VRAM480) > 0) else 1))

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def _send_bytes(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")
    def do_GET(self):
        gc_running()
        if self.path.startswith("/metrics"):
            body = metrics_text().encode()
            self.send_response(200); self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path.startswith("/history"):
            n = 100
            for kv in self.path.split("?", 1)[1:]:
                for q in kv.split("&"):
                    if q.startswith("limit="): n = int(q[6:12])
            self._send(200, history_list(n))
        elif self.path.startswith("/comp_stats"):
            self._send(200, comp_stats())
        elif self.path.startswith("/status"):
            st = probe(); queues = {}
            for ex in ("compress_gate", "llm_pool", "tts_qwen", "img_480"):
                jobs = [dict(id=k, kind=j["kind"], state=j["state"], client=j["client"],
                             prio=j.get("prio", KINDS[j["kind"]]["prio"]),
                             eta=round(max(0, j.get("est_end", time.time()) - time.time())) if j["state"] == "running" else None)
                        for k, j in STATE["jobs"].items() if j["ex"] == ex and j["state"] in ("running", "queued")]
                jobs.sort(key=lambda x: (x["prio"], x["id"]))
                queues[ex] = jobs
            st.update(queues=queues, ema={k: round(v, 1) for k, v in STATE["ema"].items()}, n_done=sum(1 for j in STATE["jobs"].values() if j["state"] == "done"),
                      dlq=[dict(id=k, kind=j["kind"], err=STATE["errs"].get(k, "")) for k, j in STATE["jobs"].items() if j["state"] == "failed"][-20:])
            self._send(200, st)
        elif self.path.startswith("/events"): self._send(200, STATE["events"])
        elif self.path in ("/", "/ui", "/ui/"):
            try:
                body = open("/home/ph7/gpu-dispatcher/ui.html", "rb").read()
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            except Exception: self._send(404, {"error": "no ui.html"})
        elif self.path.startswith("/ui/status") or self.path.startswith("/status"):
            if self.path.startswith("/ui/status"): self._send(200, ui_status())
            else:
                st = probe(); queues = {}
                for ex in ("compress_gate", "llm_pool", "tts_qwen", "img_480"):
                    jobs = [dict(id=k, kind=j["kind"], state=j["state"], client=j["client"],
                                 prio=j.get("prio", KINDS[j["kind"]]["prio"]),
                                 eta=round(max(0, j.get("est_end", time.time()) - time.time())) if j["state"] == "running" else None)
                            for k, j in STATE["jobs"].items() if j["ex"] == ex and j["state"] in ("running", "queued")]
                    jobs.sort(key=lambda x: (x["prio"], x["id"])); queues[ex] = jobs
                st.update(queues=queues, ema={k: round(v, 1) for k, v in STATE["ema"].items()},
                          n_done=sum(1 for j in STATE["jobs"].values() if j["state"] == "done"),
                          dlq=[dict(id=k, kind=j["kind"], err=STATE["errs"].get(k, ""))
                               for k, j in STATE["jobs"].items() if j["state"] == "failed"][-20:])
                self._send(200, st)
        else: self._send(404, {"error": "nf"})
    def do_POST(self):
        p = self.path
        gc_running()
        if p == "/job":
            b = self._body(); kind = KIND_ALIAS.get(b.get("kind"), b.get("kind"))
            if kind not in KINDS: return self._send(400, {"error": "unknown kind"})
            ex = b.get("ex"); ex = EXEC_ALIAS.get(ex, ex) if ex else ex
            key = b.get("key")  # Celery/Temporal-style идемпотентность: повтор = тот же билет
            if key and key in STATE["idem"]:
                jid = STATE["idem"][key]
                j = STATE["jobs"].get(jid)
                return self._send(200, dict(decision="duplicate", job_id=jid, state=(j or {}).get("state")))
            d = decide(kind, ex)
            if d["decision"] == "queued":
                jid, _ = new_job(kind, d["ex"], b.get("est_s"), b.get("client", ""), b.get("run_after", 0))
                if key: STATE["idem"][key] = jid
                d["job_id"] = jid; d["pos"] = sum(1 for j in STATE["jobs"].values() if j["ex"] == d["ex"] and j["state"] == "queued")
            self._send(200, d)
        elif p.startswith("/job/") and p.rsplit("/", 1)[-1] in ("start", "done"):
            jid = p.split("/")[2]; act = p.rsplit("/", 1)[1]
            b = self._body() if "done" in p else {}
            self._send(200, {"ok": mark(jid, "running" if act == "start" else "done", b.get("est_ms"))})
        elif p.startswith("/job/") and p.rsplit("/", 1)[-1] == "cancel":
            jid = p.split("/")[2]; j = STATE["jobs"].get(jid)
            if j and j["state"] in ("queued", "delayed", "running"):
                j["state"] = "canceled"; _journal(jid, j); preempt_release(jid); ev(f"job {j['kind']} #{jid} canceled")
                self._send(200, {"ok": True})
            else: self._send(404, {"error": "no such cancellable job"})
        elif p.startswith("/job/") and p.rsplit("/", 1)[-1] == "reprio":
            jid = p.split("/")[2]; j = STATE["jobs"].get(jid); b = self._body()
            if j and j["state"] in ("queued", "delayed") and isinstance(b.get("prio"), int):
                j["prio"] = b["prio"]; _journal(jid, j)
                ev(f"job {j['kind']} #{jid} reprio -> {b['prio']}")
                self._send(200, {"ok": True, "prio": j["prio"]})
            else: self._send(400, {"error": "only queued jobs can be reprio'd"})
        elif p == "/gate/acquire":
            b = self._body() if int(self.headers.get("Content-Length") or 0) else {}
            res = ensure_gate_ready(b.get("max_wait", 90))
            try:  # журнал попыток компрессии: ok/refused + причина + источник (статистика UI, 10.12)
                with open(ACQ_LOG, "a") as f:
                    f.write(json.dumps({"ts": int(time.time()), "ok": bool(res.get("ok")),
                                        "waited_s": res.get("waited_s", 0), "note": res.get("note", ""),
                                        "src": str(b.get("src", "?"))}) + "\n")
            except Exception: pass
            self._send(200, res)
        elif p == "/gate/release":
            self._send(200, release_gate())
        elif p.startswith("/proxy/"):
            raw_path = p.split("?", 1); pth = raw_path[0]; qs = raw_path[1] if len(raw_path) > 1 else ""
            ex_raw = pth.split("/proxy/")[1].split("/", 1)[0]
            ex = ex_raw if ex_raw in ENDPOINT_BY_EXEC else EXEC_ALIAS.get(ex_raw)
            rest = pth.split("/proxy/")[1].split("/", 1)[1]
            if ex not in ENDPOINT_BY_EXEC: return self._send(400, {"error": "unknown executor"})
            kind = bkind = None
            for kv in qs.split("&"):
                if kv.startswith("kind="): bkind = kv[5:]
            kind = KIND_ALIAS.get(bkind or "", None) or {"img_480": "img_fast", "compress_gate": "compress",
                                                        "tts_qwen": "tts", "llm_pool": "vision",
                                                        "whisper_480": "stt"}[ex]
            n = int(self.headers.get("Content-Length") or 0); raw = self.rfile.read(n)
            ckey = None
            if raw:  # GET-без-тела не кэшируем
                cached, ckey, age = cache_get(raw)
                if cached:
                    ev(f"proxy dedup {ex}: идентичный запрос {age} с назад — отвечаю из кэша, GPU не трогал")
                    return self._send_bytes(200, cached, "audio/wav" if cached[:4] == b"RIFF" else "application/json")
            if not admit(ex, KINDS[kind]["prio"]):
                return self._send(429, {"error": "pool busy with heavier jobs", "pool": EXEC_POOL[ex]})
            if ex == "tts_qwen":
                free_vram_for()
            if ex == "tts_qwen" and not ensure_tts_room():
                return self._send(503, {"error": "tts room unavailable"})
            acqj = STATE.get("acq_job")
            if ex == "compress_gate" and isinstance(acqj, str) and STATE["jobs"].get(acqj, {}).get("state") == "running":
                jid = acqj  # не плодим двойной билет: компрессия уже учтена acquire-хуком
            else:
                jid, _ = new_job(kind, ex, client="proxy"); mark(jid, "running")
            t0 = time.time()
            model = None
            try: model = json.loads(raw).get("model")
            except Exception: pass
            if model: STATE["jobs"][jid]["model"] = os.path.basename(str(model))
            # mem0-экстракторы (MiniCPM5/gemma/Ornith через прокси) — это НЕ vision: единый класс
            # kind=mem0 для истории и плана (оператор 10.12: не различить cron-эпизоды и плагин — пишем mem0)
            if kind == "vision" and not bkind and any(s in str(model) for s in ("MiniCPM5", "gemma-4", "Ornith")):
                kind = "mem0"; STATE["jobs"][jid]["kind"] = kind
            # гибридно-thinking MiniCPM: без флага ответ уходит в reasoning_content и съедает
            # время пачки (vision-батч 10 фото = 282 с thinking-ридинга, оператор 12.12) —
            # инжектим enable_thinking:false в пересылаемое тело; ключ дедупа (ckey) остаётся
            # по клиентскому raw, явный chat_template_kwargs клиента не перетираем.
            if ex == "llm_pool" and model and "MiniCPM" in str(model):
                try:
                    bj = json.loads(raw)
                    if isinstance(bj, dict) and "chat_template_kwargs" not in bj:
                        bj["chat_template_kwargs"] = {"enable_thinking": False}
                        raw = json.dumps(bj).encode()
                except Exception: pass
            if ex == "llm_pool":
                if STATE.get("swap_paused"):
                    swap_resume(); STATE["swap_paused"] = False
                    ev("proxy: swap снят с паузы под LLM-запрос")
                    if STATE.get("kv_pending"): kv_restore(STATE["kv_pending"])
                prev = STATE.get("llm_last")
                if model and prev and prev != model:
                    try:
                        if kv_save(prev):
                            ev(f"proxy: KV {os.path.basename(prev)} спасён перед выгрузкой")
                        http(SWAP + "/api/models/unload", data=json.dumps({"model_id": prev}).encode(), tmo=15)
                        ev(f"proxy: пред-выгрузка {os.path.basename(prev)} под {os.path.basename(model)}")
                        for _ in range(20):
                            v = int(open("/sys/class/drm/card2/device/mem_info_vram_used").read())
                            if v < 1_500_000_000: break
                            time.sleep(0.5)
                    except Exception as e:
                        ev(f"proxy pre-unload fail: {e}")
                    def _warm_and_restore(m=model):
                        # прогреть новое чадo (llama-swap поднимет его на 1-токенном запросе)
                        # и вернуть KV-чекпойнт ДО фактического запроса — иначе префилл платится
                        # с нуля прямо на живой картинке (оператор 11.12)
                        if m not in STATE.get("kv_saved_set", set()): return
                        try:
                            http(SWAP + "/v1/chat/completions", data=json.dumps({
                                "model": m, "messages": [{"role": "user", "content": "ok"}],
                                "max_tokens": 1,
                                "chat_template_kwargs": {"enable_thinking": False}}).encode(), tmo=300)
                            kv_restore(m)
                        except Exception as e:
                            ev(f"proxy warm-before-switch fail: {e}")
                    _warm_and_restore()
            try:
                out = http_retry(f"{ENDPOINT_BY_EXEC[ex]}/{rest}", data=raw, tmo=900)
                if raw and ckey: cache_put(ckey, out)
                if ex == "llm_pool" and model:
                    STATE["llm_last"] = model
                    threading.Thread(target=kv_save, args=(model,), daemon=True).start()
                mark(jid, "done", est_ms=int((time.time() - t0) * 1000))
                try:
                    self._send(200, json.loads(out))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    self._send_bytes(200, out, "audio/wav" if out[:4] == b"RIFF" else "application/octet-stream")
            except Exception as e:
                replayed = False
                if ex == "llm_pool" and jid == STATE.pop("killed_inflight", None):
                    ev(f"proxy llm #{jid} прерван preemption — переигрываю после resume")
                    for _ in range(600):
                        if not STATE.get("swap_paused"): break
                        time.sleep(1)
                    try:
                        if STATE.get("kv_pending") and model == STATE.get("kv_pending"):
                            kv_restore(model)
                        out = http_retry(f"{ENDPOINT_BY_EXEC[ex]}/{rest}", data=raw, tmo=900)
                        STATE["llm_last"] = model
                        threading.Thread(target=kv_save, args=(model,), daemon=True).start()
                        mark(jid, "done", est_ms=int((time.time() - t0) * 1000))
                        try: self._send(200, json.loads(out))
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            self._send_bytes(200, out, "application/octet-stream")
                        replayed = True
                    except Exception as e2:
                        e = e2
                if not replayed:
                    mark(jid, "done", est_ms=int((time.time() - t0) * 1000))
                    j = STATE["jobs"][jid];
                    if j.get("t_start"): j["dur"] = round(time.time() - j["t_start"], 2)
                    j["state"] = "failed"; STATE["errs"][jid] = str(e)[:200]
                    _journal(jid, j, str(e)[:200]); ev(f"proxy {ex} job {jid} FAILED: {str(e)[:120]}")
                    self._send(502, {"error": str(e)})
        else: self._send(404, {"error": "nf"})

if __name__ == "__main__":
    _load_journal()
    ev("gpdisp start")
    ThreadingHTTPServer(("0.0.0.0", DISP_PORT), H).serve_forever()
