"""LLM serving benchmark: Qwen3-4B NVFP4 (TensorRT-LLM on Triton, OpenAI API). Measures time-to-first-token,
decode speed and throughput at concurrency 1/2/4 (in-flight batching). Writes outputs/bench/llm_<stamp>.json."""
import json, statistics, threading, time
from datetime import datetime
from pathlib import Path
from openai import OpenAI

c = OpenAI(base_url="http://127.0.0.1:9000/v1", api_key="local")
PROMPT = [{"role": "user", "content": "Write a 150-word description of a fire mage character for a 16-bit fantasy JRPG."}]


def one(out):
    t = time.perf_counter(); first = None; n = 0
    for ch in c.chat.completions.create(model="ensemble", messages=PROMPT, max_tokens=256, temperature=0.7, stream=True):
        if ch.choices and ch.choices[0].delta.content:
            n += 1
            first = first or time.perf_counter()
    end = time.perf_counter()
    out.append({"ttft_ms": (first - t) * 1000, "total_s": end - t, "chunks": n,
                "decode_tok_s": n / (end - first) if n > 1 else None})


rows = []
one([])  # warm-up
for conc in (1, 2, 4):
    res = []; t = time.perf_counter()
    ths = [threading.Thread(target=one, args=(res,)) for _ in range(conc * 2)]
    # run in waves of `conc`
    for i in range(0, len(ths), conc):
        w = ths[i:i + conc]; [x.start() for x in w]; [x.join() for x in w]
    wall = time.perf_counter() - t
    toks = sum(r["chunks"] for r in res)
    rows.append({"concurrency": conc, "requests": len(res), "ttft_ms_p50": round(statistics.median(r["ttft_ms"] for r in res)),
                 "decode_tok_s_per_stream": round(statistics.median(r["decode_tok_s"] for r in res), 1),
                 "total_tok_s": round(toks / wall, 1)})
    print(rows[-1])
Path("outputs/bench").mkdir(parents=True, exist_ok=True)
Path(f"outputs/bench/llm_{datetime.now():%Y%m%d-%H%M%S}.json").write_text(json.dumps(rows, indent=1))
