"""Local GGUF smoke and measurement. Linux cloud only. No MTP or remote data."""
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import requests
from PIL import Image

BASE = "http://127.0.0.1:19056"
MODELS = {"tf": ("wolle-one-checkpoint-Q3_K_XL.gguf", "mmproj-BF16.gguf"),
          "hy": ("hybrid.gguf", "mmproj-Qwen4-35B-A3B-Q8_0.gguf")}


def snapshot(process):
    stat = process.memory_info()
    counts = process.io_counters()
    cpu = process.cpu_times()
    fields = Path(f"/proc/{process.pid}/status").read_text().splitlines()
    file_kib = int(next(x for x in fields if x.startswith("RssFile:")).split()[1])
    return dict(rss=stat.rss, rss_file=file_kib*1024, global_cache=psutil.virtual_memory().cached,
                proc_read=counts.read_bytes, proc_write=counts.write_bytes,
                cpu_seconds=cpu.user+cpu.system)


def post(route, data, process):
    start = snapshot(process)
    tick = time.monotonic()
    response = requests.post(BASE+route, json=data, timeout=180)
    wall = time.monotonic()-tick
    result = response.json()
    if not response.ok:
        raise ValueError(result)
    end = snapshot(process)
    return dict(seconds=wall, timing=result["timings"], start=start, end=end), result


def evaluate(process, output, length):
    output["requests"] = []
    limit = 200 if length == 32 else 10000
    for _ in range(3):
        run, result = post("/completion", dict(prompt=f"List the prime numbers between 1 and {limit}:",
                           n_predict=length, temperature=0, seed=42, cache_prompt=False,
                           return_tokens=True),process)
        ids = result["tokens"]
        if len(ids) != result["tokens_predicted"] or len(ids) != length or result["stop_type"] != "limit":
            raise ValueError((ids,result["stop_type"]))
        run.update(ids=ids, text=result["content"], accepted=len(ids), accepted_per_s=len(ids)/run["seconds"])
        output["requests"].append(run)
    if length == 256:
        return
    output["vision"] = []
    for color in ("red","blue","green"):
        buf = io.BytesIO()
        Image.new("RGB",(224,224),color).save(buf,format="PNG")
        uri = "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
        msg = [{"type":"image_url","image_url":{"url":uri}},
               {"type":"text","text":"Which color fills this image? Answer only red, green or blue."}]
        run, result = post("/v1/chat/completions", dict(messages=[dict(role="user",content=msg)],
                         max_tokens=12, temperature=0, seed=42, cache_prompt=False,
                         chat_template_kwargs={"enable_thinking":False}),process)
        answer = result["choices"][0]["message"]["content"] or ""
        run.update(expected=color, answer=answer, correct=answer.strip().lower().rstrip(".")==color,
                   image_sha256=hashlib.sha256(buf.getvalue()).hexdigest())
        output["vision"].append(run)


def questions(process, output):
    items = [
        ("Who designed the Analytical Engine? Surname only.", "Babbage"),
        ("Which element was named for Ytterby and has atomic number 70?", "ytterbium"),
        ("Podaj nazwisko autora powieści Lalka.", "Prus"),
        ("Który astronom odkrył pulsary w 1967 roku? Podaj nazwisko.", "Bell"),
        ("Кто написал оперу Садко? Только фамилия.", "Римский-Корсаков"),
        ("Какой элемент имеет порядковый номер 43?", "технеций"),
        ("Compute 37 * 19. Digits only.", "703"),
        ("Python output of print(sum(range(2,11,3)))? Digits only.", "15"),
        ("All tulips are flowers. No flowers are rocks. Can a tulip be a rock? Yes or No.", "no"),
    ]
    output["questions"] = []
    for question, answer in items:
        run, result = post("/v1/chat/completions",
                           dict(messages=[dict(role="user",content=question)],
                                max_tokens=24, temperature=0, seed=42, cache_prompt=False,
                                chat_template_kwargs={"enable_thinking":False}),process)
        text = result["choices"][0]["message"]["content"] or ""
        output["questions"].append(dict(question=question, expected=answer, response=text,
                                        seconds=run["seconds"], timing=run["timing"]))


def ten(process, output):
    barrier = threading.Barrier(10,timeout=30)

    def request(i):
        marker = str(391001+137*i)
        barrier.wait()
        run, result = post("/completion", dict(prompt=f"Code: {marker}\nRepeat this code: {marker}\nCode: {marker}\nRepeat this code: ",
                           n_predict=8, temperature=0, seed=42, cache_prompt=False,
                           return_tokens=True),process)
        ids = result["tokens"]
        if len(ids) != result["tokens_predicted"] or len(ids) != 8 or result["stop_type"] != "limit":
            raise ValueError((ids,result["stop_type"]))
        run.update(expected=marker, text=result["content"], ids=ids,
                   starts_correct=result["content"].strip().startswith(marker), accepted_per_s=len(ids)/run["seconds"])
        return run

    with ThreadPoolExecutor(10) as pool:
        start = time.monotonic()
        output["requests"] = list(pool.map(request,range(10)))
        output["seconds"] = time.monotonic()-start
        output["aggregate"] = sum(len(r["ids"]) for r in output["requests"])/output["seconds"]
    for run in output["requests"]:
        run["foreign_marker"] = any(r["expected"] in run["text"] for r in output["requests"] if r != run)


def main(key, backend, layers, mode="single", threads="8"):
    model, proj = MODELS[key]
    name = f"{backend}_{key}"
    if mode in ("ten","long","joint"):
        name += "_"+mode
    elif mode != "single":
        raise ValueError(mode)
    if threads != "8":
        name += f"_t{threads}_ngl{layers}"
    cmd = [f"llama/{backend}/bin/llama-server","-m",model,"--mmproj",proj,
           "--host","127.0.0.1","--port","19056","-t",threads,"-tb",threads,"-ngl",layers,
           "-c","5120" if mode == "ten" else "1024","-np","10" if mode == "ten" else "1","--no-warmup","--offline"]
    if backend == "gpu" and mode in ("ten", "long"):
        cmd.extend(["-lv","4"])
    if mode == "joint":
        if psutil.virtual_memory().available < 80*2**30 or shutil.disk_usage(".").free < 45*2**30:
            raise RuntimeError("insufficient reserve")
        cmd[cmd.index("-c")+1] = str(131072*10)
        cmd[cmd.index("-np")+1] = "10"
        cmd.extend(["-b","128","-ub","128","-lv","4"])
    peaks = {}
    output = dict(cmd=cmd, peak_sampled=peaks, interval_s=0.05)
    if threads != "8":
        output["affinity"] = sorted(os.sched_getaffinity(0))
    begin = time.monotonic()
    stop = threading.Event()
    with open(name+".log","w") as log:
        server = subprocess.Popen(cmd,stdout=log,stderr=log)
        process = psutil.Process(server.pid)

        def monitor():
            last_query = 0
            while not stop.wait(0.05):
                try:
                    for k,v in snapshot(process).items():
                        peaks[k] = max(peaks.get(k,0),v)
                    if backend == "gpu" and time.monotonic()-last_query > 0.4:
                        last_query = time.monotonic()
                        lines = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory",
                                                         "--format=csv,noheader,nounits"],text=True)
                        for line in lines.splitlines():
                            pid, mib = line.split(",")
                            if int(pid) == server.pid:
                                peaks["gpu_pid_mib"] = max(peaks.get("gpu_pid_mib",0), int(mib))
                except (OSError,psutil.Error):
                    return

        worker = threading.Thread(target=monitor)
        worker.start()
        try:
            while server.poll() is None and time.monotonic()-begin < 120:
                try:
                    if requests.get(BASE+"/health",timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(name+" startup")
            output["to_ready_s"] = time.monotonic()-begin
            if mode == "ten":
                ten(process,output)
            elif mode == "joint":
                evaluate(process,output,32)
                output["concurrent"] = {}
                ten(process,output["concurrent"])
                questions(process,output)
            else:
                evaluate(process,output,256 if mode == "long" else 32)
                if backend == "gpu" and mode == "single":
                    questions(process,output)
        finally:
            stop.set()
            worker.join()
            server.terminate()
            server.wait(timeout=30)
            output["total_s"] = time.monotonic()-begin
            Path(name+".json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
