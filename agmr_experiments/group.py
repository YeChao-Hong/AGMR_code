"""Generate paired training trials or run one Figure 2 condition on a fresh local worker."""

import argparse
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import sys
import time

import requests

from .build_supervision import read, write

MODELS = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "llama": "meta-llama/Llama-3.1-8B-Instruct"}


def masks(ranking, backbone, seed):
    k = 10 if backbone == "qwen" else 5
    all_heads = [(x["layer"], x["head"]) for x in ranking]
    layers, heads = (28, 28) if backbone == "qwen" else (32, 32)
    if (
        len(all_heads) != layers * heads
        or len(set(all_heads)) != len(all_heads)
        or any(not (0 <= layer < layers and 0 <= h < heads) for layer, h in all_heads)
    ):
        raise ValueError("Ranking must contain the full layer/head grid of this backbone")
    if any(a["score"] < b["score"] for a, b in zip(ranking, ranking[1:])):
        raise ValueError("Expected descending attention scores")
    return all_heads[:k], random.Random(seed).sample(sorted(all_heads[k:]), k)


def wait_ready(worker, url, name):
    with requests.Session() as client:
        client.trust_env = False
        for _ in range(600):
            if worker.poll() is not None:
                raise RuntimeError("Worker exited during startup. Check worker.log")
            try:
                status = client.post(url + "/worker_get_status", timeout=3)
                status.raise_for_status()
                if name in status.json()["model_names"]:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
    raise TimeoutError("Worker did not become ready")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", choices=MODELS, required=True)
    p.add_argument("--model", help="Local checkpoint path (defaults to the HF model ID)")
    p.add_argument(
        "--condition", choices=["react", "icl", "traj", "retrieval", "random"], required=True
    )
    p.add_argument("--task", choices=["alfworld", "sciworld"], default="alfworld")
    p.add_argument("--split", choices=["test", "train"], default="test")
    p.add_argument("--ranking", type=Path)
    p.add_argument("--ids", type=Path, help="JSON list of task indices")
    p.add_argument("--jar", type=Path, help="ScienceWorld JAR")
    p.add_argument("--embedding", default="BAAI/bge-large-en-v1.5")
    p.add_argument("--out", required=True, type=Path, help="Fresh directory for one condition")
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    name = MODELS[args.backbone]
    masked = []
    if args.condition in {"retrieval", "random"}:
        if not args.ranking:
            p.error("Masked runs require --ranking")
        selected, control = masks(read(args.ranking), args.backbone, args.seed)
        masked = selected if args.condition == "retrieval" else control
    task = read(Path(f"eval_agent/configs/task/{args.task}.json"))
    env = task["env_config"]
    if args.task == "sciworld":
        if not args.jar or not args.jar.is_file():
            p.error("Supply --jar for ScienceWorld")
        env["env_jar_path"] = str(args.jar.resolve())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.condition == "icl":
        # The default no-memory prompt builder ignores raw_icl. Add one fixed example explicitly.
        turns = read(Path(env["icl_path"]))[0]
        instruction = Path(env["instruction_path"]).read_text()
        text = "\n".join(t["content"] for t in turns)
        fixed = out / "fixed_instruction.txt"
        fixed.write_text(instruction + "\n\nHere is an example.\n\n" + text + "\n\n---\n\n")
        env["instruction_path"] = str(fixed)
    write(out / f"{args.task}.json", task)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    agent = read(Path("eval_agent/configs/model/fastchat.json"))
    agent["config"].update(controller_address=url, model_name=name)
    write(out / "fastchat.json", agent)
    worker_cmd = [
        sys.executable,
        "-m",
        "fastchat.serve.model_worker",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--worker-address",
        url,
        "--no-register",
        "--model-path",
        args.model or name,
        "--model-names",
        name,
        "--num-gpus",
        "1",
    ]
    if masked:
        worker_cmd += ["--mask-heads", ";".join(f"{layer},{h}" for layer, h in masked)]
    suffix = f"_agmr_{args.split}_{args.condition}_{time.time_ns()}"
    run = [
        sys.executable,
        "-m",
        "eval_agent.main",
        "--agent_config",
        "fastchat",
        "--exp_config",
        args.task,
        "--agent_path",
        str(out),
        "--exp_path",
        str(out),
        "--exp_name",
        suffix,
        "--model_name",
        name,
        "--split",
        args.split,
    ]
    memory = args.condition in {"traj", "retrieval", "random"}
    if memory:
        run += [
            "--use_memory",
            "--use_embedding",
            "--memory_path",
            f"data/{args.task}_traj_memory.json",
            "--embedding_model",
            args.embedding,
        ]
    if args.ids:
        run += ["--task_ids_file", str(args.ids)]
    source = (
        Path("outputs_enhanced_100")
        / name.replace("/", "_")
        / (args.task + suffix + ("_memory_emb" if memory else ""))
    )
    write(out / "commands.json", dict(worker=worker_cmd, agent=run, seed=args.seed, masked=masked))
    if args.dry_run:
        return
    child_env = dict(os.environ, NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    with (out / "worker.log").open("w") as log:
        worker = subprocess.Popen(worker_cmd, stdout=log, stderr=subprocess.STDOUT, env=child_env)
        try:
            wait_ready(worker, url, name)
            if masked:
                applied = set()
                for layer, indexes in re.findall(
                    r"Layer (\d+): Masked heads \[([\d, ]+)\]", (out / "worker.log").read_text()
                ):
                    applied.update((int(layer), int(h)) for h in indexes.split(","))
                if applied != set(masked):
                    raise RuntimeError(
                        "Worker did not confirm the requested mask. Check worker.log"
                    )
            with (out / "agent.log").open("w") as log_agent:
                subprocess.run(
                    run, stdout=log_agent, stderr=subprocess.STDOUT, env=child_env, check=True
                )
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
            if source.is_dir():
                (out / "trials").symlink_to(source.resolve(), target_is_directory=True)
    records = {
        f.stem: read(f)["meta"] for f in source.glob("*.json") if f.stem.replace("_", "").isdigit()
    }
    if not records or any(
        not x["finished"] or bool(x["memory_used"]) != memory for x in records.values()
    ):
        raise RuntimeError("Missing or invalid trial results. Inspect agent.log")
    if args.ids and set(records) != set(map(str, read(args.ids))):
        raise RuntimeError("Not all requested trial IDs finished")
    if not args.ids:
        if args.task == "alfworld":
            expected = {str(i) for i in range(134 if args.split == "test" else 3321)}
        else:
            mapping = read(Path("eval_agent/data/sciworld/taskname2id.json"))
            tasks = read(Path(f"eval_agent/data/sciworld/{args.split}_indices.json"))
            expected = {f"{mapping[task]}_{index}" for task, index in tasks}
        if set(records) != expected:
            raise RuntimeError(
                f"Expected {len(expected)} trials, got {len(records)}. See agent.log"
            )
    field = "success" if args.task == "alfworld" else "reward"
    result = dict(
        metric=field,
        tasks=len(records),
        mean_x100=100 * sum(float(x[field]) for x in records.values()) / len(records),
    )
    write(out / "summary.json", result)
    print(result)


if __name__ == "__main__":
    main()
