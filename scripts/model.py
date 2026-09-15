"""Download pinned weights or launch a separately installed vLLM service."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlparse
from rumi.config import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["download", "serve", "preflight"])
    p.add_argument("--config", default="configs/model.yaml")
    args = p.parse_args()
    c = load_config(args.config)
    path = Path(c["model_path"]).resolve()
    if args.action == "download":
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().model_info(c["repo_id"], revision=c["revision"], files_metadata=True)
        needed = sum(f.size or 0 for f in info.siblings)
        parent = path.parent
        parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(parent).free < needed + 5*1024**3:
            raise SystemExit("Insufficient disk space for checkpoint plus 5 GiB headroom")
        snapshot_download(c["repo_id"], revision=info.sha, local_dir=str(path), max_workers=2)
        (path/"model_manifest.json").write_text(json.dumps({"repo_id": c["repo_id"], "commit": info.sha,
                                                           "estimated_bytes": needed}, indent=2))
        return
    gpu_nodes = list(Path("/dev").glob("nvidia[0-9]*"))
    report = {"gpu_devices": [str(x) for x in gpu_nodes], "vllm": shutil.which("vllm"),
              "weights_present": (path/"config.json").exists(), "model_path": str(path)}
    print(json.dumps(report, indent=2))
    if args.action == "preflight":
        return
    if not gpu_nodes or not report["vllm"] or not report["weights_present"]:
        raise SystemExit("Cannot serve: enable GPU, install vLLM in a separate environment, and download weights first")
    url = urlparse(c["base_url"])
    if url.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Service must bind to loopback")
    cmd = ["vllm", "serve", str(path), "--host", url.hostname, "--port", str(url.port or 8000),
           "--served-model-name", c["served_model_name"], "--max-model-len", str(c["context_length"]),
           "--tensor-parallel-size", str(c["tensor_parallel_size"]), "--seed", str(c["seed"]),
           "--gpu-memory-utilization", str(c["gpu_memory_utilization"])]
    if c["thinking"]:
        cmd += ["--reasoning-parser", "qwen3"]
    if c["tools"]:
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
