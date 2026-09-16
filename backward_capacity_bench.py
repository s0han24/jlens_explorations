"""Find the largest Qwen model this Mac can run an interp-style backward pass on
(gradient of a scalar wrt input embeddings, propagated through the whole frozen model
-- same pattern as the vjp-on-hidden-state cell in mlx_tutorial.ipynb).

Each model is run in its own subprocess so a Metal allocation failure or an OS OOM
kill in one model doesn't take the whole benchmark down.

Usage:
    python backward_capacity_bench.py                      # run all models
    python backward_capacity_bench.py --worker <model_id>   # internal: single model
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

MODELS = [
    "mlx-community/Qwen3-1.7B-4bit",
    "mlx-community/Qwen3-8B-4bit",
]

MEMORY_LIMIT_BYTES = 14 * 1024**3  # leave ~2GB headroom for the OS on a 16GB machine
PROMPT = "Explain, in a few sentences, why the sky appears blue during the day."
SEQ_LEN_TARGET = 128
TIMEOUT_S = 900


def cache_dir_for(model_id: str) -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--"))


def cleanup_model_cache(model_id: str):
    """Delete this model's downloaded weights so the next download doesn't run us out
    of disk (we only have ~42GB free and the three models total ~23.5GB)."""
    d = cache_dir_for(model_id)
    if d.exists():
        size_gb = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1024**3
        shutil.rmtree(d)
        print(f"(cleaned up {model_id} cache, freed ~{size_gb:.1f}GB)")


def run_worker(model_id: str):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.utils import _download

    mx.set_memory_limit(MEMORY_LIMIT_BYTES)
    mx.reset_peak_memory()

    t0 = time.time()
    model_path = _download(model_id)  # network download happens here (if not cached)
    t_download = time.time() - t0

    t0 = time.time()
    model, tokenizer = load(str(model_path))  # local disk -> MLX arrays, no network
    t_load = time.time() - t0

    ids = tokenizer.encode(PROMPT)
    if len(ids) < SEQ_LEN_TARGET:
        ids = (ids * (SEQ_LEN_TARGET // len(ids) + 1))[:SEQ_LEN_TARGET]
    else:
        ids = ids[:SEQ_LEN_TARGET]
    input_ids = mx.array(ids)[None]  # (1, seq_len)

    t0 = time.time()
    embeds = model.model.embed_tokens(input_ids)
    mx.eval(embeds)
    t_embed = time.time() - t0

    def f(e):
        logits = model(input_ids, input_embeddings=e)
        return logits.astype(mx.float32).sum()

    t0 = time.time()
    grad = mx.grad(f)(embeds)
    mx.eval(grad)
    t_backward = time.time() - t0

    peak_gb = mx.get_peak_memory() / 1024**3
    print(
        f"RESULT_OK peak_gb={peak_gb:.2f} download_s={t_download:.1f} "
        f"load_s={t_load:.1f} embed_s={t_embed:.1f} backward_s={t_backward:.1f}"
    )


def main():
    results = []
    for model_id in MODELS:
        print(f"\n=== {model_id} ===", flush=True)
        t0 = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", model_id],
                capture_output=True,
                text=True,
                timeout=TIMEOUT_S,
            )
            timed_out = False
        except subprocess.TimeoutExpired as e:
            proc = None
            timed_out = True
        dt = time.time() - t0

        ok, metrics, error = False, {}, None
        if timed_out:
            error = f"timed out after {TIMEOUT_S}s (likely thrashing/swapping)"
        elif proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("RESULT_OK"):
                    ok = True
                    metrics = dict(
                        tok.split("=") for tok in line.split()[1:]
                    )  # e.g. {"peak_gb": "1.32", "download_s": "10.0", ...}
            if not ok:
                error = "worker exited 0 but no RESULT_OK line found"
        else:
            if proc.returncode < 0:
                error = f"killed by signal {-proc.returncode} (likely OS OOM kill)"
            else:
                stderr_lines = [l for l in proc.stderr.splitlines() if l.strip()]
                error = stderr_lines[-1] if stderr_lines else f"exit code {proc.returncode}"

        results.append((model_id, ok, metrics, dt, error))

        if proc is not None:
            print(proc.stdout)
            if not ok:
                print(f"FAILED: {error}")
                print("--- stderr tail ---")
                print("\n".join(proc.stderr.splitlines()[-20:]))
        else:
            print(f"FAILED: {error}")

        cleanup_model_cache(model_id)

    print("\n\n=== SUMMARY ===")
    header = f"{'model':32s} {'status':6s} {'peak_gb':8s} {'download_s':10s} {'load_s':8s} {'embed_s':8s} {'backward_s':10s} error"
    print(header)
    for model_id, ok, metrics, dt, error in results:
        status = "OK" if ok else "FAIL"
        print(
            f"{model_id:32s} {status:6s} "
            f"{metrics.get('peak_gb', '-'):8s} "
            f"{metrics.get('download_s', '-'):10s} "
            f"{metrics.get('load_s', '-'):8s} "
            f"{metrics.get('embed_s', '-'):8s} "
            f"{metrics.get('backward_s', '-'):10s} "
            f"{error or ''}"
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2])
    else:
        main()
