"""Exclusive 360-second training-time comparison using the amended selection."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import argparse, json, subprocess, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from experiments.backend import load_backend, load_graph, build_model, make_streams, pb_check
from experiments.backend import allocation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    plan = json.loads((ROOT / "configs/hypergrid/time.json").read_text())
    if a.index is None:
        for i, c in enumerate(plan):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--index",
                str(i),
                "--output",
                str(a.output / f"{i:04d}"),
                "--threads",
                str(a.threads),
            ]
            if a.dry_run:
                print(json.dumps(dict(index=i, config=c, command=cmd)))
            else:
                subprocess.run(cmd, check=True)
        return
    if not 0 <= a.index < len(plan):
        p.error("Index outside registered timing matrix")
    c = plan[a.index]
    if a.dry_run:
        print(json.dumps(c))
        return
    if a.output.exists():
        p.error("Output must be new")
    alloc = allocation("cuda", a.threads)
    import numpy as np, torch

    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5080":
        raise RuntimeError("This paper timing protocol requires an RTX 5080")
    spec, m = load_backend("hg24")
    m["runtime"].configure_torch(a.threads)
    g = load_graph(m, spec, c["task"], "cuda")
    model = build_model(m, g, c["method"], c["seed"], c["pb"])
    opt = m["training"].make_optimizer(model, c["lr"])
    st = make_streams(m, g, spec, c["seed"], c["recipe"])
    prefix = st.table.copy()
    ss, _, _ = np.random.SeedSequence([91541, int(c["seed"])]).spawn(3)
    u = np.random.default_rng(ss).random((100000, 4, 2), dtype=np.float64)
    st.table = np.where(u[:, :, 0] < 0.1, 0.0, 24 * u[:, :, 1])
    st.band_order = np.full(100000, -1, dtype=np.int64)
    assert np.array_equal(prefix, st.table[:15000])
    sample = m["training"].Sampler(model.policy)
    a.output.mkdir(parents=True)
    telemetry = []

    def exclusive():
        command = [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
        raw = subprocess.check_output(command, text=True)
        other = [
            line
            for line in raw.splitlines()
            if line.split(",")[0].strip().isdigit() and int(line.split(",")[0]) != os.getpid()
        ]
        telemetry.append(dict(time=time.time(), other_compute_count=len(other)))
        (a.output / "gpu_telemetry.json").write_text(json.dumps(telemetry, indent=2))
        if other:
            raise RuntimeError("Other compute/training processes detected; timing is invalid")

    meta = dict(
        config=c,
        status="RUNNING",
        step=0,
        training_seconds=0.0,
        allocation=alloc,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
    )

    def write():
        (a.output / "status.json").write_text(json.dumps(meta, indent=2))

    def save(name):
        m["runtime"].checkpoint_save(a.output / name, model, opt, st, meta)

    exclusive()
    save("initial.pt")
    points = [dict(index=0, path="initial.pt", step=0, seconds=0.0)]
    elapsed = 0.0
    n = 0
    index = 1
    last_check = 0.0
    torch.cuda.reset_peak_memory_stats()
    try:
        while elapsed < 360:
            if elapsed - last_check >= 5:
                exclusive()
                last_check = elapsed
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                b, u = st.draw()
                paths = sample(b, u)
                m["training"].update(model, opt, paths, b, g.utility[paths.terminals])
                n += 1
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            meta.update(step=n, training_seconds=elapsed)
            if n == 15000:
                save("step15000.pt")
            if elapsed >= index * 36:
                name = f"time{index:02d}.pt"
                save(name)
                points.append(dict(index=index, path=name, step=n, seconds=elapsed))
                index += 1
            if n % 100 == 0:
                write()
        exclusive()
        assert len(points) == 11
        save("final.pt")
        meta.update(
            status="TRAINED",
            pb_check=pb_check(model, c["pb"]),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        write()
        evaluations = []
        for point in points:
            model.load_state_dict(
                torch.load(a.output / point["path"], map_location="cpu", weights_only=False)[
                    "model"
                ]
            )
            laws, rows = m["evaluation"].full_laws(model, np.arange(0, 96.0001, 0.5))
            assert np.max(abs(laws.sum(1) - 1)) < 1e-10
            evaluations.append(dict(**point, metrics=rows))
        (a.output / "evaluation.json").write_text(json.dumps(evaluations, indent=2))
        (a.output / "points.json").write_text(json.dumps(points, indent=2))
        meta["status"] = "COMPLETE"
        write()
    except BaseException as exc:
        meta.update(status="INVALID_OR_FAILED", error=repr(exc))
        write()
        raise


if __name__ == "__main__":
    main()
