"""Command-line driver.

  sage -python run.py prepare  --deploy-seed 1 --bases 16 --R 42 --target 0.05
  sage -python run.py calibrate --lattice data/deploy1.pkl
  sage -python run.py pairs    --lattice data/deploy1.pkl --kind true --count 200 --workers 6
  sage -python run.py pairs    --lattice data/deploy1.pkl --kind null --count 400 --workers 6
  sage -python run.py summary  results/*.jsonl
"""
import argparse, json, math, os, pickle, random, sys, time
from multiprocessing import Pool

import numpy as np

from tclink.model import Instance, window_digits, R_ORDER
from tclink.lattice import (base_reduced, randomized_reduced, check_basis,
                            coset_representative, gso, log2_profile, gaussian_heuristic, n)
from tclink.tester import LinkTester, pruning_for


def _prep_job(args):
    rows0, seed, R, target = args
    rows = rows0 if seed is None else randomized_reduced(rows0, seed)
    coeffs, pred, cost = pruning_for(rows, R, target)
    return {"rows": rows, "coeffs": coeffs, "pruner_success": pred, "pruner_nodes": cost,
            "log2_gs": log2_profile(gso(rows))}


def cmd_prepare(a):
    inst = Instance(random.Random(a.deploy_seed))
    w = inst.weights()
    t0 = time.time()
    rows0 = base_reduced(w, a.deploy_seed)
    jobs = [(rows0, None, a.R, a.target)] + [
        (rows0, 1000 * a.deploy_seed + i, a.R, a.target) for i in range(1, a.bases)]
    with Pool(a.workers) as pool:
        bases = pool.map(_prep_job, jobs)
    t_red = time.time() - t0
    distinct = {tuple(map(tuple, b["rows"])) for b in bases}
    assert len(distinct) == len(bases), "duplicate bases"
    for i, b in enumerate(bases):
        check_basis(w, b["rows"])
        prof = b["log2_gs"]
        print(f"basis {i:2d}: log2|b1*|={prof[0]:.2f} log2|bn*|={prof[-1]:.2f} "
              f"pruner success={b['pruner_success']:.3f} nodes=2^{math.log2(b['pruner_nodes']):.1f}")
    data = {"deploy_seed": a.deploy_seed, "R": a.R, "target": a.target, "bases": bases,
            "reduction_seconds": t_red}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(data, f)
    print(f"{len(bases)} bases, reduction {t_red:.1f}s, GH={gaussian_heuristic():.2f} -> {a.out}")


def cmd_reprune(a):
    """Reuse the first --bases bases of a prepared deployment with a new (R, target)."""
    with open(a.lattice, "rb") as f:
        data = pickle.load(f)
    bases = []
    for b in data["bases"][:a.bases]:
        coeffs, pred, cost = pruning_for(b["rows"], a.R, a.target)
        bases.append(dict(b, coeffs=coeffs, pruner_success=pred, pruner_nodes=cost))
    print(f"{len(bases)} bases, R={a.R}, target={a.target}: pruner nodes per basis "
          f"2^{math.log2(np.mean([b['pruner_nodes'] for b in bases])):.1f}")
    out = dict(data, R=a.R, target=a.target, bases=bases)
    with open(a.out, "wb") as f:
        pickle.dump(out, f)
    print("->", a.out)


def predicted_full_nodes(prof, R):
    """Gaussian-heuristic node count of unpruned CVP enumeration up to radius R."""
    tot = 0.0
    for k in range(1, n + 1):
        lv = (k / 2) * math.log(math.pi) - math.lgamma(k / 2 + 1)
        tot += math.exp(lv + k * math.log(R) - math.log(2) * sum(prof[n - k:]))
    return tot


def cmd_fullenum(a):
    """Unpruned enumeration at small radii, measured against the Gaussian
    heuristic, then the heuristic at the radii that matter."""
    from fpylll import Enumeration
    from fpylll.fplll.enumeration import EnumerationError
    with open(a.lattice, "rb") as f:
        data = pickle.load(f)
    M = gso(data["bases"][0]["rows"])
    prof = log2_profile(M)
    inst = Instance(random.Random(data["deploy_seed"]))
    nA, sA = inst.random_note(random.Random(5))
    delta = (inst.log_commitment(nA, sA) - inst.log_nullifier_hash(nA)) % R_ORDER
    y = coset_representative(inst.lam, inst.weights(), delta)
    t = M.from_canonical(tuple(int(v) for v in y))
    for R in (24, 26, 28):
        E = Enumeration(M)
        t0 = time.perf_counter()
        try:
            E.enumerate(0, n, R * R, 0, target=t)
        except EnumerationError:
            pass
        dt = time.perf_counter() - t0
        nodes = sum(E.get_nodes(level=k) for k in range(n))
        print(f"unpruned R={R}: measured 2^{math.log2(nodes):.2f} nodes ({dt:.1f}s), "
              f"heuristic 2^{math.log2(predicted_full_nodes(prof, R)):.2f}", flush=True)
    for R in (36, 40, 44, 8 * math.sqrt(n)):  # 8 sqrt(62): the longest possible secret
        print(f"unpruned R={R:.4g}: heuristic 2^{math.log2(predicted_full_nodes(prof, R)):.1f} nodes")


def cmd_calibrate(a):
    """Pruner predictions on basis 0 over a grid of (R, target)."""
    with open(a.lattice, "rb") as f:
        data = pickle.load(f)
    rows = data["bases"][0]["rows"]
    for R in (38, 40, 42, 44, 46):
        for t in (0.01, 0.03, 0.1, 0.3):
            _, pred, cost = pruning_for(rows, R, t)
            print(f"R={R} target={t}: pruner success={pred:.3f} nodes=2^{math.log2(cost):.1f} "
                  f"nodes/success=2^{math.log2(cost/pred):.1f}", flush=True)


_TESTER = None
_INST = None


def _init(lattice_path):
    global _TESTER, _INST
    with open(lattice_path, "rb") as f:
        data = pickle.load(f)
    _TESTER = LinkTester(data)
    _INST = Instance(random.Random(data["deploy_seed"]))


def _job(args):
    kind, seed = args
    rng = random.Random(seed)
    inst = _INST
    w = inst.weights()
    nA, sA = inst.random_note(rng)
    logN = inst.log_nullifier_hash(nA)
    if kind == "true":
        logC = inst.log_commitment(nA, sA)
        planted = np.array(window_digits(sA, 248), dtype=np.int64)
    else:  # unrelated deposit: another note's commitment
        nB, sB = inst.random_note(rng)
        logC = inst.log_commitment(nB, sB)
        planted = None
    delta = (logC - logN) % R_ORDER
    if planted is not None:  # the algebra of the claim: C - N = s1 P1 + s2 P2
        assert sum(wj * int(mj) for wj, mj in zip(w, planted)) % R_ORDER == delta
    y = coset_representative(inst.lam, w, delta)
    res = _TESTER.test(y, planted=planted)
    res.update({"kind": kind, "seed": seed,
                "planted_norm": None if planted is None else float(np.linalg.norm(planted))})
    return res


def cmd_pairs(a):
    os.makedirs("results", exist_ok=True)
    with open(a.lattice, "rb") as f:
        deploy = pickle.load(f)["deploy_seed"]
    out = a.out or f"results/deploy{deploy}_{a.kind}_s{a.seed}.jsonl"
    base = {"true": 10**9, "null": 2 * 10**9}[a.kind] + 10**6 * a.seed
    jobs = [(a.kind, base + i) for i in range(a.count)]
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.lattice,)) as pool, open(out, "w") as f:
        for k, res in enumerate(pool.imap_unordered(_job, jobs)):
            res["deploy_seed"] = deploy
            f.write(json.dumps(res) + "\n"); f.flush()
            if (k + 1) % 10 == 0:
                print(f"{k+1}/{a.count} done, {time.time()-t0:.0f}s", flush=True)
    print("->", out)


def cmd_summary(a):
    recs = []
    for p in a.files:
        with open(p) as f:
            recs += [json.loads(l) for l in f if l.strip()]
    K = max(len(r["nodes"]) for r in recs)
    rate = {}
    for kind in ("true", "null"):
        rs = [r for r in recs if r["kind"] == kind]
        if not rs:
            continue
        print(f"\n{kind} pairs: {len(rs)}")
        for k in sorted({1, 2, 4, 8, 16, 32, 64, 128, K}):
            if k > K:
                break
            hit = sum(1 for r in rs if r["first_valid"] is not None and r["first_valid"] < k)
            p = hit / len(rs)
            se = math.sqrt(p * (1 - p) / len(rs))
            rate[(kind, k)] = (p, se)
            print(f"  passes within {k:3d} bases: {hit:4d}/{len(rs)} = {p:.3f} +- {se:.3f}")
        if kind == "true":
            other = sum(1 for r in rs if r["first_valid"] is not None and r["first_planted"] is None)
            print(f"  passes via a vector other than the planted secret: {other}")
            R = a.R
            if R:
                el = [r for r in rs if r["planted_norm"] <= R]
                d = sum(1 for r in el if r["first_valid"] is not None)
                print(f"  secrets with |m| <= {R}: {len(el)}/{len(rs)}, detected among them: {d}/{len(el)}")
        nodes = [x for r in rs for x in r["nodes"]]
        secs = [x for r in rs for x in r["seconds"]]
        print(f"  per-basis enumeration: mean nodes 2^{math.log2(np.mean(nodes)):.2f}, "
              f"mean {np.mean(secs):.2f}s, {1e9*np.sum(secs)/np.sum(nodes):.1f} ns/node")
        print(f"  bases run per pair: mean {np.mean([len(r['nodes']) for r in rs]):.2f}")
    if ("true", K) in rate and ("null", K) in rate:
        (pt, st), (pn, sn) = rate[("true", K)], rate[("null", K)]
        if pt > 0:
            ratio = pn / pt
            se = ratio * math.sqrt((st / pt) ** 2 + ((sn / pn) ** 2 if pn > 0 else 0))
            print(f"\nFP / detection at {K} bases: {ratio:.3f} +- {se:.3f} "
                  f"(prediction: 2^248/r = 0.165, or 0.152 with hash collisions)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--deploy-seed", type=int, required=True)
    p.add_argument("--bases", type=int, default=16)
    p.add_argument("--R", type=float, default=42.0)
    p.add_argument("--target", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--out")
    p = sub.add_parser("calibrate"); p.add_argument("--lattice", required=True)
    p = sub.add_parser("fullenum"); p.add_argument("--lattice", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--lattice", required=True)
    p.add_argument("--kind", choices=("true", "null"), required=True)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p = sub.add_parser("summary"); p.add_argument("files", nargs="+")
    p.add_argument("--R", type=float, default=None)
    p = sub.add_parser("reprune")
    p.add_argument("--lattice", required=True)
    p.add_argument("--bases", type=int, required=True)
    p.add_argument("--R", type=float, required=True)
    p.add_argument("--target", type=float, required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "prepare" and not a.out:
        a.out = f"data/deploy{a.deploy_seed}.pkl"
    {"prepare": cmd_prepare, "calibrate": cmd_calibrate, "pairs": cmd_pairs,
     "summary": cmd_summary, "reprune": cmd_reprune, "fullenum": cmd_fullenum}[a.cmd](a)


if __name__ == "__main__":
    main()
