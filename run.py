"""Command-line driver.

  sage -python run.py prepare  --deploy-seed 1 --bases 16 --R 42 --target 0.05
  sage -python run.py calibrate --lattice data/deploy1.pkl
  sage -python run.py pairs    --lattice data/deploy1.pkl --kind true --count 200 --workers 6
  sage -python run.py pairs    --lattice data/deploy1.pkl --kind null --count 400 --workers 6
  sage -python run.py summary  results/*.jsonl
  sage -python run.py verify-pedersen
"""
import argparse, json, math, os, pickle, random, sys, time
from multiprocessing import Pool

import numpy as np

from tclink.model import Instance, window_digits, segment_scalars, R_ORDER
from tclink.lattice import (base_reduced, randomized_reduced, check_basis,
                            coset_representative, gso, log2_profile, gaussian_heuristic, n)
from tclink.tester import (LinkTester, pruning_for, enum_cost, gs_frame, projected_tails,
                           planted_found, random_secrets)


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
    if planted is not None:
        res["predicted_first_planted"] = _TESTER.predict_first_planted(planted)
    res.update({"kind": kind, "seed": seed,
                "planted_norm": None if planted is None else float(np.linalg.norm(planted))})
    return res


def cmd_pairs(a):
    os.makedirs("results", exist_ok=True)
    with open(a.lattice, "rb") as f:
        ld = pickle.load(f)
    deploy = ld["deploy_seed"]
    lattice_id = [deploy, ld["R"], ld["target"], len(ld["bases"])]
    out = a.out or f"results/deploy{deploy}_{a.kind}_s{a.seed}.jsonl"
    base = {"true": 10**9, "null": 2 * 10**9}[a.kind] + 10**6 * a.seed
    done = set()
    if a.resume and os.path.exists(out):  # keep finished pairs, run the rest
        with open(out) as f:
            prev = [json.loads(l) for l in f if l.strip()]
        if any(r.get("lattice") != lattice_id for r in prev):
            sys.exit(f"{out} has pairs from a different lattice than {a.lattice}; move it away")
        done = {r["seed"] for r in prev}
    jobs = [(a.kind, base + i) for i in range(a.count) if base + i not in done]
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.lattice,)) as pool, open(out, "a" if a.resume else "w") as f:
        for k, res in enumerate(pool.imap_unordered(_job, jobs)):
            res["deploy_seed"] = deploy
            res["lattice"] = lattice_id
            f.write(json.dumps(res) + "\n"); f.flush()
            if (k + 1) % 10 == 0:
                el = time.time() - t0
                print(f"{len(done)+k+1}/{a.count} done, {el:.0f}s, "
                      f"~{el / (k + 1) * (len(jobs) - k - 1) / 60:.0f} min left", flush=True)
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
            pr = [r for r in rs if "predicted_first_planted" in r]
            if pr:
                agree = sum(1 for r in pr if r["first_planted"] is not None
                            and r["predicted_first_planted"] == r["first_planted"])
                fp = sum(1 for r in pr if r["first_planted"] is not None)
                pred_hit = sum(1 for r in pr if r["predicted_first_planted"] is not None)
                print(f"  planted secret found by enumeration: {fp}, predictor agrees on {agree}; "
                      f"predictor says reachable: {pred_hit}/{len(pr)}")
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


# ---------------------------------------------------------------------------
# Tuning for a detection target. Whether a pruned enumeration reaches a known
# secret m is a closed-form check on the projections of m (tester.planted_found),
# so detection over 10^4..10^5 random secrets costs seconds and needs no
# enumeration. Only false positives need real enumeration.

_TB = None


def _tune_init(lattice_path):
    global _TB
    with open(lattice_path, "rb") as f:
        _TB = [b["rows"] for b in pickle.load(f)["bases"]]


def _first_hits_job(args):
    """For a contiguous range of bases: first basis reaching each secret, per config."""
    lo, hi, secrets, bounds, R2s = args
    C, S = len(R2s), len(secrets)
    first = np.full((C, S), np.iinfo(np.int32).max, dtype=np.int32)
    for b in range(lo, hi):
        T = projected_tails(gs_frame(_TB[b]), secrets.astype(np.float64))
        for c in range(C):
            hit = planted_found(T, bounds[c], R2s[c]) & (first[c] > b)
            first[c][hit] = b
    return first


def first_hits(pool, workers, nb, secrets, R2s, shared):
    chunks = np.array_split(np.arange(nb), 4 * workers)
    secrets = np.asarray(secrets, dtype=np.int8)  # small to ship to workers
    jobs = [(int(c[0]), int(c[-1]) + 1, secrets, shared, R2s) for c in chunks if len(c)]
    return np.min(np.stack(pool.map(_first_hits_job, jobs)), axis=0)


def _coeffs_job(args):
    b, R, target = args
    coeffs, pred, cost = pruning_for(_TB[b], R, target)
    return coeffs, pred, cost


def _cost_job(args):
    b, R, coeffs = args
    return enum_cost(_TB[b], R, coeffs)


def cmd_tune(a):
    """Curves of detection against cost for a grid of (R, pruning target), and
    one checkpoint lattice per detection goal: the cheapest (R, target, #bases)
    reaching that goal.

    Every basis shares the pruning coefficients optimized on basis 0, so the
    curve is exactly what a checkpoint runs. Detection is fit on --secrets
    random secrets and re-measured on --validate fresh ones."""
    with open(a.lattice, "rb") as f:
        data = pickle.load(f)
    bases, nb = data["bases"], len(data["bases"])
    goals = sorted(float(g) for g in a.goals.split(","))
    configs = [(R, t) for R in (42, 43, 44, 45, 46, 48)
               for t in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)]
    tune_secrets = random_secrets(np.random.default_rng(a.seed), a.secrets)
    norms = np.linalg.norm(tune_secrets, axis=1)
    ks = np.unique(np.round(np.geomspace(1, nb, 300)).astype(int))

    with Pool(a.workers, initializer=_tune_init, initargs=(a.lattice,)) as pool:
        shared = [c for c, _, _ in pool.map(_coeffs_job, [(0, R, t) for R, t in configs])]
        first = first_hits(pool, a.workers, nb, tune_secrets, [R * R for R, _ in configs],
                           shared=shared)
        sample = list(range(min(nb, a.cost_sample)))
        nodes = [float(np.mean(pool.map(_cost_job, [(b, R, shared[c]) for b in sample])))
                 for c, (R, _) in enumerate(configs)]

        # Curves: detection within k bases against k * nodes per basis.
        with open(a.curve_out, "w") as f:
            f.write("R,target,bases,nodes,detection\n")
            for c, (R, t) in enumerate(configs):
                det = np.searchsorted(np.sort(first[c]), ks, side="left") / len(tune_secrets)
                for k, d in zip(ks, det):
                    f.write(f"{R:g},{t:g},{k},{k * nodes[c]:.6g},{d:.5f}\n")

        print(f"{nb} bases, {a.secrets} tuning secrets; bases needed "
              f"(and nodes per unrelated pair) for each detection goal\n")
        print("    R  target  in-radius  det@all  nodes/basis  " + "  ".join(f"{g:>13.1%}" for g in goals))
        need = {}
        for c, (R, t) in enumerate(configs):
            srt = np.sort(first[c])
            for g in goals:
                i = int(math.ceil(g * len(srt))) - 1  # need first < K for a fraction g of secrets
                K = int(srt[i]) + 1 if srt[i] < nb else None
                need[c, g] = K
            cells = [f"{need[c, g]:5d} 2^{math.log2(need[c, g] * nodes[c]):4.1f}" if need[c, g]
                     else f"{'-':>13}" for g in goals]
            print(f"  {R:4.0f}  {t:6.4f}  {np.mean(norms <= R):9.3f}  {np.mean(first[c] < nb):7.3f}"
                  f"  2^{math.log2(nodes[c]):5.2f}    " + "  ".join(cells), flush=True)

        chosen = []
        for g in goals:
            ok = [c for c in range(len(configs)) if need[c, g]]
            if not ok:
                sys.exit(f"goal {g} not reached with {nb} bases: prepare more bases")
            c = min(ok, key=lambda c: need[c, g] * nodes[c])
            chosen.append((g, c, need[c, g]))

        # Exact cost per basis and detection on fresh secrets for each checkpoint.
        fresh = random_secrets(np.random.default_rng(a.seed + 1), a.validate)
        cs = sorted({c for _, c, _ in chosen})
        Kmax = max(K for _, _, K in chosen)
        ffirst = first_hits(pool, a.workers, Kmax, fresh, [configs[c][0] ** 2 for c in cs],
                            shared=[shared[c] for c in cs])
        out_cfg = []
        print()
        for g, c, K in chosen:
            R, t = configs[c]
            costs = pool.map(_cost_job, [(b, R, shared[c]) for b in range(K)])
            p = float(np.mean(ffirst[cs.index(c)] < K))
            se = math.sqrt(p * (1 - p) / len(fresh))
            label = f"{int(g * 100):02d}"
            path = f"{a.out_prefix}{label}.pkl"
            new = [dict({k: v for k, v in b.items() if k != "pruner_success"},
                        coeffs=shared[c], pruner_nodes=cost) for b, cost in zip(bases[:K], costs)]
            with open(path, "wb") as f:
                pickle.dump(dict(data, R=R, target=t, bases=new, goal=g, predicted_detection=p), f)
            out_cfg.append({"goal": g, "label": label, "R": R, "target": t, "bases": K,
                            "nodes": float(sum(costs)), "predicted_detection": p})
            print(f"checkpoint {label}: R={R:g} target={t:g} {K} bases, 2^{math.log2(sum(costs)):.2f} "
                  f"nodes per unrelated pair; detection on {len(fresh)} fresh secrets "
                  f"{p:.4f} +- {se:.4f} -> {path}")
    if a.config_out:
        with open(a.config_out, "w") as f:
            json.dump(out_cfg, f, indent=1)
    print("curves ->", a.curve_out)


def cmd_check_predictor(a):
    """Compare tester.planted_found with real enumeration results (a pairs
    output for true pairs, run on the same bases)."""
    with open(a.lattice, "rb") as f:
        data = pickle.load(f)
    tester = LinkTester(data)
    inst = Instance(random.Random(data["deploy_seed"]))
    bad = n_found = 0
    with open(a.results) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    for r in recs:
        assert r["kind"] == "true" and r["deploy_seed"] == data["deploy_seed"]
        _, sA = inst.random_note(random.Random(r["seed"]))
        m = np.array(window_digits(sA, 248))
        K = len(r["nodes"])  # bases the enumeration actually ran
        pred = tester.predict_first_planted(m, max_bases=K)
        fv, fp = r["first_valid"], r["first_planted"]
        # Enumeration stopped at the first valid vector, planted or not.
        ok = (pred == fp) if fp is not None else (pred is None or (fv is not None and pred > fv))
        n_found += fp is not None
        if not ok:
            bad += 1
            print(f"mismatch: seed {r['seed']} predicted {pred}, enumeration first_valid {fv} "
                  f"first_planted {fp}")
    print(f"predictor vs enumeration: {len(recs) - bad}/{len(recs)} pairs agree "
          f"({n_found} found by enumeration)")
    if bad > a.tolerance:
        sys.exit("predictor disagrees with enumeration")


def cmd_verify_pedersen(a):
    """Check tclink.model against the hash Tornado Cash actually computes.

    tests/pedersen_vectors.json holds commitments and nullifier hashes from
    circomlib's JS pedersenHash and from a witness of tornado-core's
    CommitmentHasher circuit (tools/pedersen_vectors.js checks they agree)."""
    from tclink import babyjub as bj
    with open(a.vectors) as f:
        ref = json.load(f)
    P1, P2 = bj.BASE[1], bj.BASE[2]

    # 1. Constants: group order, generators (circuit constants vs blake256 derivation).
    assert int(ref["subOrder"]) == bj.SUBORDER == R_ORDER
    assert [tuple(map(int, b)) for b in ref["bases"]] == bj.BASE
    assert all(bj.in_subgroup(b) for b in bj.BASE)
    print("group order and generators P0, P1, P2 match circomlib")

    for k, v in enumerate(ref["notes"]):
        n_, s_ = int(v["nullifier"]), int(v["secret"])
        C, N = bj.commitment_point(n_, s_), bj.nullifier_hash_point(n_)
        # 2. Independent Python port == JS == circuit.
        assert C[0] == int(v["commitment"]) and N[0] == int(v["nullifierHash"]), k
        # 3. The model's window/segment layout gives the same points.
        model_pt = lambda digits: [bj.mul(b, sc) for b, sc in zip(bj.BASE, segment_scalars(digits))]
        acc = lambda pts: pts[0] if len(pts) == 1 else bj.add(pts[0], acc(pts[1:]))
        assert acc(model_pt(window_digits(n_ | (s_ << 248), 496))) == C, k
        assert acc(model_pt(window_digits(n_, 248))) == N, k
        # 4. The identity the test relies on: C - N = 2^60 A P1 + B P2.
        m = window_digits(s_, 248)
        A_ = sum(32 ** j * m[j] for j in range(38))
        B_ = sum(32 ** j * m[38 + j] for j in range(24))
        assert bj.add(C, bj.neg(N)) == bj.add(bj.mul(P1, 2 ** 60 * A_), bj.mul(P2, B_)), k
        # 5. Publishing only x loses nothing: (x, -y) is outside the prime-order subgroup.
        if k < 4:
            assert bj.in_subgroup(C) and not bj.in_subgroup((C[0], (-C[1]) % bj.P)), k
    print(f"{len(ref['notes'])} notes: Python port == circomlib JS == tornado-core circuit")
    print("model.window_digits/segment_scalars reproduce every commitment and nullifier hash")
    print("C - N = 2^60*A*P1 + B*P2 holds for every note; x determines the point")

    # 6. The log-level model used by the experiments agrees with point 4.
    inst = Instance(random.Random(1))
    for k, v in enumerate(ref["notes"]):
        n_, s_ = int(v["nullifier"]), int(v["secret"])
        delta = (inst.log_commitment(n_, s_) - inst.log_nullifier_hash(n_)) % R_ORDER
        assert sum(wj * mj for wj, mj in zip(inst.weights(), window_digits(s_, 248))) % R_ORDER == delta
    print("Instance.weights() gives log C - log N for every note")


def _load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _rate(hits, n):
    p = hits / n
    return p, math.sqrt(p * (1 - p) / n)


def cmd_plot(a):
    """Detection and false-positive rate against time per candidate pair.

    Line: predicted detection (best over all (R, target) at each cost), from
    tune's curves. Points: enumeration at the checkpoints. Time is nodes times
    the ns/node measured on the unrelated pairs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(a.config) as f:
        cfgs = json.load(f)
    rec = {(c["label"], kind): _load_jsonl(f"{a.results}/cp{c['label']}_{kind}.jsonl")
           for c in cfgs for kind in ("true", "null")}
    nulls = [r for (_, kind), rs in rec.items() if kind == "null" for r in rs]
    if not nulls:
        sys.exit("no unrelated-pair results yet")
    ns = 1e9 * sum(sum(r["seconds"]) for r in nulls) / sum(sum(r["nodes"]) for r in nulls)

    # Palette: reference categorical slots 1-2 (validated, light mode).
    col, fp_col = "#257de0", "#f47230"
    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.edgecolor": "#bdbdbd"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    rows = []
    # Predicted envelope: best detection reachable at each cost.
    pts = []
    with open(a.curves) as f:
        next(f)
        for line in f:
            _, _, _, nodes, det = line.strip().split(",")
            pts.append((float(nodes) * ns * 1e-9, float(det)))
    pts.sort()
    xs, ys, best = [], [], 0.0
    for x, y in pts:
        if y > best:
            best = y
            xs.append(x); ys.append(y)
    ax1.plot(xs, ys, color=col, lw=1.6, label="predicted")
    ax2.plot(xs, [a.fp_ratio * y for y in ys], color=ink2, lw=1.2, ls="--",
             label=f"{a.fp_ratio} x predicted detection")
    for c in cfgs:
        tr, nu = rec[c["label"], "true"], rec[c["label"], "null"]
        if not nu:
            continue
        x = np.mean([sum(r["nodes"]) for r in nu]) * ns * 1e-9
        K = c["bases"]
        row = {"checkpoint": c["label"], "R": c["R"], "target": c["target"],
               "bases": K, "seconds_per_pair": x, "predicted_detection": c["predicted_detection"],
               "n_null": len(nu)}
        fp, fse = _rate(sum(r["first_valid"] is not None for r in nu), len(nu))
        row.update(false_positive=fp, false_positive_se=fse)
        ax2.errorbar([x], [fp], yerr=[fse], fmt="s", color=fp_col, ms=7, mec="white", mew=1,
                     elinewidth=1.2, capsize=0, zorder=3)
        # Same runs, fewer bases: free intermediate points along this config.
        for k in (2 ** j for j in range(int(math.log2(K)) + 1)):
            if k < K and k >= K / 16:
                xk = np.mean([sum(r["nodes"][:k]) for r in nu]) * ns * 1e-9
                pk, sk = _rate(sum(r["first_valid"] is not None and r["first_valid"] < k
                                   for r in nu), len(nu))
                ax2.errorbar([xk], [pk], yerr=[sk], fmt="s", color=fp_col, ms=5, mfc="white",
                             mew=1.2, elinewidth=0.8, capsize=0, alpha=0.8, zorder=2)
        if tr:
            det, dse = _rate(sum(r["first_valid"] is not None for r in tr), len(tr))
            row.update(detection=det, detection_se=dse, n_true=len(tr))
            ax1.errorbar([x], [det], yerr=[dse], fmt="o", color=col, ms=7, mec="white",
                         mew=1, elinewidth=1.2, capsize=0, zorder=3,
                         label="enumeration" if c is cfgs[0] else None)
        rows.append(row)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.grid(True, which="major", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel(f"core-seconds per candidate pair ({ns:.0f} ns/node, all workers busy)")
        ax.set_ylim(bottom=0)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("detection (true pairs that pass)")
    ax2.set_ylabel("false positives (unrelated pairs that pass)")
    ax1.set_title("Detection", loc="left", fontsize=11)
    ax2.set_title("False positives", loc="left", fontsize=11)
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.005, "Filled: all bases of a checkpoint. Hollow: same runs, stopped after "
             "fewer bases. Bars: +-1 standard error. Excludes the one-time cost of building bases.",
             fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, facecolor="white")
    keys = ["checkpoint", "R", "target", "bases", "seconds_per_pair", "predicted_detection",
            "detection", "detection_se", "n_true", "false_positive", "false_positive_se", "n_null"]
    with open(f"{a.out}.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(k) is None else f"{r[k]:.6g}" if isinstance(r.get(k), float)
                             else str(r[k]) for k in keys) + "\n")
    print(f"-> {a.out}.png, {a.out}.pdf, {a.out}.csv")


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
    p.add_argument("--resume", action="store_true", help="skip pairs already in --out")
    p = sub.add_parser("summary"); p.add_argument("files", nargs="+")
    p.add_argument("--R", type=float, default=None)
    p = sub.add_parser("tune")
    p.add_argument("--lattice", required=True)
    p.add_argument("--out-prefix", required=True, help="checkpoint lattices: <prefix><goal%%>.pkl")
    p.add_argument("--curve-out", required=True)
    p.add_argument("--goals", default="0.3,0.5,0.7,0.8,0.905")
    p.add_argument("--config-out")
    p.add_argument("--secrets", type=int, default=20000)
    p.add_argument("--validate", type=int, default=100000)
    p.add_argument("--cost-sample", type=int, default=64)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--workers", type=int, default=7)
    p = sub.add_parser("plot")
    p.add_argument("--config", default="data/r90_checkpoints.json")
    p.add_argument("--curves", default="results/r90/curves.csv")
    p.add_argument("--results", default="results/r90")
    p.add_argument("--fp-ratio", type=float, default=0.152)
    p.add_argument("--out", default="results/r90/tradeoff")
    p = sub.add_parser("check-predictor")
    p.add_argument("--lattice", required=True)
    p.add_argument("--tolerance", type=int, default=1)
    p.add_argument("results")
    p = sub.add_parser("verify-pedersen")
    p.add_argument("--vectors", default="tests/pedersen_vectors.json")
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
     "summary": cmd_summary, "reprune": cmd_reprune, "fullenum": cmd_fullenum,
     "verify-pedersen": cmd_verify_pedersen, "tune": cmd_tune,
     "check-predictor": cmd_check_predictor, "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    main()
