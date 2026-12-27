"""Audit the independent residuals, all L2 corrections, Arnoldi bases and projections."""
import argparse
import csv
import json
from math import isclose, isfinite, sqrt
from itertools import accumulate
from pathlib import Path
from statistics import median, mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m5-pro-amg-direct"))
from analyze import MODES, read, check, work, bottom_work


def diagnostics(path, replay):
    applications = read(path/"tile.actual.csv")
    n = int(replay["coarse_steps"])
    check([int(x["application"]) for x in applications] == list(range(1,n+1)), path)
    rel = [float(x["max_relative"]) for x in applications]
    check(all(isfinite(x) and x >= 0 for x in rel) and
          isclose(rel[-1], float(replay["bottom_last_rel"]), abs_tol=1.e-14), path)
    result = dict(cfg=path.name, applications=n, median_bottom=median(rel),
                  max_bottom=max(rel), worst_application=rel.index(max(rel))+1)
    trace = read(path/"tile.restart.csv")
    sizes=[]
    counts = [int(replay["schur"])-int(replay["fine_steps"]), work(32,replay)]
    for level, (name, file, steps) in enumerate([
            ("fine", "tile.gram.csv", "fine_steps"),
            ("L1", "tile.level1.gram.csv", "coarse_steps")]):
        rows = read(path/file)
        k = {}
        active = {}
        gaps = []
        for r in trace:
            if int(r["level"]) == level:
                actual, qr = float(r["refreshed"]), float(r["qr"])
                check(actual > 0 and isfinite(actual) and 0 <= qr < float("inf"),r)
                gaps.append(abs(qr-actual)/actual)
                key = (int(r["cycle"]),int(r["rhs"]))
                check(key not in active and 1 <= int(r["used"]) <= 8, r)
                active[key] = int(r["used"])
        seen = set()
        for r in rows:
            j,i,a = (int(r[x]) for x in ("cycle","rhs","active"))
            check((j,i) not in seen and i in (0,1) and r["call"] == replay["call"] and
                  a == active.get((j,i),0) and 0 <= a <= int(r["k"]) <= 8 and
                  int(r["pairs"]) == a*(a-1)//2, (path, r))
            seen.add((j,i))
            check(int(r["k"]) == k.setdefault(j,int(r["k"])), r)
        check(len(seen) == 2*counts[level] and set(active) <= seen and
              sorted(k) == list(range(1,counts[level]+1)) and
              sum(k.values()) == int(replay[steps]), (path, name, counts, len(seen)))
        sizes.append([k[j+1] for j in range(len(k))])
        result[name+"_cycles"] = counts[level]
        result[name+"_max_qr_gap"] = max(gaps)
        for tag in ("max_offdiag", "max_diag_defect"):
            vals = [float(r[tag]) for r in rows]
            check(all(isfinite(v) and v>=0 for v in vals), name)
            result[name+"_"+tag] = max(vals)
    # Each fine step solves one L1 system until both columns reach 0.1
    # or the shared 32-step budget is exhausted. Check against the measured
    # fine steps before locating the first bottom visit of each fine cycle.
    above_target={int(r["cycle"]) for r in trace
                  if r["level"]=="1" and float(r["refreshed"])>.1}
    ends, capped = [], 0
    for j,i in enumerate(accumulate(sizes[1]),1):
        used = i - (ends[-1] if ends else 0)
        check(used <= 32, (path, j))
        if j not in above_target or used == 32:
            ends.append(i)
            capped += j in above_target
    result["L1_inexact_exits"] = capped
    check(len(ends)==sum(sizes[0]) and ends[-1]==n,path)
    starts={([0]+ends)[i] for i in [0]+list(accumulate(sizes[0]))[:-1]}
    result.update(first_in_cycle_median=median(rel[i] for i in starts),
                  other_median=median(v for i,v in enumerate(rel) if i not in starts),
                  worst_at_cycle_start=rel.index(max(rel)) in starts)
    return result


def distance(x,y):
    return sqrt(sum(abs(v-w)**2 for v,w in zip(x,y))/sum(abs(w)**2 for w in y))


def field(path):
    cfg = path.name
    meta = json.loads((path/"input.json").read_text())
    check(meta["cfg"] == cfg and meta["qio_checksum_verified"] and meta["Mass"] == "-0.0860"
          and meta["boundary"].split() == ["1","1","1","-1"], cfg)
    times = meta["times"]
    physical = meta["kind"] != "z4"
    tags = times if physical else [20261107,20261108]
    inventory=path.parent/"inventory.csv"
    if not inventory.exists():
        inventory=path.parent.parent/"inventory.csv"
    if inventory.exists():
        spec,=[r for r in read(inventory) if r["cfg"]==cfg]
        check(spec["gauge_sha256"]==meta["gauge_sha256"],cfg)
        if physical:
            check(times==[int(spec[k]) for k in ("t0_0","t0_32")],cfg)
    if physical:
        records = json.loads((path/"sources.json").read_text())
        check(records["eigen"].endswith(cfg) and records["vector"] == 0, cfg)
        sources = records["sources"]
        check([s["t"] for s in sources]==tags and all(s["sdb"].endswith(cfg) for s in sources),cfg)
        for j, s in enumerate(sources):
            diagonal = j == 1 and meta["kind"] == "diagonal"
            offsets = (0,) if diagonal else (0, 1, 8, 32)
            expected = [((tags[j]+dt) % 256, spin) for dt in offsets for spin in range(4)]
            check(s["spin"] == 0 and s["diagonal"] == diagonal and
                  [(e["t"], e["spin"]) for e in s["targets"]] == expected, (cfg, j))
    calls = read(path/"tile.csv")
    cols = read(path/"tile.columns.csv")
    hashes = read(path/"solutions.csv")
    probes = read(path/"tile.bottom.csv")
    vm = {(v["call"],v["event"]):v for v in read(path/"vm.csv")}
    balanced=meta.get("balanced",False)
    order=(["cr16", "bicg","cr32","cr16", "cr32","cr16","bicg", "cr16","bicg","cr32",
            "bicg","cr32","cr16"] if balanced else
           ["cr16","bicg","cr32","cr32","bicg","cr16","cr16"])
    n=len(order)
    check([r["mode"] for r in calls] == order and
          [r["gram"] for r in calls] == ["0"]*(n-1)+["1"] and len(hashes)==len(cols)==2*n
          and len(probes)==18 and len(vm)==2*n+2,cfg)
    timed = calls[1:10] if balanced else calls[:6]
    diags = diagnostics(path,calls[-1])
    solution, projected, worst = {}, {}, {}
    in_memory=meta.get("in_memory",False)
    if in_memory:
        verified=read(path/"tile.native.csv")
        all_hashes=read(path/"tile.hashes.csv")
        check(len(verified)==6 and len(all_hashes)==2*n and
              "PASS original Chroma" in (path/"run.log").read_text(),cfg)
    for i,r in enumerate(calls,1):
        mode = r["mode"]
        check(int(r["call"])==i and r["width"]=="2" and r["L"]=="32" and
              0<=float(r["max_relative"])<=1.e-12, r)
        work(32,r)
        if in_memory:
            native=sorted([v for v in verified if v["mode"]==mode],key=lambda v:int(v["rhs"]))
        else:
            native = read(path/f"c{i}.native.csv")
            check("PASS original Chroma" in (path/f"c{i}.native.log").read_text(),(cfg,i))
        check(len(native)==2,(cfg,i))
        if physical:
            entries = read(path/(f"{mode}.projected.csv" if in_memory else f"c{i}.projected.csv"))
        for j,v in enumerate(native):
            q = 2*(i-1)+j
            c,h = cols[q],hashes[q]
            if in_memory:
                check(all(h[k]==all_hashes[q][k] for k in ("call","rhs","solution_sha256")),cfg)
            val = float(v["full_relative"])
            check(0 <= val <= 1e-12 and 0<=float(c["relative"])<=1e-12 and v["method"]=="metal-mg"
                  and int(c["tag"])==tags[j] and int(c["call"])==int(h["call"])==i
                  and int(c["rhs"])==int(h["rhs"])==int(v["rhs"])==j and h["mode"]==mode
                  and val==float(h["full_relative"]), (cfg,i,j))
            stamp = (h["solution_sha256"], c["krylov"], c["outer"], c["relative"])
            check(stamp==solution.setdefault((mode,j),stamp), (cfg,i,j,"repeat"))
            worst[mode] = max(worst.get(mode,0.),val)
            if physical:
                rows = [e for e in entries if int(e["rhs"])==j]
                check(len(rows)==len(sources[j]["targets"]), (cfg,i,j))
                values, refs = [],[]
                for e,t in zip(rows,sources[j]["targets"]):
                    x = complex(float(e["real"]),float(e["imag"]))
                    y = complex(float(e["stored_real"]),float(e["stored_imag"]))
                    check(int(e["t_source"])==tags[j] and int(e["t_sink"])==t["t"] and
                          int(e["spin_sink"])==t["spin"] and int(e["spin_source"])==0 and
                          y==complex(t["real"],t["imag"]) and isfinite(abs(x)),e)
                    values.append(x)
                    refs.append(y)
                check(projected.setdefault((mode,j),(values,refs))==(values,refs),cfg)
    if balanced and (path.parent.parent/cfg/"solutions.csv").exists():
        for r in read(path.parent.parent/cfg/"solutions.csv"):
            check(solution[r["mode"],int(r["rhs"])][0]==r["solution_sha256"],
                  (cfg, "different solution from first sweep"))
    summaries = []
    for mode in MODES:
        same = [x for x in calls if x["mode"]==mode]
        samples = [x for x in timed if x["mode"]==mode]
        a = samples[0]
        for key in ("nominal_flops","outer","fine_steps","coarse_steps","schur"):
            check(len({r[key] for r in same})==1,(cfg,mode,key))
        pair = [float(r["seconds_per_rhs"]) for r in samples]
        ms = [r for r in probes if r["mode"]==mode]
        check([int(r["trial"]) for r in ms] == list(range(1,7)) and
              all(r["width"]=="2" and int(r["flops"])==bottom_work(32,2,mode) and
                  0<float(r["gpu_ms"])<float("inf") and 0<=float(r["relative"])<float("inf")
                  for r in ms),cfg)
        if mode=="bicg":
            baseline=pair
        swap = []
        for r in samples:
            start,end = [vm[r["call"],evt] for evt in ("BEGIN","RESULT")]
            swap.append((int(end["swapouts"])-int(start["swapouts"]))*int(end["page_bytes"]))
        sec = mean(pair)
        row = dict(cfg=cfg,kind=meta["kind"],t0=times[0],t1=times[1],mode=mode,
                   s_per_rhs=sec,median_s_per_rhs=median(pair),gflops=int(a["nominal_flops"])/(2*sec*1e9),
                   saved_pct=100*(1-sec/mean(baseline)),first=pair[0],second=pair[1],
                   first_pct=100*(1-pair[0]/baseline[0]),second_pct=100*(1-pair[1]/baseline[1]),
                   outer=a["outer"],fine=a["fine_steps"],L1=a["coarse_steps"],
                   max_chroma=worst[mode],bottom_ms=median(float(r["gpu_ms"]) for r in ms),
                   bottom_probe=max(float(r["relative"]) for r in ms),
                   hierarchy_s=a["setup_s"],factor_s=a["factor_s"],pack_s=a["pack_s"],
                   swapout_MiB=sum(swap)/2**20)
        if balanced:
            row["third"]=pair[2]
            row["third_pct"]=100*(1-pair[2]/baseline[2])
            row["bottom_ms_per_rhs"]=row["bottom_ms"]/2
            row["bottom_gflops"]=bottom_work(32,2,mode)/(row["bottom_ms"]*1e6)
            for name,delta in zip(("first", "second", "third"),swap):
                row[name+"_swapout_MiB"] = delta/2**20
        if physical:
            for j in range(2):
                values,refs=projected[mode,j]
                row[f"stored_relative_{j}"]=distance(values,refs)
                row[f"vs_bicg_relative_{j}"]=distance(values,projected["bicg",j][0])
                row[f"entries_{j}"]=len(values)
        summaries.append(row)
        print(f"{cfg} {times} {mode:4} {sec:.3f}s {row['gflops']:.1f}G {row['saved_pct']:+.1f}% "
              f"steps {row['fine']}/{row['L1']} native {worst[mode]:.3g}"
              + (f" stored {row['stored_relative_0']:.3g} {row['stored_relative_1']:.3g}" if physical else ""))
    print(f"{cfg} bottom checks {diags['applications']} max {diags['max_bottom']:.3g} "
          f"overlaps {diags['fine_max_offdiag']:.3g} {diags['L1_max_offdiag']:.3g}")
    return summaries,diags


def pool(folder, fields, rows):
    """Pool balanced, paired runs. Keep isolated GPU probes separate from solves."""
    check(fields and len(fields) == len(set(fields)) and
          all(r["kind"] == "pair" and "third" in r for r in rows), fields)
    calls = [r for cfg in fields for r in read(folder/cfg/"tile.csv")[1:10]]
    probes = [r for cfg in fields for r in read(folder/cfg/"tile.bottom.csv")]
    results = []
    for mode in MODES:
        selected = [r for r in rows if r["mode"] == mode]
        timed = [r for r in calls if r["mode"] == mode]
        ms = median(float(r["gpu_ms"]) for r in probes if r["mode"] == mode)
        elapsed = sum(float(r["solve_s"]) for r in timed)
        ops = sum(int(r["nominal_flops"]) for r in timed)
        if mode == "bicg":
            base, base_ms, control = elapsed, ms, selected
        check(len(timed) == 3*len(fields) and
              isclose(elapsed, 6*sum(r["s_per_rhs"] for r in selected)), mode)
        # Sensitivity check only. Retain every timed round in the headline comparison.
        clean = [(a[k], b[k]) for a,b in zip(control, selected) for k in ("first","second","third")
                 if a[k+"_swapout_MiB"] == b[k+"_swapout_MiB"] == 0]
        clean_saved = 100*(1-sum(y for x,y in clean)/sum(x for x,y in clean)) if clean else ""
        results.append(dict(
            fields=" ".join(fields), mode=mode, timed_rhs=2*len(timed),
            s_per_rhs=elapsed/(2*len(timed)), gflops=ops/elapsed/1e9,
            nominal_TF_per_rhs=ops/(2*len(timed)*1e12), saved_pct=100*(1-elapsed/base),
            fields_faster=sum(r["saved_pct"] > 0 for r in selected),
            rounds_faster=sum(r[k] > 0 for r in selected
                              for k in ("first_pct", "second_pct", "third_pct")),
            bottom_median_ms_per_rhs=ms/2, bottom_gflops=bottom_work(32,2,mode)/(ms*1e6),
            bottom_saved_pct=100*(1-ms/base_ms), max_chroma=max(r["max_chroma"] for r in selected),
            swapout_MiB=sum(r["swapout_MiB"] for r in selected),
            zero_swapout_pairs=len(clean), zero_swapout_saved_pct=clean_saved))
    return results


def write_csv(path, records):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)),
                         lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--dir",type=Path,default=HERE)
    ap.add_argument("--pool", type=Path, help="CSV for the selected balanced physical fields")
    ap.add_argument("cfg",nargs="*")
    args=ap.parse_args()
    fields=args.cfg or sorted(p.parent.name for p in args.dir.glob("*/solutions.csv"))
    rows,stats=[],[]
    for cfg in fields:
        data,diagnostic=field(args.dir/cfg)
        rows.extend(data)
        stats.append(diagnostic)
    if not args.cfg and fields:
        for name, records in (("comparison",rows),("stability",stats)):
            write_csv(args.dir/f"{name}.csv", records)
    if args.pool:
        write_csv(args.pool, pool(args.dir, fields, rows))
