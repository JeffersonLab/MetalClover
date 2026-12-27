"""In-memory gauge setup and native checks. Save only logs and projection samples."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from prepare import ACTION
from run860 import (BIN, CONFIGS, DATA, HERE, SHADER, digest, inspect_lime, paths,
                    setup, snapshot, sources, stamp)

STREAM = BIN/"stream"
MODES = ("bicg", "cr32", "cr16")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sweep(cfg, data, kind, results, balanced):
    seq = paths(cfg, data, kind)
    before = stamp(seq)
    info = inspect_lime(seq[0])
    gauge_hash = digest(seq[0])
    time.sleep(5)
    if before != stamp(seq):
        raise ValueError(f"{cfg} inputs are changing")
    out = results / cfg
    out.mkdir(parents=True, exist_ok=False)
    print("FIELD", cfg, kind, time.ctime(), flush=True)
    with tempfile.TemporaryDirectory(dir=BIN, prefix=cfg+"-") as tmp:
        work = Path(tmp)
        partial, prefix = work/"peram",work/"tile"
        times = sources(seq, kind, partial, prefix, out)
        if kind!="z4":
            for i,s in enumerate(json.loads((out/"sources.json").read_text())["sources"]):
                sinks=sorted(set(z["t"] for z in s["targets"]))
                Path(f"{prefix}.sinks{i}").write_text(" ".join(map(str,sinks))+"\n")
        info.update(cfg=cfg,kind=kind,times=times,gauge_sha256=gauge_hash,
                    driver_sha256=digest(STREAM),shader_sha256=digest(SHADER),
                    in_memory=True, balanced=balanced)
        os.environ.pop("METALCLOVER_860_BALANCED",None)
        if balanced:
            os.environ["METALCLOVER_860_BALANCED"]="1"
        cmd = [STREAM, ACTION, seq[0], prefix, SHADER, *map(str,times)]
        with (out/"run.log").open("x") as log, (out/"vm.csv").open("x") as vm:
            print("epoch,event,call,page_bytes,swapins,swapouts",file=vm)
            snapshot(vm,"SETUP",0)
            with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as proc:
                for line in proc.stdout:
                    print(line,end="",file=log,flush=True)
                    if line.startswith(("BEGIN ", "RESULT ")):
                        snapshot(vm,line.split()[0],int(re.search(r"call=(\d+)",line)[1]))
                    if not line.startswith("NEAR_NULL "):
                        print(line,end="",flush=True)
            snapshot(vm,"DONE",0)
        for f in work.glob("*.csv"):
            shutil.copy(f,out/f.name)
        if proc.returncode:
            raise RuntimeError(f"solver failed {proc.returncode}")
        text=(out/"run.log").read_text()
        if "PASS original Chroma" not in text or "checksum" not in text.lower():
            raise RuntimeError("missing native confirmation")
        if before != stamp(seq):
            raise ValueError("inputs changed during the experiment")
        info["qio_checksum_verified"]=True
        (out/"input.json").write_text(json.dumps(info,indent=2)+"\n")
        calls=read(out/"tile.csv")
        native=read(out/"tile.native.csv")
        hashes=read(out/"tile.hashes.csv")
        n=13 if balanced else 7
        if (len(calls),len(native),len(hashes))!=(n,6,2*n):
            raise ValueError("incomplete comparisons")
        with (out/"solutions.csv").open("x") as ledger:
            writer=csv.writer(ledger,lineterminator="\n")
            writer.writerow(["call","mode","gram","rhs","full_relative","solution_sha256"])
            for a in hashes:
                call,rhs=a["call"],a["rhs"]
                row=calls[int(call)-1]
                x,=[n for n in native if n["mode"]==row["mode"] and n["rhs"]==rhs]
                if not 0<=float(x["full_relative"])<=1.e-12:
                    raise ValueError(x)
                writer.writerow([call,row["mode"],row["gram"],rhs,x["full_relative"],
                                 a["solution_sha256"]])
        if kind!="z4":
            for i,mode in enumerate(MODES):
                subprocess.run([sys.executable,"-B",HERE/"peram.py","compare",partial,
                                f"{prefix}-m{i}",out/f"{mode}.projected.csv"],check=True)
    print("DONE",cfg,time.ctime(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("cfg",choices=CONFIGS,nargs="+")
    ap.add_argument("--kind",choices=["pair","diagonal","z4"],default="pair")
    ap.add_argument("--data",type=Path,default=DATA)
    ap.add_argument("--out",type=Path,default=HERE)
    ap.add_argument("--balanced",action="store_true")
    args=ap.parse_args()
    setup()
    for cfg in args.cfg:
        sweep(cfg,args.data,args.kind,args.out,args.balanced)
