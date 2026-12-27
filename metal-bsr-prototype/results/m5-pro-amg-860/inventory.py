"""Check all gauge payloads, MOD indices and selected n384 light entries."""
import argparse
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib
from run860 import CONFIGS, DATA, HERE, paths, stamp
from prepare import HEADER, VOLUME, digest, inspect_lime


def scidac(path):
    """QIO's DML_checksum_accum on 288 bytes per lexicographic FP32 site."""
    with path.open("rb") as f:
        while True:
            _,_,_,size,tag=HEADER.unpack(f.read(HEADER.size))
            if tag.rstrip(b"\x00")==b"ildg-binary-data":
                break
            f.seek(size+(-size%8),1)
        if size!=VOLUME*288:
            raise ValueError(path)
        a=b=0
        for start in range(0,VOLUME,16384):
            buf=memoryview(f.read(288*16384))
            if len(buf)!=288*16384:
                raise ValueError(path)
            for i in range(16384):
                x=zlib.crc32(buf[i*288:i*288+288])
                u=(start+i)%29
                v=(start+i)%31
                a ^= (x<<u) | (x>>(32-u))
                b ^= (x<<v) | (x>>(32-v))
        return a & 0xffffffff,b & 0xffffffff


def inspect(cfg, root):
    files = paths(cfg,root,"pair")
    gauge,mod,first,second = files
    before=stamp(files)
    info=inspect_lime(gauge)
    a,b=scidac(gauge)
    if (a,b)!=tuple(int(info["scidac_checksum"][k],16) for k in ("suma","sumb")):
        raise ValueError(f"{cfg} bad SciDAC checksum")
    if any(x.stat().st_size!=1819361280 for x in (first,second)):
        raise ValueError(f"{cfg} unexpected n384 SDB length")
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable,"-B",HERE/"peram.py","extract",mod,d,first,second],
                       check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        meta=json.loads((Path(d)/"metadata.json").read_text())
    x,y=meta["sources"]
    if (y["t"]-x["t"])%256!=32 or len(x["targets"])!=16 or len(y["targets"])!=16:
        raise ValueError(f"{cfg} unexpected source or sink times")
    row=dict(cfg=cfg,gauge_bytes=before[0][1],gauge_sha256=digest(gauge),
             suma=f"{a:08x}",sumb=f"{b:08x}",matching_actions=info["agreeing_header_actions"],
             eigen_bytes=before[1][1],eigenvectors=meta["num_vecs"],
             t0_0=x["t"],t0_32=y["t"],sdb0_bytes=before[2][1],sdb32_bytes=before[3][1],
             checked_entries=len(x["targets"])+len(y["targets"]))
    if before!=stamp(files):
        raise ValueError(f"{cfg} changed during checks")
    return row


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--output",type=Path,default=HERE/"inventory.csv")
    args=parser.parse_args()
    rows=[]
    for cfg in CONFIGS:
        item=inspect(cfg,args.data)
        print(cfg,item["suma"],item["sumb"],item["t0_0"],item["t0_32"],flush=True)
        rows.append(item)
    if len({v["gauge_sha256"] for v in rows})!=len(CONFIGS):
        raise ValueError("duplicate gauge")
    with args.output.open("w") as out:
        w=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
