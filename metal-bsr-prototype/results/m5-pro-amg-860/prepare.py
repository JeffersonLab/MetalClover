#!/usr/bin/env python3
"""Inspect one 32^3 x 256 LIME file. Supply FIELD to export it through Chroma."""
import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / "build/production_export"
ACTION = ROOT / "results/m5-pro-anisotropic/L32.action.xml"
SHAPE = [32, 32, 32, 256]
VOLUME = 32**3 * 256
HEADER = struct.Struct(">IHHQ128s")
# Two LIME messages in the native single-file QIO layout of 1000a.
RECORDS = [
    ("scidac-private-file-xml", 0x8000),
    ("scidac-file-xml", 0x4000),
    ("scidac-private-record-xml", 0x8000),
    ("scidac-record-xml", 0),
    ("ildg-format", 0),
    ("ildg-binary-data", 0),
    ("scidac-checksum", 0x4000),
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def signature(elem):
    """Compare the entire action, including stout and BC, ignoring XML layout."""
    value = " ".join((elem.text or "").split())
    if elem.tag in ("Mass", "clovCoeffR", "clovCoeffT", "xi_0", "nu", "rho"):
        value = Decimal(value)
    return (elem.tag, value,
            sorted(signature(child) for child in elem))


def inspect_lime(cfg):
    """Read the metadata and check all record extents. QIO checks the data at export."""
    cfg = Path(cfg)
    records = {}
    with cfg.open("rb") as f:
        length = os.fstat(f.fileno()).st_size
        for name, flags in RECORDS:
            header = f.read(HEADER.size)
            if len(header) != HEADER.size:
                raise ValueError(f"{cfg.name}: missing or incomplete {name} header")
            magic, version, bits, size, tag = HEADER.unpack(header)
            if (magic, version, bits, tag.split(b"\0", 1)[0]) != (
                    0x456789AB, 1, flags, name.encode()):
                raise ValueError(f"{cfg.name}: unexpected LIME header for {name}")
            end = f.tell() + size + (-size % 8)
            if end > length:
                raise ValueError(f"{cfg.name}: truncated {name}, need {end} bytes, got {length}")
            if name == "ildg-binary-data":
                if size != VOLUME * 4 * 3 * 3 * 2 * 4:
                    raise ValueError(f"{cfg.name}: wrong FP32 gauge payload length {size}")
            else:
                if size > 1 << 20:
                    raise ValueError(f"{cfg.name}: oversized {name}")
                records[name] = ET.fromstring(f.read(size).rstrip(b"\0"))
            f.seek(end)
        if f.tell() != length:
            raise ValueError(f"{cfg.name}: extra bytes after scidac-checksum")

    file_xml = records["scidac-private-file-xml"]
    private = records["scidac-private-record-xml"]
    record = records["scidac-record-xml"]
    ildg = records["ildg-format"]
    for elem, path in ((file_xml, "dims"), (record, "HMCTrj/nrow"),
                       (records["scidac-file-xml"], "ProgramInfo/Setgeom/latt_size")):
        if list(map(int, elem.findtext(path, "").split())) != SHAPE:
            raise ValueError(f"{cfg.name}: wrong or missing {path}")
    if (file_xml.findtext("volfmt") != "0" or
            [private.findtext(k) for k in ("recordtype", "datatype", "precision",
                                           "colors", "typesize", "datacount")] !=
            ["0", "QDP_F3_ColorMatrix", "F", "3", "72", "4"] or
            [ildg.findtext("{*}" + k) for k in ("field", "precision", "lx", "ly", "lz", "lt")] !=
            ["su3gauge", "32", *map(str, SHAPE)]):
        raise ValueError(f"{cfg.name}: unexpected SciDAC/ILDG layout")
    checksum = {k: records["scidac-checksum"].findtext(k, "").strip()
                for k in ("version", "suma", "sumb")}
    if checksum["version"] != "1.0" or not all(
            re.fullmatch("[0-9a-fA-F]{1,8}", checksum[k]) for k in ("suma", "sumb")):
        raise ValueError(f"{cfg.name}: malformed SciDAC checksum")

    reference = ET.parse(ACTION).find("./Params/Propagator/FermionAction")
    mass = reference.findtext("Mass")
    actions = [a for a in record.iter("FermionAction")
               if Decimal(a.findtext("Mass", "NaN")) == Decimal(mass)]
    if not actions or any(signature(a) != signature(reference) for a in actions):
        raise ValueError(f"{cfg.name}: missing or inconsistent 1000a light-quark action or BC")
    return dict(gauge=cfg.name, gauge_bytes=length, shape=SHAPE, Mass=mass,
                boundary=reference.findtext("FermState/FermionBC/boundary"),
                agreeing_header_actions=len(actions), action_sha256=digest(ACTION),
                scidac_checksum=checksum, qio_checksum_verified=False)


def check_bridge(path):
    # CHRMG003 stores an aligned header, four 3x3 complex FP64 links and a probe spinor per site.
    ref = ET.parse(ACTION).find("./Params/Propagator/FermionAction")
    params = [float(ref.findtext(k)) for k in ("Mass", "AnisoParam/xi_0", "AnisoParam/nu",
                                                "clovCoeffR", "clovCoeffT")]
    header = struct.pack("<8s4I5d4I", b"CHRMG003", *SHAPE, *params, 0, 0, 1, 0)
    with path.open("rb") as f:
        if f.read(len(header)) != header or path.stat().st_size != len(header) + VOLUME * 48 * 16:
            raise ValueError("wrong aligned bridge header or file size")


def prepare(cfg, field: Path):
    """Export a fresh bridge under build/ and return the contents of input.json."""
    cfg, field = Path(cfg).resolve(strict=True), Path(field).resolve()
    field.relative_to((ROOT / "build").resolve())
    before = cfg.stat()
    info = inspect_lime(cfg)
    field.mkdir(parents=True, exist_ok=True)
    outputs = ("action.xml", "cfg1000", "cfg1000.bridge", "input.json")
    for name in outputs:
        if (field / name).exists() or (field / name).is_symlink():
            raise FileExistsError(field / name)
    env = dict(os.environ, METALCLOVER_ALIGNED_BRIDGE="1", OMPI_MCA_btl="self",
               VECLIB_MAXIMUM_THREADS="1")
    env.setdefault("OMP_NUM_THREADS", "12")
    with tempfile.TemporaryDirectory(dir=field) as tmp:
        stage = Path(tmp)
        (stage / "cfg1000").symlink_to(cfg)
        (stage / "action.xml").write_bytes(ACTION.read_bytes())
        log = field / "export.log"
        with log.open("x") as out:
            subprocess.run([EXPORT, cfg, stage / "action.xml", "-", stage / "cfg1000"],
                           stdout=out, stderr=subprocess.STDOUT, env=env, check=True)
        text = log.read_text()
        if ("LIME gauge read and QIO checksum checked" not in text or
                "EXPORT reference-only PASS" not in text):
            raise RuntimeError(f"missing Chroma checksum or export confirmation in {log}")
        bridge = stage / "cfg1000.bridge"
        check_bridge(bridge)
        info.update(gauge_sha256=digest(cfg), qio_checksum_verified=True,
                    bridge_sha256=digest(bridge), exporter_sha256=digest(EXPORT))
        after = cfg.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f"{cfg.name}: gauge file changed during export")
        (stage / "input.json").write_text(json.dumps(info, indent=2) + "\n")
        for name in outputs:
            (stage / name).rename(field / name)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gauge", type=Path)
    parser.add_argument("field", type=Path, nargs="?", help="fresh field directory under build/")
    args = parser.parse_args()
    result = prepare(args.gauge, args.field) if args.field else inspect_lime(args.gauge)
    print(json.dumps(result, indent=2))
