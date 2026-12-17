"""One operator-initiated diagnostic. Never wait for a reservation or release STOP."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parent
FILES = ("flash_ref.py", "probe.py", "verify.py","tile64.py")
MODEL = "/model_copy/Hy4-flash-Channel-INT4-w4a8"


def command(engine, cid, dst, case, cap, transport):
    env = ("PYTHONDONTWRITEBYTECODE=1", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
           "MKL_NUM_THREADS=1", "HIP_VISIBLE_DEVICES=" + ",".join(map(str, range(16))))
    args = [v for item in env for v in ("-e", item)]
    return [engine, "exec", "-w", str(dst), *args, cid,
            "timeout", "--kill-after=20s", "300s", "python3", "-Bu", "-m",
            "torch.distributed.run", "--standalone", "--nnodes=1", "--max-restarts=0",
            "--nproc-per-node=16", str(dst/"probe.py"), "--model", MODEL, "--device",
            "--case", case, "--capacity", str(cap), "--transport", transport,
            "--output", str(dst)]


def prior(ct, cid, path, expected, cap, transport, fingerprints):
    ct.require(path and path.parent == ct.N and path.name.startswith("mls_check_")
               and path.resolve() == path, "expected previous diagnostic directory")
    record = json.loads((path/"launch.json").read_bytes())
    ct.require(record["hashes"] == fingerprints and record["container"] == cid,
               "diagnostic or container changed")
    for name, digest in fingerprints.items():
        ct.require(hashlib.sha256((path/name).read_bytes()).hexdigest() == digest,
                   "previous scripts changed")
    summary = json.loads((path/"passed.json").read_bytes())
    fresh = json.loads(ct.run(ct.DOCKER, "exec", cid, "python3", "-B",
                              str(path/"verify.py"), str(path), timeout=45))
    ct.require(summary == fresh and summary["case"] == expected and
               summary["capacity"] == cap and summary["transport"] == transport,
               "prior result from a different case or setup")


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--case", choices=("layout", "smoke", "trace", "boundary", "profile", "profile65", "p19", "tile64", "int8_4w", "bf16_256"), required=True)
    p.add_argument("--capacity", type=int, choices=(64, 256, 1280, 2048, 2688, 3072, 4608), required=True)
    p.add_argument("--transport", choices=("ipc", "fabric"), required=True)
    p.add_argument("--previous", type=Path)
    args = p.parse_args()
    import datetime as dt
    if SRC.name=="mls4w":
        if (args.transport!="ipc" or args.case not in ("layout","int8_4w","bf16_256")
                or args.capacity not in (256,3072)
                or args.case=="int8_4w" and args.capacity!=3072
                or args.case=="bf16_256" and args.capacity!=256):
            p.error("only approved dispatch controls in the alternate directory")
    elif args.case in ("int8_4w","bf16_256"):
        p.error("use an isolated mls4w checkout")
    if args.case in ("trace", "profile") and args.capacity < 2688:
        p.error("capacity too small for this shape set")
    if args.case == "tile64" and args.capacity != 64:
        p.error("tile64 needs capacity 64")
    if args.case == "p19" and args.capacity != 1280:
        p.error("P19 requires capacity 1280")
    if args.case == "profile65" and args.capacity != 4608:
        p.error("65536/256 requires the 4608-row workspace")
    sys.path.insert(0, str(SRC.parent))
    import controller as ct
    ct.require(ct.HOST == "pod2c2" and ct.HERE == Path("/root/chenhw5-hy4-20261216")
               and SRC.parent == ct.HERE, "wrong host or session")
    ct.checkpoint()
    with (ct.HERE/"kit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cid = ct.check_config()
        fingerprints = {f: hashlib.sha256((SRC/f).read_bytes()).hexdigest() for f in FILES}
        needed = {"int8_4w":"layout", "bf16_256":"layout", "smoke": "layout","tile64": "layout", "p19": "smoke", "trace": "smoke", "boundary": "smoke", "profile": "trace", "profile65": "profile"}
        if args.case in needed:
            prior(ct, cid, args.previous, needed[args.case], args.capacity, args.transport, fingerprints)
        stamp = "mls_check_" + str(time.time_ns())
        dst = ct.N/stamp
        for i in range(2):
            if i:
                time.sleep(3)
            ct.checkpoint()
            ct.require(ct.scan(stamp+"_"+str(i))[0], "busy or unknown, no retry")
        if SRC.name=="mls4w":
            now=ct.now()
            ct.require(dt.datetime(2026,12,17,20,40,tzinfo=ct.TZ)<=now<dt.datetime(2026,12,17,21,45,tzinfo=ct.TZ)
                       or dt.datetime(2026,12,18,0,30,tzinfo=ct.TZ)<=now<dt.datetime(2026,12,18,7,45,tzinfo=ct.TZ),
                       "not enough reservation time for a bounded diagnostic")
        dst.mkdir(mode=0o700)
        for name, digest in fingerprints.items():
            shutil.copyfile(SRC/name, dst/name)
            ct.require(hashlib.sha256((dst/name).read_bytes()).hexdigest() == digest, "copy mismatch")
        cmd = command(ct.DOCKER, cid, dst, args.case, args.capacity, args.transport)
        meta = dict(command=cmd, container=cid, hashes=fingerprints, prior=str(args.previous or ""))
        (dst/"launch.json").write_text(json.dumps(meta, indent=2))
        ct.say("Single diagnostic", dst)
        ct.checkpoint()
        with (dst/"console.log").open("xb") as log:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        (dst/"exit.txt").write_text(str(proc.returncode)+"\n")
        proc.check_returncode()
        summary = json.loads(ct.run(ct.DOCKER, "exec", cid, "python3", "-B", str(dst/"verify.py"),
                                    str(dst), timeout=45))
        ct.require((summary["case"],summary["capacity"],summary["transport"]) ==
                   (args.case,args.capacity,args.transport), "result mismatch")
        (dst/"passed.json").write_text(json.dumps(summary, indent=2)+"\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
