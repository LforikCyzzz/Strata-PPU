#!/usr/bin/env python3
"""Run one short native PPU text inference on a single explicitly assigned, idle card."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as S
import sys
import time

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sdk","engine","pack","native","ple-gguf","tokens-file","log-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--expert-profile",type=Path)
    p.add_argument("--physical-index",type=int,required=True,help="Your authorized host PPU-SMI index; never infer it from a visible runtime index.")
    p.add_argument("--uuid",required=True)
    p.add_argument("--pci",required=True,help="PCI address, e.g. 0000:01:00.0; independently verify it on your own assigned device.")
    p.add_argument("--identity-python", default=sys.executable, help="Python interpreter with ctypes for the read-only runtime identity check.")
    p.add_argument("--ppu-smi",help="Host management executable, before SDK PATH changes.")
    p.add_argument("--dry-run",action="store_true",help="Print the inference command without querying or using the device.")
    a=p.parse_args()
    if a.physical_index < 0 or not re.fullmatch(r"GPU-[0-9a-fA-F-]+",a.uuid) or not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]",a.pci):
        p.error("Explicit host index, GPU UUID and PCI address are required.")
    sdk=a.sdk.resolve()
    for f in (a.engine,a.native,a.ple_gguf,a.tokens_file,a.pack/"native_experts.txt",a.pack/"index.txt",a.pack/"dense.bin"):
        if not f.is_file():p.error(f"Missing {f}")
    if a.expert_profile and not a.expert_profile.is_file():p.error("Missing profile")
    t=a.tokens_file.read_text(encoding="ascii").strip().replace(","," ").split()
    if not t or len(t)+16>4096 or not all(x.isdecimal() for x in t):p.error("Invalid token file or context length")
    # No --gpu: in this engine the CLI option overrides HGGC_VISIBLE_DEVICES.
    args=[str(a.engine.resolve()),"--pack",str(a.pack.resolve()),"--native",str(a.native.resolve()),
          "--ple-gguf",str(a.ple_gguf.resolve()),"--tokens-file",str(a.tokens_file.resolve()),
          "--max-context","4096","--max-new","16","--expert-cache","15000","--vram-reserve-mib","4096",
          "--prefill","64","--spec","2","--greedy","--stats"]
    if a.expert_profile:args+=["--expert-profile",str(a.expert_profile.resolve())]
    print("HGGC_VISIBLE_DEVICES="+a.uuid,shlex.join(args),flush=True)
    if a.dry_run:return 0
    if a.log_dir.exists():p.error("Log directory must be new.")
    smi=a.ppu_smi or shutil.which("ppu-smi")
    if not smi:p.error("Host ppu-smi not found")
    env={k:v for k,v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER","PPU_VISIBLE_DEVICES","HGGC_VISIBLE_DEVICES","LD_PRELOAD") and not k.startswith("STRATA_")}
    env.update(PPU_SDK=str(sdk),PPU_HOME=str(sdk),PPU_PATH=str(sdk),PATH=str(sdk/"bin")+os.pathsep+env.get("PATH",""),LD_LIBRARY_PATH=str(sdk/"targets/x86_64-linux/lib"))
    def gate():
        s=S.check_output([smi,"-i",str(a.physical_index)],text=True,env=env)
        q=S.check_output([smi,"-i",str(a.physical_index),"-q"],text=True,env=env)
        m=re.search(r"(\d+)MiB\s*/\s*(\d+)MiB\s*\|\s*(\d+)%",s)
        bdf=a.pci.lower(); long_bdf="0000"+bdf
        if not (a.uuid.lower() in q.lower() and (re.search(r"(?<![0-9a-f])"+re.escape(bdf)+r"(?![0-9a-f])",s.lower()) or re.search(r"(?<![0-9a-f])"+re.escape(long_bdf)+r"(?![0-9a-f])",s.lower())) and "No running processes found" in s and m and int(m[1])<=64 and int(m[2])-int(m[1])>=40960 and int(m[3])==0):
            raise SystemExit("Physical device is occupied or mapping/size cannot be verified. Do not start.")
        return s
    before=gate();time.sleep(2);before+=gate()
    env["HGGC_VISIBLE_DEVICES"]=a.uuid
    # Read-only runtime identity check, after the explicit mask; no context allocation or kernel launch.
    lib=sdk/"targets/x86_64-linux/lib/libhggcrt.12.0.so"
    if not lib.is_file():p.error("Expected HGGC runtime library missing")
    code="import ctypes,sys; l=ctypes.CDLL(sys.argv[1]); n=ctypes.c_int(); sys.exit(2) if l.hggcGetDeviceCount(ctypes.byref(n))!=0 or n.value!=1 else None; b=ctypes.create_string_buffer(32); sys.exit(3) if l.hggcDeviceGetPCIBusId(b,32,0)!=0 or b.value.decode().lower()!=sys.argv[2].lower() else None"
    S.run([a.identity_python,"-c",code,str(lib),a.pci],env=env,check=True,timeout=20)
    # Management query is unmasked so the physical index cannot get remapped.
    env.pop("HGGC_VISIBLE_DEVICES");before+=gate();env["HGGC_VISIBLE_DEVICES"]=a.uuid
    a.log_dir.mkdir(parents=True,exist_ok=False)
    (a.log_dir/"command.json").write_text(json.dumps({"uuid":a.uuid,"pci":a.pci,"argv":args},indent=2),encoding="utf-8")
    (a.log_dir/"device-before.txt").write_text(before,encoding="utf-8")
    start=time.monotonic()
    with (a.log_dir/"stdout.log").open("w") as o,(a.log_dir/"stderr.log").open("w") as e:
        try:
            rc=S.run(args,env=env,cwd=str(a.log_dir.resolve()),stdout=o,stderr=e,timeout=300).returncode
        except S.TimeoutExpired:
            rc=124
    (a.log_dir/"result.json").write_text(json.dumps({"exit_code":rc,"wall_seconds":time.monotonic()-start}),encoding="utf-8")
    print(f"Exit {rc}; logs: {a.log_dir}")
    return rc

if __name__=="__main__":
    sys.exit(main())



