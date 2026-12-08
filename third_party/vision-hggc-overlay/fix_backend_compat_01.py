#!/usr/bin/env python3
"""Previously validated shared GGML compatibility fixes, on the isolated vision subtree only."""
from pathlib import Path
import re
p=Path(__file__).resolve().parent/'llama.cpp/ggml/src/ggml-cuda'
c=p/'common.cuh';s=c.read_text();anchor='#    define GGML_CUDA_USE_PDL'
assert s.count(anchor)==1 and s.count('.ptxVersion')==1
# Original PDL capability check is CUDA/PTX-specific; do not claim PPU implements that scheduler.
c.write_text(s.replace(anchor,'#    if !defined(COMPAT_WRAPPER_HAS_PPU_SDK)\n'+anchor+'\n#    endif').replace('.ptxVersion','.tixVersion'))
q=p/'quantize.cu';lines=q.read_text().splitlines();guards=set()
for i,l in enumerate(lines):
    if re.search(r'\b__nv_fp4x4_e2m1\b',l):
        g=next(j for j in range(i-1,-1,-1) if lines[j].lstrip().startswith(('#if','#elif','#else','#endif')))
        assert lines[g]=='#if COMPATIBLE_RT_VERSION >= 12080',lines[g];guards.add(g)
assert len(guards)==3
for g in guards:lines[g]+=' && !defined(COMPAT_WRAPPER_HAS_PPU_SDK)'
q.write_text('\n'.join(lines)+'\n')
print('Existing verified common PDL / runtime attribute and FP4 compatibility guards applied')
