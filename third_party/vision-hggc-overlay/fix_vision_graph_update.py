#!/usr/bin/env python3
"""Use original graph re-instantiation behavior for HGGC's explicit update refusal."""
from pathlib import Path
p=Path(__file__).resolve().parent/'llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu'
s=p.read_text();old='    if (stat == hggcErrorGraphExecUpdateFailure) {'
assert s.count(old)==1
new='''    if (stat != hggcSuccess) {
        std::fprintf(stderr, "STRATA_VISION_GRAPH_UPDATE status=%d (%s)\\n", (int) stat, hggcGetErrorString(stat));
    }
    // Some SDK versions report not-supported/invalid-value for a valid captured
    // graph that cannot be updated in place. A fresh executable is checked by
    // the original fallback below; all other errors still fail.
    if (stat == hggcErrorGraphExecUpdateFailure || stat == hggcErrorNotSupported || stat == hggcErrorInvalidValue) {'''
p.write_text(s.replace(old,new));print('HGGC graph update fallback extended with explicit status logging')
