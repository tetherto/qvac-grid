#!/usr/bin/env python3
"""Compile the GLM5-Next model against read-only DSA and decoder-layer header snapshots, no GPU."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build', type=Path)
    a = p.parse_args()
    roots = [os.environ.get('QVAC_GRID_TEST_GLM5_NEXT_'+lane+'_SOURCE') for lane in ('G2', 'G4')]
    if not all(roots):
        print('SKIP: set QVAC_GRID_TEST_GLM5_NEXT_{G2,G4}_SOURCE for component interface checks')
        return 77
    g2, g4 = map(Path, roots)
    for root, header in ((g2, 'qvac_grid/layers/attention/dsa_attention_backend.h'),
                         (g4, 'qvac_grid/models/glm5_next/glm5_next_decoder_layer.h')):
        if not (root/'include'/header).is_file():
            print('SKIP: dependency header is missing:', root/'include'/header)
            return 77
    source = Path(__file__).resolve().parents[2]
    # Reuse the actual target compiler/ABI/CUDA/Torch flags. No build or
    # dependency tree is modified. Ninja is the repository's preset generator.
    target = 'CMakeFiles/qvac_grid_libtorch_runtime.dir/src/models/glm5_next/glm5_next_tp_model_worker.cpp.o'
    command = subprocess.check_output(['ninja','-C',str(a.build),'-t','commands',target],text=True).splitlines()[-1]
    words = shlex.split(command)
    flags = []
    i = 1
    while i < len(words):
        word = words[i]
        if word in ('-o','-MT','-MF','-c'):
            i += 2
            continue
        if word != '-MD': flags.append(word)
        i += 1
    cpp = source/'src/models/glm5_next/glm5_next_executable_model.cpp'
    argv = [words[0],'-I'+str(g4/'include'),'-I'+str(g2/'include'),*flags,'-fsyntax-only',str(cpp)]
    print(json.dumps(argv),flush=True)
    subprocess.run(argv,check=True,cwd=a.build)
    print('component=glm5_next_g2_g4_interfaces\nstatus=pass')
    return 0

if __name__ == '__main__': sys.exit(main())
