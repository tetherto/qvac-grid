"""Resolve the native gate's build directory and architecture from CMake data."""
import json
from pathlib import Path
import re
import sys


def build_config(source, preset):
    source = Path(source).resolve()
    presets = {p['name']: p for p in json.loads((source/'CMakePresets.json').read_text())['configurePresets']}

    def resolve(name, seen=()):
        if name in seen:
            raise ValueError('cyclic CMake preset inheritance: '+name)
        if name not in presets:
            raise ValueError('missing CMake configure preset: '+name)
        entry = presets[name]
        parents = entry.get('inherits', [])
        if isinstance(parents, str): parents = [parents]
        merged, cache = {}, {}
        for parent in reversed(parents):
            inherited = resolve(parent, (*seen, name))
            merged.update(inherited)
            cache.update(inherited.get('cacheVariables', {}))
        merged.update(entry)
        cache.update(entry.get('cacheVariables', {}))
        merged['cacheVariables'] = cache
        return merged

    entry = resolve(preset)
    directory = entry.get('binaryDir', '')
    for macro, value in {'sourceDir': str(source), 'sourceParentDir': str(source.parent),
                         'sourceDirName': source.name, 'presetName': preset}.items():
        directory = directory.replace('${'+macro+'}', value)
    if not directory or '$' in directory:
        raise ValueError('gate requires an explicit CMake binaryDir without unresolved macros')
    arch = entry['cacheVariables'].get('QVAC_GRID_CUDA_ARCH')
    if isinstance(arch, dict): arch = arch.get('value')
    match = re.fullmatch(r'(\d+)([a-z]?)', str(arch))
    if not match:
        raise ValueError('gate requires an explicit QVAC_GRID_CUDA_ARCH in its CMake preset')
    digits, suffix = match.groups()
    capability = int(digits)
    return {'directory': str((source/directory).resolve()), 'cuda_arch': str(arch),
            'torch_arch': f'{capability//10}.{capability%10}{suffix}'}


if __name__ == '__main__':
    config = build_config(sys.argv[1], sys.argv[2])
    print(config[sys.argv[3]])
