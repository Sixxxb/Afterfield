"""Reproduce the two frozen-map renders and the known-texture comparison on an Apple GPU."""
import argparse
import hashlib
import re
from pathlib import Path
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--map', type=Path, required=True)
parser.add_argument('--v4', type=Path, default=root.parent / 'SplatSLAM 4-ok-version')
parser.add_argument('--v7', type=Path, default=root.parent / 'SplatSLAM_v7.0')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
work = args.output.resolve()
map_path = args.map.resolve()
references = {name: path.resolve() / 'SplatSLAM' / 'Shaders'
              for name, path in [('four', args.v4), ('seven', args.v7)]}
sources = root / 'SplatSLAM' / 'Shaders'

def run(*cmd):
    subprocess.run([str(p) for p in cmd], cwd=work, check=True)

def read_map():
    with map_path.open('rb') as f:
        header = []
        for line in f:
            header.append(line.decode().strip())
            if header[-1] == 'end_header':
                break
        names = [line.split()[-1] for line in header if line.startswith('property ')]
        if names != 'x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split():
            raise ValueError('Expected the 17-field little-endian Gaussian PLY export.')
        g = np.fromfile(f, '<f4').reshape(-1, 17)
    rows = np.zeros((len(g), 16), '<f4')
    rows[:, :3] = g[:, :3]
    rows[:, 3] = g[:, 9]
    rows[:, 4:7] = g[:, 10:13]
    rows[:, 8:12] = g[:, 13:]
    rows[:, 12:15] = 0.5 + 0.2820947918 * g[:, 6:9]
    rows.tofile(work / 'map.raw')

work.mkdir(parents=True, exist_ok=True)
for sub in ['out', 'native', 'instrumented']:
    (work / sub).mkdir(exist_ok=True)
if hashlib.sha256(map_path.read_bytes()).hexdigest() != '1c9c66bc580124bb6806c858ec5275772ab3fcd9b72b24e843d2cc3e07d62dba':
    sys.exit('Figure camera, crop labels and counts describe SplatSLAM_20261122_203650.ply. Supply that archive.')
read_map()
run(sys.executable, here / 'fixture.py')
pre = work / 'pre-interpolation.metal'
# The frozen comparison predates the opt-in FX entry points. Extract the unchanged
# default projection source before applying the historical patch and checking its digest.
plain = work / 'default-projection.metal'
source_text = (sources / 'Display.metal').read_text()
source_text = re.sub(r'^#if defined\(SP_SPATIAL_(?:FX|EDIT)\)\n.*?^#endif\n', '', source_text, flags=re.M | re.S)
plain.write_text(source_text.replace('#if !defined(SP_SPATIAL_FX) && !defined(SP_SPATIAL_EDIT)\n', '')
                 .replace('#if !defined(SP_SPATIAL_FX)\n', '').replace('#endif // default-only section\n', '')
                 .replace('#endif // shared textured vertices and fragments\n', '').replace('#endif // !SP_SPATIAL_FX\n', ''))
run('patch', '-s', '-o', pre, plain, here / 'pre-interpolation.patch')
if hashlib.sha256(pre.read_bytes()).hexdigest() != '7cd8843dc3db7b34ecc4386722020fa089e5a7874417ffd35ee0bad91d57eeb0':
    sys.exit('Could not reconstruct the pre-fix shader. Check the working copy of Display.metal.')
for model in ['four', 'seven', 'pre', 'ewa', 'fixed', 'live']:
    shader_dir = references.get(model, sources)
    ellipse = model in ['ewa', 'live']
    shader = pre if model == 'pre' else shader_dir / ('LegacyLive.metal' if ellipse else 'Display.metal')
    for order in ['native', 'instrumented']:
        if order == 'native' and model in ['fixed', 'live']:
            continue
        target = work / order
        text = shader.read_text()
        if order == 'instrumented':
            text = text.replace('uint i [[thread_position_in_grid]]',
                                'device uint* debugIDs [[buffer(12)]], uint i [[thread_position_in_grid]]', 1)
            if text.count('values[slot] = slot;') != 1:
                raise ValueError('The diagnostic source-ID hook no longer matches the shader.')
            text = text.replace('values[slot] = slot;', 'values[slot] = slot; debugIDs[slot] = i;')
        kernel = target / (model + '.metal')
        kernel.write_text(text)
        files = [kernel, shader_dir / 'RadixSort.metal']
        if ellipse:
            files.append(pre if model == 'ewa' else sources / 'Display.metal')
        objects = []
        for i, source in enumerate(files):
            air = target / f'{model}-{i}.air'
            run('xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.0', '-O3', '-I', shader_dir,
                '-c', source, '-o', air)
            objects.append(air)
        run('xcrun', '-sdk', 'macosx', 'metallib', *objects, '-o', target / (model + '.metallib'))

test = work / 'render'
run('xcrun', 'swiftc', '-O', '-import-objc-header', root / 'SplatSLAM/SplatSLAM-Bridging-Header.h',
    here / 'render.swift', '-o', test)
for scene in ['real', 'angle', 'fixture']:
    for model in ['four', 'seven', 'pre', 'ewa', 'fixed', 'live']:
        run(test, model, scene, 1 if scene == 'fixture' else 0.70, 'fixed')
        if model not in ['fixed', 'live']:
            run(test, model, scene, 1 if scene == 'fixture' else 0.70, 'native')
run(sys.executable, here / 'report.py')
