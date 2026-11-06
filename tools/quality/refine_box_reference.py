"""固定机位的独立参考收敛实验；采样、半径和深度分别留证。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('E:/HRenderResults/SSPM-Box-RT-20261104')
CASES = {
    'seed-a': (1024, .00625, 24, 104729),
    'seed-b': (1024, .00625, 24, 130363),
    'half-radius': (1024, .003125, 24, 15485863),
    'depth-48': (512, .00625, 48, 104729),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def prepare(out):
    assert not (out/'contract.json').exists(), '保留已有实验，改用新目录'
    source = json.loads((SOURCE/'provenance.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p) == s for p, s in source['sourceHashes'].items())
    contract = {
        'createdUtc': datetime.now(timezone.utc).isoformat(),
        'resolution': [1920, 1080], 'cameraReport': str(SOURCE/'D-full/result.json'),
        'cameraReportSha256': sha(SOURCE/'D-full/result.json'),
        'control': str(SOURCE/'D-full.exr'), 'controlSha256': sha(SOURCE/'D-full.exr'),
        'sourceHashes': source['sourceHashes'],
        'imageDenoising': False, 'exposureFit': False,
        'cases': {k: {'iterations': v[0], 'initialRadius': v[1], 'maxDepth': v[2], 'seed': v[3],
                      'photonsPerIteration': 2000000} for k, v in CASES.items()},
        'acceptance': {
            'scope': '区域数值收敛与有限半径敏感性；不把有限采样声明为精确真值',
            'roiMeanRelativeTolerance': .01, 'roiBlock8RmsRelativeTolerance': .02,
            'roiPixelRmsRelativeTolerance': .03,
            'separateTests': ['independent seeds', 'nested 512 to 1024', 'half radius', 'depth 24 to 48'],
            'rule': '逐区域报告，失败区域继续标注未收敛；SSPM 不参与参考生成',
        },
    }
    save(out/'contract.json', contract)
    for name, (iterations, radius, depth, _) in CASES.items():
        subprocess.run([sys.executable, str(ROOT/'tools/quality/export_pbrt_reference.py'),
            '--camera-report', contract['cameraReport'], '--output', str(out/name/'box.pbrt'),
            '--iterations', str(iterations), '--photons', '2000000', '--radius', str(radius),
            '--max-depth', str(depth), '--checkpoint-interval', '512'], check=True, cwd=ROOT)


def render(out, names, threads):
    contract = json.loads((out/'contract.json').read_text(encoding='utf-8'))
    assert sha(Path(contract['cameraReport'])) == contract['cameraReportSha256']
    for name in names:
        case = out/name
        if (case/'execution.json').exists():
            execution = json.loads((case/'execution.json').read_text(encoding='utf-8'))
            assert execution['status'] == 'completed' and execution['passedExecution'], name
            continue
        save(out/'progress.json', {'currentCase': name, 'state': 'rendering',
                                  'updatedUtc': datetime.now(timezone.utc).isoformat()})
        subprocess.run([sys.executable, str(ROOT/'tools/quality/run_reference.py'),
            '--scene', str(case/'box.pbrt'), '--seed', str(contract['cases'][name]['seed']),
            '--threads', str(threads)], check=True, cwd=ROOT)
        save(out/'progress.json', {'currentCase': name, 'state': 'completed',
                                  'updatedUtc': datetime.now(timezone.utc).isoformat()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['prepare', 'render'], required=True)
    p.add_argument('--cases', nargs='+', choices=list(CASES), default=list(CASES))
    p.add_argument('--threads', type=int, default=20)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == 'prepare':
        prepare(args.output.resolve())
    else:
        render(args.output.resolve(), args.cases, args.threads)
