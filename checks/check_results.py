"""Recheck the Perlmutter analyses and post-limiting residuals in Results. Requires NumPy 2.x."""
import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    zeroshot = root / 'zeroshot'
    batch = zeroshot / 'perlmutter' / 'batch2'
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory() as temp:
        inputs = Path(temp)
        # Five earlier pairs plus the five-seed Perlmutter aggregate for his2.
        old = zeroshot
        for result in old.glob('results_monotone_*.json'):
            if 'his2' not in result.name:
                (inputs / result.name).symlink_to(result)
        joined = batch / 'results_monotone_his2_all.json'
        (inputs / joined.name).symlink_to(joined)
        scripts = sorted((zeroshot / 'perlmutter' / 'batch1' / 'analysis').glob('*.py'))
        for script in [*scripts, batch / 'table_mono.py']:
            output = subprocess.check_output([sys.executable, str(script), temp], cwd=temp, env=environment)
            expected = script.with_name(script.stem + '_out.txt').read_bytes()
            if output != expected:
                raise ValueError(f'{script.name}: stdout differs from archived analysis')
            print(f'{script.name}: reproduced {len(expected)} bytes of archived output')

    tex = (root / 'paper' / 'main.tex').read_text().split(r'\label{sec:monotone}', 1)[1]
    results = tex.split(r'\section{', 1)[0]
    summary = (batch / 'table_mono_out.txt').read_text()
    defect = ast.literal_eval(re.search(r'^defect (.+)$', summary, re.M)[1])
    for field, bounds in defect.items():
        lo, hi = (round(100 * bound) for bound in bounds)
        if rf'{lo}--{hi}\%' not in results:
            raise ValueError(f'Monotonicity results missing {lo}--{hi}% residual range for {field}')
    print('Post-limiting residual ranges in Results agree with the cap and land analyses.')


if __name__ == '__main__':
    main()
