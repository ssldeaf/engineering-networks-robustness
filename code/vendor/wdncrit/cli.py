"""python -m wdncrit.cli <файл .inp или папка> <папка результатов> [--preq 20] [--pmin 0]"""
import argparse
import glob
import os
import sys
import warnings

from . import n1


def main(argv=None):
    # консоль Windows (cp1251) не кодирует часть символов Юникода; вывод не должен ронять расчёт (раунд 2, C4)
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog='python -m wdncrit.cli', description='N-1 по трубам: PDD-критичность и показатели')
    ap.add_argument('src', help='файл .inp или папка с .inp')
    ap.add_argument('out', help='папка результатов')
    ap.add_argument('--preq', type=float, default=20.0, help='требуемое давление PDD, м (по умолчанию 20)')
    ap.add_argument('--pmin', type=float, default=0.0, help='минимальное давление PDD, м (по умолчанию 0)')
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.src, '*.inp'))) if os.path.isdir(a.src) else [a.src]
    warnings.filterwarnings('ignore')
    failed = 0
    for f in files:
        try:
            n1.run_network(f, a.out, preq=a.preq, pmin=a.pmin)
        except Exception as ex:  # сеть не прошла — остальные продолжаются, код выхода ненулевой
            failed += 1
            print(f'{os.path.basename(f)}: ОШИБКА {type(ex).__name__}: {ex}', file=sys.stderr)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
