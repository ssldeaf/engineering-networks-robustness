"""Convenient entry point to the article's existing research implementation."""
import argparse
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--study-root', type=Path, default=Path(__file__).resolve().parents[1],
        help='Repository root, or root of an extracted complete study archive',
    )
    parser.add_argument('command', choices=('assess', 'verify', 'reproduce'))
    parser.add_argument('arguments', nargs=argparse.REMAINDER,
                        help='Arguments forwarded to the selected original script')
    options = parser.parse_args()
    scripts = {'assess': 'assess.py', 'verify': 'verify_v2.py',
               'reproduce': 'reproduce_v2.py'}
    target = options.study_root.resolve() / 'study_v2' / scripts[options.command]
    if not target.is_file():
        parser.error(f'Research script not found: {target}')
    sys.path.insert(0, str(target.parent))
    sys.argv = [str(target), *options.arguments]
    runpy.run_path(str(target), run_name='__main__')


if __name__ == '__main__':
    main()
