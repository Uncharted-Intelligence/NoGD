#!/usr/bin/env python3
"""Install the NoGD skill and point it at this checkout's backend.

Compatibility wrapper for `nogd skill install --checkout .`.
Without a checkout, `nogd skill install` points the skill at the installed
package instead. Only the destination directory is written.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nogd import __version__, errors, skill  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', '-V', action='version', version='NoGD ' + __version__)
    p.add_argument('--destination', type=Path, default=skill.default_destination())
    p.add_argument('--update', action='store_true', help='Refresh a previously installed NoGD skill')
    a = p.parse_args(argv)
    try:
        result = skill.install(a.destination, a.update, checkout=Path(__file__).resolve().parent)
    except ValueError as error:
        detail = errors.describe(error)
        print('NoGD [' + detail['code'] + ']: ' + detail['message'], file=sys.stderr)
        if detail.get('fix'):
            print('fix: ' + detail['fix'], file=sys.stderr)
        return errors.exit_code(error)
    print(result['destination'])
    if not result['check']['ok']:
        print('warning: ' + json.dumps(result['check']), file=sys.stderr)
        return errors.EXIT_CHECK_FAILED
    return errors.EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
