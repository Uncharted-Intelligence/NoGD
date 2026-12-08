"""Validate a skill folder: frontmatter fields and relative links (standard library).

    python3 -m nogd.skill_check skill
"""
import json
import sys

from .skill import check_files


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    folder = args[0] if args else 'skill'
    problems = check_files(folder)
    print(json.dumps({'skill': folder, 'ok': not problems, 'problems': problems}, indent=2))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
