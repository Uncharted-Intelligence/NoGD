#!/usr/bin/env python3
"""Run the NoGD backend named in backend.json (installed package or checkout).

Standard library only. Stale locations and version mismatches print the exact
recovery command; nothing is installed or changed by this launcher.
"""
import json
from pathlib import Path
import runpy
import subprocess
import sys

HOME = Path(__file__).resolve().parent.parent
config_path = HOME / "backend.json"
if not config_path.exists():
    raise SystemExit("NoGD backend is not configured. Install with: nogd skill install "
                     "(package) or python3 install_skill.py (checkout).")
config = json.loads(config_path.read_text())
fix = "nogd skill install --update --destination " + str(HOME)
if config.get("mode", "checkout") == "package":
    python = config.get("python", "")
    if not Path(python).is_file():
        raise SystemExit("NoGD interpreter moved (" + python + "). Recover with: " + fix)
    sys.exit(subprocess.call([python, "-m", "nogd"] + sys.argv[1:]))
root = Path(config["root"])
if not (root / "nogd_cli.py").is_file():
    raise SystemExit("NoGD checkout moved (" + str(root) + "). Re-run install_skill.py --update from the "
                     "new checkout, or: " + fix)
init = (root / "nogd" / "__init__.py").read_text()
if config.get("version") and ('"' + config["version"] + '"') not in init:
    print("NoGD warning: skill installed for " + config["version"] + " but the checkout has another version. "
          "Refresh with: python3 " + str(root / "install_skill.py") + " --update", file=sys.stderr)
sys.path.insert(0, str(root))
sys.argv[0] = str(root / "nogd_cli.py")
runpy.run_path(sys.argv[0], run_name="__main__")
