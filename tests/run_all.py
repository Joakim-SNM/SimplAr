"""Run every test in this folder, each in its own Python process.

    python tests/run_all.py

Exits with 1 if any test fails.  The GUI tests run off-screen.

  test_calibration.py   calibrations, routes and external errors
  test_routes.py        calibration routes, checked independently of the route code
  test_statistics.py    combination statistics and mixture models
  test_shared_nmad.py   outlier rejection with one NMAD over several samples
  test_flux.py          Flux monitors and Flux regression
  test_figures.py       the figure exports
  test_tools.py         the tools opening, saving and agreeing with each other
  synthetic_data.py     the made-up data the tests use
  reference_framework.py  the published equations written out independently
"""
import glob
import os
import re
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
_tmp = tempfile.mkdtemp()
# SIMPLAR_STANDARDS_FILE points at a file that does not exist, so the tests run
# on the published standards whatever the user has edited.
env = dict(os.environ, QT_QPA_PLATFORM='offscreen', MPLBACKEND='Agg',
           SIMPLAR_DATA_DIR=_tmp, PYTHONIOENCODING='utf-8',
           SIMPLAR_STANDARDS_FILE=os.path.join(_tmp, 'standards.json'))
# Qt and matplotlib objects freed at the end of a test can make Python report
# "Exception ignored ... no attribute '_alive'" from weakref callbacks. It is
# harmless, but it fills the output and would push the real error out of view.
_NOISE = re.compile(r"Exception ignored in: <function WeakMethod[^\n]*\n"
                    r"Traceback \(most recent call last\):\n(?:[ \t].*\n)*?"
                    r"AttributeError: 'NoneType' object has no attribute '_alive'\n?")


def _tail(text, n=6000):
    return _NOISE.sub('', text)[-n:]


failed = []
for path in sorted(glob.glob(os.path.join(HERE, 'test_*.py'))):
    name = os.path.basename(path)
    r = subprocess.run([sys.executable, path], cwd=HERE, env=env,
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(f"{'passed' if r.returncode == 0 else 'FAILED'}  {name}")
    if r.returncode != 0:
        failed.append(name)
        print(_tail(r.stdout), _tail(r.stderr), sep='\n')
print(f"\n{len(failed)} failed" if failed else "\nall tests passed")
sys.exit(1 if failed else 0)
