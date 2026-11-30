"""Developer test: run the tools against the TEST-ONLY synthetic feed (never use its output for submission)."""
import os, sys, tempfile
os.environ["CRYPTOLENS_DATA_DIR"] = tempfile.mkdtemp()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests import fake_binance
fake_binance.install()
import runpy
out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/offline_out"
sys.argv = ["build_submission.py", "--outdir", out]
runpy.run_path(os.path.join(ROOT, "tools", "build_submission.py"), run_name="__main__")
