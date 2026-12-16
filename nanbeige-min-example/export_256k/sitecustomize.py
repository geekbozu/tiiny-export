import sys
from pathlib import Path

_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)
try:
    import patch_large_ctx
    patch_large_ctx.apply()
except Exception:
    pass
