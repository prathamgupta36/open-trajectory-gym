"""Patch PEFT for transformers builds that do not export ``HybridCache``.

PEFT 0.17 eagerly imports ``HybridCache`` from transformers at module import
time. That symbol is absent in some transformers 5.x builds used by OTG's
vLLM-compatible setup, which crashes SFT/merge before any model code runs.

The fallback added here is safe for non-Gemma models such as Devstral/Mistral,
because the ``HybridCache`` code path is only used for Gemma prefix tuning.
For Gemma models on an older transformers build, we raise a targeted runtime
error instead of failing on import.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

IMPORT_OLD = (
    "from transformers import Cache, DynamicCache, EncoderDecoderCache, "
    "HybridCache, PreTrainedModel"
)
IMPORT_NEW = """try:
    from transformers import Cache, DynamicCache, EncoderDecoderCache, HybridCache, PreTrainedModel
except ImportError:
    from transformers import Cache, DynamicCache, EncoderDecoderCache, PreTrainedModel
    HybridCache = None
"""

HYBRID_OLD = "                new_cache = HybridCache(\n"
HYBRID_NEW = """                if HybridCache is None:
                    raise RuntimeError(
                        "HybridCache is unavailable in this transformers build; "
                        "Gemma prefix tuning requires a newer transformers release."
                    )
                new_cache = HybridCache(
"""


def _resolve_peft_model_path() -> Path | None:
    spec = importlib.util.find_spec("peft")
    origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin:
        return None
    return Path(origin).with_name("peft_model.py")


def apply() -> bool:
    src_file = _resolve_peft_model_path()
    if src_file is None or not src_file.exists():
        print("   peft not installed — skipping")
        return True

    src = src_file.read_text()
    changed = False

    if IMPORT_NEW in src:
        print("   PEFT HybridCache import already patched")
    elif IMPORT_OLD in src:
        src = src.replace(IMPORT_OLD, IMPORT_NEW, 1)
        changed = True
        print(f"   Patched HybridCache import fallback in {src_file}")
    else:
        print(f"   Import pattern not found in {src_file}")
        return False

    if HYBRID_NEW in src:
        print("   Gemma HybridCache runtime guard already patched")
    elif HYBRID_OLD in src:
        src = src.replace(HYBRID_OLD, HYBRID_NEW, 1)
        changed = True
        print(f"   Patched Gemma HybridCache runtime guard in {src_file}")
    else:
        print(f"   HybridCache construction pattern not found in {src_file}")
        return False

    if changed:
        src_file.write_text(src)

    return True


if __name__ == "__main__":
    ok = apply()
    sys.exit(0 if ok else 1)
