import os

from dual_gpu_inference import main


# Dedicated entry point for margin-gated speculative decoding.
# The underlying implementation still verifies every accepted token with the
# full model path, so greedy output should match the baseline exactly.
os.environ.setdefault("PROBE_MODE", "margin")
os.environ.setdefault("THRESHOLD", "5")
os.environ.setdefault("AUTO_DISABLE", "0")
os.environ.setdefault("SPLIT_LAYER", "28")
os.environ.setdefault("VERIFY_DEVICE", "cuda:0")
os.environ.setdefault("DRAFT_DEVICE", "cuda:1")


if __name__ == "__main__":
    main()
