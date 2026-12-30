from .qwen3_patches import apply_patches
from .engine import ParallelInferenceEngine

# Configuration
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
EXIT_THRESHOLD = 0.99
MAX_NEW_TOKENS = 100
EXIT_LAYER = 28

if __name__ == "__main__":
    # Apply Monkey Patches for Qwen3
    apply_patches()
    
    # Initialize Engine
    engine = ParallelInferenceEngine(MODEL_PATH, exit_layer=EXIT_LAYER, threshold=EXIT_THRESHOLD)
    
    # Run Generation
    engine.generate("请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。", max_new_tokens=MAX_NEW_TOKENS)
