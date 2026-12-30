import inspect
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling

print(inspect.getsource(qwen3_modeling.Qwen3Attention.forward))
