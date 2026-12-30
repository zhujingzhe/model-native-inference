from vllm import LLM, SamplingParams
import os

# Set the device to cuda:0 as requested
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

model_path = "/data1/workspace/jingzhe/models/Qwen3-8B"

# Define some prompts to test the model
prompts = [
    "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。",
    "Hello, my name is",
    "The capital of France is",
]

# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=100)

# Initialize the LLM.
# trust_remote_code=True is often needed for newer/custom models like Qwen.
try:
    llm = LLM(model=model_path, trust_remote_code=True)
except Exception as e:
    print(f"Error initializing vLLM: {e}")
    exit(1)

# Generate outputs from the prompts.
outputs = llm.generate(prompts, sampling_params)

# Print the outputs.
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}")
    print(f"Generated text: {generated_text!r}")
    print("-" * 50)
