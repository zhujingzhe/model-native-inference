import json
import os

# 配置
OUTPUT_DIR = "/data1/workspace/jingzhe/LLM/LLM-Inference/early_exploration/parallel_framework/data"

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_json(data, filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(data)} samples to {filepath}")

def prepare_easy_dataset():
    print("Generating Manual Easy dataset...")
    samples = [
        {"id": "easy_1", "prompt": "Question: What is the capital of France?\nAnswer:", "difficulty": "easy"},
        {"id": "easy_2", "prompt": "Question: What is 1 + 1?\nAnswer:", "difficulty": "easy"},
        {"id": "easy_3", "prompt": "Question: Who wrote 'Romeo and Juliet'?\nAnswer:", "difficulty": "easy"},
        {"id": "easy_4", "prompt": "Question: What color is the sky on a clear day?\nAnswer:", "difficulty": "easy"},
        {"id": "easy_5", "prompt": "Question: How many legs does a dog have?\nAnswer:", "difficulty": "easy"},
        {"id": "easy_6", "prompt": "Question: What is the opposite of 'hot'?\nAnswer:", "difficulty": "easy"},
        {"id": "easy_7", "prompt": "Question: Which planet is known as the Red Planet?\nAnswer:", "difficulty": "easy"},
        {"id": "easy_8", "prompt": "Question: What is 5 * 5?\nAnswer:", "difficulty": "easy"},
        {"id": "easy_9", "prompt": "Question: Name a fruit that is yellow and curved.\nAnswer:", "difficulty": "easy"},
        {"id": "easy_10", "prompt": "Question: What is the first letter of the alphabet?\nAnswer:", "difficulty": "easy"},
    ]
    save_json(samples, "dataset_easy.json")

def prepare_medium_dataset():
    print("Generating Manual Medium dataset...")
    samples = [
        {"id": "med_1", "prompt": "Question: If I have 3 apples and eat one, how many are left?\nAnswer:", "difficulty": "medium"},
        {"id": "med_2", "prompt": "Question: Which is heavier, a pound of feathers or a pound of lead?\nAnswer:", "difficulty": "medium"},
        {"id": "med_3", "prompt": "Question: Translate 'Hello' to Spanish.\nAnswer:", "difficulty": "medium"},
        {"id": "med_4", "prompt": "Question: A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?\nAnswer:", "difficulty": "medium"},
        {"id": "med_5", "prompt": "Question: Identify the odd one out: Apple, Banana, Car, Orange.\nAnswer:", "difficulty": "medium"},
        {"id": "med_6", "prompt": "Question: If today is Monday, what day will it be in 3 days?\nAnswer:", "difficulty": "medium"},
        {"id": "med_7", "prompt": "Question: Complete the sequence: 2, 4, 6, 8, ...\nAnswer:", "difficulty": "medium"},
        {"id": "med_8", "prompt": "Question: Why do leaves change color in the fall?\nAnswer:", "difficulty": "medium"},
        {"id": "med_9", "prompt": "Question: Write a sentence using the word 'happy'.\nAnswer:", "difficulty": "medium"},
        {"id": "med_10", "prompt": "Question: What is the main ingredient in bread?\nAnswer:", "difficulty": "medium"},
    ]
    save_json(samples, "dataset_medium.json")

def prepare_hard_dataset():
    print("Generating Manual Hard dataset...")
    samples = [
        {"id": "hard_1", "prompt": "Question: Solve for x: 2x + 5 = 15.\nAnswer:", "difficulty": "hard"},
        {"id": "hard_2", "prompt": "Question: Explain the theory of relativity in simple terms.\nAnswer:", "difficulty": "hard"},
        {"id": "hard_3", "prompt": "Question: Calculate the integral of x^2 from 0 to 3.\nAnswer:", "difficulty": "hard"},
        {"id": "hard_4", "prompt": "Question: Write a Python function to calculate the Fibonacci sequence.\nAnswer:", "difficulty": "hard"},
        {"id": "hard_5", "prompt": "Question: Analyze the themes in 'The Great Gatsby'.\nAnswer:", "difficulty": "hard"},
        {"id": "hard_6", "prompt": "Question: If a train travels at 60 mph, how long will it take to travel 150 miles?\nAnswer:", "difficulty": "hard"},
        {"id": "hard_7", "prompt": "Question: Prove that the square root of 2 is irrational.\nAnswer:", "difficulty": "hard"},
        {"id": "hard_8", "prompt": "Question: Describe the process of photosynthesis.\nAnswer:", "difficulty": "hard"},
        {"id": "hard_9", "prompt": "Question: What are the economic implications of inflation?\nAnswer:", "difficulty": "hard"},
        {"id": "hard_10", "prompt": "Question: Solve the system of equations: x + y = 10, x - y = 2.\nAnswer:", "difficulty": "hard"},
    ]
    save_json(samples, "dataset_hard.json")

def main():
    ensure_dir(OUTPUT_DIR)
    prepare_easy_dataset()
    prepare_medium_dataset()
    prepare_hard_dataset()

if __name__ == "__main__":
    main()
