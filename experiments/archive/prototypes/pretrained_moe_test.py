import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Load the pretrained model onto our GPU
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
)

model.eval()

print("Model device:", model.device)
print("Model loaded successfully!")

# Create a simple prompt
messages = [
    {
        "role": "user",
        "content": "Explain what a mixture of experts model is in one sentence."
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to("cuda")

# Generate text without updating model weights
with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
    )

# Decode only the newly generated tokens
generated = outputs[0][inputs["input_ids"].shape[-1]:]
response = tokenizer.decode(generated, skip_special_tokens=True)

print("\nModel response:")
print(response)

print("\nGPU peak allocated memory (GiB):",
      round(torch.cuda.max_memory_allocated() / 1024**3, 2))

assert response.strip(), "Model generated no text"
print("\nStep 5C test PASSED")