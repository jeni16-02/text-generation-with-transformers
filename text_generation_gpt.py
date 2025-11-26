from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

print("Loading model...")

model_name = "gpt2-medium"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

prompt = "In a distant future, humanity has discovered"

inputs = tokenizer(prompt, return_tensors="pt")

print("Generating story...")

output = model.generate(
    inputs["input_ids"],
    max_length=150,
    temperature=0.8,
    top_p=0.9,
    do_sample=True,
)

story = tokenizer.decode(output[0], skip_special_tokens=True)

print("\nGenerated Story:\n")
print(story)
