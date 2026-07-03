from unsloth import FastLanguageModel
from peft import PeftModel

# Load base model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-3B-Instruct",
    load_in_4bit=True,
)

# Load trained LoRA adapter
model = PeftModel.from_pretrained(
    model,
    "./vedaz-qwen-lora"
)

FastLanguageModel.for_inference(model)

messages = [
    {
        "role": "system",
        "content": "You are Vedaz's AI Vedic astrologer."
    },
    {
        "role": "user",
        "content": "Career mein success kab milega?"
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(
    input_ids=inputs,
    max_new_tokens=200,
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))