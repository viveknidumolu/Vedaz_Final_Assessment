# Deploying the Fine-Tuned Qwen2.5 Model on a VPS Using vLLM

## Overview

This document describes the process of deploying the fine-tuned **Qwen2.5-3B-Instruct** model with the trained **LoRA adapter** on a Virtual Private Server (VPS) using **vLLM** for high-performance inference.

---

# Prerequisites

## VPS Requirements

| Component | Recommended |
|----------|-------------|
| OS | Ubuntu 22.04 LTS |
| GPU | NVIDIA Tesla T4 / RTX 3090 / A100 |
| CUDA | 12.x or later |
| Python | 3.10+ |
| RAM | 16 GB or more |
| Storage | 25 GB or more |

---

# Step 1: Update the System

```bash
sudo apt update
sudo apt upgrade -y
```

---

# Step 2: Install NVIDIA Drivers

Verify GPU availability.

```bash
nvidia-smi
```

Expected output should display the installed NVIDIA GPU.

---

# Step 3: Install Python

```bash
sudo apt install python3 python3-pip -y
```

Verify installation.

```bash
python3 --version
```

---

# Step 4: Clone the Repository

```bash
git clone https://github.com/<your-github-username>/Vedaz_Final_Assessment.git

cd Vedaz_Final_Assessment
```

---

# Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Step 6: Install vLLM

```bash
pip install vllm
```

Verify installation.

```bash
python -c "import vllm; print(vllm.__version__)"
```

---

# Step 7: Download the Base Model

The base model used is:

```
Qwen/Qwen2.5-3B-Instruct
```

It will automatically download from Hugging Face during the first execution.

---

# Step 8: Load the LoRA Adapter

The trained adapter is stored in:

```
vedaz-qwen-lora/
```

It contains:

- adapter_model.safetensors
- adapter_config.json
- tokenizer.json
- tokenizer_config.json
- chat_template.jinja

---

# Step 9: Start the vLLM Server

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-3B-Instruct \
    --enable-lora \
    --port 8000
```

The server will start on:

```
http://localhost:8000
```

---

# Step 10: Send an Inference Request

Example using curl:

```bash
curl http://localhost:8000/v1/chat/completions \
-H "Content-Type: application/json" \
-d '{
  "model":"Qwen/Qwen2.5-3B-Instruct",
  "messages":[
      {
          "role":"user",
          "content":"Career mein success kab milega?"
      }
  ]
}'
```

---

# Deployment Workflow

```
             Client

                │

                ▼

       HTTP Request (REST API)

                │

                ▼

          vLLM API Server

                │

                ▼

      Qwen2.5 Base Model

                │

                ▼

      LoRA Adapter Applied

                │

                ▼

       Generated Response

                │

                ▼

              Client
```

---

# Advantages of vLLM

- High throughput inference
- Efficient KV cache management
- Continuous request batching
- OpenAI-compatible REST API
- Optimized GPU utilization
- Fast response generation
- Production-ready deployment

---

# Conclusion

The fine-tuned Qwen2.5 model can be efficiently deployed on a GPU-enabled VPS using vLLM. This setup enables scalable, low-latency inference while leveraging the trained LoRA adapter without modifying the original base model.