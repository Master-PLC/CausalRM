# CausalRM
Official implementation of "Causal-Theoretic Reward Modeling for RLHF from Observational Feedbacks"

## Requirements

```bash
pip install torch==2.6.0+cu124 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Quick Start

You can run the following command to train the CausalRM model.

### Stage 1: Download preference data

Download the preference data from huggingface into `rawdata` directory.

```bash
python download.py --data_name hs
```

### Stage 2: Embedding Extraction

Extract embeddings from a pretrained LLM reward model. This produces safetensors files with `embeddings` (Tensor[N, D]) and `labels` (Tensor[N]) keys. This stage requires access to the pretrained model like `FsfairX-LLaMA3-RM-v0.1`. You can download it into `ckpt` directory from [here](https://huggingface.co/sfairXC/FsfairX-LLaMA3-RM-v0.1). And then run:

```bash
python data_prepare.py --data_name hs --subset train --model_path YOUR_MODEL_PATH
python data_prepare.py --data_name hs --subset test --model_path YOUR_MODEL_PATH
```

Expected output location: `./embeddings/normal/{model_name}_{data_name}_{train|test}.safetensors`

### Stage 3: Bias and Binary Noise Simulation

Simulate bias and binary noise on the labels with bias strength $\alpha$ and noise ratio $\rho_{01}$ and $\rho_{10}$. This stage requires access to the Stage 2 safetensors files. Run:

```bash
python simulate_bias_noisy.py --alpha 0.5 --r01 0.1 --r10 0.2 --data_name hs
```
Expected output location: `./embeddings/biased_noisy/{model_name}_{data_name}_{alpha}_{r01}_{r10}.safetensors`

### Stage 4: CausalRM Training & Evaluation

```bash
python benchmark_causal_ips.py --alpha 0.5 --r01 0.1 --r10 0.2 --data_name hs --output_dir ./results/cache/causal_ips_hs_{alpha}_{r01}_{r10}
python benchmark_causal_dr.py --alpha 0.5 --r01 0.1 --r10 0.2 --data_name hs --output_dir ./results/cache/causal_dr_hs_{alpha}_{r01}_{r10}
```

This trains the CausalRM models on the biased-noisy data and evaluates it on the test set. Results will be saved in output_dir.

### Stage 5: Merge Reward Models

Running `merge_rm.py` will merge the trained CausalRM head with backbone RM into a single model directory. This is useful for downstream tasks like RLHF with verl. Run:

```bash
python merge_rm.py --src_model_dir YOUR_MODEL_PATH --src_model_class llama --rm_model_dir ./results/cache/causal_ips_hs_{alpha}_{r01}_{r10} --rm_model_class causal_ips --output_dir ./merged_rm/causal_ips_hs_{alpha}_{r01}_{r10}
python merge_rm.py --src_model_dir YOUR_MODEL_PATH --src_model_class llama --rm_model_dir ./results/cache/causal_dr_hs_{alpha}_{r01}_{r10} --rm_model_class causal_dr --output_dir ./merged_rm/causal_dr_hs_{alpha}_{r01}_{r10}
```

Note that `src_model_class=llama` only for backbone `FsfairX-LLaMA3-RM-v0.1`, for other models you may need to customize the template in `template` directory.
