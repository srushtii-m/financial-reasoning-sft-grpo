# Financial Reasoning Enhanced: SFT + GRPO Fine-Tuning

This project demonstrates advanced fine-tuning of language models for reasoning tasks using a two-phase approach: Supervised Fine-Tuning (SFT) followed by GRPO (Group Relative Policy Optimization) with multi-level reward functions.

## Overview

The Financial Reasoning Enhanced pipeline combines:
- **SFT Phase**: Initial training on structured financial reasoning examples
- **GRPO Phase**: Reinforcement learning with reward functions including:
  - Format compliance gates
  - Financial reasoning quality analysis
  - FinBERT teacher alignment
  - Confidence calibration
  - Directional consistency validation

## Key Features

- **Multi-level Reward System**: Combines format, reasoning quality, and financial expertise
- **FinBERT Integration**: Uses FinBERT as a teacher model for sentiment alignment
- **Structured Output**: Enforces consistent `<REASONING>`, `<SENTIMENT>`, and `<CONFIDENCE>` tags
- **Unsloth Integration**: Optimized for 4-bit quantization and efficient training
- **Flexible Data Sources**: Supports Financial PhraseBank, synthetic data, or custom JSONL

## Setup

**Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   - `seaborn` and `matplotlib` for visualization
   - `bitsandbytes` for 4-bit quantization


### Training Pipeline

```bash
python financial_reasoning_enhanced.py \
    --base-model "unsloth/gemma-3-270m-it" \
    --output-dir "./financial_reasoning_outputs" \
    --use-4bit \
    --data-mode "mixed"
```

### Configurations

```bash
python financial_reasoning_enhanced.py \
    --base-model "unsloth/gemma-3-270m-it" \
    --output-dir "./custom_outputs" \
    --use-4bit \
    --sft-epochs 5 \
    --grpo-epochs 3.0 \
    --sft-batch 8 \
    --grpo-batch 4 \
    --sft-lr 2e-4 \
    --grpo-lr 1e-5 \
    --beta 0.2 \
    --temperature 0.8 \
    --data-mode "real" \
    --max-real-examples 500
```

### Custom Data Training

```bash
python financial_reasoning_enhanced.py \
    --base-model "unsloth/gemma-3-270m-it" \
    --output-dir "./custom_training" \
    --use-4bit \
    --train-jsonl "./custom_sft_data.jsonl" \
    --eval-jsonl "./custom_grpo_data.jsonl"
```

## Data Format

### SFT Training Data (JSONL)
Each line should contain:
```json
{
    "text": "Tech company reports 25% revenue growth but 8% profit decline due to R&D investment",
    "reasoning": "Revenue growth is strong, reflecting demand and expansion. Profit dipped due to R&D, which is strategic with long-term upside.",
    "sentiment": "positive",
    "confidence": 0.75
}
```

### GRPO Evaluation Data (JSONL)
Each line should contain:
```json
{
    "text": "Bank announces 3% dividend increase while facing regulatory scrutiny over compliance issues"
}
```

## Output Structure

The model learns to generate responses in this exact format:
```
<REASONING> Revenue growth is strong but margins compressed due to higher input costs; guidance is cautious, suggesting near-term volatility. Therefore, outlook is balanced with upside from new products. </REASONING>
<SENTIMENT> neutral </SENTIMENT>
<CONFIDENCE> 0.72 </CONFIDENCE>
```

## Key Arguments

### Model & Training
- `--base-model`: Base model identifier (default: unsloth/gemma-3-270m-it)
- `--output-dir`: Output directory for checkpoints and final model
- `--use-4bit`: Enable 4-bit quantization for memory efficiency
- `--local-only`: Use only local files (offline mode)

### SFT Parameters
- `--sft-epochs`: Number of SFT training epochs (default: 3)
- `--sft-batch`: SFT batch size (default: 12)
- `--sft-lr`: SFT learning rate (default: 1e-4)
- `--sft-warmup`: SFT warmup ratio (default: 0.1)

### GRPO Parameters
- `--grpo-epochs`: Number of GRPO training epochs (default: 4.0)
- `--grpo-batch`: GRPO batch size (default: 12)
- `--grpo-lr`: GRPO learning rate (default: 1e-5)
- `--beta`: KL penalty coefficient (default: 0.15)
- `--temperature`: Generation temperature (default: 0.7)
- `--num-generations`: Completions per prompt (default: 6)

### Data Control
- `--data-mode`: Data source selection ["mixed", "real", "synthetic"]
- `--max-real-examples`: Maximum examples from Financial PhraseBank (default: 200)
- `--train-jsonl`: Custom SFT training data file
- `--eval-jsonl`: Custom GRPO evaluation data file

### LoRA Configuration
- `--lora-rank`: LoRA rank for parameter-efficient training (default: 32)
- `--lora-alpha`: LoRA alpha scaling factor (default: 64)

## Reward Function Components

1. **Format Gate (35%)**: Ensures proper tag structure
2. **Financial Reasoning (25%)**: Quality, logic, and context analysis
3. **Sentiment Alignment (20%)**: FinBERT teacher agreement
4. **Confidence Calibration (15%)**: Brier score-like confidence accuracy
5. **Directional Consistency (5%)**: Reasoning-sentiment alignment

## Example Outputs

### Input
```
"Energy company reports 30% production increase but faces environmental lawsuit"
```

### Expected Output
```
<REASONING> Production increase signals operational efficiency and market demand growth, which is positive for revenue. However, environmental lawsuit introduces regulatory risk and potential financial liabilities that could offset gains. </REASONING>
<SENTIMENT> neutral </SENTIMENT>
<CONFIDENCE> 0.68 </CONFIDENCE>
```

## Performance Monitoring

The training pipeline has:
- Real-time loss and reward tracking
- KL divergence monitoring
- Memory usage statistics
- Training progress visualization

## Troubleshooting

1. **Memory Errors**: Reduce batch sizes or enable 4-bit quantization
2. **Training Instability**: Lower learning rates or increase beta for KL penalty
3. **Poor Format Compliance**: Increase format gate weight in reward function
4. **Slow Convergence**: Adjust warmup ratios or learning rate schedules

## Tips

- Use 4-bit quantization for memory efficiency on consumer GPUs
- Start with synthetic data for initial testing before switching to real Financial PhraseBank data
- Monitor individual reward components (not just total reward) to diagnose training issues
- If FinBERT alignment scores are noisy, reduce its weight and rely more on format + reasoning components

## What I Learned

- How two-phase fine-tuning (SFT → GRPO) works: SFT teaches the model the output format, GRPO then optimizes the quality of responses within that format
- How to use a teacher model (FinBERT) as a reward signal — aligning student outputs with a pretrained domain expert without direct supervision
- The importance of reward decomposition: a single reward score hides which behavior is improving; breaking it into format, reasoning, sentiment, and calibration makes training interpretable
- KL penalty (`--beta`) as a stability knob — too low and the policy drifts; too high and it never moves from the SFT checkpoint
- Structured output contracts (`<REASONING>`, `<SENTIMENT>`, `<CONFIDENCE>` tags) as a practical way to make LLM outputs parseable and evaluable

## Tech Stack

Python · PyTorch · TRL · Unsloth · HuggingFace Transformers · PEFT · FinBERT
