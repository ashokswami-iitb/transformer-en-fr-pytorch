# Encoder–Decoder Transformer from Scratch (PyTorch)

A full **Encoder–Decoder Transformer** implemented from scratch in PyTorch (without high-level `nn.Transformer` modules) and trained for **English-to-French machine translation** on the `Helsinki-NLP/opus_books` dataset.

## Architecture Overview
Built directly from *Attention Is All You Need* components and modernized with **RoPE**:
- **Positional Encoding:** **Rotary Position Embeddings (RoPE)** applied directly to `Q` and `K` inside self-attention (zero extra trainable parameters)
- **Multi-Head Attention:** Scaled dot-product attention with `Q`, `K`, `V`, `O` projections
- **Encoder & Decoder Blocks:** Residual connections, LayerNorm, Dropout, and Position-Wise Feed-Forward Networks
- **Masking:** Source padding masks (`src_mask`) and combined target padding + causal lower-triangular masks (`tgt_mask`)
- **Inference:** Autoregressive greedy decoding loop starting from `<SOS>` until `<EOS>`

## Model & Training Configuration
| Parameter | Value |
| :--- | :--- |
| Dataset | `Helsinki-NLP/opus_books` (`en-fr`, 20,000 pairs; 90/10 split) |
| Tokenizer | Separate BPE tokenizers (`vocab_size=8000` each) |
| `d_model` | `128` |
| `num_heads` | `4` |
| `num_layers` | `2` encoder / `2` decoder |
| `d_ff` | `256` |
| `dropout` | `0.3` |
| Trainable Parameters | `3,742,528` |
| Optimizer | `AdamW` (`lr=1e-4`, `weight_decay=1e-4`) |
| Loss | `CrossEntropyLoss` (`ignore_index=PAD`, `label_smoothing=0.1`) |

## Ablation Study & Training Results
Initial runs with a larger model (`d_model=256`, `dropout=0.1`) overfit on 18,000 training pairs (validation loss rose from `4.52` to `4.66`). Scaling down to `d_model=128`, increasing `dropout` to `0.3`, switching to `AdamW`, and upgrading sinusoidal positional encoding to **RoPE** yielded steady convergence:

| Model Configuration | Epoch 20 Val Loss | Epoch 40 Train Loss | Epoch 40 Val Loss |
| :--- | :---: | :---: | :---: |
| Baseline (`d_model=256`, `dropout=0.1`, Sinusoidal) | — (overfit by Ep 12) | — | — |
| Regularized (`d_model=128`, `dropout=0.3`, Sinusoidal) | `5.2801` | `5.0453` | `5.0371` |
| **Final (`d_model=128`, `dropout=0.3`, RoPE)** | **`5.1908`** | **`4.9255`** | **`4.9345`** |

![Training and Validation Loss Curve](loss_curve.png)

## Sample Translations (RoPE, Epoch 40)
| English Input | Model Output (French) |
| :--- | :--- |
| `How are you today?` | `Comment vous êtes - vous ?` |
| `I love reading books.` | `Je suis sûre .` |
| `The weather is very nice.` | `Le lendemain est vrai .` |

## How to Run
1. Open the notebook in **Kaggle** (`GPU T4 x2`) or **Google Colab** (`T4 GPU`).
2. Install dependencies:
   ```bash
   pip install datasets tokenizers matplotlib
