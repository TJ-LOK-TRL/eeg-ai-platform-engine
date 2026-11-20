# src/models/nn/blocks/transformers/llama_transformer.py
import torch
import torch.nn as nn
from transformers import LlamaConfig
from src.models.nn.blocks.llama_eeg import EEGLlamaForCausalLM


class LlamaTransformerBlock(nn.Module):
    """
    Transformer using LLaMA architecture (pre-norm + RMSNorm + SwiGLU).
    Input:  (batch, seq_len, embed_dim)
    Output: (batch, seq_len, embed_dim)
    """

    def __init__(self, embed_dim: int, num_heads: int = 2, num_layers: int = 2):
        super().__init__()
        config = LlamaConfig(
            hidden_size=embed_dim,
            intermediate_size=embed_dim,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            max_position_embeddings=500,
            pad_token_id=0,
            vocab_size=32,
            dropout_ratio=0.3,
            weight_decay=0.5,
        )
        self.llama = EEGLlamaForCausalLM(config=config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.llama(inputs_embeds=x, output_hidden_states=True).hidden_states[-1]