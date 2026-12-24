"""
Neural network models for text classification (RNN, LSTM, GRU, CNN, MLP).
All GPU-optimized with mixed precision support.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class NeuralModelConfig:
    """Configuration for neural models."""
    name: str
    vocab_size: int
    num_classes: int
    embed_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    max_length: int = 512
    pad_idx: int = 0
    pretrained_embeddings: Optional[torch.Tensor] = None
    freeze_embeddings: bool = False


class EmbeddingLayer(nn.Module):
    """Embedding layer with optional pretrained embeddings."""
    
    def __init__(self, config: NeuralModelConfig):
        super().__init__()
        self.config = config
        
        if config.pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                config.pretrained_embeddings,
                freeze=config.freeze_embeddings,
                padding_idx=config.pad_idx
            )
            # Update embed_dim to match pretrained
            config.embed_dim = config.pretrained_embeddings.shape[1]
        else:
            self.embedding = nn.Embedding(
                config.vocab_size,
                config.embed_dim,
                padding_idx=config.pad_idx
            )
            
        self.dropout = nn.Dropout(config.dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        return self.dropout(embedded)


class RNNClassifier(nn.Module):
    """RNN/LSTM/GRU based text classifier."""
    
    def __init__(self, config: NeuralModelConfig, rnn_type: str = "lstm"):
        super().__init__()
        self.config = config
        self.rnn_type = rnn_type.lower()
        
        self.embedding = EmbeddingLayer(config)
        
        rnn_class = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }.get(self.rnn_type, nn.LSTM)
        
        self.rnn = rnn_class(
            input_size=config.embed_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=config.bidirectional,
            batch_first=True,
        )
        
        rnn_output_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(rnn_output_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )
        
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # input_ids: (batch_size, seq_len)
        embedded = self.embedding(input_ids)
        
        # Handle padding if attention_mask provided
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).cpu().clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )
            packed_output, hidden = self.rnn(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        else:
            output, hidden = self.rnn(embedded)
            
        # Get final hidden state
        if self.rnn_type == "lstm":
            hidden = hidden[0]  # (num_layers * num_directions, batch, hidden_dim)
            
        if self.config.bidirectional:
            # Concatenate forward and backward final hidden states
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]
            
        logits = self.classifier(hidden)
        return logits


class CNNClassifier(nn.Module):
    """CNN based text classifier (Kim 2014 style)."""
    
    def __init__(self, config: NeuralModelConfig, 
                 filter_sizes: List[int] = None, 
                 num_filters: int = 100):
        super().__init__()
        self.config = config
        self.filter_sizes = filter_sizes or [3, 4, 5]
        self.num_filters = num_filters
        
        self.embedding = EmbeddingLayer(config)
        
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, config.embed_dim)) 
            for fs in self.filter_sizes
        ])
        
        self.dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(len(self.filter_sizes) * num_filters, config.num_classes)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # input_ids: (batch_size, seq_len)
        embedded = self.embedding(input_ids)  # (batch, seq_len, embed_dim)
        embedded = embedded.unsqueeze(1)  # (batch, 1, seq_len, embed_dim)
        
        # Apply convolutions
        conv_outputs = []
        for conv in self.convs:
            # conv: (batch, num_filters, seq_len - filter_size + 1, 1)
            conv_out = F.relu(conv(embedded)).squeeze(3)
            # Max pooling over time
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pooled)
            
        # Concatenate all filter outputs
        cat = torch.cat(conv_outputs, dim=1)  # (batch, num_filters * len(filter_sizes))
        cat = self.dropout(cat)
        logits = self.fc(cat)
        return logits


class MLPClassifier(nn.Module):
    """MLP with embeddings (FastText style)."""
    
    def __init__(self, config: NeuralModelConfig, 
                 hidden_dims: List[int] = None):
        super().__init__()
        self.config = config
        self.hidden_dims = hidden_dims or [256, 128]
        
        self.embedding = EmbeddingLayer(config)
        
        layers = []
        prev_dim = config.embed_dim
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, config.num_classes))
        
        self.classifier = nn.Sequential(*layers)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # input_ids: (batch_size, seq_len)
        embedded = self.embedding(input_ids)  # (batch, seq_len, embed_dim)
        
        # Mean pooling over sequence (like FastText)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            embedded = embedded * mask
            summed = embedded.sum(dim=1)
            lengths = mask.sum(dim=1).clamp(min=1)
            pooled = summed / lengths
        else:
            pooled = embedded.mean(dim=1)
            
        logits = self.classifier(pooled)
        return logits


class AttentionPooling(nn.Module):
    """Attention-based pooling for sequence representation."""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (batch, seq_len, hidden_dim)
        weights = self.attention(x).squeeze(-1)  # (batch, seq_len)
        
        if mask is not None:
            # Slice mask to match x's actual sequence length (batch max, not max_length)
            mask = mask[:, :x.size(1)]
            # Finite minimum, not -inf: a row with no real tokens (all-zero mask)
            # would otherwise softmax to NaN and poison training.
            weights = weights.masked_fill(mask == 0, torch.finfo(weights.dtype).min)
            
        weights = F.softmax(weights, dim=-1).unsqueeze(-1)  # (batch, seq_len, 1)
        pooled = (x * weights).sum(dim=1)  # (batch, hidden_dim)
        return pooled


class LSTMWithAttentionClassifier(nn.Module):
    """LSTM with Attention mechanism for text classification.

    Processes the token sequence with a bidirectional LSTM, then applies
    attention pooling over the LSTM hidden states to weight important words
    before the final classification layer.
    """

    def __init__(self, config: NeuralModelConfig):
        super().__init__()
        self.config = config

        self.embedding = EmbeddingLayer(config)

        rnn_output_dim = config.hidden_dim * (2 if config.bidirectional else 1)

        self.lstm = nn.LSTM(
            input_size=config.embed_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=config.bidirectional,
            batch_first=True,
        )

        self.attention = AttentionPooling(rnn_output_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(rnn_output_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        embedded = self.embedding(input_ids)

        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).cpu().clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )
            packed_output, _ = self.lstm(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output, batch_first=True
            )
            pooled = self.attention(output, attention_mask)
        else:
            output, _ = self.lstm(embedded)
            pooled = self.attention(output)

        logits = self.classifier(pooled)
        return logits


class SelfAttentionClassifier(nn.Module):
    """Self-attention based classifier (Transformer-lite)."""
    
    def __init__(self, config: NeuralModelConfig, 
                 num_heads: int = 4,
                 num_layers: int = 2,
                 ff_dim: int = 512):
        super().__init__()
        self.config = config
        
        self.embedding = EmbeddingLayer(config)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(
            torch.zeros(1, config.max_length, config.embed_dim)
        )
        nn.init.normal_(self.pos_encoding, std=0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=config.dropout,
            batch_first=True,
            activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.pooling = AttentionPooling(config.embed_dim)
        
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )
        
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        embedded = self.embedding(input_ids)  # (batch, seq_len, embed_dim)
        
        # Add positional encoding
        seq_len = embedded.size(1)
        embedded = embedded + self.pos_encoding[:, :seq_len, :]
        
        # Transformer encoder
        if attention_mask is not None:
            # Convert to src_key_padding_mask (True = masked)
            src_key_padding_mask = (attention_mask == 0)
            encoded = self.transformer(embedded, src_key_padding_mask=src_key_padding_mask)
        else:
            encoded = self.transformer(embedded)
            
        # Attention pooling
        pooled = self.pooling(encoded, attention_mask)
        
        logits = self.classifier(pooled)
        return logits


# Factory function
def create_model(model_type: str, config: NeuralModelConfig, **kwargs) -> nn.Module:
    """Create a neural model by type."""
    model_type = model_type.lower()
    
    if model_type in ["rnn", "lstm", "gru"]:
        return RNNClassifier(config, rnn_type=model_type)
    elif model_type == "lstm_attention":
        return LSTMWithAttentionClassifier(config)
    elif model_type == "cnn":
        return CNNClassifier(config, **kwargs)
    elif model_type == "mlp":
        return MLPClassifier(config, **kwargs)
    elif model_type in ["self_attention", "transformer_lite", "attention"]:
        return SelfAttentionClassifier(config, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Available: rnn, lstm, gru, cnn, mlp, self_attention")


def get_model_config(model_type: str, vocab_size: int, num_classes: int,
                     embed_dim: int = 128, hidden_dim: int = 256, **kwargs) -> NeuralModelConfig:
    """Get default config for a model type."""
    return NeuralModelConfig(
        name=model_type,
        vocab_size=vocab_size,
        num_classes=num_classes,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        **kwargs
    )