import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # pe shape: [max_len, d_model]
        # Register as buffer so it's not a parameter but is part of state
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [B, T, d_model] if batch_first=True
        x = x + self.pe[:x.size(1), :].unsqueeze(0)
        return x

class ASREncoder(nn.Module):
    def __init__(self, input_dim=80, d_model=256, nhead=4, num_layers=4, dim_feedforward=1024, dropout=0.1):
        super(ASREncoder, self).__init__()
        # Convolutional feature extractor to downsample time-steps
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=d_model, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, src, src_key_padding_mask=None):
        # src: [B, T, input_dim]
        # Transpose for Conv1d: [B, input_dim, T]
        x = src.transpose(1, 2)
        x = self.conv(x)
        # Transpose back for Transformer: [B, T', d_model]
        x = x.transpose(1, 2)
        
        # Apply Positional Encoding
        x = self.pos_encoder(x)
        
        # Subsample padding mask since sequence length is reduced by 4 (stride 2 * stride 2)
        if src_key_padding_mask is not None:
            # Simple nearest downsampling for boolean mask
            src_key_padding_mask = src_key_padding_mask[:, ::4]
            # Ensure mask length matches x length
            if src_key_padding_mask.shape[1] > x.shape[1]:
                src_key_padding_mask = src_key_padding_mask[:, :x.shape[1]]
            elif src_key_padding_mask.shape[1] < x.shape[1]:
                # Pad mask if necessary
                diff = x.shape[1] - src_key_padding_mask.shape[1]
                pad = torch.zeros(src_key_padding_mask.shape[0], diff, dtype=torch.bool, device=src_key_padding_mask.device)
                src_key_padding_mask = torch.cat([src_key_padding_mask, pad], dim=1)
                
        output = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        return output, src_key_padding_mask
