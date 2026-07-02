import torch
import torch.nn as nn
from src.models.encoder import ASREncoder
from src.models.decoder import ASRDecoder

class MultilingualASRModel(nn.Module):
    def __init__(self, input_dim, vocab_size, pad_token_id, bos_token_id, eos_token_id, 
                 d_model=256, nhead=4, num_encoder_layers=4, num_decoder_layers=4, 
                 dim_feedforward=1024, dropout=0.1):
        super(MultilingualASRModel, self).__init__()
        
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        
        self.encoder = ASREncoder(
            input_dim=input_dim, 
            d_model=d_model, 
            nhead=nhead, 
            num_layers=num_encoder_layers, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout
        )
        self.decoder = ASRDecoder(
            vocab_size=vocab_size, 
            d_model=d_model, 
            nhead=nhead, 
            num_layers=num_decoder_layers, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout
        )
        
    def forward(self, src, tgt, src_key_padding_mask=None, tgt_key_padding_mask=None):
        memory, memory_key_padding_mask = self.encoder(src, src_key_padding_mask=src_key_padding_mask)
        
        # tgt is [B, L], but for transformer decoder we shift right. 
        # Usually handled outside by passing tgt[:, :-1] and expecting targets as tgt[:, 1:]
        # The decoder handles causal mask internally
        logits = self.decoder(
            tgt=tgt, 
            memory=memory, 
            tgt_key_padding_mask=tgt_key_padding_mask, 
            memory_key_padding_mask=memory_key_padding_mask
        )
        return logits

    @torch.no_grad()
    def generate(self, src, src_key_padding_mask=None, max_len=100):
        # Greedy decoding
        self.eval()
        device = src.device
        batch_size = src.size(0)
        
        memory, memory_key_padding_mask = self.encoder(src, src_key_padding_mask=src_key_padding_mask)
        
        generated_tokens = torch.full((batch_size, 1), self.bos_token_id, dtype=torch.long, device=device)
        
        for _ in range(max_len):
            tgt_mask = self.decoder.generate_square_subsequent_mask(generated_tokens.size(1), device)
            logits = self.decoder(
                tgt=generated_tokens, 
                memory=memory, 
                tgt_mask=tgt_mask, 
                memory_key_padding_mask=memory_key_padding_mask
            )
            
            next_token_logits = logits[:, -1, :] # [B, vocab_size]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True) # [B, 1]
            
            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
            
            # If all sequences generated EOS, we can stop early
            if (generated_tokens == self.eos_token_id).any(dim=-1).all():
                break
                
        return generated_tokens
