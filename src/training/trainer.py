import torch
import torch.nn as nn
from torch.optim import AdamW
from torchmetrics.text import WordErrorRate, CharErrorRate
from src.models.asr_model import MultilingualASRModel
from src.tokenizer import MultilingualTokenizer

class ASRTrainer:
    def __init__(self, model: MultilingualASRModel, tokenizer: MultilingualTokenizer, 
                 device='cpu', learning_rate=1e-4, weight_decay=1e-2):
        self.device = device
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        
        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        # Ignore padding in loss computation
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)
        
        self.wer_metric = WordErrorRate()
        self.cer_metric = CharErrorRate()

    def train_step(self, batch):
        self.model.train()
        
        mel_specs, tokens, src_key_padding_mask, tgt_key_padding_mask = [b.to(self.device) for b in batch]
        
        # Prepare inputs and targets for teacher forcing
        decoder_input = tokens[:, :-1]
        targets = tokens[:, 1:]
        tgt_key_padding_mask = tgt_key_padding_mask[:, :-1]
        
        self.optimizer.zero_grad()
        
        logits = self.model(
            src=mel_specs, 
            tgt=decoder_input, 
            src_key_padding_mask=src_key_padding_mask, 
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        
        # Calculate loss
        loss = self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        
        loss.backward()
        self.optimizer.step()
        
        return loss.item()

    def evaluate_step(self, batch):
        self.model.eval()
        
        mel_specs, tokens, src_key_padding_mask, tgt_key_padding_mask = [b.to(self.device) for b in batch]
        
        with torch.no_grad():
            generated_ids = self.model.generate(src=mel_specs, src_key_padding_mask=src_key_padding_mask)
        
        # Decode
        pred_texts = [self.tokenizer.decode(ids.tolist()) for ids in generated_ids]
        target_texts = [self.tokenizer.decode(ids.tolist()) for ids in tokens]
        
        # Calculate Metrics
        wer = self.wer_metric(pred_texts, target_texts)
        cer = self.cer_metric(pred_texts, target_texts)
        
        return wer.item(), cer.item(), pred_texts, target_texts
