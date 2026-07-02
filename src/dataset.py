import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from src.audio_processing import AudioProcessor
from src.tokenizer import MultilingualTokenizer

class ASRDataset(Dataset):
    def __init__(self, data_list, audio_processor: AudioProcessor, tokenizer: MultilingualTokenizer):
        """
        data_list: list of dicts [{'audio_path': str, 'text': str}]
        """
        self.data_list = data_list
        self.audio_processor = audio_processor
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        # Process audio to Mel-spectrogram
        mel_spec = self.audio_processor.process_audio(item['audio_path']) # [time, n_mels]
        
        # Tokenize text
        token_ids = self.tokenizer.encode(item['text'])
        token_tensor = torch.tensor(token_ids, dtype=torch.long)
        
        return mel_spec, token_tensor

class ASRDataCollator:
    def __init__(self, pad_token_id=0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        mel_specs = [item[0] for item in batch]
        tokens = [item[1] for item in batch]
        
        # Pad mel specs with 0 (pad value)
        # padding shape for mel_specs: pad_sequence pads along dimension 0 by default, 
        # which is our time dimension.
        padded_mels = pad_sequence(mel_specs, batch_first=True, padding_value=0.0) # [B, T, n_mels]
        
        # Pad tokens with pad_token_id
        padded_tokens = pad_sequence(tokens, batch_first=True, padding_value=self.pad_token_id) # [B, L]
        
        # Create attention masks (True for padding, False for actual tokens) - useful for transformer
        # In PyTorch transformers, True in src_key_padding_mask means ignore.
        src_key_padding_mask = (padded_mels.sum(dim=-1) == 0.0) # Simple approximation if padding is exactly 0
        tgt_key_padding_mask = (padded_tokens == self.pad_token_id)
        
        return padded_mels, padded_tokens, src_key_padding_mask, tgt_key_padding_mask
