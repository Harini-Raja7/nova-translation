import os
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

class MultilingualTokenizer:
    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size
        self.tokenizer = Tokenizer(BPE(unk_token="<unk>"))
        self.tokenizer.pre_tokenizer = Whitespace()
        
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        
        self.special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        
    def train(self, texts, save_path="tokenizer.json"):
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens
        )
        self.tokenizer.train_from_iterator(texts, trainer=trainer)
        self.tokenizer.save(save_path)
        
    def load(self, path="tokenizer.json"):
        self.tokenizer = Tokenizer.from_file(path)
        
    def encode(self, text: str) -> list:
        # Add bos and eos tokens
        full_text = f"{self.bos_token} {text} {self.eos_token}"
        return self.tokenizer.encode(full_text).ids
        
    def decode(self, ids: list) -> str:
        # Decode and remove special tokens
        text = self.tokenizer.decode(ids)
        for token in self.special_tokens:
            text = text.replace(token, "").strip()
        return text

    @property
    def pad_token_id(self):
        return self.tokenizer.token_to_id(self.pad_token)

    @property
    def unk_token_id(self):
        return self.tokenizer.token_to_id(self.unk_token)

    @property
    def bos_token_id(self):
        return self.tokenizer.token_to_id(self.bos_token)

    @property
    def eos_token_id(self):
        return self.tokenizer.token_to_id(self.eos_token)
