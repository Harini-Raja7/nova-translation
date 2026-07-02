import os
import sys
import yaml
import torch
import numpy as np

# Patch sys.path to allow relative imports if run from root
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.tokenizer import MultilingualTokenizer
from src.audio_processing import AudioProcessor
from src.dataset import ASRDataset, ASRDataCollator
from src.models.asr_model import MultilingualASRModel
from src.training.trainer import ASRTrainer
from torch.utils.data import DataLoader

def setup_config():
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def create_mock_data():
    import soundfile as sf
    os.makedirs('data/mock', exist_ok=True)
    
    mock_data = []
    # Create some mock 1-second 16kHz audio files
    for i in range(5):
        audio_path = f'data/mock/audio_{i}.wav'
        # 16kHz sine wave
        t = np.linspace(0, 1, 16000)
        audio = np.sin(2 * np.pi * 440 * t)
        sf.write(audio_path, audio, 16000)
        
        text = f"hello world this is mock data {i}"
        mock_data.append({'audio_path': audio_path, 'text': text})
        
    return mock_data

def main():
    print("Initializing ASR System...")
    
    # 1. Load config
    config = setup_config()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 2. Setup Tokenizer and train on mock data
    print("Setting up Tokenizer...")
    mock_data = create_mock_data()
    texts = [item['text'] for item in mock_data]
    
    tokenizer = MultilingualTokenizer(vocab_size=100) # Small vocab for mock
    tokenizer.train(texts, save_path="tokenizer.json")
    tokenizer.load("tokenizer.json")
    print(f"Tokenizer vocab size: {tokenizer.tokenizer.get_vocab_size()}")
    
    # 3. Setup Data Pipeline
    print("Setting up Data Pipeline...")
    audio_processor = AudioProcessor(
        sample_rate=config['audio']['sample_rate'],
        n_mels=config['audio']['n_mels'],
        n_fft=config['audio']['n_fft'],
        hop_length=config['audio']['hop_length']
    )
    
    dataset = ASRDataset(mock_data, audio_processor, tokenizer)
    collator = ASRDataCollator(pad_token_id=tokenizer.pad_token_id)
    
    dataloader = DataLoader(dataset, batch_size=2, collate_fn=collator)
    
    # 4. Initialize Model
    print("Initializing Model...")
    model = MultilingualASRModel(
        input_dim=config['audio']['n_mels'],
        vocab_size=tokenizer.tokenizer.get_vocab_size(),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        d_model=config['model']['d_model'],
        nhead=config['model']['nhead'],
        num_encoder_layers=config['model']['num_encoder_layers'],
        num_decoder_layers=config['model']['num_decoder_layers'],
        dim_feedforward=config['model']['dim_feedforward'],
        dropout=config['model']['dropout']
    )
    
    print(f"Model initialized. Number of parameters: {sum(p.numel() for p in model.parameters())}")
    
    # 5. Setup Trainer
    print("Setting up Trainer...")
    trainer = ASRTrainer(
        model=model,
        tokenizer=tokenizer,
        device=device,
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    # 6. Run a mock training step
    print("Running a mock training step...")
    for batch in dataloader:
        loss = trainer.train_step(batch)
        print(f"Batch Loss: {loss:.4f}")
        
        # Evaluate
        wer, cer, preds, targets = trainer.evaluate_step(batch)
        print(f"Batch WER: {wer:.4f}, CER: {cer:.4f}")
        print(f"Pred: {preds[0]} | Target: {targets[0]}")
        break # Just run one batch
        
    print("System initialization and verification completed successfully!")

if __name__ == "__main__":
    main()
