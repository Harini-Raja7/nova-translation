import yaml
import torch
from src.tokenizer import MultilingualTokenizer
from src.audio_processing import AudioProcessor
from src.models.asr_model import MultilingualASRModel

def load_model_and_processor(config_path="config/config.yaml", tokenizer_path="tokenizer.json", model_weights=None):
    # 1. Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 2. Load tokenizer
    tokenizer = MultilingualTokenizer()
    try:
        tokenizer.load(tokenizer_path)
    except Exception as e:
        print(f"Error loading tokenizer (did you run main.py first?): {e}")
        return None, None, None, device
        
    # 3. Setup Audio Processor
    audio_processor = AudioProcessor(
        sample_rate=config['audio']['sample_rate'],
        n_mels=config['audio']['n_mels'],
        n_fft=config['audio']['n_fft'],
        hop_length=config['audio']['hop_length']
    )
    
    # 4. Initialize Model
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
    ).to(device)
    
    # In a real scenario, you would load pre-trained weights here:
    # if model_weights:
    #     model.load_state_dict(torch.load(model_weights))
    
    model.eval()
    return model, tokenizer, audio_processor, device

def transcribe_audio(audio_path, model, tokenizer, audio_processor, device):
    # 1. Process audio file to Mel-spectrogram
    try:
        mel_spec = audio_processor.process_audio(audio_path) # [time, n_mels]
    except Exception as e:
        print(f"Error loading audio file {audio_path}: {e}")
        return ""
        
    # Add batch dimension: [1, time, n_mels]
    mel_spec = mel_spec.unsqueeze(0).to(device)
    
    # 2. Generate token IDs
    with torch.no_grad():
        generated_ids = model.generate(src=mel_spec)
        
    # 3. Decode token IDs to text
    transcription = tokenizer.decode(generated_ids[0].tolist())
    
    return transcription

if __name__ == "__main__":
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description="ASR Inference Script")
    parser.add_argument("--audio", type=str, default="data/mock/audio_0.wav", help="Path to audio file (.wav)")
    args = parser.parse_args()
    
    if not os.path.exists(args.audio):
        print(f"Audio file {args.audio} not found. Please provide a valid file.")
        exit(1)
        
    print(f"Loading system...")
    model, tokenizer, audio_processor, device = load_model_and_processor()
    
    if model is not None:
        print(f"Transcribing {args.audio}...")
        text = transcribe_audio(args.audio, model, tokenizer, audio_processor, device)
        print("\n--- Transcription ---")
        print(text)
        print("---------------------\n")
        print("(Note: Since the model weights are randomly initialized, the output will be untrained gibberish. You need to train the model first to get real text.)")
