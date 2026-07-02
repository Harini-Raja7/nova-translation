import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

def transcribe_audio(audio_path):
    print("Loading pre-trained Whisper model...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model_id = "openai/whisper-tiny"

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        max_new_tokens=128,
        chunk_length_s=30,
        batch_size=16,
        return_timestamps=True,
        torch_dtype=torch_dtype,
        device=device,
        generate_kwargs={"language": "english"}
    )

    print(f"Transcribing {audio_path}...")
    import scipy.io.wavfile as wav
    import numpy as np
    
    # Load audio manually to avoid ffmpeg dependency
    rate, data = wav.read(audio_path)
    # Convert to float32
    if data.dtype != np.float32:
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
        
    result = pipe({"sampling_rate": rate, "raw": data})
    
    return result["text"]

if __name__ == "__main__":
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description="Pre-trained STT Inference")
    parser.add_argument("--audio", type=str, required=True, help="Path to your real audio file (.wav, .mp3, etc.)")
    args = parser.parse_args()
    
    if not os.path.exists(args.audio):
        print(f"Error: Could not find {args.audio}")
        exit(1)
        
    text = transcribe_audio(args.audio)
    
    print("\n--- Transcription ---")
    print(text.strip())
    print("---------------------\n")
