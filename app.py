import gradio as gr
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import numpy as np

print("Loading Whisper model into memory... This might take a few seconds.")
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

def transcribe_streaming(new_chunk, accumulated_audio):
    # This function is called continuously as you speak
    if new_chunk is None:
        return accumulated_audio, ""
        
    rate, data = new_chunk
    
    if data.dtype != np.float32:
        data = data.astype(np.float32) / (np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else 1.0)
        
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    # Combine the old audio with the new audio chunk
    if accumulated_audio is None:
        accumulated_audio = data
    else:
        accumulated_audio = np.concatenate((accumulated_audio, data))

    # Transcribe the entire accumulated audio buffer in real-time
    result = pipe({"sampling_rate": rate, "raw": accumulated_audio})
    
    return accumulated_audio, result["text"]

# Create the Gradio Web UI with Streaming Enabled
interface = gr.Interface(
    fn=transcribe_streaming,
    inputs=[
        gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="Speak..."),
        "state"
    ],
    outputs=[
        "state",
        gr.Textbox(label="Live Transcription Result", lines=5)
    ],
    title="Real-Time Speech-to-Text AI",
    description="Start speaking, and it will transcribe instantly as you go! (The 'Flag' button is just to save errors for debugging, you can ignore it).",
    live=True,
    allow_flagging="never" # This removes the Flag button
)

if __name__ == "__main__":
    print("Starting Web UI on http://127.0.0.1:7860")
    interface.launch()
