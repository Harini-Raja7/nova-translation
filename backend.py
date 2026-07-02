import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import torch
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket connection established.")
    
    audio_queue = asyncio.Queue()
    accumulated_audio = np.array([], dtype=np.float32)
    is_processing = False

    async def receive_audio():
        try:
            while True:
                message = await websocket.receive()
                if "bytes" in message:
                    chunk = np.frombuffer(message["bytes"], dtype=np.float32)
                    await audio_queue.put(chunk)
                elif "text" in message:
                    if message["text"] == "RESET":
                        await audio_queue.put("RESET")
        except WebSocketDisconnect:
            pass
        except Exception as e:
            print(f"Error receiving: {e}")

    async def process_audio():
        nonlocal accumulated_audio, is_processing
        try:
            while True:
                chunk = await audio_queue.get()
                
                # Handle reset command
                if isinstance(chunk, str) and chunk == "RESET":
                    accumulated_audio = np.array([], dtype=np.float32)
                    continue

                accumulated_audio = np.concatenate((accumulated_audio, chunk))
                
                # Keep only the last 30 seconds of audio to avoid memory/processing explosion
                if len(accumulated_audio) > 16000 * 30:
                    accumulated_audio = accumulated_audio[-16000 * 30:]
                
                # Only run inference if we have enough audio and aren't already processing
                if len(accumulated_audio) >= 16000 and not is_processing:
                    is_processing = True
                    audio_snapshot = accumulated_audio.copy()
                    
                    async def run_inference():
                        nonlocal is_processing
                        try:
                            # Run model inference in thread so we don't block the async event loop
                            result = await asyncio.to_thread(pipe, {"sampling_rate": 16000, "raw": audio_snapshot})
                            text = result.get("text", "").strip()
                            if text:
                                await websocket.send_text(text)
                        except Exception as e:
                            print(f"Inference error: {e}")
                        finally:
                            is_processing = False
                            
                    asyncio.create_task(run_inference())
                    
        except Exception as e:
            print(f"Error processing: {e}")

    receiver_task = asyncio.create_task(receive_audio())
    processor_task = asyncio.create_task(process_audio())
    
    done, pending = await asyncio.wait(
        [receiver_task, processor_task], 
        return_when=asyncio.FIRST_COMPLETED
    )
    for task in pending:
        task.cancel()
    print("Client disconnected.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
