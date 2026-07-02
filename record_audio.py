import sounddevice as sd
from scipy.io.wavfile import write
import time

def record_voice(duration=5, filename="my_voice.wav", fs=16000):
    print(f"Recording for {duration} seconds... Please speak now!")
    # Start recording
    myrecording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    
    # Wait for the recording to finish
    for i in range(duration, 0, -1):
        print(f"{i} seconds left...")
        time.sleep(1)
        
    sd.wait()
    print(f"Recording finished! Saving to {filename}")
    
    # Save as WAV file
    write(filename, fs, myrecording)
    print("Done.")

if __name__ == "__main__":
    record_voice()
