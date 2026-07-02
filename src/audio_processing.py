import torch
import torchaudio
import librosa
import numpy as np

class AudioProcessor:
    def __init__(self, sample_rate=16000, n_mels=80, n_fft=400, hop_length=160):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def process_audio(self, audio_path: str) -> torch.Tensor:
        # Load audio using librosa to handle multiple formats and resample natively
        waveform, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        waveform = torch.from_numpy(waveform).unsqueeze(0) # [1, time]

        # Compute log-mel spectrogram
        mel_spec = self.mel_spectrogram(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec) # [1, n_mels, time_frames]
        
        # Length normalization / Standard scaling per feature
        mean = log_mel_spec.mean(dim=-1, keepdim=True)
        std = log_mel_spec.std(dim=-1, keepdim=True)
        log_mel_spec = (log_mel_spec - mean) / (std + 1e-5)
        
        # Remove channel dim, transpose to [time_frames, n_mels] for transformer
        log_mel_spec = log_mel_spec.squeeze(0).transpose(0, 1)
        
        return log_mel_spec
