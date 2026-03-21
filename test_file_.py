import os
from turtle import pd
import librosa
import pip
import pyflac
from pyflac import FileDecoder
import scipy.signal
from torch import stft
import torch
import torchaudio.transforms as transforms
import torchaudio
from flac2wav_ import convert_flac_to_wav as convert_fn_
import soundfile as sf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotting_sig_ import plot_signal_ as plot_signal_
from convert_dir_flac_to_wav_ import convert_flac_to_wav_dir_ as convert_dir_fn_
from audio_feature_engineering_ import AudioFeatureEngineering as AudioFeatureEngineering_
import matplotlib.pyplot as plt
from speech_vad_ import get_vad_
from torch_lpc import LPCCoefficients

the_path_ = os.getcwd()
the_path_ = the_path_.replace("\\", "/")

# audio_file_ = the_path_+'/dataset_/84280/174-84280-0001.wav' 
# data, samplerate = sf.read(audio_file_)
# print('Audio data shape: {}'.format(data.shape))
# print('Sample rate: {}'.format(samplerate))


# _-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-
# convert whole directory of flac files to wav files
# convert_dir_fn_(the_path_+'/dataset_')
# _-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-

all_audio_files_ = []
the_path_ = the_path_.replace("\\", "/")
for root, dirs, files in os.walk(the_path_):
    if len(dirs) == 0:
        audio_dir_leaf_ = root.replace("\\", "/")  
        files_ = os.listdir(audio_dir_leaf_)
        for audio_file_ in files_:
            if audio_file_.endswith('.wav'):
                wav_file = audio_dir_leaf_+'/'+audio_file_
                wav_file = wav_file.replace("\\", "/")
                all_audio_files_.append(wav_file)
                data, samplerate = sf.read(wav_file)


winL = 256
nfft = 1024
olap_length_ = int(winL // 2)

a_file_ = all_audio_files_[15]
data, samplerate = sf.read(a_file_)

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-
# ENERGY BASED VAD

vad_frame_len_ = 30 # in ms
vad_frame_shift_ = 10 # in ms
vad_energy_threshold = 0.0005, # adjusted for relatively clean waveform
vad_pre_emphasis = 0.9995

print(np.shape(data))
vad_marker_, audio_vad_sig_ = get_vad_(data, sample_rate=samplerate, frame_length=vad_frame_len_, 
                                frame_shift=vad_frame_shift_, energy_threshold=vad_energy_threshold, 
                                pre_emphasis=vad_pre_emphasis)

# # plotting the VAD signal and the original audio signal
# plt.subplot(2, 1, 1)
# plt.plot(audio_vad_sig_)
# plt.grid()
# plt.title("Audio signal after VAD processing")
# plt.subplot(2, 1, 2)
# plt.plot(vad_marker_)
# plt.plot(data)
# plt.title("VAD marker signal")
# plt.grid()
# plt.show()
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-
# AUDIO BUFFER, SPECTROGRAM, LPC SPECTRUM
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- AUDIO BUFFER
data = audio_vad_sig_
# audio_buffer_ = AudioFeatureEngineering_.compute_audio_buffer_(data, samplerate, winL, hop_length_)
audio_buff_ = AudioFeatureEngineering_.buffer_signal(data, winL, olap_length_)
print('Audio buffer shape: {}, Data length: {}'.format(np.shape(audio_buff_), len(data)))
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- LIBROSA SPECTROGRAM 
# audio_spectrogram_librosa_, log_spectrogram_librosa_, stft_librosa_ = AudioFeatureEngineering_.compute_spectrogram_librosa_(data, samplerate, nfft, hop_length_, win_length=winL, plot_flag_=True)
# print('Librosa spectrogram shape: {}'.format(audio_spectrogram_librosa_.shape))
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- SCIPY SPECTROGRAM
# freqs, bins, spec_scipy_ = AudioFeatureEngineering_.compute_spectrogram_scipy_(data, samplerate, nfft, winL, hop_length_, plot_flag_=False)
# print('Scipy spectrogram shape: {}'.format(spec_scipy_.shape))
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- LINEAR PREDICTION COEFFICIENTS AND LPC SPECTRUM
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- LINEAR PREDICTION ANALYSIS USING TORCH_LPC 

sr = samplerate
frame_duration = .016 # in seconds, typically 10-20ms for speech processing
frame_overlap  = .5 # 50% overlap between frames
K              = 14 # LPC order
lpc_prep       = LPCCoefficients(
    sr,
    duration=frame_duration,
    overlap=frame_overlap,
    order = ( K - 1 ), 
    padded=True
)

data = torch.from_numpy(data).float().unsqueeze(0) # Add batch dimension
alphas = lpc_prep( data )
lpcoeff_mat_ = alphas.cpu().detach().numpy()
lpcoeff_mat_ = lpcoeff_mat_.squeeze(0) # Remove batch dimension

lpspectrum_torch_ = []
for a_frame_ in lpcoeff_mat_:
    fft = np.fft.fft(a_frame_, n=nfft)
    magnitude = 1/np.abs(fft[:len(fft)//2])
    magnitude = magnitude/np.max(np.abs(magnitude))
    if len(lpspectrum_torch_) == 0:
        lpspectrum_torch_ = magnitude # Normalize the magnitude spectrum
    else:
       lpspectrum_torch_ = np.vstack([lpspectrum_torch_, magnitude])
# print('LPC spectrum shape: {}'.format(lpspectrum_torch_.shape))
plt.figure(figsize=(10, 6))
plt.imshow(10*np.log10(lpspectrum_torch_.T), aspect='auto', origin='lower', cmap='magma')
plt.xlabel("Frame #")
plt.ylabel("Frequency")
plt.title("LPC Spectrum using torch_lpc")
plt.grid()
plt.show()


#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- LINEAR PREDICTION SYNTHESIS 


#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- MEL FREQUENCY CEPSTRAL COEFFICIENTS (MFCCs) USING TORCHAUDIO 

transform = transforms.MFCC(
sample_rate=samplerate,
n_mfcc=13,
melkwargs={"n_fft": 512, "hop_length": 256, "n_mels": 23, "center": False},
)
mfcc = transform(data)
print('MFCC shape: {}'.format(mfcc.shape))
mfcc_mat_ = mfcc.squeeze(0) # Remove batch dimension