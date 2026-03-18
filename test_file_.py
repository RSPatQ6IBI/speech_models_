import os
from turtle import pd
import pip
import pyflac
from pyflac import FileDecoder
import scipy.signal
from torch import stft
import torch
from flac2wav_ import convert_flac_to_wav as convert_fn_
import soundfile as sf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotting_sig_ import plot_signal_ as plot_signal_
from convert_dir_flac_to_wav_ import convert_flac_to_wav_dir_ as convert_dir_fn_
from audio_feature_engineering_ import AudioFeatureEngineering as AudioFeatureEngineering_
import matplotlib.pyplot as plt

from uaing_torch_lpc_ import change_conda_env_
the_path_ = os.getcwd()
the_path_ = the_path_.replace("\\", "/")
from speech_vad_ import get_vad_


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


winL = 512
nfft = 1024
olap_length_ = int(winL // 4)
a_file_ = all_audio_files_[5]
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
# audio_spectrogram_librosa_, log_spectrogram_librosa_ = AudioFeatureEngineering_.compute_spectrogram_librosa_(data, samplerate, nfft, hop_length_, win_length=winL, plot_flag_=True)
# print('Librosa spectrogram shape: {}'.format(audio_spectrogram_librosa_.shape))
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- SCIPY SPECTROGRAM
# freqs, bins, spec_scipy_ = AudioFeatureEngineering_.compute_spectrogram_scipy_(data, samplerate, nfft, winL, hop_length_, plot_flag_=False)
# print('Scipy spectrogram shape: {}'.format(spec_scipy_.shape))
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- LINEAR PREDICTION COEFFICIENTS AND LPC SPECTRUM
# audio_buffer_ = audio_buff_
# lporder_ = 14
# lpspectrum_ = []
# lpresidual_ = []
# for a_frame_ in audio_buffer_:
#     coeff_, res_ = AudioFeatureEngineering_.lpc_analysis(a_frame_, lporder_)
#     fft = np.fft.fft(coeff_, n=nfft)
#     magnitude = 1/np.abs(fft[:len(fft)//2])
#     if len(lpspectrum_) == 0:
#         lpspectrum_ = magnitude
#         lpresidual_ = res_
#     lpspectrum_ = np.vstack([lpspectrum_, magnitude])
#     lpresidual_ = np.vstack([lpresidual_, res_])
# print('LPC spectrum shape: {}, and residual shape: {}'.format(lpspectrum_.shape, lpresidual_.shape))
# #-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- LINEAR PREDICTION RESIDUAL
# res_sig_ = []
# hop_ = winL - olap_length_
# for idx_ in range(lpresidual_.shape[0]-1):
#     tempA_ = lpresidual_[idx_,hop_:]
#     tempB_ = lpresidual_[idx_+1,:olap_length_]
#     tempC_ = scipy.signal.oaconvolve(tempA_, tempB_, mode='same')
    
#     if len(res_sig_) == 0:
#         res_sig_ = tempA_[:hop_]
#         res_sig_ = np.hstack([res_sig_, tempC_])
#     else:
#         print( len(lpresidual_[idx_,olap_length_:-olap_length_]) ,len(tempC_))
#         res_sig_ = np.hstack([res_sig_,  lpresidual_[idx_,olap_length_:-olap_length_],tempC_])
#         print('Residual signal shape: {}'.format(res_sig_.shape))

# print(len(data))
# plt.subplot(2, 1, 1)
# plt.plot(res_sig_)
# plt.grid()
# plt.subplot(2, 1, 2)
# plt.plot(data)
# plt.plot(res_sig_)
# plt.grid()
# plt.show()


# # # PLOT AND COMPARE FFT SPECTROGRAM AND LPC SPECTRUM
# plt.figure(figsize=(10, 6))
# plt.subplot(2, 1, 1)
# plt.imshow(10*np.log10(lpspectrum_.T), aspect='auto', origin='lower', cmap='magma')
# plt.ylabel("Frequency")
# plt.subplot(2, 1, 2)
# plt.imshow(log_spectrogram_librosa_, aspect='auto', origin='lower', cmap='plasma')
# plt.xlabel("Frame #")
# plt.ylabel("Frequency")
# plt.show()

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_- LINEAR PREDICTION SYNTHESIS 

