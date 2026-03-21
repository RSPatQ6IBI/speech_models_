import numpy as np
import matplotlib.pyplot as plt
import librosa
import scipy.linalg
from scipy.fftpack import fft
from scipy import signal
from scipy.signal import freqs, stft
from scipy.io import wavfile
import matplotlib.pyplot as plt


class AudioFeatureEngineering:
    def __init__(self, samples, rate):
        self.samples = samples
        self.rate = rate

    def buffer_signal(data, windowLen, dataOverlap):
        step = windowLen - dataOverlap
        # Calculate required segments, padding with zeros if needed
        num_segments = int(np.ceil((len(data) - dataOverlap) / step))
        padded_data = np.pad(data, (0, (num_segments * step + dataOverlap) - len(data)), 'constant')
        
        # Create windows using stride_tricks for efficiency (alternative to manual slicing)
        shape = (num_segments, windowLen)
        strides = (padded_data.strides[0] * step, padded_data.strides[0])
        return np.lib.stride_tricks.as_strided(padded_data, shape=shape, strides=strides)


    def compute_audio_buffer_(samples, rate, buffer_size_, hop_length_):
        overlap_ = buffer_size_ - hop_length_
        num_buffers_ = (len(samples)-buffer_size_)//hop_length_
        audio_buffers = []
        for idx_ in range(num_buffers_):
            start = idx_ * hop_length_
            end = start + buffer_size_
            buffer = samples[start:end]
            if len(buffer) < buffer_size_:
                buffer = np.pad(buffer, (0, buffer_size_ - len(buffer)), mode='constant')
            audio_buffers.append(buffer)
        return np.array(audio_buffers)


    def compute_linear_prediction_coefficients_(samples, rate, order_):
        # Compute linear prediction coefficients using autocorrelation method
        autocorr = np.correlate(samples, samples, mode='full')
        autocorr = autocorr[len(autocorr) // 2:]
        R = autocorr[:order_ + 1]
        a = np.zeros(order_)
        for i in range(order_):
            a[i] = (R[i + 1] - np.dot(a[:i], R[1:i + 1][::-1])) / R[0]
        return a


    def compute_fft_(samples, rate, plot_flag_):
        fft = np.fft.fft(samples)
        magnitude = np.abs(fft)
        frequency = np.linspace(0, rate, len(magnitude))
        left_freq = frequency[:int(len(frequency)/2)]
        left_mag = magnitude[:int(len(frequency)/2)]
        if plot_flag_:
            plt.plot(left_freq, left_mag)
            plt.xlabel("Frequency")
            plt.ylabel("Magnitude")
        return left_freq, left_mag

    def compute_spectrogram_librosa_(samples, rate, nfft=1024, hop_length=None, win_length=None, plot_flag_ = False):
        if hop_length is None:
            hop_length = nfft // 2
        if win_length is None:
            win_length = nfft
        stft = librosa.stft(samples, hop_length=hop_length, n_fft=nfft, win_length=win_length)
        spectrogram = np.abs(stft)
        log_spectrogram = librosa.amplitude_to_db(spectrogram)
        if plot_flag_:
            librosa.display.specshow(log_spectrogram, sr=rate, hop_length=hop_length)
            plt.xlabel("Time")
            plt.ylabel("Frequency")
            plt.colorbar()
            plt.show()
        return spectrogram, log_spectrogram, stft
    
    def compute_spectrogram_scipy_(samples, rate, nfft=1024, winL=None, hop_length=None, plot_flag_ = False):
        from scipy import signal
        import plotly.offline as pyo
        import plotly.graph_objs as go
        N = 512 #Number of point in the fft
        w = signal.get_window('hann', winL, fftbins=True)
        freqs, bins, spec_scipy_ = signal.spectrogram(samples, rate ,window = w,nfft=N)
        if plot_flag_:
        # Plot with plotly
            trace = [go.Heatmap(
                x= bins,
                y= freqs/1000,
                z= 10*np.log10(spec_scipy_),
                colorscale='magma',
                )]
            layout = go.Layout(
                title = 'Log Spectrogram with plotly',
                yaxis = dict(title = 'Frequency (kHz)'), # x-axis label
                xaxis = dict(title = 'Time'), # y-axis label
                )
            fig = go.Figure(data=trace, layout=layout)
            pyo.plot(fig, filename='Spectrogram')
        return freqs, bins, spec_scipy_ 

    
    def compute_stft_scipy_(samples, rate,  window='hann_periodic', nperseg=256, 
                            noverlap=None, nfft=None, detrend=False, return_onesided=True):
        return signal.stft(samples, fs=rate, window=window, nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend=detrend, return_onesided=return_onesided)    
    
    # Function to compute LPC coefficients and residual
    def lpc_analysis(speech_segment, order):
        # Autocorrelation method to find coefficients
        r = signal.correlate(speech_segment, speech_segment, mode='full')
        r = r[len(r)//2:]    
        # to fit the Yule-Walker equations
        R = r[:order+1]
        # Build the Toeplitz matrix
        R_matrix = scipy.linalg.toeplitz(R[:order])
        R_vector = R[1:order+1]
        a_coeffs = np.linalg.solve(R_matrix, -R_vector) # Note the sign convention might vary
        a_filter = np.concatenate([[1.0], a_coeffs])
        res_ = signal.lfilter(a_filter, [1.0], speech_segment)
        return a_coeffs, res_

# # --- Main part of the script ---

# # 1. Load a speech file (replace 'path/to/your/speech.wav' with an actual file)
# # You will need a .wav file for this to work.
# try:
#     fs, speech_signal = wavfile.read('path/to/your/speech.wav')
# except FileNotFoundError:
#     print("Error: The speech file was not found. Please provide a valid .wav file path.")
#     exit()

# # Normalize the signal to float for processing
# speech_signal = speech_signal.astype(float) / np.max(np.abs(speech_signal))

# # 2. Parameters
# order = 12  # Common LPC order for speech signals
# frame_length = int(0.02 * fs) # 20 ms frame length

# # Take a single frame for simplicity of demonstration
# # You would typically loop this for continuous analysis
# start_index = 10000
# end_index = start_index + frame_length
# speech_frame = speech_signal[start_index:end_index]

# # 3. Perform LPC analysis
# lpc_coeffs, residual = lpc_analysis(speech_frame, order)

# # 4. Display results
# print(f"LPC Coefficients (order {order}):\n{lpc_coeffs}")
# print(f"\nResidual Signal Segment:\n{residual[:100]}...") # Print first 100 samples

# # 5. Plot the original frame and the residual
# time = np.arange(len(speech_frame)) / fs

# plt.figure(figsize=(10, 6))

# plt.subplot(2, 1, 1)
# plt.plot(time * 1000, speech_frame, label='Original Speech Frame')
# plt.xlabel('Time (ms)')
# plt.ylabel('Amplitude')
# plt.title('Original Speech Frame')
# plt.legend()
# plt.grid(True)

# plt.subplot(2, 1, 2)
# plt.plot(time * 1000, residual, color='red', label='LP Residual Signal')
# plt.xlabel('Time (ms)')
# plt.ylabel('Amplitude')
# plt.title('Linear Prediction Residual Signal')
# plt.legend()
# plt.grid(True)

# plt.tight_layout()
# plt.show()

# # To use a more direct function, the older scipy.signal.lpc is useful.
# # If you are in an environment where it's still available, it provides a simpler interface.






# CUSTOM LPC ANALYSIS FUNCTION
# audio_buffer_ = audio_buff_
# lporder_ = 13
# lpspectrum_ = []
# lpspectrum_librosa_ = []
# lpresidual_ = []
# for a_frame_ in audio_buffer_:
#     # a_frame_pre_ = librosa.effects.preemphasis(a_frame_, coef=0.97)
#     # coeff_, res_ = AudioFeatureEngineering_.lpc_analysis(a_frame_pre_, lporder_)
#     coeff_librosa_ = librosa.lpc(a_frame_, order=lporder_)
#     # fft = np.fft.fft(coeff_, n=nfft)
#     fft_librosa_ = np.fft.fft(coeff_librosa_, n=nfft)
#     # magnitude = 1/np.abs(fft[(len(fft)//2):])
#     # magnitude = magnitude/np.max(np.abs(magnitude)) # Normalize the magnitude spectrum
#     magnitude_librosa_ = 1/np.abs(fft_librosa_[:len(fft_librosa_)//2])
#     magnitude_librosa_ = magnitude_librosa_/np.max(np.abs(magnitude_librosa_)) # Normalize the magnitude spectrum
#     if len(lpspectrum_) == 0:
#         # lpspectrum_ = magnitude # Normalize the magnitude spectrum
#         # lpresidual_ = res_
#         lpspectrum_librosa_ = magnitude_librosa_
#     else:
#         lpspectrum_ = np.vstack([lpspectrum_, magnitude])
#         lpresidual_ = np.vstack([lpresidual_, res_])
#         lpspectrum_librosa_ = np.vstack([lpspectrum_librosa_, magnitude_librosa_])
# # print('LPC spectrum shape: {}, and residual shape: {}'.format(lpspectrum_.shape, lpresidual_.shape))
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
#         # print( len(lpresidual_[idx_,olap_length_:-olap_length_]) ,len(tempC_))
#         res_sig_ = np.hstack([res_sig_,  lpresidual_[idx_,olap_length_:-olap_length_],tempC_])


# # print(len(data))
# # plt.subplot(2, 1, 1)
# # plt.plot(res_sig_)
# # plt.grid()
# # plt.subplot(2, 1, 2)
# # plt.plot(data)
# # plt.plot(res_sig_)
# # plt.grid()
# # plt.show()


# # # PLOT AND COMPARE FFT SPECTROGRAM AND LPC SPECTRUM
# # plt.figure(figsize=(10, 6))
# # plt.subplot(2, 1, 1)
# # plt.imshow(10*np.log10(lpspectrum_.T), aspect='auto', origin='lower', cmap='magma')
# # plt.ylabel("Frequency")
# # plt.subplot(2, 1, 2)
# # plt.imshow(log_spectrogram_librosa_, aspect='auto', origin='lower', cmap='plasma')
# # plt.xlabel("Frame #")
# # plt.ylabel("Frequency")
# # plt.show()


def remove_silence(audio, sample_rate):
    # ---- Remove silence using pydub
    from pydub.silence import split_on_silence
    from pydub import AudioSegment, effects 
    from scipy.io.wavfile import read, write
    # Pass audio
    audio_chunks = split_on_silence(
    audio,
    min_silence_len = 2*sample_rate,
    silence_thresh = -45,
    keep_silence = sample_rate/100,)
    #audio chunks are combined here
    audio_processed = sum(audio_chunks)
    audio_processed = np.array(audio_processed.get_array_of_samples()) 
    return audio_processed
    
    # ---- Remove silence using pyaudioanalysis 
    # https://github.com/tyiannak/pyAudioAnalysis/tree/master/pyAudioAnalysis
    from pyAudioAnalysis import audioBasicIO as aIO
    from pyAudioAnalysis import audioSegmentation as aS
    
    segments = aS.silence_removal(x = audio, Fs = sample_rate,st_win=0.020, st_step=0.020, smooth_window=1.0, 
                                weight=0.3, 
                                plot=True)