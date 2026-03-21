from audio_feature_engineering_ import AudioFeatureEngineering as AudioFeatureEngineering_
import soundfile as sf
import os
the_path_ = os.getcwd()
the_path_ = the_path_.replace("\\", "/")

audio_file_ = the_path_+'/dataset_/84280/174-84280-0001.wav' 
data, samplerate = sf.read(audio_file_)
print('Audio data shape: {}'.format(data.shape))
print('Sample rate: {}'.format(samplerate))

winL = 256
hop_length = int(winL // 2)
freqs, bins, spec_scipy_  = AudioFeatureEngineering_.compute_spectrogram_scipy_(data, samplerate, nfft=1024, winL=winL, hop_length=hop_length, plot_flag_ = True)
print('Spectrogram shape: {}'.format(spec_scipy_.shape) )
print('Frequency bins shape: {}'.format(freqs.shape) )
print('Time bins shape: {}'.format(bins.shape) )