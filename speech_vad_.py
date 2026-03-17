from vad import EnergyVAD
import vad
import numpy as np

# load audio file in "audio" variable
def get_vad_(audio, sample_rate=16000, frame_length=25, frame_shift=20, energy_threshold=0.05, pre_emphasis=0.95):
    vad = EnergyVAD(
        sample_rate = sample_rate,
        frame_length = frame_length, # in milliseconds
        frame_shift = frame_shift, # in milliseconds
        energy_threshold = energy_threshold, # you may need to adjust this value
        pre_emphasis = pre_emphasis,
    ) # default values are used here
    voice_activity = vad(audio) # returns a boolean array indicating whether a frame is speech or not
    

    vad_line_ = np.where(voice_activity == True, 1, 0)
    vad_line_ = np.repeat(vad_line_, frame_shift * sample_rate // 1000) # Convert frame-based VAD to sample-based
    vad_line_ = vad_line_[:len(audio)]
    start_markers_ = np.where(np.diff(vad_line_) == 1)[0] 
    end_markers_ = np.where(np.diff(vad_line_) == -1)[0]
    dur_vad_ = end_markers_ - start_markers_
    gap_vad_ = start_markers_[1:] - end_markers_[:-1] 
    for idx_ in range(len(dur_vad_)):
        if dur_vad_[idx_] < 0.1 * sample_rate: # If duration of speech segment is less than 100ms, consider it as non-speech
            vad_line_[start_markers_[idx_]:end_markers_[idx_]] = 0
    for idx_ in range(len(gap_vad_)):
        if gap_vad_[idx_] < 0.1 * sample_rate: # If gap between speech segments is less than 100ms, consider it as speech
            vad_line_[end_markers_[idx_]:start_markers_[idx_+1]] = 1
    audio = audio[:len(vad_line_)]
    audio_vad_processed_ = audio[vad_line_ == 1]

    
    return vad_line_, audio_vad_processed_