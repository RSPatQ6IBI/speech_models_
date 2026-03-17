
import soundfile as sf
from send2trash import send2trash

def convert_flac_to_wav(flacfile_):
    wav_path = flacfile_.replace(".flac", ".wav")
    data, samplerate = sf.read(flacfile_)
    sf.write(wav_path, data, samplerate)
    
    try:
        send2trash(flacfile_)
        print(f"File '{flacfile_}' sent to trash.")
    except Exception as e:
        print(f"Error sending to trash: {e}")


    