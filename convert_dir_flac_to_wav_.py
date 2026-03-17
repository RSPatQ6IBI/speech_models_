import os

from flac2wav_ import convert_flac_to_wav

def convert_flac_to_wav_dir_(audio_dir_base_path_):
    the_path_ = audio_dir_base_path_.replace("\\", "/")
    for root, dirs, files in os.walk(the_path_):
        if len(dirs) == 0:
            audio_dir_leaf_ = root.replace("\\", "/")  
            print(f"Current Directory: {audio_dir_leaf_}")
            files_ = os.listdir(audio_dir_leaf_)
            for audio_file_ in files_:
                if audio_file_.endswith('.flac'):
                    flac_file = audio_dir_leaf_+'/'+audio_file_
                    flac_file = flac_file.replace("\\", "/")
                    convert_flac_to_wav(flac_file)
                    
