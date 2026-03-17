import numpy as np
import plotly.graph_objects as go
import pandas as pd

def plot_signal_(data_, samplerate_):

    data_sig_ = {
    "wav_signal_" : data_,
    "xaxis" : np.arange(len(data_))/samplerate_,
    }
    df = pd.DataFrame(data_sig_)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=list(df['xaxis']), y=list(df['wav_signal_']), name='speech')
        )
    fig.update_layout(
        title_text="Audio Signal"
    )
    fig.update_layout(
    xaxis=dict(
        rangeslider=dict(
        visible=True
        ),
    )
    )
    fig.update_yaxes(range=[-1,1])
    fig.show()
