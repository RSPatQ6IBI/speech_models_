import torch
import torch.nn as nn
import  numpy as np

#_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
IN_DIM = 513  # input features/channels/dimensions
OUT_CHANNELS = 33 # output features/filters
KERNEL_SIZE = 3   # window size (number of samples the kernel covers)
STRIDE = 2        # no of steps the window moves at a time
num_classes = 10 # number of output classes for classification (if applicable)
# Create the Conv1d module
conv1d_layer = nn.Conv1d(
    in_channels=IN_DIM, # number of input features/dimensions
    out_channels=OUT_CHANNELS, # number of output features/filters
    kernel_size=KERNEL_SIZE,
    stride=STRIDE
)
#_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# (batch_size, in_channels, seq_length)
# print(f"Conv1d layer defined: {conv1d_layer}")
# BATCH_SIZE = 20 # Number of batches to process at once 
# SEQUENCE_LENGTH = 10  # Number of data samples in the sequence 
# # INPUT SHAPE IN CONV-1D PyTorch: (Batch_size, Channels, Length)
# input_data = torch.randn(BATCH_SIZE, IN_DIM, SEQUENCE_LENGTH) # Shape: (20, 513, 10)
# print(f"\nInput tensor shape: {input_data.shape}")
# print(f"\n Weight tensor shape: {conv1d_layer.weight.shape}") # kernel's shape
# # Pass input through the Conv1d
# output_data = conv1d_layer(input_data)
# print(f"Output tensor shape: {output_data.shape}")
#_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_

# 

class conv1d_sig(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, final_out, num_classes):
        super(conv1d_sig, self).__init__()
        self.final_out = final_out
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.kernel = nn.Linear(kernel_size*in_channels, out_channels)
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding='valid'),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(0.5)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(self.out_channels,self.final_out, 4, 1, padding=1),
            nn.BatchNorm1d(final_out),
            nn.ReLU(),
            nn.MaxPool1d(4)
        )
        self.ap = nn.AdaptiveAvgPool1d(1)
        self.linear = nn.Linear(self.final_out, self.num_classes)
        
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.ap(x)
        x = x.view(x.size(0), -1)
        x = self.linear(x)
        return x

model = conv1d_sig(in_channels=IN_DIM, out_channels=OUT_CHANNELS, kernel_size=KERNEL_SIZE, stride=STRIDE, final_out=64, num_classes=num_classes)
print(model)

