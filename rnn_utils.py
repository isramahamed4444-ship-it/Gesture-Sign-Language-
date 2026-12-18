from collections import deque
import numpy as np
import pickle
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

def get_data(input_data_dump, num_frames_per_video, labels, ifTrain):
    """Get sequence data from saved CNN feature pickles."""
    X = []
    y = []
    temp_list = deque()

    # Normalize label keys to lowercase mapping
    norm_labels = {k.lower(): v for k, v in labels.items()}

    with open(input_data_dump, 'rb') as fin:
        frames = pickle.load(fin)
        for frame in frames:
            features = frame[0]
            actual_str = str(frame[1]).lower()

            if actual_str not in norm_labels:
                continue
            actual = norm_labels[actual_str]

            if len(temp_list) == num_frames_per_video - 1:
                temp_list.append(features)
                flat = list(temp_list)
                X.append(np.array(flat, dtype=np.float32))
                y.append(actual)
                temp_list.clear()
            else:
                temp_list.append(features)

    print("Class Name\tNumeric Label")
    for key in labels:
        print(f"{key}\t\t{labels[key]}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    print("Dataset shape: ", X.shape)

    if ifTrain:
        if len(X) > 1:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        else:
            X_train, X_test, y_train, y_test = X, X, y, y
        return X_train, X_test, y_train, y_test
    else:
        return X, y

class PyTorchLSTM(nn.Module):
    def __init__(self, seq_len, input_size, num_classes, hidden_size=256):
        super(PyTorchLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)
        out, (hn, cn) = self.lstm(x)
        # Take the last time step output: (batch_size, hidden_size)
        last_out = out[:, -1, :]
        logits = self.fc(last_out)
        return logits

def get_network_wide(frames, input_size, num_classes):
    return PyTorchLSTM(seq_len=frames, input_size=input_size, num_classes=num_classes, hidden_size=256)
