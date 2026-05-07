import torch
import torch.nn as nn
import numpy as np

class LSTMNet(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super(LSTMNet, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

class LSTMModel:
    def __init__(self, seq_length=8):
        self.model = LSTMNet()
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        self.seq_length = seq_length
        self.min_val = 0
        self.max_val = 1
        
    def create_sequences(self, data):
        xs = []
        ys = []
        for i in range(len(data) - self.seq_length):
            x = data[i:(i + self.seq_length)]
            y = data[i + self.seq_length]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)
        
    def fit(self, train_df, target_col='Total', epochs=100):
        y = train_df[target_col].values
        # Simple MinMax scaling
        self.min_val = np.min(y)
        self.max_val = np.max(y)
        y_scaled = (y - self.min_val) / (self.max_val - self.min_val + 1e-8)
        
        if len(y_scaled) <= self.seq_length:
            # Not enough data
            return
            
        X, Y = self.create_sequences(y_scaled)
        X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
        Y = torch.tensor(Y, dtype=torch.float32).unsqueeze(-1)
        
        self.model.train()
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            output = self.model(X)
            loss = self.criterion(output, Y)
            loss.backward()
            self.optimizer.step()
            
    def predict(self, val_df, train_df, target_col='Total'):
        y_train = train_df[target_col].values
        y_val = val_df[target_col].values
        y_all = np.concatenate([y_train, y_val])
        y_all_scaled = (y_all - self.min_val) / (self.max_val - self.min_val + 1e-8)
        
        X, _ = self.create_sequences(y_all_scaled)
        # We only need the last len(val_df) sequences
        X = X[-len(val_df):]
        if len(X) == 0:
            return np.zeros(len(val_df))
            
        X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
        
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X).squeeze().numpy()
            
        # Inverse transform
        preds = preds * (self.max_val - self.min_val) + self.min_val
        return preds
        
    def forecast(self, steps, history):
        """
        history: array of last `seq_length` values from training data
        """
        self.model.eval()
        preds = []
        current_seq = (history - self.min_val) / (self.max_val - self.min_val + 1e-8)
        current_seq = list(current_seq)
        
        with torch.no_grad():
            for _ in range(steps):
                x = torch.tensor(current_seq[-self.seq_length:], dtype=torch.float32).view(1, self.seq_length, 1)
                pred = self.model(x).item()
                preds.append(pred)
                current_seq.append(pred)
                
        preds = np.array(preds) * (self.max_val - self.min_val) + self.min_val
        return preds
