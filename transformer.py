import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging
import math

# Setting up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
df = pd.read_csv("sensors.csv")

# Prepare features and targets
feature_columns = df.columns.drop(['Timestamp'] + [f'RC Channel {i}' for i in range(1, 9)])
target_columns = [f'RC Channel {i}' for i in range(1, 9)]

# Preprocessing
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X = scaler_X.fit_transform(df[feature_columns])
y = scaler_y.fit_transform(df[target_columns])

# Function to create sequences
def create_sequences(X, y, seq_length=10):
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i:i+seq_length])
        ys.append(y[i+seq_length])
    return np.array(Xs), np.array(ys)

# Create sequences
seq_length = 10  # You can adjust this value
X_seq, y_seq = create_sequences(X, y, seq_length)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

# Convert to PyTorch tensors
X_train = torch.FloatTensor(X_train)
y_train = torch.FloatTensor(y_train)
X_test = torch.FloatTensor(X_test)
y_test = torch.FloatTensor(y_test)

# Dataset and DataLoader
class SensorDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = SensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

# Positional Encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=15000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

# Transformer Model
class TransformerModel(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_layers, output_size):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.decoder = nn.Linear(d_model, output_size)

    def forward(self, src):
        src = self.embedding(src)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = self.decoder(output[:, -1, :])
        return output

# Hyperparameters
input_size = len(feature_columns)
d_model = 64
nhead = 8
num_layers = 2
output_size = len(target_columns)
num_epochs = 100
learning_rate = 0.001

# Initialize model
model = TransformerModel(input_size, d_model, nhead, num_layers, output_size).to(device)

# Loss and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
logging.info("Starting training...")
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        
        # Forward pass
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    if (epoch + 1) % 10 == 0:
        logging.info(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')

logging.info("Training completed.")

# Evaluation
model.eval()
with torch.no_grad():
    X_test = X_test.to(device)
    y_pred = model(X_test)
    y_pred = y_pred.cpu().numpy()
    y_test = y_test.cpu().numpy()

# Postprocessing
y_pred = scaler_y.inverse_transform(y_pred)
y_test = scaler_y.inverse_transform(y_test)

# Compute metrics
mse = np.mean((y_pred - y_test)**2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(y_pred - y_test))

logging.info(f"Mean Squared Error: {mse:.4f}")
logging.info(f"Root Mean Squared Error: {rmse:.4f}")
logging.info(f"Mean Absolute Error: {mae:.4f}")

# Function to make predictions
def predict(model, X, seq_length=10):
    model.eval()
    with torch.no_grad():
        X = scaler_X.transform(X)
        X_seq = np.array([X[i:i+seq_length] for i in range(len(X) - seq_length + 1)])
        X_seq = torch.FloatTensor(X_seq).to(device)
        y_pred = model(X_seq)
        y_pred = scaler_y.inverse_transform(y_pred.cpu().numpy())
    return y_pred

# Example usage:
# new_data = pd.DataFrame(...)  # New data in the same format as original df
# predictions = predict(model, new_data[feature_columns])