import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

# Define the data
data = {
    'RC Channel 1': [1498, 1498, 1498, 1498],
    'RC Channel 2': [1503, 1503, 1503, 1503],
    'RC Channel 3': [1006, 1006, 1006, 1006],
    'RC Channel 4': [1497, 1497, 1497, 1497],
    'RC Channel 5': [1500, 1500, 1500, 1500],
    'RC Channel 6': [1942, 1942, 1942, 1942],
    'RC Channel 7': [1500, 1500, 1500, 1500],
    'RC Channel 8': [1499, 1499, 1499, 1499],
    'GPS Latitude': [0, 0, 0, 0],
    'GPS Longitude': [0, 0, 0, 0],
    'GPS Altitude': [3.92, 3.92, 3.92, 3.92],
    'Heading': [350, 350, 350, 350],
    'Roll': [-5.269883681, -5.269883681, -5.269883681, -5.269883681],
    'Pitch': [2.46700307, 2.46700307, 2.46700307, 2.46700307],
    'Yaw': [-9.156906771, -9.156906771, -9.156906771, -9.156906771],
    'Accelerometer X': [0, 0, 0, 0],
    'Accelerometer Y': [0, 0, 0, 0],
    'Accelerometer Z': [0, 0, 0, 0],
}

# Create DataFrame
df = pd.DataFrame(data)

# Prepare input data for inference
X_inference = df.values

# Define the LSTM model (ensure this matches your trained model architecture)
class LSTMModel(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = torch.nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = torch.nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

# Load the trained model
input_size = X_inference.shape[1]
hidden_size = 128  # Adjust if different in your trained model
num_layers = 4    # Adjust if different in your trained model
output_size = 8   # Assuming 8 RC channels as output

model = LSTMModel(input_size, hidden_size, num_layers, output_size)
model.load_state_dict(torch.load('lstm.pth'))
model.eval()

# Prepare scalers (assuming you have saved these during training)
scaler_X = StandardScaler()

# Sample target data corresponding to the RC channels
y_train = np.array([[1498, 1503, 1006, 1497, 1500, 1942, 1500, 1499], 
                    [1498, 1503, 1006, 1497, 1500, 1942, 1500, 1499], 
                    [1498, 1503, 1006, 1497, 1500, 1942, 1500, 1499], 
                    [1498, 1503, 1006, 1497, 1500, 1942, 1500, 1499]])

# Fit scaler_y on the sample target data
scaler_y = StandardScaler()
scaler_y.fit(y_train)


# If you haven't saved the scalers, you'll need to fit them on your training data
# For this example, we'll just fit on the inference data (not recommended in practice)
scaler_X.fit(X_inference)

# Define the prediction function
def predict(model, X, scaler_X, scaler_y, time_steps=10):
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        X = scaler_X.transform(X)
        
        # Ensure X has at least 2 dimensions
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # If we have fewer samples than time_steps, pad the input
        if X.shape[0] < time_steps:
            pad_size = time_steps - X.shape[0]
            X = np.pad(X, ((0, pad_size), (0, 0)), mode='constant')
        
        # Create sequences
        X_seq = np.array([X[i:i+time_steps] for i in range(max(1, len(X) - time_steps + 1))])
        
        # Reshape to (batch_size, sequence_length, input_size)
        X_seq = X_seq.reshape(-1, time_steps, X.shape[1])
        
        X_seq = torch.FloatTensor(X_seq).to(device)
        y_pred = model(X_seq)
        y_pred = scaler_y.inverse_transform(y_pred.cpu().numpy())
    return y_pred

# Run inference
predictions = predict(model, X_inference, scaler_X, scaler_y)

print("Predictions:")
print(predictions)