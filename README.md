# sensor-regression
predicting control inputs based on time series data of hardware signals

## notes

- perplexity suggests we don't use RL and instead take the more traditional supervised learning route first.
- it suggested we try the following models to attack the problem:
  - random forests
  - xgboost
  - RNN
  - LSTM
  - Transformers
- ive written something for random forests, LSTM, and a Transformer-based encoder-only architecture. The LSTM produced lower loss metrics during training than the transformer-based model.
- there's code to train the LSTM, save its state dict in `.pth` foramt, and load it to run inference.
- we could try investigating xLSTM as an improvement.
