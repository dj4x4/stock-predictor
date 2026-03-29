# Stock Pattern Predictor — Neural Network from Scratch

A fully custom neural network built in pure Python (no ML libraries) that predicts the next 7 days of stock movement for any NSE/BSE listed stock.

## What it does
- Downloads 2 years of real stock data using `yfinance`
- Trains a neural network with full backpropagation to recognize price patterns
- Predicts whether a stock will go **UP ↑** or **DOWN ↓** for each of the next 7 days
- Shows confidence % for each prediction

## How it works
- **Input:** 100-day normalized closing price window
- **Architecture:** 100 → 69 → 38 → 7 (funnel design)
- **Training:** MSE loss + gradient descent backpropagation
- **Output:** 7 probabilities (one per day)

Everything — neurons, forward pass, backprop, weight updates — is implemented from scratch using only Python's `math` and `random` libraries.

## Setup

```bash
pip install yfinance
python stock_predictor.py
```

## Usage

Change the ticker in `stock_predictor.py`:

```python
TICKER = "RELIANCE.NS"   # Try "TCS.NS", "INFY.NS", "HDFCBANK.NS"
EPOCHS = 500
LR     = 0.01
```

## Example Output

```
Next 7-day predictions for RELIANCE.NS:
  Day 1: UP  ↑  (confidence: 67.3%)
  Day 2: DOWN ↓  (confidence: 54.1%)
  ...
```

## Built with
- Python 3
- yfinance (data only)
- No NumPy, no TensorFlow, no shortcuts

---
*Built from scratch as a portfolio project.*
