import math
import random
import yfinance as yf


# ── Activation function ───────────────────────────────────────────────────────

def Sigmoid(Value):
    return 1 / (1 + math.exp(-Value))


# ── Single neuron: weighted sum → sigmoid ─────────────────────────────────────

def Neurons(Input, Weight, bias):
    Total = bias
    for i in range(len(Input)):
        Total = Total + (Input[i] * Weight[i])
    return Sigmoid(Total)


# ── Data fetching & preparation ───────────────────────────────────────────────

def get_stock_data(ticker, window=100, future=7):
    """
    Downloads 2 years of daily closing prices for a stock.
    Returns:
        X  — list of normalised 100-day windows (values between 0 and 1)
        Y  — list of 7-day UP/DOWN labels (1 = up, 0 = down)
    """
    print(f"Downloading data for {ticker}...")
    df = yf.download(ticker, period="2y", auto_adjust=True)
    prices = list(df["Close"].squeeze())
    print(f"Got {len(prices)} days of data.")

    X = []
    Y = []

    for i in range(len(prices) - window - future):
        # Input: 100 closing prices, normalised between 0 and 1
        window_prices = prices[i : i + window]
        min_p = min(window_prices)
        max_p = max(window_prices)
        if max_p == min_p:
            continue  # skip flat windows to avoid division by zero
        normalised = [(p - min_p) / (max_p - min_p) for p in window_prices]
        X.append(normalised)

        # Output: did price go UP (1) or DOWN (0) for each of next 7 days?
        labels = []
        for j in range(future):
            today    = prices[i + window + j - 1]
            tomorrow = prices[i + window + j]
            labels.append(1 if tomorrow > today else 0)
        Y.append(labels)

    return X, Y


# ── Neural network ────────────────────────────────────────────────────────────

class layers:
    def __init__(self, Number_of_layers_h, Input=[], days_to_perdict=7):
        self.Weights = []
        self.Biases  = []
        self.Number_of_nuerons_per_layer = [len(Input)]
        self.values  = [Input]
        self.Number_of_layers_h = Number_of_layers_h
        self.Input   = Input
        self.days_to_perdict = days_to_perdict

        # Build funnel architecture: 100 → 69 → 38 → 7
        for i in range(Number_of_layers_h):
            x = ((len(Input) - days_to_perdict) / Number_of_layers_h) * (i + 1)
            self.Number_of_nuerons_per_layer.append(round(len(Input) - x))

        self.Number_of_nuerons_per_layer.append(days_to_perdict)

    def ran_weights(self):
        """Initialise all weights randomly between -2 and 2."""
        for x in range(self.Number_of_layers_h + 2):
            y_list = []
            for y in range(self.Number_of_nuerons_per_layer[x]):
                z_list = []
                if x > 0:
                    for z in range(self.Number_of_nuerons_per_layer[x - 1]):
                        z_list.append(random.uniform(-2, 2))
                else:
                    for z in range(self.Number_of_nuerons_per_layer[x]):
                        z_list.append(0)
                y_list.append(z_list)
            self.Weights.append(y_list)

    def ran_bias(self):
        """Initialise all biases randomly between -1 and 1."""
        for x in range(1, self.Number_of_layers_h + 2):
            layer_biases = []
            for y in range(self.Number_of_nuerons_per_layer[x]):
                layer_biases.append(random.uniform(-1, 1))
            self.Biases.append(layer_biases)

    def layer_mapping(self):
        """Returns neuron count per layer."""
        return self.Number_of_nuerons_per_layer

    def values_(self):
        """Forward pass: feeds input through every layer, returns final predictions."""
        current_input = self.Input

        for x in range(1, self.Number_of_layers_h + 2):
            layer_output = []

            for y in range(self.Number_of_nuerons_per_layer[x]):
                neuron_output = Neurons(
                    current_input,
                    self.Weights[x][y],
                    self.Biases[x - 1][y]
                )
                layer_output.append(neuron_output)

            self.values.append(layer_output)
            current_input = layer_output

        return self.values[-1]

    def training(self, X, Y, epochs, lr):
        """
        Trains the network using backpropagation.
        X      — list of input samples
        Y      — list of expected outputs (0 or 1 per output neuron)
        epochs — how many times to loop over all training data
        lr     — learning rate (how big each weight nudge is)
        """
        for epoch in range(epochs):
            total_loss = 0

            for i in range(len(X)):

                # Step 1: Forward pass
                self.Input  = X[i]
                self.values = [X[i]]
                prediction  = self.values_()

                # Step 2: MSE loss
                loss = 0
                for j in range(len(prediction)):
                    loss += (prediction[j] - Y[i][j]) ** 2
                total_loss += loss

                # Step 3: Output layer deltas
                output_deltas = []
                for j in range(len(prediction)):
                    error     = prediction[j] - Y[i][j]
                    sig_deriv = prediction[j] * (1 - prediction[j])
                    output_deltas.append(error * sig_deriv)

                # Step 4: Hidden layer deltas (working backwards)
                all_deltas = [output_deltas]
                for layer in range(self.Number_of_layers_h, 0, -1):
                    layer_deltas = []
                    for j in range(self.Number_of_nuerons_per_layer[layer]):
                        weighted_sum = 0
                        for k in range(len(all_deltas[0])):
                            weighted_sum += self.Weights[layer + 1][k][j] * all_deltas[0][k]
                        sig_deriv = self.values[layer][j] * (1 - self.values[layer][j])
                        layer_deltas.append(weighted_sum * sig_deriv)
                    all_deltas.insert(0, layer_deltas)

                # Step 5: Update weights and biases
                for layer in range(1, self.Number_of_layers_h + 2):
                    for j in range(self.Number_of_nuerons_per_layer[layer]):
                        for k in range(self.Number_of_nuerons_per_layer[layer - 1]):
                            self.Weights[layer][j][k] -= lr * all_deltas[layer - 1][j] * self.values[layer - 1][k]
                        self.Biases[layer - 1][j] -= lr * all_deltas[layer - 1][j]

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss:.4f}")

    def predict(self, input_window):
        """
        Makes a prediction for one input window.
        Returns a list of 7 values: probability of going UP each day.
        """
        self.Input  = input_window
        self.values = [input_window]
        return self.values_()

    def accuracy(self, X_test, Y_test):
        """
        Measures how accurate the network is on test data.
        Counts how many UP/DOWN predictions match the real answers.
        """
        correct = 0
        total   = 0
        for i in range(len(X_test)):
            preds = self.predict(X_test[i])
            for j in range(len(preds)):
                predicted = 1 if preds[j] >= 0.5 else 0
                if predicted == Y_test[i][j]:
                    correct += 1
                total += 1
        return round((correct / total) * 100, 2)


# ── Run everything ────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Change this to any NSE stock you like!
    TICKER = "RELIANCE.NS"   # e.g. "TCS.NS", "INFY.NS", "HDFCBANK.NS"
    EPOCHS = 500
    LR     = 0.01

    # 1. Fetch real stock data
    X, Y = get_stock_data(TICKER)

    # 2. Split into 80% training, 20% testing
    split   = int(len(X) * 0.8)
    X_train = X[:split];  Y_train = Y[:split]
    X_test  = X[split:];  Y_test  = Y[split:]
    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    # 3. Build and initialise the network
    net = layers(3, X_train[0])
    net.ran_weights()
    net.ran_bias()
    print(f"Architecture: {net.layer_mapping()}")

    # 4. Train
    print("\nTraining...\n")
    net.training(X_train, Y_train, epochs=EPOCHS, lr=LR)

    # 5. Evaluate accuracy on unseen test data
    acc = net.accuracy(X_test, Y_test)
    print(f"\nTest accuracy: {acc}%")

    # 6. Predict the next 7 days using the most recent 100 days
    latest_window = X[-1]
    predictions   = net.predict(latest_window)
    print(f"\nNext 7-day predictions for {TICKER}:")
    for day, prob in enumerate(predictions, 1):
        direction = "UP  ↑" if prob >= 0.5 else "DOWN ↓"
        print(f"  Day {day}: {direction}  (confidence: {round(prob * 100, 1)}%)")
