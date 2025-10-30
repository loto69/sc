import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

input_data = np.array([[0, 0],
                       [0, 1],
                       [1, 0],
                       [1, 1]])

target_data = np.array([[0],
                        [1],
                        [1],
                        [0]])

input_size = 2
hidden_size = 2
output_size = 1
learning_rate = 0.1
epochs = 10000

np.random.seed(42)
hidden_weights = np.random.uniform(size=(input_size, hidden_size))
output_weights = np.random.uniform(size=(hidden_size, output_size))

for _ in range(epochs):
    hidden_input = np.dot(input_data, hidden_weights)
    hidden_output = sigmoid(hidden_input)
    final_input = np.dot(hidden_output, output_weights)
    predicted_output = sigmoid(final_input)

    error = target_data - predicted_output
    output_delta = error * sigmoid_derivative(predicted_output)

    hidden_error = output_delta.dot(output_weights.T)
    hidden_delta = hidden_error * sigmoid_derivative(hidden_output)

    output_weights += hidden_output.T.dot(output_delta) * learning_rate
    hidden_weights += input_data.T.dot(hidden_delta) * learning_rate

print("\nTrained Network Predictions:")
for data in input_data:
    hidden_output = sigmoid(np.dot(data, hidden_weights))
    predicted_output = sigmoid(np.dot(hidden_output, output_weights))
    print(f"Input: {data} => Predicted Output: {np.round(predicted_output[0], 3)}")
