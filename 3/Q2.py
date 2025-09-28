import numpy as np
import matplotlib.pyplot as plt

# Creating an array of sigmoid outputs between 0 and 1
sigmoid_outputs = np.linspace(1e-6, 1-1e-6, 1000)  # avoid log(0)

# Defining the loss functions
def binary_cross_entropy(sig_output, y):
    return -(1 - y) * np.log(1 - sig_output) - y * np.log(sig_output)

# Calculate losses for y = 0 and y = 1
loss_y0 = binary_cross_entropy(sigmoid_outputs, y=0)
loss_y1 = binary_cross_entropy(sigmoid_outputs, y=1)

# Plotting
plt.figure(figsize=(8,6))
plt.plot(sigmoid_outputs, loss_y0, label="y = 0", color="blue")
plt.plot(sigmoid_outputs, loss_y1, label="y = 1", color="red")
plt.xlabel("Sigmoid Output (sig[f(x,ϕ)])")
plt.ylabel("Loss L")
plt.title("Binary Cross-Entropy Loss vs Sigmoid Output")
plt.legend()
plt.grid(True)
plt.show()