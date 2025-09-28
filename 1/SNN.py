import numpy as np
import matplotlib.pyplot as plt

def heaviside(z):
    return np.where(z >= 0, 1, 0)

def tanh(z):
    return np.tanh(z)

def rect(z):
    return np.where(z < 0, 0, np.where(z <= 1, 1, 0))

def SNN(x, activation_function):
    z1, z2, z3 = -0.2 + 0.4*x, -0.9 + 0.9*x, 1.1 - 0.7*x
    a1, a2, a3 = activation_function(z1), activation_function(z2), activation_function(z3)
    return -0.23 - 1.3*a1 + 1.3*a2 + 0.66*a3

# Plot function to highlight linear regions properly
def plot_linear_regions(x_values, y_values, title, xlabel, ylabel, activation_function_name):
    plt.figure(figsize=(8, 6))
    plt.plot(x_values, y_values, label=activation_function_name, color='g')  # Main plot

    # Identify linear regions based on activation function
    if activation_function_name == 'heaviside':
        # Highlight all flat regions as trivially linear
        plt.axvspan(x_values[0], x_values[-1], facecolor='r', alpha=0.2, label='Linear Region')

    elif activation_function_name == 'rect':
        # Highlight all flat regions as trivially linear
        plt.axvspan(x_values[0], x_values[-1], facecolor='r', alpha=0.2, label='Linear Region')
       
    elif activation_function_name == 'tanh':
        # Highlight smooth transition region as approx. linear
        plt.axvspan(0, 0.4, facecolor='r', alpha=0.2, label='Approx. Linear Region ')
        plt.axvspan(1.4, 1.8, facecolor='r', alpha=0.2)
        plt.axvspan(x_values[0],-10 , facecolor='r', alpha=0.2)
        plt.axvspan(10, x_values[-1], facecolor='r', alpha=0.2)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()
    plt.show()
    
x_values = np.linspace(-15, 15, 400)
y_heaviside=[SNN(x, heaviside) for x in x_values]
plot_linear_regions(x_values, y_heaviside, 'Shallow Neural Network with Heaviside Activation', 'Input (x)', 'Output (y)', 'heaviside')

y_rect=[SNN(x, rect) for x in x_values]
plot_linear_regions(x_values, y_rect, 'Shallow Neural Network with Rectified Linear Activation', 'Input (x)', 'Output (y)', 'rect')

y_tanh=[SNN(x, tanh) for x in x_values]
plot_linear_regions(x_values, y_tanh, 'Shallow Neural Network with Hyperbolic Tangent Activation', 'Input (x)', 'Output (y)', 'tanh')
