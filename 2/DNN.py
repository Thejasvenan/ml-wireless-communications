import numpy as np
import matplotlib.pyplot as plt

# Define the piecewise linear function for y = f(x)
def fx(x):
    if x < -0.4:
        return 1/0.6*x + 1/0.6   
    elif x < 0:
        return -2/0.4*x - 1 
    elif x < 0.6:
        return 2/0.6*x - 1 
    else:
        return -1/0.4*x + 1/0.4   

# Define the piecewise linear function for y' = f(y)
def fy(y):
    if y < -0.2:
        return -1.4/0.8*y + 0.6 - 1.4/0.8  
    elif y < 0.5:
        return 0.1/0.5*y + 0.1*0.2/0.5 - 0.8    
    elif y < 0.75:
        return 0.65/0.25*y - 0.65*0.75/0.25   
    else:
        return 0   

# Create a range of x values
x_vals = np.linspace(-1, 1, 400)
y_vals = np.array([fx(x) for x in x_vals])
y_prime_vals = np.array([fy(y) for y in y_vals])

plt.figure(figsize=(8, 6))
plt.plot(x_vals, y_vals, label="$y = f(x)$", color='green')
plt.plot(y_vals, y_prime_vals, label="$y' = g(f(x))$", color='red')
plt.title("Piecewise Linear Function $y = f(x)$ and $y' = g(f(x))$")
plt.xlim(-1, 1)
plt.xlabel("$x$")
plt.ylabel("$y$")
plt.grid(True)
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)
plt.legend()
plt.show()

# Plot x vs y'
plt.figure(figsize=(8, 6))
plt.plot(x_vals, y_prime_vals, label="$y' = g(f(x))$", color='blue')
plt.title("Composed Output $y'$ vs Input $x$")
plt.xlabel("$x$")
plt.ylabel("$y'$")
plt.grid(True)
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)
plt.legend()
plt.show()
