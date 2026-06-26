import matplotlib.pyplot as plt

# Number of threads
processes = [1, 2, 3, 4]

# Actual speedup (from your data/graph)
actual_speedup = [1.0, 2.2038, 3.0512, 2.6238]

# Ideal speedup (linear scaling)
ideal_speedup = processes  # 1x, 2x, 4x, 8x

# Create the plot
plt.figure(figsize=(8, 6))

plt.plot(
    processes,
    actual_speedup,
    marker='o',
    linestyle='-',
    label='Actual Speedup'
)

plt.plot(
    processes,
    ideal_speedup,
    marker='x',
    linestyle='--',
    label='Ideal Speedup'
)

# Labels and title
plt.xlabel("Number of Processes")
plt.ylabel("Speedup")
plt.title("Speedup vs Number of Processes")

# Grid and legend
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

# Annotate actual values
for x, y in zip(processes, actual_speedup):
    plt.text(x, y + 0.1, f"{y:.1f}x", ha='center')

# Show plot
plt.show()