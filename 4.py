import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
data = np.random.rand(100, 2)

grid_size = (10, 10)
input_dim = 2
learning_rate = 0.2
num_epochs = 100

weight_matrix = np.random.rand(grid_size[0], grid_size[1], input_dim)

for epoch in range(num_epochs):
    for input_vector in data:
        distances = np.linalg.norm(weight_matrix - input_vector, axis=-1)
        bmu_coords = np.unravel_index(np.argmin(distances), distances.shape)

        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                distance_to_bmu = np.linalg.norm(np.array([i, j]) - np.array(bmu_coords))
                influence = np.exp(-distance_to_bmu**2 / (2 * (epoch + 1)**2))
                weight_matrix[i, j] += influence * learning_rate * (input_vector - weight_matrix[i, j])

cluster_map = np.zeros((grid_size[0], grid_size[1]), dtype=int)

for i in range(grid_size[0]):
    for j in range(grid_size[1]):
        distances = np.linalg.norm(data - weight_matrix[i, j], axis=-1)
        cluster_map[i, j] = np.argmin(distances)

plt.figure(figsize=(8, 8))
plt.pcolormesh(cluster_map, cmap='viridis', shading='auto')
plt.colorbar(label='Cluster')
plt.scatter(data[:, 0] * grid_size[0], data[:, 1] * grid_size[1],
            color='red', s=10, label='Data Points')
plt.legend()
plt.title('Self-Organizing Map (SOM) Clustering')
plt.show()
