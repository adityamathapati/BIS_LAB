import random
def fitness(x):
    return x * (10 - x)
rows, cols = 4, 5
iterations = 50
mutation_rate = 0.2
grid = [[random.uniform(0, 10) for _ in range(cols)] for _ in range(rows)]
def get_neighbors(r, c):
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    return [grid[(r + dr) % rows][(c + dc) % cols] for dr, dc in offsets]
for _ in range(iterations):
    new_grid = [[0.0 for _ in range(cols)] for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            neighbors = get_neighbors(r, c)
            best_neighbor = max(neighbors, key=fitness)
            alpha = random.random()
            child = alpha * grid[r][c] + (1 - alpha) * best_neighbor
            if random.random() < mutation_rate:
                child += random.uniform(-0.5, 0.5)
            child = max(0, min(10, child))
            if fitness(child) > fitness(grid[r][c]):
                new_grid[r][c] = child
            else:
                new_grid[r][c] = grid[r][c]
    grid = new_grid
best_solution = max((cell for row in grid for cell in row), key=fitness)
print("Best Solution:", best_solution)
print("Maximum Fitness:", fitness(best_solution))
