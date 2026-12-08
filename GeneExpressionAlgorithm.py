import random
def fitness(x):
    return x * (10 - x)
n = 20
iterations = 50
head_length = 4
tail_length = head_length + 1
gene_length = head_length + tail_length
mutation_rate = 0.2
functions = ['+', '-', '*']
terminals = [1.0, 2.0, 3.0, 4.0, 5.0]
def create_gene():
    head = [random.choice(functions + terminals) for _ in range(head_length)]
    tail = [random.choice(terminals) for _ in range(tail_length)]
    return head + tail
def express_gene(gene):
    idx = 1
    def evaluate(node):
        nonlocal idx
        if isinstance(node, float):
            return node
        left = gene[idx]
        right = gene[idx + 1]
        idx += 2
        l_val = evaluate(left)
        r_val = evaluate(right)
        if node == '+':
            return l_val + r_val
        elif node == '-':
            return l_val - r_val
        elif node == '*':
            return l_val * r_val
    val = evaluate(gene[0])
    return max(0, min(10, val))
population = [create_gene() for _ in range(n)]
for _ in range(iterations):
    decoded = [express_gene(g) for g in population]
    best_idx = max(range(n), key=lambda i: fitness(decoded[i]))
    best_gene = population[best_idx].copy()
    new_population = [best_gene]
    while len(new_population) < n:
        p1 = max(random.sample(population, 3), key=lambda g: fitness(express_gene(g)))
        p2 = max(random.sample(population, 3), key=lambda g: fitness(express_gene(g)))
        pt = random.randint(1, gene_length - 1)
        child = p1[:pt] + p2[pt:]
        for i in range(gene_length):
            if random.random() < mutation_rate:
                if i < head_length:
                    child[i] = random.choice(functions + terminals)
                else:
                    child[i] = random.choice(terminals)
        new_population.append(child)
    population = new_population
best_solution = max((express_gene(g) for g in population), key=fitness)
print("Best Solution:", best_solution)
print("Maximum Fitness:", fitness(best_solution))
