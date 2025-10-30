import random
import math

def fitness_function(x, y, z):
    return -(x**2 + y**2 + z**2) + 10 * (
        math.cos(2 * math.pi * x) +
        math.cos(2 * math.pi * y) +
        math.cos(2 * math.pi * z)
    )

def initialize_population(pop_size, lower_bound, upper_bound):
    return [
        (
            random.uniform(lower_bound, upper_bound),
            random.uniform(lower_bound, upper_bound),
            random.uniform(lower_bound, upper_bound)
        )
        for _ in range(pop_size)
    ]

def select_parents(population):
    total_fitness = sum(fitness_function(x, y, z) for x, y, z in population)
    if total_fitness == 0:
        total_fitness = 1e-6
    roulette_wheel = [fitness_function(x, y, z) / total_fitness for x, y, z in population]
    parent1 = random.choices(population, weights=roulette_wheel)[0]
    parent2 = random.choices(population, weights=roulette_wheel)[0]
    return parent1, parent2

def crossover(parent1, parent2, crossover_prob=0.7):
    if random.random() < crossover_prob:
        alpha = random.uniform(0, 1)
        child1 = (
            alpha * parent1[0] + (1 - alpha) * parent2[0],
            alpha * parent1[1] + (1 - alpha) * parent2[1],
            alpha * parent1[2] + (1 - alpha) * parent2[2]
        )
        beta = random.uniform(0, 1)
        child2 = (
            beta * parent1[0] + (1 - beta) * parent2[0],
            beta * parent1[1] + (1 - beta) * parent2[1],
            beta * parent1[2] + (1 - beta) * parent2[2]
        )
        return child1, child2
    else:
        return parent1, parent2

def mutate(individual, mutation_prob=0.01):
    x, y, z = individual
    if random.random() < mutation_prob:
        x += random.uniform(-0.1, 0.1)
    if random.random() < mutation_prob:
        y += random.uniform(-0.1, 0.1)
    if random.random() < mutation_prob:
        z += random.uniform(-0.1, 0.1)
    return x, y, z

def genetic_algorithm(generations, pop_size, lower_bound, upper_bound):
    population = initialize_population(pop_size, lower_bound, upper_bound)
    for gen in range(generations):
        new_population = []
        while len(new_population) < pop_size:
            parent1, parent2 = select_parents(population)
            child1, child2 = crossover(parent1, parent2)
            child1 = mutate(child1)
            child2 = mutate(child2)
            new_population.extend([child1, child2])
        population = new_population[:pop_size]
        best_individual = max(population, key=lambda ind: fitness_function(*ind))
        best_fitness = fitness_function(*best_individual)
        print(f"Generation {gen+1}: Best individual = {tuple(round(v, 4) for v in best_individual)}, Fitness = {round(best_fitness, 4)}")
    return max(population, key=lambda ind: fitness_function(*ind))

if __name__ == "__main__":
    generations = 50
    pop_size = 100
    lower_bound = -1
    upper_bound = 1

    best_solution = genetic_algorithm(generations, pop_size, lower_bound, upper_bound)
    print(f"\nBest solution found: {tuple(round(v, 4) for v in best_solution)}, Fitness = {round(fitness_function(*best_solution), 4)}")
