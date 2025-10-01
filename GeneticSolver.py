from typing import List
from GraphColoringProblem import *


class GeneticSolver:
    """
    You are free to define new methods and change the inside of "solve" method
    """
    problem: GraphColoringProblem       #: Given problem with the graph
    graph: Graph                        #: Given problem graph
    selection_method: str               #: Selection method *'Tournament'* or *'Roulette Wheel'*
    population_size: int                #: Number of individuals in the population
    mutation_rate: float                #: Probability of mutating individuals
    elitism_ratio: float                #: Ratio of population for elitism
    max_iterations: int                 #: Number of generations
    rnd: random.Random                  #: Random generator

    def __init__(self, problem: GraphColoringProblem,
                 selection_method: str,
                 population_size: int,
                 mutation_rate: float,
                 elitism_ratio: float,
                 max_iteration: int,
                 seed: int):
        """
        Constructor
        :param problem: Given problem with the graph
        :param selection_method: Selection method *'Tournament'* or *'Roulette Wheel'*
        :param population_size: Number of individuals in the population
        :param mutation_rate: Probability of mutating individuals
        :param elitism_ratio: Ratio of population for elitism
        :param max_iteration: Number of generations
        :param seed: Random seed
        """
        # Store the variables and parameters
        self.problem = problem
        self.graph = self.problem.graph
        self.selection_method = selection_method
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.elitism_ratio = elitism_ratio
        self.max_iterations = max_iteration
        self.rnd = random.Random(seed)

        # Validate the parameters
        assert self.selection_method in ['Tournament', 'Roulette Wheel'], "Invalid selection method."
        assert 0 <= self.elitism_ratio <= 1, f"Invalid elitism ratio {self.elitism_ratio} must be in [0, 1]."
        assert 0 <= self.mutation_rate <= 1, f"Invalid mutation rate {self.mutation_rate} must be in [0, 1]."
        assert self.population_size > 0, f"Invalid population size {self.population_size} must be a positive integer."
        assert self.max_iterations > 0, f"Invalid max. generations {self.max_iteration} must be a positive integer."
    
    def initialize_population(self):
        population = []      
        for _ in range(self.population_size):
            chromosome = self.problem.random_solution
            population.append(chromosome)
        return population

    def fitness(self, chromosome):
        conflicts = 0
        for node, neighbors in self.graph.items():
            for neighbor in neighbors:
                if chromosome[node] == chromosome[neighbor]:
                    conflicts += 1
        score = self.problem.objective(chromosome)
        return score - conflicts

    def tournament_selection(self, population, fitness_values, tournament_size=3):
        selected_fitnessValue_indices = self.rnd.sample(range(len(population)), tournament_size)
        best_index = selected_fitnessValue_indices[0]
        best_value = fitness_values[best_index]

        for index in selected_fitnessValue_indices:
            if fitness_values[index] > best_value:
                best_value = fitness_values[index]
                best_index = index
        return population[best_index]

    def roulette_wheel_selection(self, population, fitness_values):
        if all(fitness == 0 for fitness in fitness_values):
            return self.rnd.choice(population)

        min_fitness = min(fitness_values)
        if min_fitness < 0:
            adjusted_fitness_values = [fitness - min_fitness + 1 for fitness in fitness_values]
        else:
            adjusted_fitness_values = fitness_values

        total_adjusted_fitness = sum(adjusted_fitness_values)
        probabilities = [fitness / total_adjusted_fitness for fitness in adjusted_fitness_values]
        selected_individual = self.rnd.choices(population, weights=probabilities, k=1)[0]
        return selected_individual

    def crossover(self, parent1, parent2):
        crossover_point = self.rnd.randint(1, len(parent1) - 1)
        child1 = {}
        child2 = {}

        for i, key in enumerate(parent1.keys()):
            if i < crossover_point:
                child1[key] = parent1[key]
                child2[key] = parent2[key]
            else:
                child1[key] = parent2[key]
                child2[key] = parent1[key]
        return child1, child2

    def mutate(self, chromosome):
        num_nodes = len(chromosome)
        for i in range(num_nodes):
            if self.rnd.random() < self.mutation_rate:
                chromosome[i] = self.rnd.choice(list(COLORS.keys()))
        return chromosome
    
    def elitism(self, population, fitness_values):
        elite_count = int(self.elitism_ratio * self.population_size)
        elites = []
        for _ in range(elite_count):
            max_fitness = max(fitness_values)
            max_index = fitness_values.index(max_fitness)
        
            elites.append(population[max_index])

            fitness_values.pop(max_index)
            population.pop(max_index)
        return elites
    
    def solve(self) -> Solution:
        population = self.initialize_population()
        best_solution = None
        best_score = float('-inf')  
        
        for generation in range(self.max_iterations):
            fitness_values = [self.fitness(individual) for individual in population]
            for i in range(len(population)):
                if fitness_values[i] > best_score and self.problem.feasibility(population[i]):
                    best_score = fitness_values[i]
                    best_solution = population[i]

            new_population = self.elitism(population, fitness_values)
            while len(new_population) < self.population_size:
                if self.selection_method == 'Tournament':
                    parent1 = self.tournament_selection(population, fitness_values)
                    parent2 = self.tournament_selection(population, fitness_values)
                else:
                    parent1 = self.roulette_wheel_selection(population, fitness_values)
                    parent2 = self.roulette_wheel_selection(population, fitness_values)

                child1, child2 = self.crossover(parent1, parent2)
                new_population.extend([self.mutate(child1), self.mutate(child2)])
            population = new_population
        return best_solution if best_solution else max(population, key=self.problem.objective)