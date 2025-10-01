from GeneticSolver import GeneticSolver
from GraphColoringProblem import *


if __name__ == '__main__':
    # Define parameters
    FILE_PATH = "/Users/mertkorkmaz/Desktop/code_base/dataset3.pkl"
    RANDOM_SEED = 1234

    BEST_SELECTION_METHOD = 'Tournament'
    BEST_POPULATION_SIZE = 100
    BEST_MUTATION_RATE = 0.05
    BEST_ELITISM_RATIO = 0.3
    BEST_MAX_ITERATIONS = 800

    # Define the problem
    graph = GraphColoringProblem.read(FILE_PATH)
    problem = GraphColoringProblem(graph)

    # Solve via Genetic Algorithm
    solver = GeneticSolver(problem,
                           selection_method=BEST_SELECTION_METHOD,
                           population_size=BEST_POPULATION_SIZE,
                           mutation_rate=BEST_MUTATION_RATE,
                           elitism_ratio=BEST_ELITISM_RATIO,
                           max_iteration=BEST_MAX_ITERATIONS,
                           seed=RANDOM_SEED)

    solution = solver.solve()

    # Print details
    print(solution)
    print("Feasibility:", problem.feasibility(solution))
    print("Objective:", problem.objective(solution))
    solver.problem.draw(solution)