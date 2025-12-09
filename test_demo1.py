import numpy as np
import matplotlib.pyplot as plt

# Sphere 函数
def sphere_function(x):
    return np.sum(x ** 2)

# Schwefel's 1.2 函数
def schwefel_1_2_function(x):
    result = np.sum(np.cumsum(x, axis=0) ** 2, axis=0)
    return np.log(result)

# Circle 映射函数
def circle_map(theta_0, a, b, num_iterations):
    theta = np.zeros(num_iterations)
    theta[0] = theta_0
    for n in range(1, num_iterations):
        theta[n] = (theta[n-1] + b - (a / (2 * np.pi)) * np.sin(2 * np.pi * theta[n-1])) % 1
    return theta

# 鲸鱼优化算法
class WhaleOptimizationAlgorithm:
    def __init__(self, objective_function, dim, population_size=30, max_iter=300, a=2, a_decrease=1, lb=-100, ub=100, use_circle=False):
        self.objective_function = objective_function
        self.dim = dim
        self.population_size = population_size
        self.max_iter = max_iter
        self.a = a
        self.a_decrease = a_decrease
        self.population = None
        self.fitness = None
        self.best_position = None
        self.best_fitness = float('inf')
        self.lb = lb
        self.ub = ub
        self.use_circle = use_circle

    # 初始化鲸鱼种群
    def initialize_population(self, lower_bound=-100, upper_bound=100):
        if self.use_circle:
            theta_0 = np.random.rand()
            a = 0.5
            b = 2.2
            theta = circle_map(theta_0, b, a, self.population_size * self.dim)
            theta = theta[:self.population_size * self.dim].reshape(self.population_size, self.dim)
            self.population = lower_bound + theta * (upper_bound - lower_bound)
        else:
            self.population = np.random.uniform(lower_bound, upper_bound, (self.population_size, self.dim))
        
        self.fitness = np.apply_along_axis(self.objective_function, 1, self.population)
        best_idx = np.argmin(self.fitness)
        self.best_position = self.population[best_idx].copy()
        self.best_fitness = self.fitness[best_idx]

    # 更新鲸鱼位置
    def update_positions(self):
        a = self.a * (1 - self.a_decrease * (self.max_iter / self.max_iter))
        for i in range(self.population_size):
            r1 = np.random.rand()
            r2 = np.random.rand()
            A = 2 * a * r1 - a
            C = 2 * r2
            p = np.random.rand()

            if p < 0.5:
                if np.abs(A) < 1:
                    D = np.abs(C * self.best_position - self.population[i])
                    self.population[i] = self.best_position - A * D
                else:
                    random_whale_idx = np.random.randint(0, self.population_size)
                    random_whale = self.population[random_whale_idx]
                    D = np.abs(C * random_whale - self.population[i])
                    self.population[i] = random_whale - A * D
            else:
                distance = np.abs(self.best_position - self.population[i])
                b = 1
                l = np.random.uniform(-1, 1)
                self.population[i] = distance * np.exp(b * l) * np.cos(2 * np.pi * l) + self.best_position

            self.population[i] = np.clip(self.population[i], -100, 100)

        self.fitness = np.apply_along_axis(self.objective_function, 1, self.population)
        current_best_idx = np.argmin(self.fitness)
        if self.fitness[current_best_idx] < self.best_fitness:
            self.best_position = self.population[current_best_idx].copy()
            self.best_fitness = self.fitness[current_best_idx]

    # 运行 WOA
    def run(self):
        self.initialize_population()
        best_fitness_history = [self.best_fitness]
        for t in range(self.max_iter):
            self.update_positions()
            best_fitness_history.append(self.best_fitness)
        return best_fitness_history

# 主程序
if __name__ == "__main__":
    dim = 30
    population_size = 30
    max_iter = 50

    # 不使用 Circle 混沌初始化
    print("Running WOA without Circle Initialization...")
    woa_without_circle = WhaleOptimizationAlgorithm(
        objective_function=schwefel_1_2_function,
        dim=dim,
        population_size=population_size,
        max_iter=max_iter,
        use_circle=False
    )
    best_fitness_history_without = woa_without_circle.run()

    # 使用 Circle 混沌初始化
    print("Running WOA with Circle Initialization...")
    woa_with_circle = WhaleOptimizationAlgorithm(
        objective_function=schwefel_1_2_function,
        dim=dim,
        population_size=population_size,
        max_iter=max_iter,
        use_circle=True
    )
    best_fitness_history_with = woa_with_circle.run()

    # 绘制收敛曲线对比
    plt.figure(figsize=(10, 6))
    plt.plot(best_fitness_history_without, label="Without Circle Initialization")
    plt.plot(best_fitness_history_with, label="With Circle Initialization")
    plt.title("Convergence Comparison of WOA with and without Circle Initialization")
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness")
    plt.legend()
    plt.grid(True)
    plt.show()

    # 输出结果
    print("\nResults without Circle Initialization:")
    print(f"Best Position: {woa_without_circle.best_position}")
    print(f"Best Fitness: {woa_without_circle.best_fitness}")

    print("\nResults with Circle Initialization:")
    print(f"Best Position: {woa_with_circle.best_position}")
    print(f"Best Fitness: {woa_with_circle.best_fitness}")