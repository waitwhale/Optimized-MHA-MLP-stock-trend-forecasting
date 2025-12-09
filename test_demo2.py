import numpy as np
import matplotlib.pyplot as plt

# 定义单峰测试函数
def sphere(x):
    return np.sum(x**2)

def schwefel_2_22(x):
    return np.sum(np.abs(x)) + np.prod(np.abs(x))

def schwefel_1_2(x):
    result = 0
    for i in range(len(x)):
        result += np.sum(x[:i+1])**2
    return result

def schwefel_2_21(x):
    return np.max(np.abs(x))

def rosenbrock(x):
    result = 0
    for i in range(len(x)-1):
        result += 100*(x[i+1] - x[i]**2)**2 + (x[i] - 1)**2
    return result

def step(x):
    return np.sum(np.round(np.abs(x)))

def quartic(x):
    return np.sum((i+1)*x[i]**4 for i in range(len(x))) + np.random.random()

# 原始鲸鱼优化算法 (WOA)
class WhaleOptimizer:
    def __init__(self, obj_func, dim, population_size, max_iter, lb, ub):
        self.obj_func = obj_func
        self.dim = dim
        self.population_size = population_size
        self.max_iter = max_iter
        self.lb = lb
        self.ub = ub
        self.population = np.random.uniform(self.lb, self.ub, (self.population_size, self.dim))
        self.fitness = np.array([self.obj_func(ind) for ind in self.population])
        self.best_individual = self.population[np.argmin(self.fitness)]
        self.best_fitness = np.min(self.fitness)
        self.convergence_curve = []

    def update_position(self):
        a = 2 - 2 * self.iter / self.max_iter  # 线性递减因子
        A = 2 * a * np.random.rand() - a
        C = 2 * np.random.rand()
        p = np.random.rand()

        if p < 0.5:
            # 缩小包围圈
            D = np.abs(C * self.best_individual - self.population)
            new_population = self.best_individual - A * D
        else:
            # 螺旋更新
            D = np.abs(self.best_individual - self.population)
            l = np.random.uniform(-1, 1)
            new_population = D * np.exp(1) * np.cos(2 * np.pi * l) + self.best_individual

        # 边界检查
        new_population = np.clip(new_population, self.lb, self.ub)
        return new_population

    def run(self):
        self.convergence_curve = []
        for self.iter in range(self.max_iter):
            # 更新位置
            new_population = self.update_position()
            # 计算新种群的适应度
            new_fitness = np.array([self.obj_func(ind) for ind in new_population])
            # 更新种群
            self.population = new_population
            self.fitness = new_fitness
            # 更新最优解
            current_best_idx = np.argmin(self.fitness)
            if self.fitness[current_best_idx] < self.best_fitness:
                self.best_individual = self.population[current_best_idx]
                self.best_fitness = self.fitness[current_best_idx]
            # 记录收敛曲线
            self.convergence_curve.append(self.best_fitness)
        return self.best_individual, self.best_fitness, self.convergence_curve

# 改进的TPWOA算法
class TPWhaleOptimizer(WhaleOptimizer):
    def __init__(self, obj_func, dim, population_size, max_iter, lb, ub):
        super().__init__(obj_func, dim, population_size, max_iter, lb, ub)
        # Circle混沌映射初始化
        self.circle_initialization()

    def circle_initialization(self):
        a, b = 0.5, 0.2  # Circle映射参数
        x = np.random.rand(self.population_size, self.dim)
        for _ in range(100):  # 混沌迭代次数
            x = (x + b - (a / (2 * np.pi)) * np.sin(2 * np.pi * x)) % 1
        self.population = self.lb + x * (self.ub - self.lb)

    def t_distribution_wavelet_mutation(self, individual, iter):
        g = 10000
        zeta = 5
        beta = np.exp(-np.log(g) * (1 - iter / self.max_iter) ** zeta) + np.log(g)
        phi = np.random.uniform(-2.5 * beta, 2.5 * beta)
        gamma = (1 / beta) * np.exp(-(phi / beta)**2) * np.cos(5 * (phi / beta))
        mutated = gamma * individual + np.random.rand() * (self.ub + self.lb - individual * iter)
        return np.clip(mutated, self.lb, self.ub)

    def polynomial_differential_learning(self, individual):
        p = np.random.rand() - 0.5
        new_individual = self.best_individual + p * (p * self.best_individual - individual)
        return np.clip(new_individual, self.lb, self.ub)

    def update_position(self):
        a = 2 - 2 * self.iter / self.max_iter  # 线性递减因子
        A = 2 * a * np.random.rand() - a
        C = 2 * np.random.rand()
        p = np.random.rand()

        # T-分布小波变异
        if np.random.rand() < 0.5:
            self.population = np.array([self.t_distribution_wavelet_mutation(ind, self.iter) for ind in self.population])

        if p < 0.5:
            # 缩小包围圈
            D = np.abs(C * self.best_individual - self.population)
            new_population = self.best_individual - A * D
        else:
            # 螺旋更新
            D = np.abs(self.best_individual - self.population)
            l = np.random.uniform(-1, 1)
            new_population = D * np.exp(1) * np.cos(2 * np.pi * l) + self.best_individual

        # 多项式差分学习
        new_population = np.array([self.polynomial_differential_learning(ind) for ind in new_population])

        # 边界检查
        new_population = np.clip(new_population, self.lb, self.ub)
        return new_population

# 测试函数
functions = {
    'Sphere': sphere,
    'Schwefel_2_22': schwefel_2_22,
    'Schwefel_1_2': schwefel_1_2,
    'Schwefel_2_21': schwefel_2_21,
    'Rosenbrock': rosenbrock,
    # 'Step': step,
    'Quartic': quartic
}

# 参数设置
dim = 30
population_size = 30
max_iter = 300
lb = -100
ub = 100

# 创建一个包含多个子图的图形
fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(12, 8))
axes = axes.flatten()

# 运行对比
for i, (func_name, func) in enumerate(functions.items()):
    print(f"Testing function: {func_name}")
    
    # 运行原始WOA
    woa = WhaleOptimizer(func, dim, population_size, max_iter, lb, ub)
    _, _, woa_curve = woa.run()
    
    # 运行改进TPWOA
    tpwoa = TPWhaleOptimizer(func, dim, population_size, max_iter, lb, ub)
    _, _, tpwoa_curve = tpwoa.run()
    
    # 绘制收敛曲线
    ax = axes[i]
    ax.plot(woa_curve, label='WOA', linewidth=2)
    ax.plot(tpwoa_curve, label='TPWOA', linewidth=2, linestyle='--')
    ax.set_yscale('log')
    ax.set_title(f'{func_name}')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best Fitness')
    ax.legend()
    # ax.grid(True)

# 调整子图间距
plt.tight_layout()
plt.show()