import numpy as np

# 原始鲸鱼优化算法 (WOA)
class WhaleOptimizer:
    def __init__(self, obj_func, bounds, num_whales=10, max_iter=50):
        self.obj_func = obj_func
        self.bounds = np.array(bounds)
        self.num_whales = num_whales
        self.max_iter = max_iter
        self.dim = len(bounds)
        
        # 初始化种群
        self.positions = np.random.rand(num_whales, self.dim)
        for i in range(self.dim):
            self.positions[:, i] = self.positions[:, i] * (bounds[i][1] - bounds[i][0]) + bounds[i][0]
        
        # 正无穷
        self.best_score = float('inf')
        self.best_pos = None
        self.best_scores = []  # 用于记录每次迭代的最佳适应度
        
    def optimize(self):
        for iter in range(self.max_iter):
            a = 2 - iter * (2 / self.max_iter)  # a decreases linearly from 2 to 0
            a2 = -1 + iter * (-1 / self.max_iter)  # a2 linearly decreases from -1 to -2
            
            for i in range(self.num_whales):
                # 校准current_num_heads和current_num_layers
                valid_heads = [2, 5, 10]
                current_num_heads = min(valid_heads, key=lambda x: abs(x - self.positions[i, 0]))
                current_num_layers = int(np.round(self.positions[i, 1]))
                
                # 评估适应度
                fitness = self.obj_func(current_num_heads, current_num_layers)
                
                # 更新最佳解
                if fitness < self.best_score:
                    self.best_score = fitness
                    self.best_pos = self.positions[i].copy()
                
                # WOA算法核心更新逻辑
                r1 = np.random.rand(self.dim)
                r2 = np.random.rand(self.dim)
                
                A = 2 * a * r1 - a
                C = 2 * r2
                
                b = 1  # 定义螺旋形状的参数
                l = np.random.rand() * 2 - 1  # 在[-1, 1]之间的随机数
                p = np.random.rand()
                
                for j in range(self.dim):
                    if p < 0.5:
                        if abs(A[j]) < 1:
                            D = abs(C[j] * self.best_pos[j] - self.positions[i, j])
                            self.positions[i, j] = self.best_pos[j] - A[j] * D
                        else:
                            rand_index = np.random.randint(0, self.num_whales)
                            X_rand = self.positions[rand_index]
                            D = abs(C[j] * X_rand[j] - self.positions[i, j])
                            self.positions[i, j] = X_rand[j] - A[j] * D
                    else:
                        D = abs(self.best_pos[j] - self.positions[i, j])
                        self.positions[i, j] = D * np.exp(b * l) * np.cos(2 * np.pi * l) + self.best_pos[j]
                    
                    # 确保参数在边界内
                    self.positions[i, j] = np.clip(self.positions[i, j], self.bounds[j][0], self.bounds[j][1])
                    
            # 记录每次迭代的最佳适应度
            self.best_scores.append(self.best_score)
            
        return int(np.round(self.best_pos[0])), int(np.round(self.best_pos[1]))

# 改进的TPWOA算法
class TPWhaleOptimizer(WhaleOptimizer):
    def __init__(self, obj_func, bounds, num_whales=10, max_iter=50):
        super().__init__(obj_func, bounds, num_whales, max_iter)
        # Circle混沌映射初始化
        self.circle_initialization()

    def circle_initialization(self):
        a, b = 0.5, 0.2  # Circle映射参数
        for i in range(self.num_whales):
            x = np.random.rand(self.dim)
            for j in range(self.dim):
                x_k = x[j]
                x_k_plus_1 = (x_k + b - (a / (2 * np.pi)) * np.sin(2 * np.pi * x_k)) % 1
                x[j] = x_k_plus_1
            self.positions[i] = x * (self.bounds[:, 1] - self.bounds[:, 0]) + self.bounds[:, 0]

    def optimize(self):
        for iter in range(self.max_iter):
            a = 2 - iter * (2 / self.max_iter)  # a decreases linearly from 2 to 0
            a2 = -1 + iter * (-1 / self.max_iter)  # a2 linearly decreases from -1 to -2
            
            # T-分布小波变异
            if np.random.rand() < 0.5:
                self.positions = self.t_distribution_wavelet_mutation(iter)
            
            for i in range(self.num_whales):
                # 校准current_num_heads和current_num_layers
                valid_heads = [2, 5, 10]
                current_num_heads = min(valid_heads, key=lambda x: abs(x - self.positions[i, 0]))
                current_num_layers = int(np.round(self.positions[i, 1]))
                
                # 评估适应度
                fitness = self.obj_func(current_num_heads, current_num_layers)
                
                # 更新最佳解
                if fitness < self.best_score:
                    self.best_score = fitness
                    self.best_pos = self.positions[i].copy()
                
                # WOA算法核心更新逻辑
                r1 = np.random.rand(self.dim)
                r2 = np.random.rand(self.dim)
                
                A = 2 * a * r1 - a
                C = 2 * r2
                
                b = 1  # 定义螺旋形状的参数
                l = np.random.rand() * 2 - 1  # 在[-1, 1]之间的随机数
                p = np.random.rand()
                
                for j in range(self.dim):
                    if p < 0.5:
                        if abs(A[j]) < 1:
                            D = abs(C[j] * self.best_pos[j] - self.positions[i, j])
                            self.positions[i, j] = self.best_pos[j] - A[j] * D
                        else:
                            rand_index = np.random.randint(0, self.num_whales)
                            X_rand = self.positions[rand_index]
                            D = abs(C[j] * X_rand[j] - self.positions[i, j])
                            self.positions[i, j] = X_rand[j] - A[j] * D
                    else:
                        D = abs(self.best_pos[j] - self.positions[i, j])
                        self.positions[i, j] = D * np.exp(b * l) * np.cos(2 * np.pi * l) + self.best_pos[j]
                    
                    # 确保参数在边界内
                    self.positions[i, j] = np.clip(self.positions[i, j], self.bounds[j][0], self.bounds[j][1])
                    
            # 多项式差分学习
            self.polynomial_differential_learning()
            
            # 记录每次迭代的最佳适应度
            self.best_scores.append(self.best_score)
            
        return int(np.round(self.best_pos[0])), int(np.round(self.best_pos[1]))

    def t_distribution_wavelet_mutation(self, iter):
        g = 10000
        zeta = 5
        beta = np.exp(-np.log(g) * (1 - iter / self.max_iter) ** zeta) + np.log(g)
        gamma = (1 / beta) * np.exp(- (np.random.rand() / beta) ** 2) * np.cos(5 * (np.random.rand() / beta))
        return gamma * self.positions + np.random.rand(*self.positions.shape) * (self.bounds[:, 1] - self.positions)

    def polynomial_differential_learning(self):
        p = np.random.rand() - 0.5
        for i in range(self.num_whales):
            if np.random.rand() < 0.5:
                self.positions[i] = self.best_pos + p * (p * self.best_pos - self.positions[i])
                self.positions[i] = np.clip(self.positions[i], self.bounds[:, 0], self.bounds[:, 1])
