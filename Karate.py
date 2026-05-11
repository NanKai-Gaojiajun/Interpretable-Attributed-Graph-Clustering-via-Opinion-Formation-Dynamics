import numpy as np
import pandas as pd
from itertools import combinations

# ============= 0. 设置随机种子保证结果可复现（可选） =============
np.random.seed(2)

# ============= 1. 参数设定 =============
K = 2  # 聚类簇数
d = 64  # 意见向量维度
rho = 0.5  # 置信界衰减因子
alpha = d  # SE 散度对应的 alpha
epsilon = 1e-3  # 收敛阈值（0.1%）
max_iters_opinion = 1000  # 意见传播最大迭代次数
max_iters_cluster = 1000  # 聚类优化最大迭代次数

# ============= 2. 构建 Karate 网络 =============
edges = [
    [2, 1], [3, 1], [3, 2], [4, 1], [4, 2], [4, 3], [5, 1], [6, 1],
    [7, 1], [7, 5], [7, 6], [8, 1], [8, 2], [8, 3], [8, 4], [9, 1],
    [9, 3], [10, 3], [11, 1], [11, 5], [11, 6], [12, 1], [13, 1],
    [13, 4], [14, 1], [14, 2], [14, 3], [14, 4], [17, 6], [17, 7],
    [18, 1], [18, 2], [20, 1], [20, 2], [22, 1], [22, 2], [26, 24],
    [26, 25], [28, 3], [28, 24], [28, 25], [29, 3], [30, 24], [30, 27],
    [31, 2], [31, 9], [32, 1], [32, 25], [32, 26], [32, 29], [33, 3],
    [33, 9], [33, 15], [33, 16], [33, 19], [33, 21], [33, 23], [33, 24],
    [33, 30], [33, 31], [33, 32], [34, 9], [34, 10], [34, 14], [34, 15],
    [34, 16], [34, 19], [34, 20], [34, 21], [34, 23], [34, 24], [34, 27],
    [34, 28], [34, 29], [34, 30], [34, 31], [34, 32], [34, 33]
]

n = 34  # 节点总数
m = len(edges)  # 边数

# 转换为 0-based 索引
edges_zero = [(u - 1, v - 1) for u, v in edges]

# 构建邻接表（无向，不含自环）
adj = [[] for _ in range(n)]
degrees = np.zeros(n, dtype=int)
for u, v in edges_zero:
    adj[u].append(v)
    adj[v].append(u)
    degrees[u] += 1
    degrees[v] += 1

# ============= 3. 初始化意见向量（兼作属性向量） =============
# 用户要求：初始化为64维随机0-1向量
opinions = np.random.rand(n, d)  # 当前意见 o_i(t)
opinions_prev = np.zeros_like(opinions)  # 上一时刻意见

# 属性向量（固定，用于计算 J_ij）
attributes = opinions.copy()  # 用初始意见作为属性


# ============= 4. 定义 SE 散度及其他辅助函数 =============
def se_distance(x, y):
    """平方欧氏距离"""
    return np.sum((x - y) ** 2)


def compute_J(i, j, attributes):
    """计算属性相似度 J_ij (Eq.1)"""
    diff = attributes[i] - attributes[j]
    return np.exp(-0.5 * np.sum(diff ** 2))


# 预计算所有边的 J_ij（节省时间）
J = {}  # (i,j) -> J_ij
for u, v in edges_zero:
    val = compute_J(u, v, attributes)
    J[(u, v)] = val
    J[(v, u)] = val

# ============= 5. 算法1：意见传播 =============
print("开始意见传播...")
for t in range(1, max_iters_opinion + 1):
    # 存储上一轮意见用于收敛判断
    opinions_prev_prev = opinions_prev.copy()
    opinions_prev = opinions.copy()

    # 当前置信界
    bound = alpha * (rho ** t)

    new_opinions = np.zeros_like(opinions)

    for i in range(n):
        # 确定 N_i(t)：i 自己 + 满足置信界的邻居
        N_i_t = [i]  # 包含自己
        for j in adj[i]:
            if se_distance(opinions[j], opinions[i]) <= bound:
                N_i_t.append(j)

        if len(N_i_t) == 1:  # 只有自己
            new_opinions[i] = opinions[i]
            continue

        # 计算 p_ij
        beta = np.random.rand()  # 当前时刻节点 i 的免疫因子
        sum_J = 0.0
        for j in N_i_t:
            if j != i:
                sum_J += J[(i, j)]

        if sum_J > 0:
            # 为满足 ∑ p = 1，p_ii = beta，其余人分配 (1-beta)
            p_ii = beta
            for j in N_i_t:
                if j == i:
                    new_opinions[i] += p_ii * opinions[i]
                else:
                    p_ij = (1 - beta) * J[(i, j)] / sum_J
                    new_opinions[i] += p_ij * opinions[j]
        else:
            # sum_J = 0，邻居与自己完全相同，均匀分配（但保留自我权重）
            p_ii = beta
            new_opinions[i] += p_ii * opinions[i]
            others = len(N_i_t) - 1
            if others > 0:
                w = (1 - beta) / others
                for j in N_i_t:
                    if j != i:
                        new_opinions[i] += w * opinions[j]

    opinions = new_opinions

    # 检查收敛
    converged = True
    for i in range(n):
        f_prev = se_distance(opinions_prev[i], opinions_prev_prev[i])
        f_curr = se_distance(opinions[i], opinions_prev[i])
        if f_prev > 1e-12:
            rel_change = abs(f_prev - f_curr) / f_prev
            if rel_change > epsilon:
                converged = False
                break
        else:
            if f_curr > 1e-12:
                converged = False
                break
    if converged:
        print(f"意见传播在第 {t} 轮收敛")
        break

opinions_star = opinions.copy()  # 稳定后的意见

# ============= 6. 算法2：意见领袖识别，初始化 K 个中心 =============
print("初始化聚类中心...")
R = np.zeros(n)
for i in range(n):
    for j in adj[i]:
        g_ij = J[(i, j)] * np.exp(-se_distance(opinions_star[i], opinions_star[j]))
        R[i] += g_ij

sigma = np.zeros(n)
for i in range(n):
    ki = degrees[i]
    if ki == 0:
        sigma[i] = 0
    else:
        count = sum(1 for j in adj[i] if R[j] <= R[i])
        sigma[i] = count / ki

# 按 sigma 降序访问节点，选出 K 个中心
order = np.argsort(-sigma)
centroids = []
visited = np.zeros(n, dtype=bool)

for idx in order:
    if not visited[idx]:
        centroids.append(opinions_star[idx].copy())
        visited[idx] = True
        for nb in adj[idx]:
            visited[nb] = True
        if len(centroids) == K:
            break

# 若不足 K 个（理论上不会），补充随机中心
while len(centroids) < K:
    i = np.random.randint(0, n)
    centroids.append(opinions_star[i].copy())

z = np.array(centroids)  # K x d

# ============= 7. 算法3：J^od 优化 =============
print("开始聚类优化...")
# 初始化 U：每个节点分配给最近的 z_k（忽略 τ 约束）
U = np.zeros((K, n))  # U[k,i] = 1 if i in cluster k
for i in range(n):
    dists = [se_distance(opinions_star[i], z[k]) for k in range(K)]
    k_best = np.argmin(dists)
    U[k_best, i] = 1


# 计算 τ_ki = U[k,i] + sum_{j∈N_i} U[k,j]
def compute_tau(U):
    tau = np.zeros((K, n))
    for k in range(K):
        for i in range(n):
            tau[k, i] = U[k, i] + sum(U[k, j] for j in adj[i])
    return tau


# 计算目标函数 J^od
def compute_Jod(U, z):
    total = 0.0
    tau = compute_tau(U)
    for k in range(K):
        for i in range(n):
            if U[k, i] == 1:
                if tau[k, i] == 0:
                    total += 1e12  # 惩罚，但理论上不应出现
                else:
                    total += se_distance(opinions_star[i], z[k])
    return total


J_prev = compute_Jod(U, z)

for iter in range(max_iters_cluster):
    tau = compute_tau(U)

    # 更新 U（每个节点选择使 F = I(tau>0)*dist 最小的簇）
    for i in range(n):
        best_F = 1e12
        best_k = -1
        for k in range(K):
            if tau[k, i] > 0:
                F = se_distance(opinions_star[i], z[k])
            else:
                F = 1e12
            if F < best_F:
                best_F = F
                best_k = k
        # 更新 U
        U[:, i] = 0
        U[best_k, i] = 1

    # 更新 τ
    tau = compute_tau(U)

    # 更新 z
    for k in range(K):
        members = np.where(U[k, :] == 1)[0]
        if len(members) > 0:
            z[k] = np.mean(opinions_star[members], axis=0)
        # 否则保持不变（极少发生）

    J_curr = compute_Jod(U, z)
    if J_prev > 1e-12:
        change_ratio = abs(J_prev - J_curr) / J_prev
    else:
        change_ratio = 0.0
    if change_ratio <= epsilon:
        print(f"聚类优化在第 {iter + 1} 轮收敛")
        break
    J_prev = J_curr

# 最终簇标签（0/1）
labels = np.argmax(U, axis=0)  # 每个节点所属簇编号

# ============= 8. 计算评价指标 =============
#  8a. Modularity
cluster_indices = {}
for i in range(n):
    c = labels[i]
    cluster_indices.setdefault(c, []).append(i)

Modu = 0.0
for k, nodes in cluster_indices.items():
    # L_k_in: 簇内边数
    Lk_in = 0
    for u in nodes:
        for v in adj[u]:
            if v in nodes and u < v:  # 无向边只计一次
                Lk_in += 1
    Dk = sum(degrees[i] for i in nodes)
    Modu += Lk_in / m - (Dk / (2 * m)) ** 2

print(f"Modularity: {Modu:.4f}")

#  8b. Average F1
# 真实标签：用户给出的两组
# 集合A: [1,2,3,4,5,6,7,8,9,11,12,13,14,17,18,20,22] (注意原列表)
truth_group = [6, 18, 22, 12, 20, 7, 11, 17, 1, 2, 9, 3, 4, 5, 8, 13, 14]  # 这些节点为簇0，其余为簇1
true_labels = np.zeros(n, dtype=int)
for node in truth_group:
    true_labels[node - 1] = 0  # 这些为0
# 其他自动为1，未显式初始化的已经是0？需要设置：
for i in range(n):
    if i + 1 not in truth_group:
        true_labels[i] = 1


def f1_score(prec, rec):
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


# 计算簇之间的 F1 并取平均
C = [list(np.where(labels == k)[0]) for k in range(K)]
C_star = [list(np.where(true_labels == k)[0]) for k in range(2)]


def avg_f1(Clist, Cstar_list):
    Kp = len(Clist)
    G = len(Cstar_list)
    term1 = 0.0
    for i, ci in enumerate(Clist):
        ci_set = set(ci)
        best_f1 = 0.0
        for cj_star in Cstar_list:
            cj_set = set(cj_star)
            inter = len(ci_set & cj_set)
            prec = inter / len(ci_set) if len(ci_set) > 0 else 0
            rec = inter / len(cj_set) if len(cj_set) > 0 else 0
            score = f1_score(prec, rec)
            if score > best_f1:
                best_f1 = score
        term1 += best_f1
    term1 /= Kp

    term2 = 0.0
    for j, cj_star in enumerate(Cstar_list):
        cj_set = set(cj_star)
        best_f1 = 0.0
        for ci in Clist:
            ci_set = set(ci)
            inter = len(ci_set & cj_set)
            prec = inter / len(ci_set) if len(ci_set) > 0 else 0
            rec = inter / len(cj_set) if len(cj_set) > 0 else 0
            score = f1_score(prec, rec)
            if score > best_f1:
                best_f1 = score
        term2 += best_f1
    term2 /= G
    return (term1 + term2) / 2


avgf1 = avg_f1(C, C_star)
print(f"Average F1: {avgf1:.4f}")

# ============= 9. 输出结果到 Excel =============
df = pd.DataFrame({
    'NodeID': np.arange(1, n + 1),
    'Cluster': labels
})
df.to_excel('karate_clusters_OFD.xlsx', index=False)
print("聚类结果已保存至 karate_clusters_OFD.xlsx")