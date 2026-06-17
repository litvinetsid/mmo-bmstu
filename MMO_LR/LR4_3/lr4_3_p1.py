"""
Лабораторная работа №4_3, Часть 1
Многоэкстремальная оптимизация: методы мультистарта
Задание: Функция Шекеля, вариант 1 (a=2, b=3, c=1, α=0, β=5)

Реализованы алгоритмы:
  1. Случайный мультистарт
  2. Метод ближайшего соседа (кластеризация + мультистарт)
  3. Метод конкурирующих точек

Студент: Литвинец Илья Дмитриевич, ИУ5-21М
Преподаватель: Гапанюк Ю.Е.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ─── Параметры задачи (вариант 1) ────────────────────────────
A_COEF = 2       # числитель
B_COEF = 3       # коэффициент квадратного расстояния
C_COEF = 1       # f0 = c (знаменатель в нуле)
ALPHA  = 0.0     # левая граница области
BETA   = 5.0     # правая граница области
N_DIM  = 3       # размерность

# Центры локальных минимумов (фиксированы, seed=42)
np.random.seed(42)
X0 = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 1.0, 2.0],
    [2.0, 4.0, 1.0],
])
BOUNDS = [(ALPHA, BETA)] * N_DIM


# ─── Целевая функция ──────────────────────────────────────────
def shekel(x):
    """
    Функция Шекеля:
    f(x) = -Σᵢ a / (c + b·||x - X0ᵢ||²),  i = 1,2,3
    """
    val = 0.0
    for i in range(3):
        denom = C_COEF + B_COEF * np.sum((x - X0[i])**2)
        val += A_COEF / denom
    return -val


# ══════════════════════════════════════════════════════════════
# МЕТОД 1: Случайный мультистарт
# ══════════════════════════════════════════════════════════════

def random_multistart(K=200, seed=0):
    """
    Случайный мультистарт: K локальных оптимизаций из случайных точек.
    Возвращает: лучшую точку, f*, список всех найденных точек.
    """
    np.random.seed(seed)
    best_x, best_f = None, np.inf
    all_pts = []
    n_calls = 0

    for _ in range(K):
        x0 = np.random.uniform(ALPHA, BETA, N_DIM)
        res = minimize(shekel, x0, method='L-BFGS-B', bounds=BOUNDS,
                       options={'ftol': 1e-14, 'gtol': 1e-12})
        n_calls += res.nfev
        all_pts.append((res.x.copy(), res.fun))
        if res.fun < best_f:
            best_f = res.fun
            best_x = res.x.copy()

    # Уникальные минимумы
    all_pts.sort(key=lambda t: t[1])
    unique = []
    for x, fv in all_pts:
        if not any(np.linalg.norm(x - u[0]) < 0.3 for u in unique):
            unique.append((x, fv))

    return best_x, best_f, n_calls, unique


# ══════════════════════════════════════════════════════════════
# Кластеризация методом ближайшего соседа
# ══════════════════════════════════════════════════════════════

def nearest_neighbor_clustering(points, delta):
    """
    Агломеративная кластеризация методом ближайшего соседа.
    Объединяет точки с расстоянием < delta в один кластер.
    Возвращает список кластеров (каждый — список индексов).
    """
    labels = list(range(len(points)))

    while True:
        min_d, mi, mj = np.inf, -1, -1
        n = len(points)
        for i in range(n):
            for j in range(i + 1, n):
                if labels[i] != labels[j]:
                    d = np.linalg.norm(points[i] - points[j])
                    if d < min_d:
                        min_d, mi, mj = d, i, j
        if min_d > delta or mi < 0:
            break
        old_label = labels[mj]
        new_label = labels[mi]
        labels = [new_label if l == old_label else l for l in labels]

    unique_labels = list(dict.fromkeys(labels))
    clusters = {l: [] for l in unique_labels}
    for i, l in enumerate(labels):
        clusters[l].append(i)
    return list(clusters.values())


# ══════════════════════════════════════════════════════════════
# МЕТОД 2: Метод ближайшего соседа
# ══════════════════════════════════════════════════════════════

def nearest_neighbor_multistart(K=100, delta=0.3, seed=1):
    """
    Ш.1. K случайных точек.
    Ш.2. Локальный поиск из каждой (предварительный).
    Ш.3. Кластеризация методом ближайшего соседа.
    Ш.4. Финальный локальный поиск от лучшего представителя каждого кластера.
    """
    np.random.seed(seed)
    x0_pts = np.random.uniform(ALPHA, BETA, (K, N_DIM))
    z_pts, fz_vals = [], []
    n_calls = 0

    # Предварительный локальный поиск
    for x0 in x0_pts:
        res = minimize(shekel, x0, method='L-BFGS-B', bounds=BOUNDS,
                       options={'ftol': 1e-12, 'gtol': 1e-10})
        n_calls += res.nfev
        z_pts.append(res.x.copy())
        fz_vals.append(res.fun)

    z_arr = np.array(z_pts)
    fz_arr = np.array(fz_vals)

    # Кластеризация
    clusters = nearest_neighbor_clustering(z_arr, delta)

    # Финальный поиск от лучшего представителя каждого кластера
    best_x, best_f = None, np.inf
    cluster_results = []
    for cl in clusters:
        rep_idx = min(cl, key=lambda i: fz_arr[i])
        res = minimize(shekel, z_arr[rep_idx], method='L-BFGS-B', bounds=BOUNDS,
                       options={'ftol': 1e-15, 'gtol': 1e-13})
        n_calls += res.nfev
        cluster_results.append((res.x.copy(), res.fun))
        if res.fun < best_f:
            best_f = res.fun
            best_x = res.x.copy()

    return best_x, best_f, n_calls, len(clusters), cluster_results


# ══════════════════════════════════════════════════════════════
# МЕТОД 3: Метод конкурирующих точек
# ══════════════════════════════════════════════════════════════

def competing_points(N=60, delta=0.3, max_outer=30, seed=2):
    """
    Ш.1. N начальных точек.
    Ш.2. Несколько итераций локального поиска.
    Ш.3. Кластеризация → m кластеров.
    Ш.4. Если m > 1: выбор представителей, переход к Ш.2.
    Ш.5. Если m = 1: финальный точный поиск.
    """
    np.random.seed(seed)
    points = np.random.uniform(ALPHA, BETA, (N, N_DIM))
    n_calls = 0
    outer_iters = 0

    for outer in range(max_outer):
        outer_iters += 1
        z, fz = [], []
        for x0 in points:
            res = minimize(shekel, x0, method='L-BFGS-B', bounds=BOUNDS,
                           options={'ftol': 1e-12, 'maxiter': 20})
            n_calls += res.nfev
            z.append(res.x.copy())
            fz.append(res.fun)
        z = np.array(z)
        fz = np.array(fz)

        clusters = nearest_neighbor_clustering(z, delta)
        m = len(clusters)

        if m == 1:
            # Ш.5: финальный поиск
            rep_idx = min(clusters[0], key=lambda i: fz[i])
            res_fin = minimize(shekel, z[rep_idx], method='L-BFGS-B', bounds=BOUNDS,
                               options={'ftol': 1e-15})
            n_calls += res_fin.nfev
            return res_fin.x, res_fin.fun, n_calls, outer_iters

        # Ш.4: представители кластеров
        new_pts = []
        for cl in clusters:
            rep_idx = min(cl, key=lambda i: fz[i])
            new_pts.append(z[rep_idx])
        points = np.array(new_pts)

    # Если не сошлось — лучшее из последней итерации
    best_idx = np.argmin(fz)
    return z[best_idx], fz[best_idx], n_calls, outer_iters


# ══════════════════════════════════════════════════════════════
# ВИЗУАЛИЗАЦИЯ
# ══════════════════════════════════════════════════════════════

def plot_results(ms_result, nn_result, cp_result):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1) Контурный срез f(x1, x2, x3=2.997)
    x1g = np.linspace(0, 5, 200)
    x2g = np.linspace(0, 5, 200)
    X1, X2 = np.meshgrid(x1g, x2g)
    x3_slice = ms_result[0][2]
    Z = np.array([[shekel(np.array([X1[i, j], X2[i, j], x3_slice]))
                   for j in range(200)] for i in range(200)])

    cs = axes[0].contourf(X1, X2, Z, levels=30, cmap='viridis')
    plt.colorbar(cs, ax=axes[0])
    axes[0].contour(X1, X2, Z, levels=15, colors='white', linewidths=0.3, alpha=0.5)
    for i, x0 in enumerate(X0):
        axes[0].plot(x0[0], x0[1], 'r*', markersize=12, zorder=5)
        axes[0].annotate(f'X0[{i+1}]', (x0[0], x0[1]),
                         xytext=(5, 4), textcoords='offset points',
                         color='white', fontsize=8)
    x_star = ms_result[0]
    axes[0].plot(x_star[0], x_star[1], 'yo', markersize=10, zorder=6,
                 label=f'x* = ({x_star[0]:.3f}, {x_star[1]:.3f})')
    axes[0].set_xlabel('x₁'); axes[0].set_ylabel('x₂')
    axes[0].set_title(f'Функция Шекеля, срез x₃={x3_slice:.3f}')
    axes[0].legend(fontsize=8)

    # 2) Сравнение числа вызовов функции
    methods = ['Случайный\nмультистарт', 'Метод\nближ. соседа', 'Конкурирующие\nточки']
    calls   = [ms_result[2], nn_result[2], cp_result[2]]
    colors  = ['steelblue', 'darkorange', 'green']
    bars = axes[1].bar(range(3), calls, color=colors, alpha=0.85, width=0.5,
                       edgecolor='black', lw=0.7)
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(methods, fontsize=9)
    axes[1].set_ylabel('Число вызовов f(x)')
    axes[1].set_title('Эффективность методов мультистарта')
    for bar, c in zip(bars, calls):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 150, str(c),
                     ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('lr4_3_part1_plot1.png', dpi=150, bbox_inches='tight')
    print("Рисунок 1 сохранён: lr4_3_part1_plot1.png")
    plt.close()

    # 3) 3D + кластеры
    fig, axes2 = plt.subplots(1, 2, figsize=(13, 5))

    ax3d = fig.add_subplot(121, projection='3d')
    x1g2 = np.linspace(0, 5, 60)
    x2g2 = np.linspace(0, 5, 60)
    X1b, X2b = np.meshgrid(x1g2, x2g2)
    Zb = np.array([[shekel(np.array([X1b[i, j], X2b[i, j], x3_slice]))
                    for j in range(60)] for i in range(60)])
    ax3d.plot_surface(X1b, X2b, Zb, cmap='coolwarm', alpha=0.8)
    ax3d.scatter([x_star[0]], [x_star[1]], [ms_result[1]],
                 color='red', s=60, zorder=5)
    ax3d.set_xlabel('x₁'); ax3d.set_ylabel('x₂'); ax3d.set_zlabel('f(x)')
    ax3d.set_title(f'3D поверхность, x₃={x3_slice:.2f}')
    fig.delaxes(axes2[0])
    fig.delaxes(axes2[1])
    plt.tight_layout()
    plt.savefig('lr4_3_part1_plot2.png', dpi=150, bbox_inches='tight')
    print("Рисунок 2 сохранён: lr4_3_part1_plot2.png")
    plt.close()


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 60)
    print("ЛР4_3, Часть 1: Мультистарт, функция Шекеля")
    print(f"Вариант 1: a={A_COEF}, b={B_COEF}, c={C_COEF}, α={ALPHA}, β={BETA}")
    print("=" * 60)

    print("\n[1] Случайный мультистарт (K=200)...")
    ms_x, ms_f, ms_calls, ms_unique = random_multistart(K=200, seed=0)
    print(f"    f* = {ms_f:.8f}, вызовов: {ms_calls}")
    print(f"    x* = {ms_x.round(6)}")
    print(f"    Уникальных минимумов: {len(ms_unique)}")

    print("\n[2] Метод ближайшего соседа (K=100, δ=0.3)...")
    nn_x, nn_f, nn_calls, nn_clusters, nn_cl_res = nearest_neighbor_multistart(K=100, delta=0.3, seed=1)
    print(f"    Кластеров: {nn_clusters}, вызовов: {nn_calls}")
    print(f"    f* = {nn_f:.8f}")
    print(f"    x* = {nn_x.round(6)}")

    print("\n[3] Метод конкурирующих точек (N=60, δ=0.3)...")
    cp_x, cp_f, cp_calls, cp_iters = competing_points(N=60, delta=0.3, max_outer=30, seed=2)
    print(f"    Итераций: {cp_iters}, вызовов: {cp_calls}")
    print(f"    f* = {cp_f:.8f}")
    print(f"    x* = {cp_x.round(6)}")

    print("\n=== ИТОГОВАЯ ТАБЛИЦА ===")
    print(f"{'Метод':<28} {'N':>5} {'δ':>5} {'Вызовов':>9} {'f*':>14}")
    print("-" * 65)
    print(f"{'Случайный мультистарт':<28} {200:>5} {'-':>5} {ms_calls:>9} {ms_f:>14.8f}")
    print(f"{'Метод ближайшего соседа':<28} {100:>5} {0.3:>5} {nn_calls:>9} {nn_f:>14.8f}")
    print(f"{'Конкурирующие точки':<28} {60:>5} {0.3:>5} {cp_calls:>9} {cp_f:>14.8f}")

    print("\n=== ПРОВЕРКА ДОПУСТИМОСТИ ===")
    x_star = ms_x
    for i, xi in enumerate(x_star):
        ok = ALPHA <= xi <= BETA
        print(f"  x{i+1} = {xi:.6f} ∈ [{ALPHA}, {BETA}]: {'✓' if ok else '✗'}")
    print(f"  f(x*) = {shekel(x_star):.8f}")

    print("\n[Построение графиков...]")
    plot_results((ms_x, ms_f, ms_calls), (nn_x, nn_f, nn_calls), (cp_x, cp_f, cp_calls))
    print("Готово.")
