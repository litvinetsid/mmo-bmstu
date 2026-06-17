"""
Лабораторная работа № 4_2 (ЛР4_2)
Необходимые и достаточные условия условного экстремума
Задание 1.4

Студент: Литвинец Илья Дмитриевич, ИУ5-21М
Преподаватель: Гапанюк Ю.Е.

Задача:
    f(x) = 3x1^2 + 4x1*x2 + 5x2^2 → min
    g1(x) = 4 - x1 - x2 <= 0   (x1 + x2 >= 4)
    g2(x) = -x1 <= 0            (x1 >= 0)
    g3(x) = -x2 <= 0            (x2 >= 0)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sympy import symbols, diff, hessian, solve, Matrix, Rational, latex


# ──────────────────────────────────────────────────────────────
# 1. АНАЛИТИЧЕСКОЕ РЕШЕНИЕ (ККТ-условия)
# ──────────────────────────────────────────────────────────────

def analytical_solution():
    """Аналитическое решение задачи методом ККТ (функция Лагранжа)."""
    print("=" * 60)
    print("АНАЛИТИЧЕСКОЕ РЕШЕНИЕ")
    print("=" * 60)

    x1, x2 = symbols('x1 x2', real=True)
    l1, l2, l3 = symbols('lambda1 lambda2 lambda3', real=True)

    f = 3*x1**2 + 4*x1*x2 + 5*x2**2
    g1 = 4 - x1 - x2
    g2 = -x1
    g3 = -x2

    # Классическая функция Лагранжа
    L = f + l1*g1 + l2*g2 + l3*g3
    print(f"\nФункция Лагранжа:")
    print(f"  L = f + λ1·g1 + λ2·g2 + λ3·g3")
    print(f"  L = {L}")

    dL1 = diff(L, x1)
    dL2 = diff(L, x2)
    print(f"\nУсловия стационарности:")
    print(f"  ∂L/∂x1 = {dL1} = 0")
    print(f"  ∂L/∂x2 = {dL2} = 0")

    H = hessian(L, [x1, x2])
    print(f"\nМатрица Гессе L:")
    print(f"  H = {H}")
    print(f"  det(H) = {H.det()}  > 0  =>  H положительно определена")

    print("\n" + "─" * 60)
    print("Случай 1: активно только g1 (x1+x2=4), λ2=0, λ3=0")
    sol = solve([dL1.subs([(l2, 0), (l3, 0)]),
                 dL2.subs([(l2, 0), (l3, 0)]),
                 x1 + x2 - 4], [x1, x2, l1])
    x1v, x2v, l1v = sol[x1], sol[x2], sol[l1]
    fval = f.subs([(x1, x1v), (x2, x2v)])
    print(f"  x* = ({x1v}, {x2v}),  λ1 = {l1v},  f(x*) = {fval}")
    print(f"  λ1 = {l1v} >= 0  ✓")
    print(f"  g2(x*) = {-x1v} < 0  (пассивное)  ✓")
    print(f"  g3(x*) = {-x2v} < 0  (пассивное)  ✓")
    print(f"  λ1·g1(x*) = {l1v}·0 = 0  ✓  (дополняющая нежёсткость)")

    # Достаточные условия 2-го порядка
    h = symbols('h')
    dx = Matrix([h, -h])   # касательное пространство: dx1 + dx2 = 0
    d2L = (dx.T * H * dx)[0, 0]
    print(f"\nДостаточные условия 2-го порядка:")
    print(f"  Касательное пространство (dg1=0): dx2 = -dx1")
    print(f"  d²L = dx^T·H·dx = {d2L} > 0  для h ≠ 0  ✓")
    print(f"\n  => x* = ({x1v}, {x2v}) — условный локальный МИНИМУМ")
    print(f"     f(x*) = {fval}")

    print("\n" + "─" * 60)
    print("Случай 2: активны g1 и g2  →  λ3=0, x1=0, x2=4")
    sol2 = solve([dL1.subs(l3, 0),
                  dL2.subs(l3, 0),
                  x1, x1 + x2 - 4], [x1, x2, l1, l2])
    print(f"  λ1={sol2[l1]}, λ2={sol2[l2]}  =>  λ2 < 0  ✗  (не ККТ-точка)")

    print("\n" + "─" * 60)
    print("Случай 3: активны g1 и g3  →  λ2=0, x2=0, x1=4")
    sol3 = solve([dL1.subs(l2, 0),
                  dL2.subs(l2, 0),
                  x2, x1 + x2 - 4], [x1, x2, l1, l3])
    print(f"  λ1={sol3[l1]}, λ3={sol3[l3]}  =>  λ3 < 0  ✗  (не ККТ-точка)")

    return float(x1v), float(x2v), float(fval)


# ──────────────────────────────────────────────────────────────
# 2. ЧИСЛЕННОЕ РЕШЕНИЕ (SLSQP + штрафной метод)
# ──────────────────────────────────────────────────────────────

def f_num(x):
    return 3*x[0]**2 + 4*x[0]*x[1] + 5*x[1]**2

def g1_num(x): return 4 - x[0] - x[1]
def g2_num(x): return -x[0]
def g3_num(x): return -x[1]

constraints = [
    {"type": "ineq", "fun": lambda x: -g1_num(x)},
    {"type": "ineq", "fun": lambda x: -g2_num(x)},
    {"type": "ineq", "fun": lambda x: -g3_num(x)},
]

def solve_slsqp():
    x0 = np.array([0.5, 0.5])
    history = []

    def cb(xk):
        history.append(f_num(xk))

    res = minimize(f_num, x0, method='SLSQP', constraints=constraints,
                   options={'ftol': 1e-12, 'maxiter': 100}, callback=cb)
    return res, history

def solve_penalty():
    x0 = np.array([0.5, 0.5])
    x = x0.copy()
    r = 1.0
    fvals = []
    for k in range(30):
        def pen(xv, r=r):
            p = sum(max(0, g(xv))**2 for g in [g1_num, g2_num, g3_num])
            return f_num(xv) + r/2 * p
        res = minimize(pen, x, method='BFGS', options={'gtol': 1e-9})
        x = res.x
        fvals.append(f_num(x))
        viol = sum(max(0, g(x))**2 for g in [g1_num, g2_num, g3_num])
        if viol < 1e-12:
            break
        r *= 5
    return x, fvals


# ──────────────────────────────────────────────────────────────
# 3. ВИЗУАЛИЗАЦИЯ
# ──────────────────────────────────────────────────────────────

def plot_contour(x_star):
    fig, ax = plt.subplots(figsize=(7, 6))
    x = np.linspace(-0.3, 5, 400)
    y = np.linspace(-0.3, 5, 400)
    X, Y = np.meshgrid(x, y)
    F = 3*X**2 + 4*X*Y + 5*Y**2

    levels = [10, 20, 30, 44, 60, 80, 110]
    cs = ax.contour(X, Y, F, levels=levels, colors='steelblue', linewidths=1.0)
    ax.clabel(cs, fmt='%.0f', fontsize=8, inline=True)

    xfill = np.linspace(0, 5, 400)
    y_lower = np.maximum(0, 4 - xfill)
    ax.fill_between(xfill, y_lower, 5,
                    alpha=0.18, color='green', label='Допустимая область')

    ax.axvline(0, color='gray', linestyle='--', linewidth=1.0, label='$g_2$: $x_1=0$')
    ax.axhline(0, color='orange', linestyle='--', linewidth=1.0, label='$g_3$: $x_2=0$')
    xb = np.linspace(0, 5, 200)
    ax.plot(xb, 4 - xb, 'r-', linewidth=1.5, label='$g_1$: $x_1+x_2=4$')

    ax.plot(*x_star, 'ro', markersize=9, zorder=5,
            label=f'$x^*=({x_star[0]:.0f},{x_star[1]:.0f})$, $f^*=44$')
    ax.annotate(f'$x^*=(3,1)$\n$f^*=44$', xy=x_star, xytext=(3.4, 1.7),
                fontsize=9, color='darkred',
                arrowprops=dict(arrowstyle='->', color='darkred', lw=1.2))

    ax.set_xlim(-0.3, 5)
    ax.set_ylim(-0.3, 5)
    ax.set_xlabel('$x_1$', fontsize=12)
    ax.set_ylabel('$x_2$', fontsize=12)
    ax.set_title('Линии уровня $f(x)$ и допустимая область (задание 1.4)', fontsize=11)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig('lr42_plot.png', dpi=150, bbox_inches='tight')
    print("Рисунок 1 сохранён: lr42_plot.png")
    plt.close()


def plot_convergence(slsqp_hist, penalty_fvals):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(slsqp_hist, 'b-o', markersize=4, linewidth=1.5)
    axes[0].axhline(44.0, color='r', linestyle='--', linewidth=1, label='$f^*=44$')
    axes[0].set_xlabel('Итерация')
    axes[0].set_ylabel('$f(x)$')
    axes[0].set_title('Сходимость SLSQP')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(1, len(penalty_fvals)+1), penalty_fvals,
                 'g-s', markersize=5, linewidth=1.5)
    axes[1].axhline(44.0, color='r', linestyle='--', linewidth=1, label='$f^*=44$')
    axes[1].set_xlabel('Внешняя итерация')
    axes[1].set_ylabel('$f(x)$')
    axes[1].set_title('Сходимость штрафного метода')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lr42_convergence.png', dpi=150, bbox_inches='tight')
    print("Рисунок 2 сохранён: lr42_convergence.png")
    plt.close()


# ──────────────────────────────────────────────────────────────
# 4. MAIN
# ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Аналитика
    x1s, x2s, fs = analytical_solution()

    # Численные методы
    print("\n" + "=" * 60)
    print("ЧИСЛЕННОЕ РЕШЕНИЕ")
    print("=" * 60)

    res_slsqp, hist_slsqp = solve_slsqp()
    print(f"\nSLSQP:")
    print(f"  x* = {res_slsqp.x},  f* = {res_slsqp.fun:.8f},  итераций: {res_slsqp.nit}")
    print(f"  g1(x*) = {g1_num(res_slsqp.x):.2e} <= 0  ✓")
    print(f"  g2(x*) = {g2_num(res_slsqp.x):.4f} <= 0  ✓")
    print(f"  g3(x*) = {g3_num(res_slsqp.x):.4f} <= 0  ✓")

    x_pen, fvals_pen = solve_penalty()
    print(f"\nШтрафной метод:")
    print(f"  x* = {x_pen},  f* = {f_num(x_pen):.8f},  итераций: {len(fvals_pen)}")

    # Графики
    print("\n" + "=" * 60)
    print("ПОСТРОЕНИЕ ГРАФИКОВ")
    print("=" * 60)
    plot_contour((x1s, x2s))
    plot_convergence(hist_slsqp, fvals_pen)

    print("\n" + "=" * 60)
    print(f"ИТОГ: x* = ({x1s}, {x2s}),  f(x*) = {fs}")
    print("=" * 60)
