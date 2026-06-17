"""
Лабораторная работа №4_3, Часть 2
Многоэкстремальная оптимизация: генетический алгоритм
Задание: Функция f6 (Растригин), n=3, α=0, β=20

Алгоритм по методичке (Ш.1–Ш.6):
  Ш.1 Формирование исходной популяции
  Ш.2 Отбор (селекция — колесо рулетки)
  Ш.3 Кроссинговер (арифметический)
  Ш.4 Мутация (равномерная замена гена)
  Ш.5 Формирование новой популяции (элитизм)
  Ш.6 Проверка условия останова

Студент: Литвинец Илья Дмитриевич, ИУ5-21М
Преподаватель: Гапанюк Ю.Е.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─── Параметры задачи (функция 6) ────────────────────────────
N_DIM   = 3      # размерность
ALPHA   = 0.0    # левая граница
BETA    = 20.0   # правая граница

# ─── Параметры ГА (методичка: Mp∈[30,60], Pc∈[0.3,0.5], Pm∈[0.05,0.2]) ──
MP = 50          # размер популяции
NP = 300         # число поколений
PC = 0.4         # вероятность кроссинговера
PM = 0.1         # вероятность мутации


# ─── Целевая функция ──────────────────────────────────────────
def rastrigin(x):
    """
    Функция Растригина (f6):
    f(x) = Σᵢ [xᵢ² - 10·cos(2π·xᵢ) + 10],  i = 1..n
    Теоретический минимум: x* = (0,...,0), f* = 0
    """
    return float(sum(xi**2 - 10*np.cos(2*np.pi*xi) + 10 for xi in x))


def fitness(x):
    """
    Функция фитнеса (Замечание 1 методички): μ(x) = 1 / (1 + f(x))
    Максимизируем μ(x) ↔ минимизируем f(x).
    """
    return 1.0 / (1.0 + rastrigin(x))


# ══════════════════════════════════════════════════════════════
# ГЕНЕТИЧЕСКИЙ АЛГОРИТМ
# ══════════════════════════════════════════════════════════════

def genetic_algorithm(Mp=MP, Np=NP, Pc=PC, Pm=PM, seed=42):
    """
    Генетический алгоритм по алгоритму из методички.

    Параметры:
        Mp   — размер популяции
        Np   — максимальное число поколений
        Pc   — вероятность кроссинговера
        Pm   — вероятность мутации
        seed — инициализация генератора случайных чисел

    Возвращает:
        best_x       — найденная точка минимума
        best_f       — значение f в best_x
        f_best_hist  — история f(x_best) по поколениям
        f_mean_hist  — история среднего f по популяции
    """
    np.random.seed(seed)

    # ── Ш.1: Формирование исходной популяции ─────────────────
    # Ш.1.1: t=0, Mp особей
    pop = np.random.uniform(ALPHA, BETA, (Mp, N_DIM))

    # Ш.1.3: вычислить фитнес
    fit = np.array([fitness(ind) for ind in pop])

    best_idx = np.argmax(fit)
    best_x   = pop[best_idx].copy()
    best_fit = fit[best_idx]

    f_best_hist = []
    f_mean_hist = []

    for t in range(Np):

        # ── Ш.2: Отбор (колесо рулетки) ──────────────────────
        fit_sum = max(fit.sum(), 1e-10)
        probs   = fit / fit_sum
        cum     = np.cumsum(probs)
        new_pop = np.zeros_like(pop)
        for i in range(Mp):
            r   = np.random.uniform(0, 1)
            idx = np.searchsorted(cum, r)
            new_pop[i] = pop[min(idx, Mp - 1)].copy()
        pop = new_pop.copy()

        # ── Ш.3: Кроссинговер (арифметический) ───────────────
        for i in range(0, Mp - 1, 2):
            if np.random.rand() < Pc:
                c_c  = np.random.rand()            # c ∈ (0,1)
                xi   = pop[i].copy()
                xj   = pop[i + 1].copy()
                # X = c·xi + (1-c)·xj,  Y = (1-c)·xi + c·xj
                pop[i]     = np.clip(c_c * xi + (1 - c_c) * xj, ALPHA, BETA)
                pop[i + 1] = np.clip((1 - c_c) * xi + c_c * xj, ALPHA, BETA)

        # ── Ш.4: Мутация (равномерная замена одного гена) ─────
        for i in range(Mp):
            if np.random.rand() < Pm:
                p          = np.random.randint(0, N_DIM)   # выбор гена
                pop[i, p]  = np.random.uniform(ALPHA, BETA)

        # ── Ш.5: Обновление популяции + элитизм ──────────────
        fit = np.array([fitness(ind) for ind in pop])
        cur_best = np.argmax(fit)
        if fit[cur_best] > best_fit:
            best_fit = fit[cur_best]
            best_x   = pop[cur_best].copy()
        else:
            # Заменяем худшую особь лучшей из истории
            worst_idx       = np.argmin(fit)
            pop[worst_idx]  = best_x.copy()
            fit[worst_idx]  = best_fit

        # История
        f_best_hist.append(rastrigin(best_x))
        f_mean_hist.append(np.mean([rastrigin(ind) for ind in pop]))

    return best_x, rastrigin(best_x), f_best_hist, f_mean_hist


# ══════════════════════════════════════════════════════════════
# ВИЗУАЛИЗАЦИЯ
# ══════════════════════════════════════════════════════════════

def plot_results(all_results, best_run_idx, hist_best_f, hist_mean_f):
    fs = [r[1] for r in all_results]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1) Сходимость всех запусков
    gens = list(range(1, NP + 1))
    for i, (_, _, f_hist, _) in enumerate(all_results):
        color = 'red' if i == best_run_idx else 'lightblue'
        lw    = 2.0   if i == best_run_idx else 0.5
        alpha = 1.0   if i == best_run_idx else 0.4
        label = f'Лучший (запуск {best_run_idx + 1})' if i == best_run_idx else None
        axes[0].plot(gens, f_hist, color=color, lw=lw, alpha=alpha, label=label)

    axes[0].axhline(0, color='green', ls='--', lw=1.5, label='Теор. минимум f=0')
    axes[0].set_yscale('log')
    axes[0].set_ylim(bottom=0.05)
    axes[0].set_xlabel('Поколение')
    axes[0].set_ylabel('f(x_best)  [лог. шкала]')
    axes[0].set_title('Сходимость ГА (15 запусков)')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # 2) Столбцы f* по запускам
    runs   = list(range(1, 16))
    colors = ['red' if i == best_run_idx else 'steelblue' for i in range(15)]
    axes[1].bar(runs, fs, color=colors, alpha=0.85, edgecolor='black', lw=0.5)
    axes[1].axhline(0, color='green', ls='--', lw=1.5, label='Теор. f*=0')
    axes[1].axhline(np.mean(fs), color='orange', ls='--', lw=1.5,
                    label=f'Среднее={np.mean(fs):.3f}')
    axes[1].set_xlabel('Номер запуска')
    axes[1].set_ylabel('f*')
    axes[1].set_title('Результаты ГА по запускам (красный = лучший)')
    axes[1].legend(fontsize=8)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('lr4_3_part2_plot1.png', dpi=150, bbox_inches='tight')
    print("Рисунок 1 сохранён: lr4_3_part2_plot1.png")
    plt.close()

    # 3) Контур функции + f_best vs f_mean для лучшего запуска
    fig, axes2 = plt.subplots(1, 2, figsize=(13, 5))

    x1g = np.linspace(ALPHA, 5, 300)
    x2g = np.linspace(ALPHA, 5, 300)
    X1, X2 = np.meshgrid(x1g, x2g)
    Z = X1**2 + X2**2 - 10*np.cos(2*np.pi*X1) - 10*np.cos(2*np.pi*X2) + 20
    cs = axes2[0].contourf(X1, X2, Z, levels=30, cmap='plasma')
    plt.colorbar(cs, ax=axes2[0])
    best_x = all_results[best_run_idx][0]
    axes2[0].plot(0, 0, 'r*', markersize=14, label='Глоб. минимум (0,0)')
    axes2[0].plot(best_x[0], best_x[1], 'yo', markersize=10,
                  label=f'x* ГА=({best_x[0]:.3f},{best_x[1]:.3f})')
    axes2[0].set_xlabel('x₁'); axes2[0].set_ylabel('x₂')
    axes2[0].set_title('Функция Растригина, срез x₃=0 (область [0,5]²)')
    axes2[0].legend(fontsize=8)

    axes2[1].plot(gens, hist_best_f, 'b-', lw=1.5, label='f(x_best)')
    axes2[1].plot(gens, hist_mean_f, 'orange', lw=1.0, alpha=0.7, label='f(x_mean)')
    axes2[1].axhline(0, color='green', ls='--', lw=1, label='Теор. f=0')
    axes2[1].set_yscale('log'); axes2[1].set_ylim(bottom=0.05)
    axes2[1].set_xlabel('Поколение')
    axes2[1].set_ylabel('f  [лог. шкала]')
    axes2[1].set_title('f_best и f_mean лучшего запуска')
    axes2[1].legend(fontsize=8)
    axes2[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lr4_3_part2_plot2.png', dpi=150, bbox_inches='tight')
    print("Рисунок 2 сохранён: lr4_3_part2_plot2.png")
    plt.close()


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 60)
    print("ЛР4_3, Часть 2: Генетический алгоритм, функция f6")
    print(f"Растригин: n={N_DIM}, α={ALPHA}, β={BETA}")
    print(f"ГА: Mp={MP}, Np={NP}, Pc={PC}, Pm={PM}")
    print("=" * 60)

    N_RUNS = 15
    all_results = []
    for seed in range(N_RUNS):
        bx, bf, fh, fm = genetic_algorithm(seed=seed * 7)
        all_results.append((bx, bf, fh, fm))

    fs = [r[1] for r in all_results]
    best_run_idx = int(np.argmin(fs))
    best_x, best_f, hist_best_f, hist_mean_f = all_results[best_run_idx]

    print(f"\n=== СТАТИСТИКА ({N_RUNS} запусков) ===")
    print(f"  Лучшее f*:  {min(fs):.8f}")
    print(f"  Среднее f*: {np.mean(fs):.8f}")
    print(f"  Худшее f*:  {max(fs):.8f}")
    print(f"  Стд. откл.: {np.std(fs):.8f}")
    print(f"  Успешных (f<1): {sum(1 for f in fs if f < 1)}/{N_RUNS}")

    print(f"\n=== ЛУЧШИЙ РЕЗУЛЬТАТ (запуск {best_run_idx + 1}) ===")
    print(f"  x* = {best_x.round(8)}")
    print(f"  f* = {best_f:.10f}")
    print(f"  Теор. минимум: f=0 при x=(0,0,0)")

    print(f"\n=== ПРОВЕРКА ДОПУСТИМОСТИ ===")
    for i, xi in enumerate(best_x):
        ok = ALPHA <= xi <= BETA
        print(f"  x{i+1} = {xi:.8f} ∈ [{ALPHA}, {BETA}]: {'✓' if ok else '✗'}")

    print(f"\n=== ТАБЛИЦА ВСЕХ ЗАПУСКОВ ===")
    print(f"{'№':>4} {'f*':>12} {'x1*':>10} {'x2*':>10} {'x3*':>10}")
    print("-" * 50)
    for i, (xr, fr, _, _) in enumerate(all_results):
        m = " ←" if i == best_run_idx else ""
        print(f"{i+1:>4} {fr:>12.6f} {xr[0]:>10.6f} {xr[1]:>10.6f} {xr[2]:>10.6f}{m}")

    print(f"\n=== ИСТОРИЯ СХОДИМОСТИ (лучший запуск) ===")
    print(f"{'Поколение':>12} {'f_best':>12} {'f_mean':>12}")
    print("-" * 38)
    for gen in [1, 10, 25, 50, 75, 100, 150, 200, 250, 300]:
        print(f"{gen:>12} {hist_best_f[gen-1]:>12.6f} {hist_mean_f[gen-1]:>12.6f}")

    print("\n[Построение графиков...]")
    plot_results(all_results, best_run_idx, hist_best_f, hist_mean_f)
    print("Готово.")
