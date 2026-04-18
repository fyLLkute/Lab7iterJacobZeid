import numpy as np
import time

# ─────────────────────────────────────────────
# ПУНКТ 1 — Генерація матриці A та вектора B
# ─────────────────────────────────────────────

def generate_diagonally_dominant_matrix(n: int, seed: int = 42) -> np.ndarray:
    """Генерує матрицю A розміру n×n з діагональним переважанням."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(-10.0, 10.0, (n, n))
    # Діагональне переважання: |a_ii| > sum_{j≠i} |a_ij|
    for i in range(n):
        row_sum = np.sum(np.abs(A[i])) - np.abs(A[i, i])
        A[i, i] = row_sum + rng.uniform(1.0, 5.0)   # завжди > суми позадіагональних
    return A

def compute_rhs(A: np.ndarray, x_true: np.ndarray) -> np.ndarray:
    """Обчислює вектор вільних членів b = A @ x_true."""
    return A @ x_true

def save_matrix(A: np.ndarray, filename: str) -> None:
    """Зберігає матрицю в текстовий файл."""
    np.savetxt(filename, A, fmt="%.10f")
    print(f"  Матрицю збережено у '{filename}'")

def save_vector(b: np.ndarray, filename: str) -> None:
    """Зберігає вектор в текстовий файл."""
    np.savetxt(filename, b, fmt="%.10f")
    print(f"  Вектор збережено у '{filename}'")

# ─────────────────────────────────────────────
# ПУНКТ 2 — Допоміжні функції
# ─────────────────────────────────────────────

def read_matrix(filename: str) -> np.ndarray:
    """Зчитує матрицю з текстового файлу."""
    return np.loadtxt(filename)

def read_vector(filename: str) -> np.ndarray:
    """Зчитує вектор з текстового файлу."""
    return np.loadtxt(filename)

def matvec(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Добуток матриці на вектор."""
    return A @ x

def vector_norm(x: np.ndarray) -> float:
    """Нескінченна норма вектора (максимум абсолютних значень)."""
    return float(np.max(np.abs(x)))

def matrix_norm(A: np.ndarray) -> float:
    """Нескінченна норма матриці (максимум суми рядків)."""
    return float(np.max(np.sum(np.abs(A), axis=1)))

# ─────────────────────────────────────────────
# Метод простої ітерації  X^{k+1} = (E - A)X^k + f
# (з параметром τ: X^{k+1} = X^k - τ*(A*X^k - f))
# ─────────────────────────────────────────────

def simple_iteration(A: np.ndarray, b: np.ndarray,
                     x0: np.ndarray, eps: float = 1e-14,
                     max_iter: int = 10_000):

    n = len(b)
    # Оцінка параметра τ через норму матриці
    lam_max = matrix_norm(A)       # груба оцінка згори
    lam_min = lam_max / (n * n)    # груба оцінка знизу (для ДП матриці)
    tau = 2.0 / (lam_min + lam_max)

    x = x0.copy()
    for k in range(1, max_iter + 1):
        r = matvec(A, x) - b               # нев'язка
        x_new = x - tau * r
        if vector_norm(x_new - x) < eps:
            return x_new, k
        x = x_new
    return x, max_iter

# ─────────────────────────────────────────────
# Метод Якобі
# ─────────────────────────────────────────────

def jacobi(A: np.ndarray, b: np.ndarray,
           x0: np.ndarray, eps: float = 1e-14,
           max_iter: int = 10_000):
    """
    Метод Якобі.
    x_i^{k+1} = (b_i - Σ_{j≠i} a_ij * x_j^k) / a_ii
    """
    n = len(b)
    x = x0.copy()
    d = np.diag(A)                  # головна діагональ
    R = A - np.diag(d)              # A без діагоналі

    for k in range(1, max_iter + 1):
        x_new = (b - matvec(R, x)) / d
        if vector_norm(x_new - x) < eps:
            return x_new, k
        x = x_new
    return x, max_iter

# ─────────────────────────────────────────────
# Метод Зейделя (Gauss-Seidel)
# ─────────────────────────────────────────────

def seidel(A: np.ndarray, b: np.ndarray,
           x0: np.ndarray, eps: float = 1e-14,
           max_iter: int = 10_000):
    """
    Метод Гаусса-Зейделя.
    x_i^{k+1} = (b_i - Σ_{j<i} a_ij*x_j^{k+1} - Σ_{j>i} a_ij*x_j^k) / a_ii
    """
    n = len(b)
    x = x0.copy()

    for k in range(1, max_iter + 1):
        x_new = x.copy()
        for i in range(n):
            s = b[i]
            for j in range(n):
                if j != i:
                    s -= A[i, j] * x_new[j]   # x_new вже оновлено для j < i
            x_new[i] = s / A[i, i]
        if vector_norm(x_new - x) < eps:
            return x_new, k
        x = x_new
    return x, max_iter

# ─────────────────────────────────────────────
# MAIN — запуск усіх пунктів
# ─────────────────────────────────────────────

def main():
    n = 100
    eps = 1e-14

    print("=" * 60)
    print("  Лабораторна робота № 8")
    print("  Ітераційні методи розв'язку СЛАР")
    print("=" * 60)

    # ── Пункт 1 ──────────────────────────────
    print("\n[Пункт 1] Генерація матриці A та вектора B")
    A = generate_diagonally_dominant_matrix(n)
    x_true = np.full(n, 2.5)           # x_i = 2.5 для всіх i
    b = compute_rhs(A, x_true)

    save_matrix(A, "matrix_A.txt")
    save_vector(b, "vector_B.txt")

    # Перевірка діагонального переважання
    dominant = all(
        abs(A[i, i]) > sum(abs(A[i, j]) for j in range(n) if j != i)
        for i in range(n)
    )
    print(f"  Діагональне переважання: {'ТАК ✓' if dominant else 'НІ ✗'}")
    print(f"  Норма матриці A (∞): {matrix_norm(A):.6f}")

    # ── Пункт 2 — зчитування ─────────────────
    print("\n[Пункт 2] Зчитування матриці та вектора з файлів")
    A_loaded = read_matrix("matrix_A.txt")
    b_loaded = read_vector("vector_B.txt")
    print(f"  Розмір зчитаної матриці: {A_loaded.shape}")
    print(f"  Розмір зчитаного вектора: {b_loaded.shape}")

    # ── Пункт 3 — початкове наближення ───────

    print("\n[Пункт 3] Початкове наближення x0[i] = 1.0 * (i+1)")
    x0 = np.array([1.0 * (i + 1) for i in range(n)])
    print(f"  x0 = [1.0, 2.0, 3.0, ..., {float(n):.1f}]")

    # ── Пункт 4 — розв'язання ────────────────
    print(f"\n[Пункт 4] Розв'язання СЛАР (n={n}, eps={eps:.0e})")
    print("-" * 60)

    results = {}

    # Проста ітерація
    t0 = time.perf_counter()
    x_si, iters_si = simple_iteration(A_loaded, b_loaded, x0, eps)
    t_si = time.perf_counter() - t0
    err_si = vector_norm(x_si - x_true)
    res_si = vector_norm(matvec(A_loaded, x_si) - b_loaded)
    results["Проста ітерація"] = (iters_si, err_si, res_si, t_si)

    # Якобі
    t0 = time.perf_counter()
    x_jac, iters_jac = jacobi(A_loaded, b_loaded, x0, eps)
    t_jac = time.perf_counter() - t0
    err_jac = vector_norm(x_jac - x_true)
    res_jac = vector_norm(matvec(A_loaded, x_jac) - b_loaded)
    results["Якобі"] = (iters_jac, err_jac, res_jac, t_jac)

    # Зейдель
    t0 = time.perf_counter()
    x_sei, iters_sei = seidel(A_loaded, b_loaded, x0, eps)
    t_sei = time.perf_counter() - t0
    err_sei = vector_norm(x_sei - x_true)
    res_sei = vector_norm(matvec(A_loaded, x_sei) - b_loaded)
    results["Зейдель"] = (iters_sei, err_sei, res_sei, t_sei)

    # Виведення результатів
    print(f"{'Метод':<20} {'Ітерацій':>10} {'||x-x*||∞':>14} {'||Ax-b||∞':>14} {'Час (с)':>10}")
    print("-" * 72)
    for name, (iters, err, res, t) in results.items():
        print(f"{name:<20} {iters:>10d} {err:>14.6e} {res:>14.6e} {t:>10.4f}")

    # Перші 5 компонент розв'язку
    print("\nПерші 5 компонент розв'язку (x_true = 2.5):")
    print(f"  {'i':>4}  {'Проста іт.':>14}  {'Якобі':>14}  {'Зейдель':>14}")
    for i in range(5):
        print(f"  {i+1:>4}  {x_si[i]:>14.10f}  {x_jac[i]:>14.10f}  {x_sei[i]:>14.10f}")

    print("\n" + "=" * 60)
    print("  Усі пункти виконано успішно.")
    print("=" * 60)

if __name__ == "__main__":
    main()