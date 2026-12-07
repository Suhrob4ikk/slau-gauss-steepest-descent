// slau.cpp — реализация численных методов и вспомогательных функций.

#include "slau.h"

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <utility>

// =====================================================================
//                    Формирование исходных данных
// =====================================================================

int read_int_token(FILE *f, int *value)
{
    char word[64];
    if (fscanf(f, "%63s", word) != 1) return READ_END;
    char *end;
    errno = 0;
    long v = strtol(word, &end, 10);
    if (end == word || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX)
        return READ_BAD_NUMBER;                     // не всё слово — целое число
    *value = (int)v;
    return READ_OK;
}

int read_double_token(FILE *f, double *value)
{
    char word[64];
    if (fscanf(f, "%63s", word) != 1) return READ_END;
    char *end;
    double v = strtod(word, &end);
    if (end == word || *end != '\0' || !std::isfinite(v))
        return READ_BAD_NUMBER;                     // не число, nan или бесконечность
    *value = v;
    return READ_OK;
}

int fill_keyboard(double *a, double *b, int n)
{
    printf("Enter matrix A (%d x %d), row by row:\n", n, n);
    for (int i = 0; i < n * n; i++)
        if (read_double_token(stdin, &a[i]) != READ_OK) return READ_BAD_NUMBER;

    printf("Enter vector b (%d numbers):\n", n);
    for (int i = 0; i < n; i++)
        if (read_double_token(stdin, &b[i]) != READ_OK) return READ_BAD_NUMBER;

    return READ_OK;
}

int read_size_from_file(FILE *f, int *n)
{
    if (read_int_token(f, n) != READ_OK) return READ_BAD_NUMBER;
    if (*n < 1 || *n > MAX_N) return READ_BAD_SIZE;
    return READ_OK;
}

int fill_file(FILE *f, double *a, double *b, int n)
{
    // каждая строка файла: a_i0 a_i1 ... a_i,n-1 b_i
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            if (read_double_token(f, &a[i * n + j]) != READ_OK) return READ_BAD_NUMBER;
        if (read_double_token(f, &b[i]) != READ_OK) return READ_BAD_NUMBER;
    }
    char extra[2];
    if (fscanf(f, "%1s", extra) == 1) return READ_EXTRA_DATA;   // после данных — только пробелы
    return READ_OK;
}

void set_alternating_solution(double *x_exact, int n)
{
    for (int i = 0; i < n; i++)
        x_exact[i] = (i % 2 == 0) ? 1.0 : -1.0;     // (-1)^i
}

// случайное число из [lo, hi]
static double random_in(double lo, double hi)
{
    return lo + (hi - lo) * (double)rand() / RAND_MAX;
}

void fill_random(double *a, double *b, double *x_exact, int n)
{
    for (int i = 0; i < n * n; i++)
        a[i] = random_in(-10.0, 10.0);

    set_alternating_solution(x_exact, n);
    mat_vec(a, x_exact, b, n);                      // b = A x_exact
}

void fill_formula(double *a, double *b, double *x_exact, int n)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            a[i * n + j] = 1.0 / (1.0 + i + j);

    set_alternating_solution(x_exact, n);
    mat_vec(a, x_exact, b, n);                      // b_i = sum_j a_ij (-1)^j
}

void fill_random_spd(double *a, double *b, double *x_exact, int n)
{
    // 1) симметричная часть: a_ij = a_ji — случайные числа из [-1, 1]
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            double v = random_in(-1.0, 1.0);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    // 2) диагональ: a_ii = sum_{j != i} |a_ij| + 1  — строгое диагональное
    //    преобладание и a_ii > 0. По теореме Гершгорина все собственные
    //    числа лежат в кругах |lambda - a_ii| <= sum_{j!=i}|a_ij|, т.е. lambda >= 1 > 0.
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++)
            if (j != i) s += fabs(a[i * n + j]);
        a[i * n + i] = s + 1.0;
    }

    set_alternating_solution(x_exact, n);
    mat_vec(a, x_exact, b, n);
}

// =====================================================================
//                               Вывод
// =====================================================================

static void print_row(const double *a, const double *b, int n, int i, int show)
{
    if (show >= n) {
        for (int j = 0; j < n; j++) printf("%9.2f", a[i * n + j]);
    } else {
        for (int j = 0; j < show; j++) printf("%9.2f", a[i * n + j]);
        printf("      ...%9.2f", a[i * n + n - 1]);
    }
    if (b) printf("  |%9.2f", b[i]);
    printf("\n");
}

static void print_matrix_impl(const double *a, const double *b, int n, int show)
{
    if (show < 1) show = 1;
    int cols = (show >= n) ? n : show + 2;          // сколько колонок на экране

    printf("%*s", cols * 9 / 2 + 1, "A");
    if (b) printf("%*s", cols * 9 / 2 + 6, "b");
    printf("\n");

    if (show >= n) {
        for (int i = 0; i < n; i++) print_row(a, b, n, i, show);
        return;
    }
    for (int i = 0; i < show; i++) print_row(a, b, n, i, show);
    for (int j = 0; j < cols; j++) printf("    .....");
    if (b) printf("  |    .....");
    printf("\n");
    print_row(a, b, n, n - 1, show);
}

void print_system(const double *a, const double *b, int n, int show)
{
    print_matrix_impl(a, b, n, show);
}

void print_matrix(const double *a, int n, int show)
{
    print_matrix_impl(a, nullptr, n, show);
}

void print_vector(const char *name, const double *v, int n, int show)
{
    printf("%s:\n", name);
    if (show >= n) {
        for (int i = 0; i < n; i++) printf("  [%4d] % .7e\n", i, v[i]);
        return;
    }
    for (int i = 0; i < show; i++) printf("  [%4d] % .7e\n", i, v[i]);
    printf("  ...\n");
    printf("  [%4d] % .7e\n", n - 1, v[n - 1]);
}

// =====================================================================
//                        Линейная алгебра
// =====================================================================

void copy_array(const double *from, double *to, int count)
{
    for (int i = 0; i < count; i++) to[i] = from[i];
}

void mat_vec(const double *a, const double *x, double *y, int n)
{
    for (int i = 0; i < n; i++) {
        const double *ai = a + i * n;               // начало i-й строки
        double s = 0.0;
        for (int j = 0; j < n; j++) s += ai[j] * x[j];
        y[i] = s;
    }
}

double dot(const double *u, const double *v, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += u[i] * v[i];
    return s;
}

double max_abs_element(const double *a, int n)
{
    double m = 0.0;
    for (int i = 0; i < n * n; i++)
        if (fabs(a[i]) > m) m = fabs(a[i]);
    return m;
}

// =====================================================================
//                           Метод Гаусса
// =====================================================================

void swap_rows(double *a, double *b, int n, int r1, int r2)
{
    if (r1 == r2) return;
    for (int j = 0; j < n; j++)
        std::swap(a[r1 * n + j], a[r2 * n + j]);
    std::swap(b[r1], b[r2]);                        // b переставляем вместе со строкой
}

void swap_columns(double *a, int n, int c1, int c2)
{
    if (c1 == c2) return;
    for (int i = 0; i < n; i++)
        std::swap(a[i * n + c1], a[i * n + c2]);
}

void eliminate_step(double *a, double *b, int n, int k)
{
    const double *ak = a + k * n;                   // ведущая строка k
    for (int i = k + 1; i < n; i++) {
        double *ai = a + i * n;
        double m = ai[k] / ak[k];                   // множитель a_ik / a_kk
        ai[k] = 0.0;
        for (int j = k + 1; j < n; j++)
            ai[j] -= m * ak[j];                     // a_ij -= (a_ik / a_kk) * a_kj
        b[i] -= m * b[k];                           // то же для правой части
    }
}

void back_substitution(const double *a, const double *b, double *x, int n)
{
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < n; j++)
            s -= a[i * n + j] * x[j];
        x[i] = s / a[i * n + i];                    // x_i = (b_i - sum a_ij x_j) / a_ii
    }
}

// Порог «главный элемент равен нулю»: относительно самого большого
// элемента исходной матрицы (абсолютный порог не работает, если все
// элементы матрицы очень маленькие или очень большие).
static double pivot_tolerance(const double *a, int n)
{
    return PIVOT_EPS * max_abs_element(a, n);
}

// Проверка главного элемента: 0 — делить нельзя, метод останавливается;
// |pivot| <= tol — считаем дальше, но запоминаем предупреждение.
static int check_pivot(double pivot, double tol, bool *small)
{
    if (pivot == 0.0) return SLAU_ZERO_PIVOT;
    if (fabs(pivot) <= tol) *small = true;
    return SLAU_OK;
}

// ---------- 5.1. Без выбора главного элемента ----------
int gauss_no_pivot(double *a, double *b, double *x, int n)
{
    double tol = pivot_tolerance(a, n);
    bool small = false;
    for (int k = 0; k < n; k++) {
        if (check_pivot(a[k * n + k], tol, &small) != SLAU_OK) return SLAU_ZERO_PIVOT;
        eliminate_step(a, b, n, k);
    }
    back_substitution(a, b, x, n);
    return small ? SLAU_SMALL_PIVOT : SLAU_OK;
}

// ---------- 5.2. Выбор главного элемента по столбцу ----------
// Ищем max |a_ik| по i = k..n-1 и меняем строки p и k (и b_p, b_k).
// Порядок неизвестных не меняется.
int gauss_column_pivot(double *a, double *b, double *x, int n)
{
    double tol = pivot_tolerance(a, n);
    bool small = false;
    for (int k = 0; k < n; k++) {
        int p = k;
        for (int i = k + 1; i < n; i++)
            if (fabs(a[i * n + k]) > fabs(a[p * n + k])) p = i;

        if (check_pivot(a[p * n + k], tol, &small) != SLAU_OK) return SLAU_ZERO_PIVOT;
        swap_rows(a, b, n, p, k);
        eliminate_step(a, b, n, k);
    }
    back_substitution(a, b, x, n);
    return small ? SLAU_SMALL_PIVOT : SLAU_OK;
}

// ---------- 5.3. Выбор главного элемента по строке ----------
// Ищем max |a_kj| по j = k..n-1 и меняем столбцы q и k.
// Перестановка столбцов = перестановка неизвестных, поэтому запоминаем
// perm[j] — номер исходной неизвестной, которая сейчас стоит в столбце j.
int gauss_row_pivot(double *a, double *b, double *x, int n)
{
    double tol = pivot_tolerance(a, n);
    bool small = false;
    std::unique_ptr<int[]> perm(new int[n]);
    std::unique_ptr<double[]> y(new double[n]);
    for (int j = 0; j < n; j++) perm[j] = j;

    for (int k = 0; k < n; k++) {
        int q = k;
        for (int j = k + 1; j < n; j++)
            if (fabs(a[k * n + j]) > fabs(a[k * n + q])) q = j;

        if (check_pivot(a[k * n + q], tol, &small) != SLAU_OK) return SLAU_ZERO_PIVOT;
        swap_columns(a, n, q, k);
        std::swap(perm[q], perm[k]);
        eliminate_step(a, b, n, k);
    }
    back_substitution(a, b, y.get(), n);            // y — неизвестные в новом порядке
    for (int k = 0; k < n; k++) x[perm[k]] = y[k];  // восстанавливаем исходный порядок
    return small ? SLAU_SMALL_PIVOT : SLAU_OK;
}

// ---------- 5.4. Выбор главного элемента по всей оставшейся матрице ----------
// Ищем max |a_ij| по i, j = k..n-1, меняем строки p, k (и b) И столбцы q, k.
int gauss_full_pivot(double *a, double *b, double *x, int n)
{
    double tol = pivot_tolerance(a, n);
    bool small = false;
    std::unique_ptr<int[]> perm(new int[n]);
    std::unique_ptr<double[]> y(new double[n]);
    for (int j = 0; j < n; j++) perm[j] = j;

    for (int k = 0; k < n; k++) {
        int p = k, q = k;
        double best = fabs(a[k * n + k]);
        for (int i = k; i < n; i++) {
            const double *ai = a + i * n;
            for (int j = k; j < n; j++)
                if (fabs(ai[j]) > best) { best = fabs(ai[j]); p = i; q = j; }
        }

        if (check_pivot(best, tol, &small) != SLAU_OK) return SLAU_ZERO_PIVOT;
        swap_rows(a, b, n, p, k);
        swap_columns(a, n, q, k);
        std::swap(perm[q], perm[k]);
        eliminate_step(a, b, n, k);
    }
    back_substitution(a, b, y.get(), n);
    for (int k = 0; k < n; k++) x[perm[k]] = y[k];
    return small ? SLAU_SMALL_PIVOT : SLAU_OK;
}

// ---------- 5.4'. То же, через массивы индексов ----------
// Данные в памяти не двигаются. Логический элемент (i, j) — это
// a[row[i] * n + col[j]]: «перестановка строк/столбцов» = обмен двух чисел
// в row[] или col[] за O(1) вместо обмена n чисел. Цена — косвенный доступ
// к элементам при исключении. col[k] сразу равен номеру исходной неизвестной.
int gauss_full_pivot_index(double *a, double *b, double *x, int n)
{
    double tol = pivot_tolerance(a, n);
    bool small = false;
    std::unique_ptr<int[]> row(new int[n]);
    std::unique_ptr<int[]> col(new int[n]);
    std::unique_ptr<double[]> y(new double[n]);
    for (int i = 0; i < n; i++) { row[i] = i; col[i] = i; }

    for (int k = 0; k < n; k++) {
        // поиск максимума в оставшейся подматрице: строки row[k..], столбцы col[k..]
        int p = k, q = k;
        double best = fabs(a[row[k] * n + col[k]]);
        for (int i = k; i < n; i++) {
            const double *ai = a + row[i] * n;
            for (int j = k; j < n; j++)
                if (fabs(ai[col[j]]) > best) { best = fabs(ai[col[j]]); p = i; q = j; }
        }

        if (check_pivot(best, tol, &small) != SLAU_OK) return SLAU_ZERO_PIVOT;
        std::swap(row[p], row[k]);                  // «переставили строки»
        std::swap(col[q], col[k]);                  // «переставили столбцы»

        const double *ak = a + row[k] * n;
        double pivot = ak[col[k]];
        for (int i = k + 1; i < n; i++) {
            double *ai = a + row[i] * n;
            double m = ai[col[k]] / pivot;
            ai[col[k]] = 0.0;
            for (int j = k + 1; j < n; j++)
                ai[col[j]] -= m * ak[col[j]];
            b[row[i]] -= m * b[row[k]];
        }
    }

    // обратный ход в логических индексах
    for (int i = n - 1; i >= 0; i--) {
        const double *ai = a + row[i] * n;
        double s = b[row[i]];
        for (int j = i + 1; j < n; j++)
            s -= ai[col[j]] * y[j];
        y[i] = s / ai[col[i]];
    }
    for (int k = 0; k < n; k++) x[col[k]] = y[k];
    return small ? SLAU_SMALL_PIVOT : SLAU_OK;
}

// =====================================================================
//                     Точность решения (метрики)
// =====================================================================

void residual(const double *a, const double *x, const double *b, double *r, int n)
{
    mat_vec(a, x, r, n);
    for (int i = 0; i < n; i++) r[i] -= b[i];       // r = A x - b
}

double norm_euclid(const double *v, int n)
{
    return sqrt(dot(v, v, n));
}

double norm_manhattan(const double *v, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += fabs(v[i]);
    return s;
}

double norm_chebyshev(const double *v, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; i++)
        if (fabs(v[i]) > m) m = fabs(v[i]);
    return m;
}

double mean_abs_error(const double *r, int n)
{
    return norm_manhattan(r, n) / n;
}

void error_vector(const double *x_exact, const double *x, double *e, int n)
{
    for (int i = 0; i < n; i++) e[i] = x_exact[i] - x[i];
}

// =====================================================================
//              Метод наискорейшего градиентного спуска
// =====================================================================

bool is_symmetric(const double *a, int n)
{
    double tol = SYMMETRY_EPS * max_abs_element(a, n);
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (fabs(a[i * n + j] - a[j * n + i]) > tol) return false;
    return true;
}

int steepest_descent(const double *a, const double *b, double *x, int n,
                     double eps, int max_iter, int *iterations, double *history)
{
    *iterations = 0;

    // проверка применимости: нужна A = A^T > 0
    if (!is_symmetric(a, n)) return SLAU_NOT_SYMMETRIC;
    for (int i = 0; i < n; i++)
        if (a[i * n + i] <= 0.0) return SLAU_NOT_POSITIVE;   // a_ii = (A e_i, e_i) > 0

    std::unique_ptr<double[]> r(new double[n]);     // невязка r_k = A x_k - b
    std::unique_ptr<double[]> ar(new double[n]);    // A r_k

    for (int i = 0; i < n; i++) x[i] = 0.0;         // x_0 = 0
    residual(a, x, b, r.get(), n);                  // r_0 = -b

    double b_norm = norm_euclid(b, n);
    if (b_norm == 0.0) {                            // b = 0  =>  x = 0
        if (history) history[0] = 0.0;
        return SLAU_OK;
    }

    int k = 0;
    while (true) {
        double rel = norm_euclid(r.get(), n) / b_norm;
        if (history) history[k] = rel;
        if (rel <= eps) break;                      // критерий остановки
        if (k == max_iter) { *iterations = k; return SLAU_NO_CONVERGENCE; }

        mat_vec(a, r.get(), ar.get(), n);           // A r_k  (одно умножение за шаг)
        double rr = dot(r.get(), r.get(), n);       // (r_k, r_k)
        double arr = dot(ar.get(), r.get(), n);     // (A r_k, r_k)
        if (arr <= 0.0) { *iterations = k; return SLAU_NOT_POSITIVE; }

        double tau = rr / arr;                      // оптимальный шаг
        for (int i = 0; i < n; i++) {
            x[i] -= tau * r[i];                     // x_{k+1} = x_k - tau_k r_k
            r[i] -= tau * ar[i];                    // r_{k+1} = r_k - tau_k A r_k
        }
        k++;
        // r_{k+1} получен из r_k без умножения на A; ошибки округления
        // накапливаются, поэтому время от времени считаем r = A x - b заново
        if (k % RESIDUAL_REFRESH == 0) residual(a, x, b, r.get(), n);
    }
    *iterations = k;
    return SLAU_OK;
}
