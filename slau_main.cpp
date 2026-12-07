// slau_main.cpp — главная функция: диалог с пользователем, вызов методов,
// вывод результатов и сравнение методов.

#include "slau.h"

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <memory>
#include <new>

// номера методов в меню
enum Method {
    M_GAUSS_NO_PIVOT = 1,
    M_GAUSS_COLUMN = 2,
    M_GAUSS_ROW = 3,
    M_GAUSS_FULL = 4,
    M_GAUSS_FULL_INDEX = 5,
    M_STEEPEST_DESCENT = 6,
    M_COMPARE_ALL = 7
};

// параметры итерационного метода
struct DescentParams {
    double eps = 1e-10;
    int max_iter = 1000;
};

// результат одного запуска (для итоговой таблицы сравнения)
struct RunResult {
    int status = SLAU_OK;
    double seconds = 0.0;
    double r_euclid = 0.0, r_manhattan = 0.0, r_chebyshev = 0.0, r_mean = 0.0;
    double e_chebyshev = -1.0;          // -1: точное решение неизвестно
    int iterations = 0;
};

// ---------------------- ввод с проверкой ----------------------

static void skip_rest_of_line()
{
    int c;
    while ((c = getchar()) != '\n' && c != EOF) {}
}

// Читает целое из [lo, hi]. При неверном вводе переспрашивает (до 3 раз).
static bool read_int(const char *prompt, int lo, int hi, int *out)
{
    for (int attempt = 0; attempt < 3; attempt++) {
        printf("%s", prompt);
        int v;
        int got = read_int_token(stdin, &v);     // всё слово должно быть целым: «3.5» — ошибка
        if (got == READ_END) return false;
        if (got == READ_OK && v >= lo && v <= hi) { *out = v; return true; }
        skip_rest_of_line();
        printf("Wrong input: expected an integer from %d to %d.\n", lo, hi);
    }
    return false;
}

static bool read_double(const char *prompt, double lo, double hi, double *out)
{
    for (int attempt = 0; attempt < 3; attempt++) {
        printf("%s", prompt);
        double v;
        int got = read_double_token(stdin, &v);
        if (got == READ_END) return false;
        if (got == READ_OK && v >= lo && v <= hi) { *out = v; return true; }
        skip_rest_of_line();
        printf("Wrong input: expected a number from %g to %g.\n", lo, hi);
    }
    return false;
}

// ---------------------- служебные функции ----------------------

static const char *method_name(int m)
{
    switch (m) {
    case M_GAUSS_NO_PIVOT:   return "Gauss, no pivoting";
    case M_GAUSS_COLUMN:     return "Gauss, pivot by column";
    case M_GAUSS_ROW:        return "Gauss, pivot by row";
    case M_GAUSS_FULL:       return "Gauss, full pivoting";
    case M_GAUSS_FULL_INDEX: return "Gauss, full pivoting (index arrays)";
    case M_STEEPEST_DESCENT: return "Steepest descent";
    default:                 return "?";
    }
}

static const char *status_message(int status)
{
    switch (status) {
    case SLAU_OK:             return "OK";
    case SLAU_SMALL_PIVOT:    return "a pivot element was close to zero: the system is nearly "
                                     "degenerate (ill-conditioned), the answer may be inaccurate";
    case SLAU_ZERO_PIVOT:     return "pivot element is zero: the method cannot be applied "
                                     "(for no pivoting) or the matrix is degenerate";
    case SLAU_NOT_SYMMETRIC:  return "matrix is not symmetric: steepest descent requires A = A^T > 0";
    case SLAU_NOT_POSITIVE:   return "matrix is not positive definite: steepest descent requires A = A^T > 0";
    case SLAU_NO_CONVERGENCE: return "no convergence within max_iter iterations";
    default:                  return "unknown error";
    }
}

static bool read_descent_params(DescentParams *p)
{
    if (!read_double("Steepest descent: stop when ||Ax-b|| / ||b|| <= eps. Enter eps (e.g. 1e-10): ",
                     1e-16, 1.0, &p->eps))
        return false;
    return read_int("Max number of iterations (e.g. 1000): ", 1, 1000000, &p->max_iter);
}

// Решает систему выбранным методом на копиях исходных данных, выводит
// решение, невязку, метрики и время. Исходные a_saved, b_saved не меняются.
static RunResult run_method(int method, const double *a_saved, const double *b_saved,
                            const double *x_exact, int n, int show,
                            const DescentParams &dp, bool print_matrix_after)
{
    RunResult res;
    // Гаусс портит a и b — ему нужна копия матрицы. Спуск матрицу не меняет
    // (принимает const double*), поэтому ему копия A не нужна: экономим n*n чисел.
    std::unique_ptr<double[]> a;
    if (method != M_STEEPEST_DESCENT) a.reset(new double[(size_t)n * n]);
    std::unique_ptr<double[]> b(new double[n]);
    std::unique_ptr<double[]> x(new double[n]);
    std::unique_ptr<double[]> r(new double[n]);
    std::unique_ptr<double[]> history;
    if (method == M_STEEPEST_DESCENT) history.reset(new double[dp.max_iter + 1]);

    if (a) copy_array(a_saved, a.get(), n * n);     // методы Гаусса портят a и b —
    copy_array(b_saved, b.get(), n);                // работаем с копиями

    printf("\n==================== %s ====================\n", method_name(method));

    // время — только сам алгоритм (без ввода, вывода и метрик)
    clock_t t = clock();
    switch (method) {
    case M_GAUSS_NO_PIVOT:   res.status = gauss_no_pivot(a.get(), b.get(), x.get(), n); break;
    case M_GAUSS_COLUMN:     res.status = gauss_column_pivot(a.get(), b.get(), x.get(), n); break;
    case M_GAUSS_ROW:        res.status = gauss_row_pivot(a.get(), b.get(), x.get(), n); break;
    case M_GAUSS_FULL:       res.status = gauss_full_pivot(a.get(), b.get(), x.get(), n); break;
    case M_GAUSS_FULL_INDEX: res.status = gauss_full_pivot_index(a.get(), b.get(), x.get(), n); break;
    case M_STEEPEST_DESCENT:
        res.status = steepest_descent(a_saved, b.get(), x.get(), n,
                                      dp.eps, dp.max_iter, &res.iterations, history.get());
        break;
    }
    t = clock() - t;
    res.seconds = (double)t / CLOCKS_PER_SEC;

    if (method == M_STEEPEST_DESCENT &&
        (res.status == SLAU_OK || res.status == SLAU_NO_CONVERGENCE)) {
        printf("Convergence: ||r_k|| / ||b||\n");
        int last = res.iterations;
        int step = last > 20 ? last / 10 : 1;
        for (int k = 0; k <= last; k += step)
            printf("  k = %6d   %.3e\n", k, history[k]);
        if (last % step != 0) printf("  k = %6d   %.3e\n", last, history[last]);
        printf("Iterations: %d\n", res.iterations);
    }

    if (res.status == SLAU_SMALL_PIVOT) {
        printf("Warning: %s.\n", status_message(res.status));
    } else if (res.status != SLAU_OK) {
        printf("Error: %s.\n", status_message(res.status));
        if (res.status != SLAU_NO_CONVERGENCE) return res;
        printf("Showing the last approximation.\n");
    }

    if (print_matrix_after && method != M_STEEPEST_DESCENT && method != M_GAUSS_FULL_INDEX) {
        printf("\nMatrix after the forward pass (upper triangular):\n");
        print_system(a.get(), b.get(), n, show);
    }

    printf("\n");
    print_vector("Solution x", x.get(), n, show);

    residual(a_saved, x.get(), b_saved, r.get(), n);   // r = Ax - b на ИСХОДНЫХ данных
    printf("\n");
    print_vector("Residual r = Ax - b", r.get(), n, show);

    res.r_euclid = norm_euclid(r.get(), n);
    res.r_manhattan = norm_manhattan(r.get(), n);
    res.r_chebyshev = norm_chebyshev(r.get(), n);
    res.r_mean = mean_abs_error(r.get(), n);
    printf("\nEuclidean norm    ||r||_2   = %.7e\n", res.r_euclid);
    printf("Manhattan norm    ||r||_1   = %.7e\n", res.r_manhattan);
    printf("Chebyshev norm    ||r||_inf = %.7e\n", res.r_chebyshev);
    printf("Mean abs error    ||r||_1/n = %.7e\n", res.r_mean);

    if (x_exact) {
        std::unique_ptr<double[]> e(new double[n]);
        error_vector(x_exact, x.get(), e.get(), n);
        res.e_chebyshev = norm_chebyshev(e.get(), n);
        printf("\n");
        print_vector("Error e = x_exact - x", e.get(), n, show);
        printf("Error norms: ||e||_2 = %.7e   ||e||_1 = %.7e   ||e||_inf = %.7e\n",
               norm_euclid(e.get(), n), norm_manhattan(e.get(), n), res.e_chebyshev);
    }

    printf("\nElapsed time: %.6f seconds\n", res.seconds);
    return res;
}

static void print_comparison_table(const int *methods, const RunResult *res, int count)
{
    printf("\n=============================== Comparison (same system) ===============================\n");
    printf("%-36s %10s %12s %12s %12s %12s %12s\n",
           "method", "time, s", "||r||_2", "||r||_1", "||r||_inf", "||r||_1/n", "||e||_inf");
    for (int i = 0; i < count; i++) {
        printf("%-36s ", method_name(methods[i]));
        if (res[i].status < 0 && res[i].status != SLAU_NO_CONVERGENCE) {
            printf("%10.4f  not applicable: %s\n", res[i].seconds,
                   res[i].status == SLAU_ZERO_PIVOT ? "zero pivot" :
                   res[i].status == SLAU_NOT_SYMMETRIC ? "A is not symmetric" :
                   "A is not positive definite");
            continue;
        }
        printf("%10.4f %12.4e %12.4e %12.4e %12.4e ", res[i].seconds, res[i].r_euclid,
               res[i].r_manhattan, res[i].r_chebyshev, res[i].r_mean);
        if (res[i].e_chebyshev >= 0) printf("%12.4e", res[i].e_chebyshev);
        else printf("%12s", "-");
        if (methods[i] == M_STEEPEST_DESCENT) printf("   (%d iter.)", res[i].iterations);
        if (res[i].status == SLAU_SMALL_PIVOT) printf("   (!) small pivot");
        if (res[i].status == SLAU_NO_CONVERGENCE) printf("   (!) no convergence");
        printf("\n");
    }
}

// =====================================================================

// Весь диалог. Вынесен из main, чтобы main мог перехватить нехватку памяти.
static int run_program()
{
    srand((unsigned)time(nullptr));

    printf("Solving a linear system Ax = b\n\n");
    printf("How to fill the matrix A and vector b:\n");
    printf("  1 - keyboard\n");
    printf("  2 - file\n");
    printf("  3 - random, known solution x_i = (-1)^i\n");
    printf("  4 - formula a_ij = 1/(1+i+j), known solution x_i = (-1)^i\n");
    printf("  5 - random symmetric positive definite (for steepest descent), x_i = (-1)^i\n");

    int fill_type;
    if (!read_int("Your choice: ", 1, 5, &fill_type)) {
        printf("Too many wrong inputs.\n");
        return 1;
    }

    int n = 0;
    FILE *f = nullptr;
    if (fill_type == 2) {
        char fname[256];
        printf("File name (e.g. data/system_3x3.txt): ");
        if (scanf("%255s", fname) != 1) return 1;
        f = fopen(fname, "r");
        if (!f) {
            printf("Can't open file '%s'.\n", fname);
            return 2;
        }
        int st = read_size_from_file(f, &n);
        if (st != READ_OK) {
            printf(st == READ_BAD_SIZE ? "Wrong size n in the file (must be 1..%d).\n"
                                       : "File must start with the size n.\n", MAX_N);
            fclose(f);
            return 3;
        }
    } else if (!read_int("Size of the system n: ", 1, MAX_N, &n)) {
        printf("Too many wrong inputs.\n");
        return 1;
    }

    // одномерные динамические массивы; unique_ptr сам вызовет delete[],
    // поэтому при любом выходе из main утечек памяти нет
    std::unique_ptr<double[]> a_saved(new double[(size_t)n * n]);   // исходная A
    std::unique_ptr<double[]> b_saved(new double[n]);               // исходный b
    std::unique_ptr<double[]> x_exact;                              // если известно

    switch (fill_type) {
    case 1:
        if (fill_keyboard(a_saved.get(), b_saved.get(), n) != READ_OK) {
            printf("Wrong number in the input (not a number, nan or inf).\n");
            return 4;
        }
        break;
    case 2: {
        int st = fill_file(f, a_saved.get(), b_saved.get(), n);
        fclose(f);
        if (st == READ_EXTRA_DATA) {
            printf("File has extra data after n*(n+1) numbers.\n");
            return 5;
        }
        if (st != READ_OK) {
            printf("File has fewer than n*(n+1) numbers, a non-number, nan or inf.\n");
            return 5;
        }
        break;
    }
    case 3:
        x_exact.reset(new double[n]);
        fill_random(a_saved.get(), b_saved.get(), x_exact.get(), n);
        break;
    case 4:
        x_exact.reset(new double[n]);
        fill_formula(a_saved.get(), b_saved.get(), x_exact.get(), n);
        break;
    case 5:
        x_exact.reset(new double[n]);
        fill_random_spd(a_saved.get(), b_saved.get(), x_exact.get(), n);
        break;
    }

    int show;
    if (!read_int("\nHow many rows/columns to display: ", 1, MAX_N, &show)) return 1;
    printf("\n");
    print_system(a_saved.get(), b_saved.get(), n, show);

    DescentParams dp;
    while (true) {
        printf("\nChoose the method:\n");
        printf("  1 - Gauss without pivoting\n");
        printf("  2 - Gauss with pivoting by column\n");
        printf("  3 - Gauss with pivoting by row\n");
        printf("  4 - Gauss with pivoting over the whole remaining matrix\n");
        printf("  5 - the same as 4, with index arrays (no physical swaps)\n");
        printf("  6 - steepest descent (A = A^T > 0)\n");
        printf("  7 - compare all methods on this system\n");
        printf("  0 - exit\n");

        int m;
        if (!read_int("Your choice: ", 0, 7, &m) || m == 0) break;

        if (m == M_STEEPEST_DESCENT && !read_descent_params(&dp)) break;

        if (m != M_COMPARE_ALL) {
            run_method(m, a_saved.get(), b_saved.get(), x_exact.get(), n, show, dp, true);
            continue;
        }

        // сравнение: все методы на одной и той же исходной системе
        const int methods[] = {M_GAUSS_NO_PIVOT, M_GAUSS_COLUMN, M_GAUSS_ROW, M_GAUSS_FULL,
                               M_GAUSS_FULL_INDEX, M_STEEPEST_DESCENT};
        const int count = sizeof(methods) / sizeof(methods[0]);
        if (is_symmetric(a_saved.get(), n) && !read_descent_params(&dp)) break;
        RunResult results[count];
        for (int i = 0; i < count; i++)
            results[i] = run_method(methods[i], a_saved.get(), b_saved.get(), x_exact.get(),
                                    n, show, dp, false);
        print_comparison_table(methods, results, count);
    }

    printf("Bye.\n");
    return 0;
}

int main()
{
    try {
        return run_program();
    } catch (const std::bad_alloc &) {
        // new[] не смог выделить память (слишком большое n для этого компьютера)
        printf("Not enough memory for a system of this size.\n");
        return 6;
    }
}
