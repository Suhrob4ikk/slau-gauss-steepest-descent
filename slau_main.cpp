// slau_main.cpp — главная функция: ввод данных, выбор метода, вывод результатов

#include "slau.h"
#include <cmath>
#include <cstdlib>
#include <ctime>

// названия методов; номер в меню = индекс в массиве
const char *method_names[] = {
    "",
    "Gauss (no pivoting)",
    "Gauss (pivot by column)",
    "Gauss (pivot by row)",
    "Gauss (pivot in whole matrix)",
    "Steepest descent",
};
const int METHODS = sizeof(method_names) / sizeof(method_names[0]) - 1;  // сколько методов
const int COMPARE = METHODS + 1;                                         // пункт «сравнить все»

double sd_eps = 1e-10;     // точность для спуска
int sd_max_iter = 1000;    // максимум итераций для спуска

// Решает систему методом method, печатает решение, невязку, нормы и время.
// a_saved, b_saved — исходные данные, они не меняются.
// В norms возвращает 4 нормы невязки, в time — время в секундах.
// Возвращает код метода (отрицательный — не получилось решить).
int run_method(int method, double *a_saved, double *b_saved, int n, int size,
               int known, double *norms, double *time)
{
    double *a = new double[n * n];
    double *b = new double[n];
    double *x = new double[n];
    double *r = new double[n];

    // методы Гаусса портят a и b, поэтому работаем с копиями
    for (int i = 0; i < n * n; i++) a[i] = a_saved[i];
    for (int i = 0; i < n; i++) b[i] = b_saved[i];

    printf("\n========== %s ==========\n", method_names[method]);

    int res = 0;
    clock_t t = clock();                       // время только самого метода
    if (method == 1) res = gauss(a, b, x, n);
    if (method == 2) res = gauss_column(a, b, x, n);
    if (method == 3) res = gauss_row(a, b, x, n);
    if (method == 4) res = gauss_full(a, b, x, n);
    if (method == 5) res = steepest_descent(a, b, x, n, sd_eps, sd_max_iter);
    t = clock() - t;
    *time = (double)t / CLOCKS_PER_SEC;

    int ok = 1;
    if (method == 5) {
        if (res == -1) { printf("Matrix is not symmetric: steepest descent can't be used.\n"); ok = 0; }
        else if (res == -2) { printf("Matrix is not positive definite: steepest descent can't be used.\n"); ok = 0; }
        else if (res == -3) printf("No convergence in %d iterations, showing the last x.\n", sd_max_iter);
        else printf("Converged in %d iterations (eps = %g).\n", res, sd_eps);
    } else
    {
        if (res == -1) { printf("Pivot element is zero: the system can't be solved by this method.\n"); ok = 0; }
        if (res == 1) printf("Warning: pivot element is almost zero, the answer may be inaccurate.\n");
    }

    if (ok) {
        printf("Solution x:\n");
        print_vector("x", x, n, size);

        residual(a_saved, x, b_saved, r, n);   // невязка по ИСХОДНЫМ A и b
        printf("Residual r = Ax - b:\n");
        print_vector("r", r, n, size);

        norms[0] = norm_euclid(r, n);
        norms[1] = norm_manhattan(r, n);
        norms[2] = norm_chebyshev(r, n);
        norms[3] = mean_error(r, n);
        printf("Euclidean norm:  %.7e\n", norms[0]);
        printf("Manhattan norm:  %.7e\n", norms[1]);
        printf("Chebyshev norm:  %.7e\n", norms[2]);
        printf("Mean error:      %.7e\n", norms[3]);

        if (known) {                           // точное решение x_i = (-1)^i
            double err = 0;
            for (int i = 0; i < n; i++) {
                double e = fabs((i % 2 == 0 ? 1.0 : -1.0) - x[i]);
                if (e > err) err = e;
            }
            printf("Error max|x_exact - x|: %.7e\n", err);
        }
        printf("Time: %.6f s\n", *time);
    }

    delete[] a; delete[] b; delete[] x; delete[] r;
    return ok ? res : -1;
}

int main()
{
    srand(time(0));
    int type, n, size;

    printf("How to fill the system Ax = b:\n");
    printf("1 - keyboard\n2 - file\n3 - random\n4 - formula a_ij = 1/(1+i+j)\n");
    printf("5 - random symmetric positive definite (for steepest descent)\n");
    int max_type = 4;
    max_type = 5;
    printf("Your choice: ");
    if (scanf("%d", &type) != 1 || type < 1 || type > max_type) {
        printf("Wrong input\n");
        return 1;
    }

    FILE *f = NULL;
    if (type == 2) {
        char name[256];
        printf("File name: ");
        if (scanf("%255s", name) != 1) return 2;
        f = fopen(name, "r");
        if (!f) { printf("Can't open file\n"); return 2; }
        if (fscanf(f, "%d", &n) != 1 || n < 1) {
            printf("Wrong size in file\n");
            fclose(f);
            return 3;
        }
    } else {
        printf("Size n: ");
        if (scanf("%d", &n) != 1 || n < 1 || n > 5000) {
            printf("Wrong size\n");
            return 1;
        }
    }

    double *a_saved = new double[n * n];   // исходная матрица (не меняется)
    double *b_saved = new double[n];       // исходный вектор b

    int known = 0;                         // известно ли точное решение
    if (type == 1 && fill_keyboard(a_saved, b_saved, n) != 0) {
        printf("Wrong number\n");
        delete[] a_saved; delete[] b_saved;
        return 4;
    }
    if (type == 2) {
        int res = fill_file(f, a_saved, b_saved, n);
        fclose(f);
        if (res != 0) {
            printf("Not enough numbers in file\n");
            delete[] a_saved; delete[] b_saved;
            return 5;
        }
    }
    if (type == 3) { fill_random(a_saved, b_saved, n); known = 1; }
    if (type == 4) { fill_formula(a_saved, b_saved, n); known = 1; }
    if (type == 5) { fill_symmetric(a_saved, b_saved, n); known = 1; }

    printf("How many rows/columns to show: ");
    if (scanf("%d", &size) != 1 || size < 1) size = 5;
    printf("\n");
    print_system(a_saved, b_saved, n, size);

    double norms[4], time;
    while (true) {
        printf("\nChoose method:\n");
        for (int m = 1; m <= METHODS; m++) printf("%d - %s\n", m, method_names[m]);
        printf("%d - compare all methods\n0 - exit\nYour choice: ", COMPARE);
        int m;
        if (scanf("%d", &m) != 1 || m == 0) break;
        if (m < 1 || m > COMPARE) { printf("Wrong input\n"); continue; }

        if (m == 5 || m == COMPARE) {
            printf("Steepest descent eps (e.g. 1e-10): ");
            if (scanf("%lf", &sd_eps) != 1 || sd_eps <= 0) sd_eps = 1e-10;
            printf("Max iterations (e.g. 1000): ");
            if (scanf("%d", &sd_max_iter) != 1 || sd_max_iter < 1) sd_max_iter = 1000;
        }
        if (m != COMPARE) {
            run_method(m, a_saved, b_saved, n, size, known, norms, &time);
            continue;
        }

        // сравнение: все методы на одной и той же системе
        double all_norms[6][4], all_time[6];
        int all_res[6];
        for (int k = 1; k <= METHODS; k++)
            all_res[k] = run_method(k, a_saved, b_saved, n, size, known, all_norms[k], &all_time[k]);

        printf("\n%-32s %10s %12s %12s %12s %12s\n", "method", "time, s",
               "euclid", "manhattan", "chebyshev", "mean");
        for (int k = 1; k <= METHODS; k++) {
            if (all_res[k] < 0 && all_res[k] != -3) {
                printf("%-32s %10.4f   can't be used for this matrix\n", method_names[k], all_time[k]);
                continue;
            }
            printf("%-32s %10.4f %12.4e %12.4e %12.4e %12.4e\n", method_names[k], all_time[k],
                   all_norms[k][0], all_norms[k][1], all_norms[k][2], all_norms[k][3]);
        }
    }

    delete[] a_saved;
    delete[] b_saved;
    return 0;
}
