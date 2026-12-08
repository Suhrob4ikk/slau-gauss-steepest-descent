// slau.cpp — численные методы и вспомогательные функции

#include "slau.h"
#include <cmath>
#include <cstdlib>

// ======================= заполнение =======================

int fill_keyboard(double *a, double *b, int n)
{
    printf("Enter matrix A (%d x %d) row by row:\n", n, n);
    for (int i = 0; i < n * n; i++)
        if (scanf("%lf", &a[i]) != 1) return -1;

    printf("Enter vector b (%d numbers):\n", n);
    for (int i = 0; i < n; i++)
        if (scanf("%lf", &b[i]) != 1) return -1;
    return 0;
}

// В файле после n идут n строк: a_i0 a_i1 ... a_i,n-1 b_i
int fill_file(FILE *f, double *a, double *b, int n)
{
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            if (fscanf(f, "%lf", &a[i * n + j]) != 1) return -1;
        if (fscanf(f, "%lf", &b[i]) != 1) return -1;
    }
    return 0;
}

// b = A * x, где x_j = (-1)^j  ->  точное решение известно заранее
static void make_b(double *a, double *b, int n)
{
    for (int i = 0; i < n; i++) {
        double sum = 0;
        for (int j = 0; j < n; j++)
            sum += a[i * n + j] * (j % 2 == 0 ? 1.0 : -1.0);
        b[i] = sum;
    }
}

void fill_random(double *a, double *b, int n)
{
    for (int i = 0; i < n * n; i++)
        a[i] = (rand() % 2001 - 1000) / 100.0;      // от -10 до 10
    make_b(a, b, n);
}

void fill_formula(double *a, double *b, int n)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            a[i * n + j] = 1.0 / (1 + i + j);
    make_b(a, b, n);
}


// ======================= вывод =======================

static void print_row(double *a, double *b, int n, int i, int size)
{
    if (size >= n) {
        for (int j = 0; j < n; j++) printf("%9.2f", a[i * n + j]);
    } else {
        for (int j = 0; j < size; j++) printf("%9.2f", a[i * n + j]);
        printf("      ...%9.2f", a[i * n + n - 1]);
    }
    printf("  |%9.2f\n", b[i]);
}

void print_system(double *a, double *b, int n, int size)
{
    printf("         A ... | b\n");
    if (size >= n) {
        for (int i = 0; i < n; i++) print_row(a, b, n, i, size);
        return;
    }
    for (int i = 0; i < size; i++) print_row(a, b, n, i, size);
    printf("      ...      ...      ...\n");
    print_row(a, b, n, n - 1, size);
}

void print_vector(const char *name, double *x, int n, int size)
{
    int m = (size < n) ? size : n;
    for (int i = 0; i < m; i++) printf("  %s[%d] = % .7e\n", name, i, x[i]);
    if (m < n) printf("  ...\n  %s[%d] = % .7e\n", name, n - 1, x[n - 1]);
}

// ======================= метод Гаусса =======================

// Шаг k прямого хода: из каждой строки i ниже k вычитаем строку k,
// умноженную на m = a_ik / a_kk. После этого под a_kk стоят нули.
void forward_step(double *a, double *b, int n, int k)
{
    for (int i = k + 1; i < n; i++) {
        double m = a[i * n + k] / a[k * n + k];
        for (int j = k; j < n; j++)
            a[i * n + j] -= m * a[k * n + j];
        b[i] -= m * b[k];
    }
}

// Обратный ход: x_i = (b_i - сумма a_ij x_j по j > i) / a_ii, от i = n-1 до 0
void back_substitution(double *a, double *b, double *x, int n)
{
    for (int i = n - 1; i >= 0; i--) {
        double sum = b[i];
        for (int j = i + 1; j < n; j++)
            sum -= a[i * n + j] * x[j];
        x[i] = sum / a[i * n + i];
    }
}

// Проверка главного элемента: 0 — делить нельзя (-1),
// очень маленький — считаем, но предупреждаем (1), нормальный — 0.
static int check_pivot(double p)
{
    if (p == 0) return -1;
    if (fabs(p) < EPS) return 1;
    return 0;
}

static void swap_rows(double *a, double *b, int n, int r1, int r2)
{
    for (int j = 0; j < n; j++) {
        double t = a[r1 * n + j];
        a[r1 * n + j] = a[r2 * n + j];
        a[r2 * n + j] = t;
    }
    double t = b[r1]; b[r1] = b[r2]; b[r2] = t;
}

static void swap_columns(double *a, int n, int c1, int c2)
{
    for (int i = 0; i < n; i++) {
        double t = a[i * n + c1];
        a[i * n + c1] = a[i * n + c2];
        a[i * n + c2] = t;
    }
}

// Возвращают: 0 — решено, 1 — решено, но был почти нулевой главный элемент,
//            -1 — главный элемент равен нулю, решить нельзя.

int gauss(double *a, double *b, double *x, int n)
{
    int warning = 0;
    for (int k = 0; k < n; k++) {
        int c = check_pivot(a[k * n + k]);
        if (c == -1) return -1;
        if (c == 1) warning = 1;
        forward_step(a, b, n, k);
    }
    back_substitution(a, b, x, n);
    return warning;
}

// По столбцу: на шаге k ищем max |a_ik| среди строк i = k..n-1
// и меняем строку с ним и строку k (вместе с b).
int gauss_column(double *a, double *b, double *x, int n)
{
    int warning = 0;
    for (int k = 0; k < n; k++) {
        int p = k;
        for (int i = k + 1; i < n; i++)
            if (fabs(a[i * n + k]) > fabs(a[p * n + k])) p = i;
        if (p != k) swap_rows(a, b, n, p, k);

        int c = check_pivot(a[k * n + k]);
        if (c == -1) return -1;
        if (c == 1) warning = 1;
        forward_step(a, b, n, k);
    }
    back_substitution(a, b, x, n);
    return warning;
}

// По строке: на шаге k ищем max |a_kj| среди столбцов j = k..n-1
// и меняем столбцы. Столбец — это неизвестная, поэтому запоминаем
// в order[j], какая неизвестная сейчас стоит в столбце j.
int gauss_row(double *a, double *b, double *x, int n)
{
    int *order = new int[n];
    double *y = new double[n];
    for (int j = 0; j < n; j++) order[j] = j;

    int warning = 0;
    for (int k = 0; k < n; k++) {
        int q = k;
        for (int j = k + 1; j < n; j++)
            if (fabs(a[k * n + j]) > fabs(a[k * n + q])) q = j;
        if (q != k) {
            swap_columns(a, n, q, k);
            int t = order[q]; order[q] = order[k]; order[k] = t;
        }

        int c = check_pivot(a[k * n + k]);
        if (c == -1) { delete[] order; delete[] y; return -1; }
        if (c == 1) warning = 1;
        forward_step(a, b, n, k);
    }
    back_substitution(a, b, y, n);
    for (int k = 0; k < n; k++) x[order[k]] = y[k];   // возвращаем исходный порядок

    delete[] order;
    delete[] y;
    return warning;
}

// По всей матрице: ищем max |a_ij| при i, j = k..n-1,
// меняем и строки (с b), и столбцы (с order).
int gauss_full(double *a, double *b, double *x, int n)
{
    int *order = new int[n];
    double *y = new double[n];
    for (int j = 0; j < n; j++) order[j] = j;

    int warning = 0;
    for (int k = 0; k < n; k++) {
        int p = k, q = k;
        double max = fabs(a[k * n + k]);
        for (int i = k; i < n; i++)
            for (int j = k; j < n; j++)
                if (fabs(a[i * n + j]) > max) { max = fabs(a[i * n + j]); p = i; q = j; }
        if (p != k) swap_rows(a, b, n, p, k);
        if (q != k) {
            swap_columns(a, n, q, k);
            int t = order[q]; order[q] = order[k]; order[k] = t;
        }

        int c = check_pivot(a[k * n + k]);
        if (c == -1) { delete[] order; delete[] y; return -1; }
        if (c == 1) warning = 1;
        forward_step(a, b, n, k);
    }
    back_substitution(a, b, y, n);
    for (int k = 0; k < n; k++) x[order[k]] = y[k];

    delete[] order;
    delete[] y;
    return warning;
}

// ======================= точность =======================

void residual(double *a, double *x, double *b, double *r, int n)
{
    for (int i = 0; i < n; i++) {
        double sum = 0;
        for (int j = 0; j < n; j++) sum += a[i * n + j] * x[j];
        r[i] = sum - b[i];
    }
}

double norm_euclid(double *v, int n)
{
    double s = 0;
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    return sqrt(s);
}

double norm_manhattan(double *v, int n)
{
    double s = 0;
    for (int i = 0; i < n; i++) s += fabs(v[i]);
    return s;
}

double norm_chebyshev(double *v, int n)
{
    double m = 0;
    for (int i = 0; i < n; i++)
        if (fabs(v[i]) > m) m = fabs(v[i]);
    return m;
}

double mean_error(double *v, int n)
{
    return norm_manhattan(v, n) / n;
}

