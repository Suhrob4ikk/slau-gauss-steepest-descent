// slau.h — объявления функций и констант проекта «Решение СЛАУ Ax = b».
//
// Матрица A размера n*n хранится в ОДНОМЕРНОМ динамическом массиве:
//     A_ij = a[i * n + j]   (строка за строкой, индексы с нуля).
// Почему так: один непрерывный блок памяти (одно выделение, одно освобождение),
// строка лежит подряд — проход по строке идёт по соседним ячейкам памяти,
// это быстро (кэш процессора), а размер n задаётся во время работы программы.

#ifndef SLAU_H
#define SLAU_H

#include <cstdio>   // FILE

// ---------------------------- константы ----------------------------

constexpr int MAX_N = 5000;              // максимальная размерность системы
constexpr double PIVOT_EPS = 1e-12;      // главный элемент «близок к нулю», если
                                         // |a_kk| <= PIVOT_EPS * max|a_ij|
constexpr double SYMMETRY_EPS = 1e-12;   // относительный допуск проверки A = A^T
constexpr int RESIDUAL_REFRESH = 50;     // в спуске: раз в 50 шагов пересчитываем
                                         // невязку заново, r = Ax - b

// коды возврата методов
constexpr int SLAU_OK = 0;
constexpr int SLAU_SMALL_PIVOT = 1;      // решено, но был главный элемент, близкий к нулю
                                         // (система почти вырождена — ответ может быть неточным)
constexpr int SLAU_ZERO_PIVOT = -1;      // главный элемент равен нулю — делить нельзя
constexpr int SLAU_NOT_SYMMETRIC = -2;   // спуск: A не симметрична
constexpr int SLAU_NOT_POSITIVE = -3;    // спуск: A не положительно определена
constexpr int SLAU_NO_CONVERGENCE = -4;  // спуск: не сошёлся за max_iter шагов

// коды ошибок чтения
constexpr int READ_OK = 0;
constexpr int READ_BAD_NUMBER = -10;     // не число / чисел меньше, чем нужно
constexpr int READ_BAD_SIZE = -11;       // размерность вне [1, MAX_N]
constexpr int READ_END = -12;            // ввод закончился (EOF)
constexpr int READ_EXTRA_DATA = -13;     // в файле лишние данные после n*(n+1) чисел

// ---------------------- формирование исходных данных ----------------------

// Чтение ОДНОГО слова из потока и проверка, что это целиком число:
// «3.5» не целое, «1e400» и «nan» не конечные — такие значения отвергаются.
int read_int_token(FILE *f, int *value);
int read_double_token(FILE *f, double *value);

// Способ 1. Ручной ввод: n*n элементов A по строкам, затем n элементов b.
int fill_keyboard(double *a, double *b, int n);

// Способ 2. Файл: первое число — n, затем n строк по n+1 числу: a_i0 ... a_i,n-1 b_i.
int read_size_from_file(FILE *f, int *n);
int fill_file(FILE *f, double *a, double *b, int n);

// Способ 3. Случайная матрица, x_exact_i = (-1)^i, b = A x_exact.
void fill_random(double *a, double *b, double *x_exact, int n);

// Способ 4. a_ij = 1/(1+i+j), b_i = sum_j a_ij (-1)^j  (точное решение (-1)^i).
void fill_formula(double *a, double *b, double *x_exact, int n);

// Способ 5 (для спуска). Случайная симметричная матрица со строгим
// диагональным преобладанием и a_ii > 0  =>  A симметрична и положительно определена.
void fill_random_spd(double *a, double *b, double *x_exact, int n);

void set_alternating_solution(double *x_exact, int n);   // x_i = (-1)^i

// ------------------------------ вывод ------------------------------

// Вывод A | b: при show < n — первые show строк и столбцов, «...», последний
// столбец, строка из точек и последняя строка.
void print_system(const double *a, const double *b, int n, int show);
void print_matrix(const double *a, int n, int show);
// Вывод вектора: при show < n — первые show компонент, «...», последняя.
void print_vector(const char *name, const double *v, int n, int show);

// ------------------------- линейная алгебра -------------------------

void copy_array(const double *from, double *to, int count);
void mat_vec(const double *a, const double *x, double *y, int n);   // y = A x
double dot(const double *u, const double *v, int n);                // (u, v)
double max_abs_element(const double *a, int n);                     // max |a_ij|

// ------------------------- метод Гаусса -------------------------
// Все варианты портят a и b (прямой ход пишет прямо в них), поэтому
// вызывать их нужно на КОПИЯХ исходных данных. Ответ пишется в x.

void swap_rows(double *a, double *b, int n, int r1, int r2);
void swap_columns(double *a, int n, int c1, int c2);
// Шаг k прямого хода: обнуляет столбец k под диагональю.
void eliminate_step(double *a, double *b, int n, int k);
// Обратный ход для верхнетреугольной матрицы.
void back_substitution(const double *a, const double *b, double *x, int n);

int gauss_no_pivot(double *a, double *b, double *x, int n);       // без выбора
int gauss_column_pivot(double *a, double *b, double *x, int n);   // по столбцу
int gauss_row_pivot(double *a, double *b, double *x, int n);      // по строке
int gauss_full_pivot(double *a, double *b, double *x, int n);     // по всей матрице
// По всей матрице, но строки и столбцы не переставляются физически:
// меняются только массивы индексов row[] и col[].
int gauss_full_pivot_index(double *a, double *b, double *x, int n);

// --------------------- точность решения (метрики) ---------------------

void residual(const double *a, const double *x, const double *b, double *r, int n);  // r = Ax - b
double norm_euclid(const double *v, int n);      // sqrt(sum v_i^2)
double norm_manhattan(const double *v, int n);   // sum |v_i|
double norm_chebyshev(const double *v, int n);   // max |v_i|
double mean_abs_error(const double *r, int n);   // ||r||_1 / n
void error_vector(const double *x_exact, const double *x, double *e, int n);  // e = x_exact - x

// ---------------- метод наискорейшего градиентного спуска ----------------

bool is_symmetric(const double *a, int n);

// Для A = A^T > 0:  r_k = A x_k - b,  tau_k = (r_k, r_k) / (A r_k, r_k),
//                   x_{k+1} = x_k - tau_k r_k,   x_0 = 0.
// Остановка: ||r_k||_2 <= eps * ||b||_2  или k = max_iter.
// iterations — сколько шагов сделано; history (можно nullptr) — массив
// длины max_iter + 1, куда пишется ||r_k||_2 / ||b||_2 на каждом шаге.
int steepest_descent(const double *a, const double *b, double *x, int n,
                     double eps, int max_iter, int *iterations, double *history);

#endif // SLAU_H
