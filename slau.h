// slau.h — объявления функций; A[i][j] = a[i * n + j]

#ifndef SLAU_H
#define SLAU_H

#include <cstdio>

const double EPS = 1e-12;   // главный элемент < EPS * max|a_ij| — «почти ноль»

// ---------- заполнение матрицы A и вектора b ----------
int  fill_keyboard(double *a, double *b, int n);          // 1: ручной ввод
int  fill_file(FILE *f, double *a, double *b, int n);     // 2: из файла
void fill_random(double *a, double *b, int n);            // 3: случайные числа
void fill_formula(double *a, double *b, int n);           // 4: a_ij = 1/(1+i+j)
void fill_symmetric(double *a, double *b, int n);         // 5: симметричная, для спуска

// ---------- вывод ----------
void print_system(double *a, double *b, int n, int size);
void print_vector(const char *name, double *x, int n, int size);

// ---------- метод Гаусса ----------
void forward_step(double *a, double *b, int n, int k);    // шаг k прямого хода
void back_substitution(double *a, double *b, double *x, int n);   // обратный ход
int gauss(double *a, double *b, double *x, int n);                // без выбора
int gauss_column(double *a, double *b, double *x, int n);         // выбор по столбцу
int gauss_row(double *a, double *b, double *x, int n);            // выбор по строке
int gauss_full(double *a, double *b, double *x, int n);           // выбор по всей матрице

// ---------- точность ----------
void residual(double *a, double *x, double *b, double *r, int n); // r = Ax - b
double norm_euclid(double *v, int n);       // sqrt(сумма v_i^2)
double norm_manhattan(double *v, int n);    // сумма |v_i|
double norm_chebyshev(double *v, int n);    // max |v_i|
double mean_error(double *v, int n);        // сумма |v_i| / n

// ---------- метод наискорейшего спуска ----------
int is_symmetric(double *a, int n);
int steepest_descent(double *a, double *b, double *x, int n, double eps, int max_iter);

#endif
