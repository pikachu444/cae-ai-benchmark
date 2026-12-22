// The caller owns all buffers, CSC upper triangle of a symmetric matrix.
#include <cholmod.h>
#include <cstring>
extern "C" int solve33(int n, int *p, int *i, double *a, double *f, double *x) {
    cholmod_common c;
    if (!cholmod_start(&c)) return -1;
    c.nmethods = 1;
    c.method[0].ordering = CHOLMOD_AMD;
    cholmod_sparse K{};
    K.nrow = K.ncol = n;
    K.nzmax = p[n];
    K.p = p;
    K.i = i;
    K.x = a;
    K.stype = 1;
    K.itype = CHOLMOD_INT;
    K.xtype = CHOLMOD_REAL;
    K.dtype = CHOLMOD_DOUBLE;
    K.sorted = K.packed = 1;
    cholmod_dense b{};
    b.nrow = b.d = b.nzmax = n;
    b.ncol = 1;
    b.x = f;
    b.xtype = CHOLMOD_REAL;
    b.dtype = CHOLMOD_DOUBLE;
    int status = -2;
    cholmod_factor *L = cholmod_analyze(&K, &c);
    if (L && c.lnz < 160000000 && cholmod_factorize(&K, L, &c) &&
        L->minor == static_cast<size_t>(n) && c.status == CHOLMOD_OK) {
        auto solution = cholmod_solve(CHOLMOD_A, L, &b, &c);
        if (solution) {
            std::memcpy(x, solution->x, sizeof(double) * n);
            status = 0;
            cholmod_free_dense(&solution, &c);
        }
    }
    if (L) cholmod_free_factor(&L, &c);
    cholmod_finish(&c);
    return status;
}
