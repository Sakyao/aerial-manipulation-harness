/* Batch a complete X650 RTI step around the existing generated acados capsule.
 * The Python owner retains the capsule and allocates one primal buffer per
 * instance. No global mutable state, memory allocation or file IO per step.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "acados_solver_x650_arc.h"

enum { H = X650_ARC_N, NX = X650_ARC_NX, NU = X650_ARC_NU, NP = X650_ARC_NP };
_Static_assert(H == 32 && NX == 13 && NU == 6 && NP == 26 && X650_ARC_NBX0 == 13,
               "Incompatible X650 solver dimensions");

static int finite_array(const double *a, int size) {
    for (int i = 0; i < size; ++i) if (!isfinite(a[i])) return 0;
    return 1;
}

static double qnorm(const double *x) {
    return sqrt(x[6]*x[6] + x[7]*x[7] + x[8]*x[8] + x[9]*x[9]);
}

static int valid_inertia(const double *a) {
    if (!finite_array(a, 9) || fabs(a[1]-a[3]) > 1.e-10 ||
            fabs(a[2]-a[6]) > 1.e-10 || fabs(a[5]-a[7]) > 1.e-10) return 0;
    /* Positive leading principal minors of the symmetric locked inertia. */
    double minor = a[0]*a[4] - a[3]*a[3];
    double det = minor*a[8] - a[0]*a[7]*a[7] + 2.*a[3]*a[6]*a[7] - a[4]*a[6]*a[6];
    return a[0] > 0. && minor > 0. && det > 0. && isfinite(det);
}

static void shift(double *data, int count, int stride, double fraction) {
    /* Forward iteration keeps the next node unmodified until it is read. */
    for (int i = 0; i < (count-1)*stride; ++i)
        data[i] += fraction * (data[i+stride] - data[i]);
}

static int guess(double *x, double *u, const double *state, double mass, double fraction, int warm) {
    if (warm) {
        shift(x, H+1, NX, fraction);
        shift(u, H, NU, fraction);
        double dot = 0.;
        for (int i = 6; i < 10; ++i) dot += x[i]*state[i];
        double sign = dot < 0. ? -1. : 1.;
        for (int i = 0; i <= H; ++i) {
            double *node = x + i*NX;
            double norm = qnorm(node);
            if (!isfinite(norm) || norm < 1.e-6) return -2;
            for (int j = 6; j < 10; ++j) node[j] /= sign * norm;
        }
        memcpy(x, state, NX*sizeof(double));
    } else {
        for (int i = 0; i <= H; ++i) memcpy(x+i*NX, state, NX*sizeof(double));
        memset(u, 0, H*NU*sizeof(double));
        for (int i = 0; i < H; ++i) u[i*NU+2] = mass * ARC_GRAVITY;
    }
    return 0;
}

/* Use the exact generated solve function belonging to the supplied capsule.
 * The adapter only links libacados, not a second copy of the OCP library. */
typedef int (*solve_fn)(x650_arc_solver_capsule *);

int x650_step(x650_arc_solver_capsule *c, solve_fn solve, double *primal, int warm,
              double *state, const double *ref, double mass, const double *inertia,
              const double *offset, double dt, int64_t *solve_ns) {
    *solve_ns = 0;
    if (!c || !solve || !isfinite(mass) || mass <= 0. || !(dt > 0. && dt <= ARC_DT)
            || !finite_array(state, NX) || !finite_array(ref, NX) || !finite_array(offset, 3)
            || fabs(qnorm(state)-1.) > 1.e-5 || fabs(qnorm(ref)-1.) > 1.e-5
            || !valid_inertia(inertia)) return -1;

    double params[(H+1)*NP];
    for (int i = 0; i <= H; ++i) {
        double *p = params + i*NP;
        p[0] = mass;
        memcpy(p+1, inertia, 9*sizeof(double));
        memcpy(p+10, ref, NX*sizeof(double));
        for (int j = 0; j < 3; ++j) p[10+j] += (i*ARC_DT)*ref[3+j];
        memcpy(p+23, offset, 3*sizeof(double));
    }
    double *x = primal, *u = x + (H+1)*NX;
    if (guess(x, u, state, mass, dt/ARC_DT, warm)) return -2;
    ocp_nlp_set_all(c->nlp_solver, c->nlp_in, c->nlp_out, "p", params);
    ocp_nlp_set_all(c->nlp_solver, c->nlp_in, c->nlp_out, "x", x);
    ocp_nlp_set_all(c->nlp_solver, c->nlp_in, c->nlp_out, "u", u);
    if (ocp_nlp_constraints_model_set(c->nlp_config, c->nlp_dims, c->nlp_in, c->nlp_out, 0, "lbx", state)
        || ocp_nlp_constraints_model_set(c->nlp_config, c->nlp_dims, c->nlp_in, c->nlp_out, 0, "ubx", state))
        return -3;

    struct timespec start, stop;
    clock_gettime(CLOCK_MONOTONIC, &start);
    int status = solve(c);
    clock_gettime(CLOCK_MONOTONIC, &stop);
    *solve_ns = (int64_t)(stop.tv_sec-start.tv_sec)*1000000000 + stop.tv_nsec-start.tv_nsec;
    if (status != 0) return status;
    ocp_nlp_get_all(c->nlp_solver, c->nlp_in, c->nlp_out, "x", x);
    ocp_nlp_get_all(c->nlp_solver, c->nlp_in, c->nlp_out, "u", u);
    if (!finite_array(primal, (H+1)*NX + H*NU)) return -2;
    for (int i = 0; i <= H; ++i) if (qnorm(x+i*NX) < 1.e-6) return -2;
    return 0;
}
