#define IKFAST_NO_MAIN
#include SOLVER

// At a singularity take IKFast's zero-free-angle representative.
// Python expands the coupled angles and validates the result against USD FK.
extern "C" int solutions(const double* r, double* out, int capacity) {
    try {
        ikfast::IkSolutionList<double> sols;
        if (!ComputeIk(nullptr, r, nullptr, sols)) return 0;
        int count = 0;
        for (size_t i=0; i<sols.GetNumSolutions(); ++i) {
            const auto& sol = sols.GetSolution(i);
            if (sol.GetFree().size() > 1) return -2;
            if (count >= capacity) return -1;
            double zero = 0;
            sol.GetSolution(out + 3*count++, &zero);
        }
        return count;
    } catch (...) { return -3; }
}
