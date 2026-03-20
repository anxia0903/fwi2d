#pragma once
#include "config.h"
#include "model.h"
#include "cpml.h"
#include "data.h"
#include "device_memory.h"
#include <vector>
#include <cuda_runtime.h>

struct SourceArray {
    std::vector<int> ix, iz;
    int ns() const { return static_cast<int>(ix.size()); }
};

class FwiEngine {
public:
    explicit FwiEngine(const FwiConfig& cfg);
    ~FwiEngine();

    // Compute observed seismograms using the "true" model
    SeismogramBank compute_observed(const ElasticModel& true_model,
                                    const CpmlParams& cpml,
                                    const float* rick,
                                    const SourceArray& sources);

    // One FWI iteration: forward + backward (adjoint), returns misfit
    float compute_gradient(const ElasticModel& model,
                           const CpmlParams& cpml,
                           const float* rick,
                           const SourceArray& sources,
                           const SeismogramBank& obs,
                           Gradient& grad);

    // CG model update with backtracking line search
    bool update_model(ElasticModel& model,
                      const Gradient& grad,
                      CGState& cg_state,
                      float misfit,
                      const CpmlParams& cpml,
                      const float* rick,
                      const SourceArray& sources,
                      const SeismogramBank& obs);

    // Complete multi-scale FWI loop
    void run_inversion(ElasticModel& model, const SourceArray& sources);

    // Expose arena for testing
    GpuArena& arena() { return arena_; }

private:
    FwiConfig cfg_;
    GpuArena  arena_;
    cudaStream_t stream_compute_{nullptr};
    cudaStream_t stream_transfer_{nullptr};
    cudaEvent_t  ev_fwd_done_{nullptr};
    cudaEvent_t  ev_xfr_done_{nullptr};
};
