/*
 * bindings.cpp
 *
 * pybind11 Python bindings for fwi2d.
 *
 * Build:  see CMakeLists.txt (pybind11_add_module)
 * Usage:
 *   import fwi2d
 *   cfg = fwi2d.FwiConfig()
 *   cfg.nz = 187; cfg.nx = 801; cfg.pml = 20
 *   cfg.compute_grid()
 *   engine = fwi2d.FwiEngine(cfg)
 *   model = fwi2d.ElasticModel.load("input/ini_vp_cut.dat", ..., cfg.grid)
 *   engine.run_inversion(model, sources)
 *   import numpy as np
 *   vp = np.array(model.vp, copy=False)
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "fwi2d/config.h"
#include "fwi2d/grid.h"
#include "fwi2d/model.h"
#include "fwi2d/cpml.h"
#include "fwi2d/data.h"
#include "fwi2d/fwi_engine.h"

namespace py = pybind11;

// Helper: expose a std::vector<float> member as a numpy array (zero-copy view)
template<typename T>
py::array_t<T> vec_to_numpy(py::object owner, std::vector<T>& vec, std::vector<ssize_t> shape)
{
    return py::array_t<T>(
        shape,
        vec.data(),
        owner
    );
}

PYBIND11_MODULE(fwi2d, m)
{
    m.doc() = "2D Elastic Full Waveform Inversion (FWI) — CUDA-accelerated";

    // -----------------------------------------------------------------------
    // GridParams
    // -----------------------------------------------------------------------
    py::class_<GridParams>(m, "GridParams")
        .def(py::init<>())
        .def_readwrite("nz",  &GridParams::nz)
        .def_readwrite("nx",  &GridParams::nx)
        .def_readwrite("pml", &GridParams::pml)
        .def_readwrite("ntz", &GridParams::ntz)
        .def_readwrite("ntx", &GridParams::ntx)
        .def_readwrite("ntp", &GridParams::ntp)
        .def_readwrite("dz",  &GridParams::dz)
        .def_readwrite("dx",  &GridParams::dx)
        .def("compute", &GridParams::compute,
             "Derive ntz=nz+2*pml, ntx=nx+2*pml, ntp=ntz*ntx after setting nz/nx/pml")
        ;

    // -----------------------------------------------------------------------
    // FwiConfig
    // -----------------------------------------------------------------------
    py::class_<FwiConfig>(m, "FwiConfig")
        .def(py::init<>())
        .def_readwrite("grid",            &FwiConfig::grid)
        .def_readwrite("itmax",           &FwiConfig::itmax)
        .def_readwrite("dt",              &FwiConfig::dt)
        .def_readwrite("f0",              &FwiConfig::f0)
        .def_readwrite("t0",              &FwiConfig::t0)
        .def_readwrite("ns",              &FwiConfig::ns)
        .def_readwrite("multiscale",      &FwiConfig::multiscale)
        .def_readwrite("n_freq_bands",    &FwiConfig::n_freq_bands)
        .def_readwrite("n_iter_per_freq", &FwiConfig::n_iter_per_freq)
        .def_readwrite("output_snapshots",&FwiConfig::output_snapshots)
        // f0_target / t0_target as Python lists via property
        .def_property("f0_target",
            [](const FwiConfig& c) -> py::list {
                py::list lst;
                for(int i = 0; i < c.n_freq_bands; ++i) lst.append(c.f0_target[i]);
                return lst;
            },
            [](FwiConfig& c, py::list lst) {
                int n = std::min((int)len(lst), 10);
                for(int i = 0; i < n; ++i) c.f0_target[i] = lst[i].cast<float>();
            })
        .def_property("t0_target",
            [](const FwiConfig& c) -> py::list {
                py::list lst;
                for(int i = 0; i < c.n_freq_bands; ++i) lst.append(c.t0_target[i]);
                return lst;
            },
            [](FwiConfig& c, py::list lst) {
                int n = std::min((int)len(lst), 10);
                for(int i = 0; i < n; ++i) c.t0_target[i] = lst[i].cast<float>();
            })
        ;

    // -----------------------------------------------------------------------
    // ElasticModel
    // -----------------------------------------------------------------------
    py::class_<ElasticModel>(m, "ElasticModel")
        .def(py::init<>())
        .def_readwrite("grid", &ElasticModel::grid)
        // numpy zero-copy views (read-write; C-contiguous, shape=[ntz, ntx])
        .def_property("vp",
            [](py::object self) {
                auto& m = self.cast<ElasticModel&>();
                return vec_to_numpy<float>(self, m.vp,
                    {m.grid.ntz, m.grid.ntx});
            }, nullptr)
        .def_property("vs",
            [](py::object self) {
                auto& m = self.cast<ElasticModel&>();
                return vec_to_numpy<float>(self, m.vs,
                    {m.grid.ntz, m.grid.ntx});
            }, nullptr)
        .def_property("rho",
            [](py::object self) {
                auto& m = self.cast<ElasticModel&>();
                return vec_to_numpy<float>(self, m.rho,
                    {m.grid.ntz, m.grid.ntx});
            }, nullptr)
        .def_property("lambda_",
            [](py::object self) {
                auto& m = self.cast<ElasticModel&>();
                return vec_to_numpy<float>(self, m.lambda,
                    {m.grid.ntz, m.grid.ntx});
            }, nullptr)
        .def_property("mu",
            [](py::object self) {
                auto& m = self.cast<ElasticModel&>();
                return vec_to_numpy<float>(self, m.mu,
                    {m.grid.ntz, m.grid.ntx});
            }, nullptr)
        .def_static("load",
            [](const std::string& vp_path,
               const std::string& vs_path,
               const std::string& rho_path,
               const GridParams& g) {
                return ElasticModel::load(vp_path, vs_path, rho_path, g);
            },
            py::arg("vp_path"), py::arg("vs_path"), py::arg("rho_path"),
            py::arg("grid"),
            "Load binary model files (raw float32, row-major nz×nx)")
        .def("save",         &ElasticModel::save,
             py::arg("prefix"),
             "Save model to binary files with given prefix")
        .def("compute_lame", &ElasticModel::compute_lame,
             "Compute lambda, mu, lambda+2mu from vp, vs, rho")
        .def("extend_pml_halos", &ElasticModel::extend_pml_halos,
             "Extend model into PML halos by replicating boundary values")
        .def("smooth",       &ElasticModel::smooth,
             py::arg("window"),
             "2D moving-average smoothing with given half-window size")
        ;

    // -----------------------------------------------------------------------
    // SourceArray
    // -----------------------------------------------------------------------
    py::class_<SourceArray>(m, "SourceArray")
        .def(py::init<>())
        .def_readwrite("ix", &SourceArray::ix)
        .def_readwrite("iz", &SourceArray::iz)
        .def("ns", &SourceArray::ns)
        ;

    // -----------------------------------------------------------------------
    // FwiEngine
    // -----------------------------------------------------------------------
    py::class_<FwiEngine>(m, "FwiEngine")
        .def(py::init<const FwiConfig&>(),
             py::arg("config"),
             "Construct engine; allocates GPU arena once")

        .def("run_inversion",
             &FwiEngine::run_inversion,
             py::arg("model"), py::arg("sources"),
             py::call_guard<py::gil_scoped_release>(),
             "Run complete multi-scale FWI. Updates model in place. "
             "Releases the GIL during CUDA kernel execution.")

        .def("compute_gradient",
             [](FwiEngine& eng,
                ElasticModel& model,
                const CpmlParams& cpml,
                py::array_t<float, py::array::c_style | py::array::forcecast> rick,
                const SourceArray& sources,
                const SeismogramBank& obs) -> std::pair<float, Gradient>
             {
                 Gradient grad;
                 float misfit = eng.compute_gradient(
                     model, cpml, rick.data(), sources, obs, grad);
                 return {misfit, std::move(grad)};
             },
             py::arg("model"), py::arg("cpml"), py::arg("rick"),
             py::arg("sources"), py::arg("obs"),
             py::call_guard<py::gil_scoped_release>(),
             "One FWI iteration: forward + adjoint. Returns (misfit, gradient).")
        ;

    // -----------------------------------------------------------------------
    // Gradient (read-only numpy views)
    // -----------------------------------------------------------------------
    py::class_<Gradient>(m, "Gradient")
        .def(py::init<>())
        .def_property_readonly("lambda_",
            [](py::object self) {
                auto& g = self.cast<Gradient&>();
                return vec_to_numpy<float>(self, g.lambda,
                    {g.grid.ntz, g.grid.ntx});
            })
        .def_property_readonly("mu",
            [](py::object self) {
                auto& g = self.cast<Gradient&>();
                return vec_to_numpy<float>(self, g.mu,
                    {g.grid.ntz, g.grid.ntx});
            })
        ;
}
