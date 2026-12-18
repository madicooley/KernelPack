#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>

// Writes a [rows, cols] float64 tensor as a .pt file (torch::save format),
// which is what LoadedPDEDomain reads.
inline void writeMatrixFixture(const std::filesystem::path& path,
                               std::uint32_t rows,
                               std::uint32_t cols,
                               const std::vector<double>& values) {
    if (values.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols)) {
        throw std::runtime_error("writeMatrixFixture: shape mismatch.");
    }
    auto t = torch::tensor(values, torch::TensorOptions().dtype(torch::kFloat64))
                 .view({static_cast<int64_t>(rows), static_cast<int64_t>(cols)});
    torch::save(t, path.string());
}

inline std::filesystem::path makeTempRoot(const std::string& name) {
    const auto root = std::filesystem::temp_directory_path() / "pann_smoke_tests" / name;
    std::filesystem::create_directories(root);
    return root;
}

inline void writeForwardPDEFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 1) {
    std::filesystem::create_directories(loader_dir);
    const std::string prefix =
        "fixture_pdeproblem-poisson_tstfunc-test5_bndtyp-dirichlet_smpl-equispaced_domtyp-box";
    const std::string n = std::to_string(ncol);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_fTrain.pt"),    ncol, 1, std::vector<double>(ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uTrain.pt"),    ncol, 1, std::vector<double>(ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"),                 ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"),                 ncol, 1, std::vector<double>(ncol, 0.0));
}

inline void writeAllenCahnFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 1) {
    std::filesystem::create_directories(loader_dir);
    const std::string prefix =
        "fixture_pdeproblem-allencahn_tstfunc-test6_bndtyp-dirichlet_smpl-equispaced_domtyp-box";
    const std::string n = std::to_string(ncol);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_fTrain.pt"),    ncol, 1, std::vector<double>(ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uTrain.pt"),    ncol, 1, std::vector<double>(ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"),                 ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"),                 ncol, 1, std::vector<double>(ncol, 0.0));
}

inline void writeKdvFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 2) {
    std::filesystem::create_directories(loader_dir);
    const std::string prefix =
        "fixture_pdeproblem-kdv_tstfunc-test7_bndtyp-periodic_smpl-equispaced_domtyp-box";
    const std::string n = std::to_string(ncol);

    std::vector<double> xcol{
        0.0, -0.5,
        0.8,  0.25
    };
    std::vector<double> xbnd_min{
        0.0, -1.0,
        1.0, -1.0
    };
    std::vector<double> xbnd_max{
        0.0,  1.0,
        1.0,  1.0
    };
    std::vector<double> xic{
        0.0, -0.5,
        0.0,  0.5
    };
    std::vector<double> xtest{
        0.0, -1.0,
        1.0,  1.0
    };

    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, 2, xcol);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_fTrain.pt"),    ncol, 1, {0.1, -0.2});
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrainMin.pt"), ncol, 2, xbnd_min);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrainMax.pt"), ncol, 2, xbnd_max);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XicTrain.pt"), ncol, 2, xic);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uicTrain.pt"), ncol, 1, {0.5, -0.25});
    writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"), ncol, 2, xtest);
    writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"), ncol, 1, {0.0, 0.0});
}

inline void writeKuramotoFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 2) {
    std::filesystem::create_directories(loader_dir);
    const std::string prefix =
        "fixture_pdeproblem-kuramoto_sivashinsky_tstfunc-test8_bndtyp-periodic_smpl-equispaced_domtyp-box";
    const std::string n = std::to_string(ncol);

    std::vector<double> xcol{
        0.1, -0.75,
        0.9,  0.4
    };
    std::vector<double> xbnd_min{
        0.1, -1.0,
        0.9, -1.0
    };
    std::vector<double> xbnd_max{
        0.1,  1.0,
        0.9,  1.0
    };
    std::vector<double> xic{
        0.0, -0.6,
        0.0,  0.6
    };
    std::vector<double> xtest{
        0.0, -1.0,
        1.0,  1.0
    };

    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, 2, xcol);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_fTrain.pt"),    ncol, 1, {0.0, 0.0});
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrainMin.pt"), ncol, 2, xbnd_min);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrainMax.pt"), ncol, 2, xbnd_max);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XicTrain.pt"), ncol, 2, xic);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uicTrain.pt"), ncol, 1, {0.2, -0.1});
    writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"), ncol, 2, xtest);
    writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"), ncol, 1, {0.0, 0.0});
}

inline void writeRegressionFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 1) {
    std::filesystem::create_directories(loader_dir);
    const std::string n = std::to_string(ncol);
    const std::vector<std::string> prefixes = {
        "fixture_pdeproblem-none_tstfunc-test4_bndtyp-none_smpl-equispaced_domtyp-box"
    };
    for (const auto& prefix : prefixes) {
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_fTrain.pt"),    ncol, 1, std::vector<double>(ncol, 0.0));
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uTrain.pt"),    ncol, 1, std::vector<double>(ncol, 1.0));
        writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"),                 ncol, 2, std::vector<double>(2 * ncol, 0.0));
        writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"),                 ncol, 1, std::vector<double>(ncol, 1.0));
    }
}

// Regression data as the bundled datasets store it: no fTrain, and a distinct value in
// every row so that misaligned batches are detectable. Row i has X = (i, -i), u = 10 + i.
inline void writeDistinctRegressionFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol,
                                              const std::string& test_func = "test4") {
    std::filesystem::create_directories(loader_dir);
    const std::string prefix =
        "fixture_pdeproblem-none_tstfunc-" + test_func + "_bndtyp-none_smpl-equispaced_domtyp-box";
    const std::string n = std::to_string(ncol);
    std::vector<double> x, u;
    for (std::uint32_t i = 0; i < ncol; ++i) {
        x.push_back(static_cast<double>(i));
        x.push_back(-static_cast<double>(i));
        u.push_back(10.0 + i);
    }
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, 2, x);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uTrain.pt"),    ncol, 1, u);
    writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"),                 ncol, 2, x);
    writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"),                 ncol, 1, u);
}

inline std::filesystem::path writeTotalDegreeIndicesD2M2(const std::filesystem::path& root) {
    std::filesystem::create_directories(root);
    const auto path = root / "totaldegree_inds_D2_M2.txt";
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("writeTotalDegreeIndicesD2M2: failed to open file.");
    }
    out << "0 0\n";
    out << "1 0\n";
    out << "0 1\n";
    out.close();
    return path;
}

inline std::filesystem::path writePolyLayerTotalDegreeIndicesD3M2(const std::filesystem::path& root) {
    std::filesystem::create_directories(root);
    const auto path = root / "totaldegree_inds_D3_M2.txt";
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("writePolyLayerTotalDegreeIndicesD3M2: failed to open file.");
    }
    out << "0 0 0\n";
    out << "1 0 0\n";
    out << "0 1 0\n";
    out << "0 0 1\n";
    out.close();
    return path;
}
