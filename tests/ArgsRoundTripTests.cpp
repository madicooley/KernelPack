#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/catch_approx.hpp>

#include <sstream>
#include <stdexcept>
#include <string>

#include "config/Args.h"

// Test: Args basis enum parsing and formatting round-trip
TEST_CASE("Args basis enum parsing and formatting round-trip", "[args]") {
    REQUIRE(parseBasisType("legendre") == BasisType::Legendre);
    REQUIRE(parseBasisGenType("totaldegree") == BasisGenType::TotalDegree);

    REQUIRE(toString(BasisType::Legendre) == "legendre");
    REQUIRE(toString(BasisGenType::TotalDegree) == "totaldegree");

    REQUIRE_THROWS_WITH(parseBasisType("bad_basis"),
                        Catch::Matchers::ContainsSubstring("Invalid basis_typ"));
    REQUIRE_THROWS_WITH(parseBasisGenType("bad_gen"),
                        Catch::Matchers::ContainsSubstring("Invalid basis_gen_typ"));
    REQUIRE_THROWS_WITH(parseBasisGenType("tensorproduct"),
                        Catch::Matchers::ContainsSubstring("Invalid basis_gen_typ"));
}

// Test: ModelConfig applyCommon copies shared fields
TEST_CASE("ModelConfig applyCommon copies shared fields", "[args]") {
    ModelConfig base;
    base.input_dim = 3;
    base.output_dim = 2;
    base.verbose = true;
    base.input_norm_type = "standardize";
    base.fourier_feat_embedd = true;
    base.periodic_feat_embedd = true;
    base.embedding.input_dim = 3;
    base.embedding.embed_dim = 9;
    base.embedding.fourier_feat_scale = 2.5f;
    base.embedding.axes = {true, false, true};
    base.embedding.periods = {1.0f, 2.0f, 3.0f};
    base.domain_bounds = {{-1.0, 1.0}, {0.0, 2.0}, {-2.0, 2.0}};

    ModelConfig copy;
    copy.applyCommon(base);

    REQUIRE(copy.input_dim == 3);
    REQUIRE(copy.output_dim == 2);
    REQUIRE(copy.verbose);
    REQUIRE(copy.input_norm_type == "standardize");
    REQUIRE(copy.fourier_feat_embedd);
    REQUIRE(copy.periodic_feat_embedd);
    REQUIRE(copy.embedding.embed_dim == 9);
    REQUIRE(copy.embedding.axes.size() == 3);
    REQUIRE(copy.embedding.periods[2] == Catch::Approx(3.0f));
    REQUIRE(copy.domain_bounds.size() == 3);
}

// Test: Args-family print methods include key sections
TEST_CASE("Args-family print methods include key sections", "[args]") {
    NeuralNetArgs nn_args;
    nn_args.layers = {2, 8, 1};

    PolyLayerArgs poly_args;
    poly_args.ell = 3;
    poly_args.totaldegree_inds_dir = "tmp_inds";

    PolyNetArgs polynet_args;
    polynet_args.neuralnet_args = nn_args;
    polynet_args.polylayer_args = poly_args;
    polynet_args.orth_typ = "A";
    polynet_args.orth_strength = 0.25f;

    ModelConfig model_cfg;
    model_cfg.model_type = "polynn";
    model_cfg.layers = {2, 8, 1};
    model_cfg.arch = polynet_args;
    model_cfg.domain_bounds = {{-1.0, 1.0}, {-1.0, 1.0}};

    Args args;
    args.dim = 2;
    args.seed = 123;
    args.model_args = model_cfg;

    std::ostringstream os;
    args.print(os);
    const std::string out = os.str();

    REQUIRE(out.find("[Args]") != std::string::npos);
    REQUIRE(out.find("[DomainConfig]") != std::string::npos);
    REQUIRE(out.find("[ModelConfig]") != std::string::npos);
    REQUIRE(out.find("[TrainingConfig]") != std::string::npos);
    REQUIRE(out.find("[PolyNetArgs]") != std::string::npos);
    REQUIRE(out.find("orth_typ") != std::string::npos);
}
