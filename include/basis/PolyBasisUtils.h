#pragma once

#include <map>
#include <memory>
#include <utility>
#include <string>
#include <vector>
#include <torch/torch.h>

#include "config/Args.h"
#include "basis/BasisStats.h"
#include "basis/LegendreBasisBuilder.h"
#include "data/LoadedDomain.h"
#include "pdes/PDEUtils.h"

struct PolyBasisBuildResult {
    std::map<std::string, torch::Tensor> bases;
    torch::Tensor basis_indices;
    std::shared_ptr<const LegendreBasisBuilder> builder;  // evaluates the same basis at any X
};

// Number of derivative orders a periodic_legendre basis makes periodic: the requested order,
// or for 0 the PDE's highest spatial derivative order, so that u, u_x, ... up to one below it
// match across the boundary (kdv: u_xxx -> 3, kuramoto_sivashinsky: u_xxxx -> 4, else 2).
inline int resolvePeriodicBasisOrder(const std::string& pde_problem, int requested_order) {
    TORCH_CHECK(requested_order >= 0, "periodic_basis_order must be >= 0.");
    if (requested_order > 0) return requested_order;
    if (pde_problem == "kdv") return 3;
    if (pde_utils::isKuramotoProblemName(pde_problem)) return 4;
    return 2;
}

// The recombination settings for `poly_args` on `domain`: off for the plain Legendre basis,
// otherwise periodic in the domain's periodic dimensions (periodicDerivativeDims).
inline PeriodicRecombination periodicRecombinationFor(const LoadedPDEDomain& domain,
                                                      const PolyLayerArgs& poly_args) {
    if (poly_args.basis_typ != BasisType::PeriodicLegendre) return {};
    TORCH_CHECK(domain.bnd_typ == "periodic",
                "basis_typ=periodic_legendre requires bnd_typ=periodic, got bnd_typ=", domain.bnd_typ, ".");
    return PeriodicRecombination{periodicDerivativeDims(domain.dim),
                                 resolvePeriodicBasisOrder(domain.pde_problem, poly_args.periodic_basis_order)};
}

// With derivative_bases=false (the naive PANN baseline) only the value bases and the
// preconditioners are built; the model differentiates the basis with autograd instead.
inline PolyBasisBuildResult buildPolyBases(LoadedPDEDomain* domain,
                                           const PolyLayerArgs& poly_args,
                                           const std::vector<std::vector<double>>& domain_bounds,
                                           torch::Device device,
                                           torch::Dtype dtype,
                                           bool poly_precond,
                                           bool verbose=false,
                                           bool derivative_bases=true) {
    TORCH_CHECK(poly_args.basis_typ == BasisType::Legendre ||
                    poly_args.basis_typ == BasisType::PeriodicLegendre,
                "Only the legendre and periodic_legendre bases are supported.");
    TORCH_CHECK(poly_args.basis_gen_typ == BasisGenType::TotalDegree,
                "Legendre basis requires basis_gen_typ='totaldegree'.");
    TORCH_CHECK(poly_args.basis_typ == BasisType::PeriodicLegendre || poly_args.periodic_basis_order == 0,
                "periodic_basis_order is only used with basis_typ=periodic_legendre.");
    const int input_dim = domain_bounds.empty() ? domain->dim : static_cast<int>(domain_bounds.size());
    auto builder = std::make_shared<const LegendreBasisBuilder>(input_dim,
                               poly_args.ell,
                               poly_args.basis_gen_typ,
                               poly_args.totaldegree_inds_dir,
                               domain_bounds,
                               device,
                               dtype,
                               periodicRecombinationFor(*domain, poly_args));
    const LegendreBasisBuilder& basis = *builder;
    if (verbose) {
        basis.printConfiguredSummary();
    }
    if (basis.getPeriodicRecombination().enabled()) {
        basis.checkPeriodicBoundaryPairs(domain->getBndNodesA(), domain->getBndNodesB());
    }

    std::map<std::string, torch::Tensor> bases;
    torch::Tensor X_col = domain->getColNodes();
    bases["P_col"] = basis.buildBasis(X_col).detach().to(device, dtype);

    if (poly_precond) {
        bases["K_col"] = polyPreconditioner(bases["P_col"]).detach().to(device, dtype);
    }

    torch::Tensor X_test = domain->getTestingNodes();
    bases["P_test"] = basis.buildBasis(X_test).detach().to(device, dtype);

    if (!derivative_bases) {
        // Nothing to precompute: autograd differentiates the model.
    } else if (domain->pde_problem == "poisson" || domain->pde_problem == "allencahn") {
        bases["P_pde"] = basis.buildBasisPDE(X_col).detach().to(device, dtype);
    } else if (domain->pde_problem == "kdv") {
        if (X_col.size(1) >= 1) {
            bases["P_col_dx"] = basis.buildBasisDx(X_col, 0).detach().to(device, dtype); // dt
        }
        if (X_col.size(1) >= 2) {
            bases["P_col_dy"] = basis.buildBasisDx(X_col, 1).detach().to(device, dtype); // dx
            bases["P_col_dxxx"] = basis.buildBasisDxxx(X_col, 1).detach().to(device, dtype); // dxxx
        }
    } else if (pde_utils::isKuramotoProblemName(domain->pde_problem)) {
        if (X_col.size(1) >= 1) {
            bases["P_col_dx"] = basis.buildBasisDx(X_col, 0).detach().to(device, dtype); // dt
        }
        if (X_col.size(1) >= 2) {
            bases["P_col_dy"] = basis.buildBasisDx(X_col, 1).detach().to(device, dtype); // dx
            bases["P_col_dyy"] = basis.buildBasisDxx(X_col, 1).detach().to(device, dtype); // dxx
            bases["P_col_dxxxx"] = basis.buildBasisDxxxx(X_col, 1).detach().to(device, dtype); // dxxxx
        }
    } else if (domain->pde_problem == "greyscott") {
        if (X_col.size(1) >= 1) {
            bases["P_col_dx"] = basis.buildBasisDx(X_col, 0).detach().to(device, dtype); // dt
        }
        if (X_col.size(1) >= 3) {
            bases["P_col_dxx"] = basis.buildBasisDxx(X_col, 1).detach().to(device, dtype); // dxx
            bases["P_col_dyy"] = basis.buildBasisDxx(X_col, 2).detach().to(device, dtype); // dyy
        }
    }

    if (domain->initial_cond) {
        torch::Tensor X_ic = domain->getICNodes();
        bases["P_ic"] = basis.buildBasis(X_ic).detach().to(device, dtype);
        if (poly_precond) {
            bases["K_ic"] = polyPreconditioner(bases["P_ic"]).detach().to(device, dtype);
        }
    }

    if (domain->bnd_typ == "periodic") {
        torch::Tensor X_min = domain->getBndNodesA();
        torch::Tensor X_max = domain->getBndNodesB();
        bases["P_bnd_min"] = basis.buildBasis(X_min).detach().to(device, dtype);
        bases["P_bnd_max"] = basis.buildBasis(X_max).detach().to(device, dtype);
        if (poly_precond) {
            bases["K_bnd_min"] = polyPreconditioner(bases["P_bnd_min"]).detach().to(device, dtype);
            bases["K_bnd_max"] = polyPreconditioner(bases["P_bnd_max"]).detach().to(device, dtype);
        }

        const std::vector<int> periodic_dims = periodicDerivativeDims(domain->dim);

        for (int deriv_dim : periodic_dims) {
            if (!derivative_bases) break;
            const std::string min_key = "P_bnd_min_d" + std::to_string(deriv_dim);
            const std::string max_key = "P_bnd_max_d" + std::to_string(deriv_dim);
            bases[min_key] = basis.buildBasisDx(X_min, deriv_dim).detach().to(device, dtype);
            bases[max_key] = basis.buildBasisDx(X_max, deriv_dim).detach().to(device, dtype);
        }

    } else if (domain->bnd_typ == "dirichlet") {
        torch::Tensor X_bnd = domain->getBndNodes();
        bases["P_bnd"] = basis.buildBasis(X_bnd).detach().to(device, dtype);
        if (poly_precond) {
            bases["K_bnd"] = polyPreconditioner(bases["P_bnd"]).detach().to(device, dtype);
        }
    }

    return PolyBasisBuildResult{std::move(bases), basis.getIndices().detach().to(torch::kLong).cpu(),
                                std::move(builder)};
}
