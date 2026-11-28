#ifndef PP_CORE_POWERCELLS_H
#define PP_CORE_POWERCELLS_H

#include <string>
#include <vector>

namespace PP
{

class Domain;

// Integrated quantities of the power cells V_i = cell_i ∩ domain.
struct PowerCells
{
    // Facet A_ij shared by two neighbor cells (a segment in 2D, a polygon
    // in 3D).
    struct Facet
    {
        int                 _i = 0;     // first site, i < j
        int                 _j = 0;     // second site
        double              _area = 0.0;  // measure A_ij (length in 2D)
        std::vector<double> _centroid;    // c_ij = 1/A_ij ∫_{A_ij} x dA, dim values
        // Central second moment ∫_{A_ij} (x - c_ij)(x - c_ij)^T dA,
        // dim x dim row-major. With the centroid it gives every facet
        // integral of the centroid-constraint Hessians, e.g.
        //   ∫ (x - a)(x - b)^T = secondMoment + A (c - a)(c - b)^T.
        std::vector<double> _secondMoment;
    };

    // Free surface of a cell (Domain::HasFreeSurface()): its boundary on the
    // sphere of radius sqrt(lambda_i) about its site (arcs in 2D), with the
    // same moments as a facet.
    struct Surface
    {
        int                 _i = 0;
        double              _area = 0.0;
        std::vector<double> _centroid;
        std::vector<double> _secondMoment;
    };

    int                 _dim = 0;
    std::vector<double> _volumes;        // V_i (area in 2D)
    std::vector<double> _centroids;      // c_i, dim per site (site position if V_i = 0)
    std::vector<double> _secondMoments;  // M_i = ∫_{V_i} |x - q_i|^2 dx
    std::vector<Facet>  _facets;         // pairs of neighbor cells
    std::vector<Surface> _surfaces;      // free surfaces, one per cell that has one

    int GetNumEmptyCells() const;
};

// Computes the power cells of weighted sites, clipped to domain, and
// their volumes, centroids, second moments and shared facets. The power
// distance of x to site i is |x - sites_i|^2 - weights_i. With a free
// surface (Domain::HasFreeSurface()), each cell is also clipped by the ball
// of radius sqrt(weights_i) about its site (empty if weights_i <= 0): the
// air is a site of constant power distance 0.
//
// sites   dim doubles per site (dim = domain.GetDimension())
// weights 1 double per site
bool ComputePowerCells(
    const Domain& domain,
    const std::vector<double>& sites,
    const std::vector<double>& weights,
    PowerCells& out,
    std::string& err);

// Weight R^2 of the ball of volume V in dim dimensions: with a free surface,
// the weight at which an isolated cell has volume V (zero weights are empty
// balls). The default start of the weights of the solves and integrators.
double GetIsolatedBallWeight(double volume, int dim);

// Default initial weights of power diagrams with the prescribed volumes on
// domain: zeros (the Voronoi diagram), or GetIsolatedBallWeight() of each
// volume with a free surface.
std::vector<double> GetDefaultWeights(const Domain& domain, const std::vector<double>& volumes);

} // namespace PP

#endif // PP_CORE_POWERCELLS_H
