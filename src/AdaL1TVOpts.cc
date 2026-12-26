#include <iostream>
#include <sstream>
#include <cmath>
#include <vector>
#include <stdexcept>
#include "CLI11.hpp"
#include "AdaL1TVOpts.h"

// Register the options common to all inversion programs.
void
CommonOpts::addTo (CLI::App &app)
{
	app.add_option ("-f,--infile", infn, "Input magnetic anomaly data file\n"
		"Format: x(NS), y(EW), z(depth, km), f(nT) [, data error(nT)]")
		->type_name ("FILE")
		->required ();

	app.add_option ("-e,--error_floor", err_floor,
		"Error floor added to the data errors (nT): sigma = floor + err.\n"
		"Valid only when the input data file contains the error [5th column].\n")
		->capture_default_str ();

	app.add_option ("-n,--numgrd", numgrd_, "Number of grid cells: nx/ny/nz")
		->delimiter ('/')
		->expected (3)
		->required ();

	app.add_option ("-r,--range", range_, "Model space range: west/east/south/north/top/bottom (km)")
		->delimiter ('/')
		->expected (6)
		->required ();

	app.add_option ("-d,--direction", incdec_,
		"Inclination and declination of external field and magnetization:\n"
		"exf_inc/exf_dec/mgz_inc/mgz_dec")
		->delimiter ('/')
		->expected (4)
		->required ();

	app.add_option ("-p,--penalty", mu, "Penalty parameter: mu")
		->capture_default_str ();

	// Show the default values of the composite options in --help
	std::ostringstream	os;
	os << nu << "/" << lower << "/" << upper;
	app.add_option ("-b,--bounds", bounds_, "Penalty parameter nu, and lower and upper bounds: nu/lower/upper")
		->delimiter ('/')
		->expected (3)
		->default_str (os.str ());
	os.str ("");
	os.clear ();

	os << tolerance << "/" << maxiter;
	app.add_option ("-i,--iteration", iter_, "Tolerance and maximum number of iterations: tol/maxiter")
		->delimiter ('/')
		->default_str (os.str ());

	app.add_option ("-t,--terrain", terrainfn, "Terrain file")
		->type_name ("FILE");

	app.add_flag ("-v,--verbose", verbose, "Enable verbose output")
		->default_str ("false");
}

// Validate the parsed values and convert them into the final member variables.
// Must be called after CLI::App::parse().
void
CommonOpts::finalize ()
{
	// Grid size
	if (numgrd_[0] <= 0 || numgrd_[1] <= 0 || numgrd_[2] <= 0)
		throw std::runtime_error ("Number of grid cells (nx, ny, nz) must be > 0.");
	nx = numgrd_[0];
	ny = numgrd_[1];
	nz = numgrd_[2];

	// Model space range
	xx = {range_[0], range_[1]};
	yy = {range_[2], range_[3]};
	if (xx[0] >= xx[1] || yy[0] >= yy[1] || range_[4] >= range_[5])
		throw std::runtime_error ("Invalid range: must satisfy west < east, south < north, and top < bottom.");
	zz = {- range_[4], - range_[5]};

	// Directions of the external field and the magnetization
	exf_inc = incdec_[0];
	exf_dec = incdec_[1];
	mgz_inc = incdec_[2];
	mgz_dec = incdec_[3];

	// Bound constraint (active only when nu > 0)
	nu = bounds_[0];
	lower = bounds_[1];
	upper = bounds_[2];
	if (nu > 0. && upper < lower) throw std::runtime_error ("Invalid bounds: lower must not exceed upper.");

	// Convergence criteria
	tolerance = iter_.first;
	maxiter = iter_.second;
}

// Register the common options plus the L1L2-specific option (alpha).
void
L1L2Opts::addTo (CLI::App &app)
{
	CommonOpts::addTo (app);

	app.add_option ("-l,--loglambda", log10_lambdas_,
		"log10(lambda) [ with -a: lambda1=a*10^loglambda, lambda2=(1-a)*10^loglambda],\n"
		"or log10(lambda1)/log10(lambda2)")
		->delimiter ('/')
		->expected(1, 2)
		->required ();

	app.add_option ("-a,--alpha", alpha, "Mixing ratio of L1 and L2 penalties\n"
		"0 <= alpha <= 1 (only with a single -l)")
		->check(CLI::Range(0., 1.));
}

// Validate and finalize the common values (no L1L2-specific processing is needed yet).
void
L1L2Opts::finalize ()
{
	CommonOpts::finalize ();

	if (log10_lambdas_.size () == 1) {
		if (alpha < 0.) throw std::runtime_error ("-a is required when -l has a single value");
		double	lambda = std::pow (10., log10_lambdas_[0]);
		lambda1 = alpha * lambda;
		lambda2 = (1. - alpha) * lambda;
	} else {
		if (alpha >= 0.)      // -a was given (alpha is initialised to -1)
			throw std::runtime_error ("-a cannot be used with -l log10(lambda1)/log10(lambda2).");
		lambda1 = std::pow (10., log10_lambdas_[0]);
		lambda2 = std::pow (10., log10_lambdas_[1]);
	}
}

// Register the common options plus the AdaL1TV-specific options (guide model, eps, M, contrast).
void
AdaL1TVOpts::addTo (CLI::App &app)
{
	CommonOpts::addTo (app);

	app.add_option ("-l,--loglambda", log10_lambda, "Regularization parameter: log10(lambda)")
		->delimiter ('/')
		->required ();

	app.add_option ("-g,--guide", guidefn,
		"Guide model file name.\n"
		"If not specified, the -e, -m and -c options are ignored and plain L1TV is performed.")
		->type_name ("FILE");
/*
	app.add_option ("-e,--eps", epss_,
		"Thresholds of the effective non-zero elements: eps1/eps2\n"
		"(eps1 for |beta|, eps2 for |D beta| of the guide model, absolute values in the units of the model).\n"
		"Also used as the regularization of the denominator of the adaptive weights.\n"
		"Required with -g.")
		->delimiter ('/')
		->expected (2)
		->type_name ("EPS1/EPS2");
*/
/*
	app.add_option ("-m,--repr", Ms_,
		"Representative values of the effective non-zero elements: M1/M2\n"
		"(M1 for |beta|, M2 for |D beta| of the guide model, absolute values in the units of the model).\n"
		"Required with -g.")
		->delimiter ('/')
		->expected (2)
		->type_name ("M1/M2");
*/

	app.add_option ("-k,--km", km,
		"Ratio of eps to the median of the non-zero |beta^guide|: eps = km * median [10]")
		->type_name ("FLOAT")
		->capture_default_str ();

	app.add_option ("-c,--contrast", contrast, "Contrast ratio R between zero and non-zero grid cells\n"
		"(weight exponent gamma = ln R / ln (M / eps) for each block; R = 1: no adaptation).\n"
		"If <= 0 is specified, weight exponent gamma is set to 1.\n"
		"Used only when -g is specified.")
		->capture_default_str ();
}

// Validate the common values and unpack eps1, eps2, M1, M2.
void
AdaL1TVOpts::finalize ()
{
	CommonOpts::finalize ();
	lambda = std::pow (10., log10_lambda);

/*
	if (!guidefn.empty ()) {
		if (epss_.size () != 2) throw std::runtime_error ("-e eps1/eps2 is required with -g.");
		if (Ms_.size () != 2) throw std::runtime_error ("-m M1/M2 is required with -g.");
		eps1 = epss_[0];
		eps2 = epss_[1];
		M1 = Ms_[0];
		M2 = Ms_[1];
		if (eps1 <= 0. || eps2 <= 0.) throw std::runtime_error ("-e: eps1 and eps2 must be > 0.");
		if (M1 <= eps1 || M2 <= eps2) throw std::runtime_error ("-m: M1 and M2 must be larger than eps1 and eps2.");
	}
*/
	if (km <= 0.)
		throw std::runtime_error ("-k: km must be > 0.");
	if (contrast > 0. && contrast < 1.)
		throw std::runtime_error ("-c: contrast must be >= 1 (R < 1 would penalize large elements more than zero ones).");
}
