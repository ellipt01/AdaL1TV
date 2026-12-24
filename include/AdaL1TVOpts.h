#ifndef ADAL1TV_OPTS_H_
#define ADAL1TV_OPTS_H_

#include <string>
#include <vector>
#include <utility>
#include "CLI11.hpp"

class CommonOpts
{
public:
	std::string	infn;
	std::string	terrainfn;

	double		err_floor = 0.1;

	int			nx = 0;
	int			ny = 0;
	int			nz = 0;

	std::vector <double>	xx;
	std::vector <double>	yy;
	std::vector <double>	zz;

	double		exf_inc = 0.;
	double		exf_dec = 0.;
	double		mgz_inc = 0.;
	double		mgz_dec = 0.;

	double		mu = 1.;
	double		nu = -1.;
	double		upper = 0.;
	double		lower = 0.;

	double		tolerance = 1.e-3;
	size_t		maxiter = 1000;

	bool			verbose = false;	

protected:
	std::vector <double>	range_;
	std::vector <int>	numgrd_;
	std::vector <double>	incdec_;
	std::vector <double>	bounds_ = {-1., 0., 0.};
	std::pair <double, size_t>	iter_ = {1.e-3, 1000};

public:
	CommonOpts () = default;
	CommonOpts(const CommonOpts&) = delete;
    CommonOpts& operator=(const CommonOpts&) = delete;
    virtual ~CommonOpts() = default;
    
	virtual void		addTo (CLI::App &app);
	virtual void		finalize ();

};

class L1L2Opts : public CommonOpts {

public:
	double	lambda1;
	double	lambda2;
	double	alpha = -1.;
	std::vector <double>	log10_lambdas_;

public:
	L1L2Opts () = default;

	void		addTo (CLI::App &app) override;
	void		finalize () override;

};

class AdaL1TVOpts : public CommonOpts {

public:
	double		log10_lambda;
	double		lambda;
	std::string	guidefn;

	// Thresholds eps (lower bound of the effective non-zero elements, also the regularization of the
	// denominator of the adaptive weights) and the representative values M of the effective non-zero
	// elements of the guide model: 1: | beta |, 2: | D beta |  (absolute values, same units as the model).
	// Both are read from the guide model (select_eps.py) and required with -g.
	double		eps1 = 0.;
	double		eps2 = 0.;
	double		M1 = 0.;
	double		M2 = 0.;

	double		contrast = -1.;
public:
	AdaL1TVOpts () = default;

	void		addTo (CLI::App &app) override;
	void		finalize () override;

protected:
	std::vector <double>	epss_;   // -e eps1/eps2
	std::vector <double>	Ms_;     // -m M1/M2
};


#endif // ADAL1TV_OPTS_H_
