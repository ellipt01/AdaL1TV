#ifndef _ADMM_ADA_L1_TV_H_
#define _ADMM_ADA_L1_TV_H_

/*
	ADMM_AdaL1TV: ADMM solver for adaptive L1-TV regularization.

	Objective:
	    minimize   (1/2) * ||X * beta - y||_2^2 + lambda * Σ_i w_i |D_i * beta|

	Features:
	- Adaptive weights for differential operators
	- 3D derivative operators Dx, Dy, Dz
	- Linear solvers: SMW or CG (with optional diagonal preconditioning)
 */
class ADMM_AdaL1TV : public ADMM {

	size_t		k_ = 4; // dim(D) = k * n × n  (identity + Dx + Dy + Dz)

	double		lambda_ = 0.; // regularization parameter for L1 norm penalty

	// Adaptive weights for differential operators (length = n)
	double		*adap_w_ = nullptr;

	size_t		nx_ = 0;
	size_t		ny_ = 0;
	size_t		nz_ = 0;

	// Differential operators
	mm_real		*Dx_ = nullptr;
	mm_real		*Dy_ = nullptr;
	mm_real		*Dz_ = nullptr;
	/*
		P = mu * D.T * D + (mu + nu) * I
		    = mu * (Dx.T * Dx + Dy.T * Dy + Dz.T * Dz) + (mu + nu) * I
	*/
	bool			P_is_modified_ = false;
	mm_real		*P_ =  nullptr;  // A symmetric sparse matrix P = mu * D.T * D + (mu + nu) * I
	mm_real		*invP_XT_ = nullptr;  // Solution of a linear system X.T = inv(P) * invP_XT
	PardisoSolver	*solverP_ = nullptr;  // Pardiso solver for linear system P * x = b

	mm_real		*d_ = nullptr; // d = D * beta, dim(d) = k * n

	// Temporary vector of size k * n
	mm_real		*tmp_kn_ = nullptr;

	DiffOp		*diff_ = nullptr;

public:
	ADMM_AdaL1TV (size_t m, size_t n, double lambda);
	~ADMM_AdaL1TV ();

	// Set the adaptive weights from the guide model:  w_j = ( M / ( |d_j| + eps ) )^gamma,
	// d = [ I, Dx, Dy, Dz ] * guide_model (sensitivity weighted).
	// eps and M are determined from the guide model inside this function:
	//   eps = km * median of the non-zero | beta^guide |  (common to both blocks; the upper limit of the
	//         zero level, also used as the regularization of the denominator)
	//   M1  : mass-weighted median of the | beta | elements exceeding eps  (block of | beta |)
	//   M2  : same for the | D * beta | elements                            (block of the TV terms)
	//   gamma = ln (contrast) / ln (M / eps)   (contrast = 1: no adaptation, contrast = 0: gamma = 1)
	void		setAdaptiveWeighting (double contrast, double km, const mm_real *guide_model);

	// Set TV regularization parameters and differential operators
	void		setTVRegularization (double mu, size_t nx, size_t ny, size_t nz);

	// Apply initial model
	void		applyInitialModel (const mm_real *beta);

	// Run ADMM iterations until convergence
	size_t	solve (size_t maxiter, double tol);

	// Return d = [I, Dx, Dy, Dz]^T * beta
	mm_real	*getRegularizationVector () { return d_; }

	// Export the evaluation of the objective function at the current model:
	// misfit and penalty.
	void		exportObjective (FILE *stream, bool header = false);

protected:
	// One ADMM iteration
	void		iterate ();

	// Update primal and dual vectors
	void		update_rhs ();     // update right-hand side vector b
	void		update_beta ();    // update solution vector beta
	void		update_slack_s (); // update slack vector s
	void		update_dual_u ();  // update dual vector u

	// Evaluate primal and dual residuals
	double	eval_residuals ();

	// eps = km * median (|beta^guide|), the median over the non-zero elements.
	double	eval_epsilon (const mm_real *guide_model, double km);
	// M1, M2: mass-weighted medians of the elements exceeding eps
	void		eval_mass_median_of_structure (const mm_real *d, double eps, double *M1, double *M2);

	// Export adaptive weights to files
	void		export_adaptive_weight_ ();

private:
	// Apply linear operator D: returns vector of size k * n
	mm_real	*D_dot_y (const mm_real *y);

	// Apply transpose D.T: returns vector of size n
	mm_real	*DT_dot_y (const mm_real *y);

	// SMW solver related
	void		factorize_C (); // C = I + X * Pi * X.T
	void		factorize_P (); // P = mu * D.T * D + nu * I
	void		solve_with_SMW (mm_real *b, mm_real *x);
};

#endif // _ADMM_ADA_L1_TV_H_
