# -*- coding: utf-8 -*-
"""
Created on Mon Dec 02 2024  15:25:00

Copyright (c) 2024 University of Strasbourg
Author: Massyl Moudoud <mmoudoud@unistra.fr>
Contributor(s) : Céline Meillier <meillier@unistra.fr>, Vincent Mazet <vincent.mazet@unistra.fr>

This work has been supported by the ANR project DynaSTI: ANR-22-CE45-0008

This software is governed by the CeCILL  license under French law and
abiding by the rules of distribution of free software.  You can  use,
modify and/ or redistribute the software under the terms of the CeCILL
license as circulated by CEA, CNRS and INRIA at the following URL
"http://www.cecill.info".

As a counterpart to the access to the source code and  rights to copy,
modify and redistribute granted by the license, users are provided only
with a limited warranty  and the software's author,  the holder of the
economic rights,  and the successive licensors  have only  limited
liability.

In this respect, the user's attention is drawn to the risks associated
with loading,  using,  modifying and/or developing or reproducing the
software by the user in light of its specific status of free software,
that may mean  that it is complicated to manipulate,  and  that  also
therefore means  that it is reserved for developers  and  experienced
professionals having in-depth computer knowledge. Users are therefore
encouraged to load and test the software's suitability as regards their
requirements in conditions enabling the security of their systems and/or
data to be ensured and,  more generally, to use and operate it in the
same conditions as regards security.

The fact that you are presently reading this means that you have had
knowledge of the CeCILL license and that you accept its terms.
"""

import numpy as np

# to check correct data type
import collections.abc
import numbers

import sys

functionPath = "../"
sys.path.append(functionPath)

from Estimation_D.FISTA_D import FISTA_D
from Estimation_A.FISTA_A import FISTA_A


def rescale_D_A(D, A):
    beta = np.max(np.abs(D), axis=0, keepdims=True)
    beta[np.isclose(beta, 0)] = 1

    return D / beta, A * beta.T


def gamma_hat(
    D, A, lambda_L1_D, lambda_L1_A, lambda_TV_A, j, k, q=1, r=1, gamma_prev=None
):
    """
    j: regularization function on D
    k: regularization function on A
    q: degree of homogenetity for D: j(gamma*D) = (gamma**q) * j(D)
    q: degree of homogenetity for A: j(gamma*A) = (gamma**r) * k(A)
    """

    P = D.shape[1]

    # check if lambda_l1 is scalar or vector
    if isinstance(lambda_L1_A, numbers.Real):
        lambda_L1_A = np.ones(P) * lambda_L1_A
    if isinstance(lambda_TV_A, numbers.Real):
        lambda_TV_A = np.ones(P) * lambda_TV_A
    if isinstance(lambda_L1_D, numbers.Real):
        lambda_L1_D = np.ones(P) * lambda_L1_D

    if gamma_prev is not None:
        gamma = gamma_prev.copy()
    else:
        gamma = np.zeros(P)

    for fcu in range(P):
        norm_D = j(D[:, fcu])
        norm_A = k(A[fcu, :], lambda_L1_A[fcu], lambda_TV_A[fcu])

        if norm_A < 1e-12 or np.isclose(lambda_L1_A[fcu], 0):
            if gamma_prev is None:
                gamma[fcu] = 0
            else:
                gamma[fcu] = 1
            continue
        elif norm_D < 1e-12 or np.isclose(lambda_L1_D[fcu], 0):
            if gamma_prev is None:
                gamma[fcu] = 0
            else:
                gamma[fcu] = 1
            continue

        tmp = (q * lambda_L1_D[fcu] * norm_D) / (r * lambda_L1_A[fcu] * norm_A)
        gamma[fcu] = np.sqrt(tmp) if (q + r == 2) else tmp ** (1 / (r + q))

    return gamma


def joint_estimation_A_D_vector_AMORS(
    Cvec,
    D_tilde,
    max_iter,
    param_D,
    param_A,
    D_init=None,
    ret_err=False,
    C_VT=None,
    D_VT=None,
    A_VT=None,
):
    """
    Performs joint estimation of matrices A and D with the alternating optmization method

    Inputs:
        Cvec: R x T matrix of vectorized correlation matrices.
                R: Number of pairs of regions
                T: Number of windows
        D_tilde: R x P binary matrix. The support of the dictionary D
                P: Number of FCU
        max_iter: maximum number of iterations of the main optimization algorithm
        param_A: Dictionary of parameters to A optimization step with sunsalTV
                { "lambda_l1" , "maxIter" ,  "lambda_TV" }
                (see FISTA_A for details)
        param_D: Dictionary of parameters to D optimization step with ADMM
                {"rho" , "maxIter" }
        D_init : Initialization of D, if None, D_tilde is used
        ret_err: If True retruns the estimation error for each iteration
        C_VT   : Ground truth correlation matrix (when run on simulation data)
        D_VT   : Ground truth dictionary
        A_VT   : Ground truth activation matrix

    Outputs:
        D_est : Estimated Dictionary
        A_est : Estimated Activation A
        err   : Convergence of the reconstruction error  ||Cvec _ D_est * A_est||F
    """

    # extract parameters for D and A steps:
    # for D
    lambda_l2_D = param_D["lambda_l2"]
    maxIter_D = param_D["maxIter"]
    # for A
    lambda_l1_A = param_A["lambda_l1"]
    lambda_TV_A = param_A["lambda_TV"]
    maxIter_A = param_A["maxIter"]

    if ret_err:
        err = np.zeros((max_iter, 4))

    converged = False

    # number of pairs of ROI and FCUs
    E, P = D_tilde.shape
    # number of timepoints (windows)
    T = Cvec.shape[1]

    # initialize D
    if D_init is None:
        D_est = D_tilde.copy()
    else:
        D_est = D_init.copy()

    # keep scaling factor
    gamma = np.ones((max_iter + 1, P))  # one gamma per FCU

    # intialize rescaling factor
    rescaling_factor = np.ones((P, 1))

    # define degree of homogeneity of regularizations
    # For D L2 norm
    # J_D = lambda x: np.sum(x**2)
    J_D = lambda x: np.mean(x**2)
    q = 2  # for D l2

    # For A L1 norm + TV
    # K_A = lambda x: np.sum(np.abs(x)) + (lambda_TV_A/lambda_l1_A) * np.sum(np.abs(np.diff(x)))
    def K_A(x, lambda_l1, lambda_TV):
        return np.mean(np.abs(x)) + (lambda_TV / lambda_l1) * np.mean(
            np.abs(np.diff(x))
        )

    r = 1  # for A L1

    epsi = 1e-5

    # initialize A
    A_est = np.zeros((P, T))


    
    
    gamma_init = np.ones(P)
    
    # Initialization of Gamma
    
    # Set limit for gamma init loop
    init_iters = 0
    max_init_iters = 2000
    
    for init_iters in range(max_init_iters):
        break
        gamma_prev = gamma_init.copy()
        
        A_est = FISTA_A(
                D_est,
                Cvec,
                A_est,
                lambda_l1=lambda_l1_A,
                lambda_TV=lambda_TV_A,
                maxIter=maxIter_A,
            )
        
        # update scaling factor
        gamma_init = gamma_hat(
            D_est,
            A_est,
            lambda_l2_D,
            lambda_l1_A,
            lambda_TV_A,
            J_D,
            K_A,
            q=2,
            r=1,
            gamma_prev=gamma_prev,
        )
        
        # Correct scale factor
        D_est = D_init/ gamma_init
        
        # If gama converged stop
        if np.max(np.abs(np.log(gamma_init / gamma_prev))) < epsi :
            break
    
    # After init
    gamma[0, :] = gamma_init
    
    # AM optimization
    
    for k in range(max_iter):
        # keep previous estimate
        A_prev = A_est.copy()
        D_prev = D_est.copy()

        # A steps
        
        # Optimize A
        A_est = FISTA_A(
            D_est,
            Cvec,
            A_est,
            lambda_l1=lambda_l1_A,
            lambda_TV=lambda_TV_A,
            maxIter=maxIter_A,
        )

        # update scaling factor
        gamma_intermediate = gamma_hat(
            D_est,
            A_est,
            lambda_l2_D,
            lambda_l1_A,
            lambda_TV_A,
            J_D,
            K_A,
            q=2,
            r=1,
            gamma_prev=gamma[k, :],
        )

        # Correct scale factor
        D_est = D_est/ gamma_intermediate
        A_est = A_est * gamma_intermediate[:, np.newaxis]
        
        # D step
        
        # optimize D
        D_est = FISTA_D(
            C=Cvec,
            D_tilde=D_tilde,
            D_init=D_est,
            A=A_est * (gamma_intermediate[:, np.newaxis]),
            lambda_l2=lambda_l2_D,
            maxIter=maxIter_D,
        )

        

        # update scaling factor
        gamma[k + 1, :] = gamma_hat(
            D_est,
            A_est,
            lambda_l2_D,
            lambda_l1_A,
            lambda_TV_A,
            J_D,
            K_A,
            q=2,
            r=1,
            gamma_prev=gamma_intermediate,
        )
        
        # Correct scale factor
        D_est = D_est/ gamma[k + 1, : ]
        A_est = A_est * gamma[k + 1, : , np.newaxis]
        
        #############################################################
        # check if values in D and A are not too big (or too small)
        # if it is the case, rescale to avoid numerical instability
        # For that check gamma

        threshold = 11.5  # dB
        if np.max(np.abs(np.log10(gamma[k+1, :]))) > threshold:
            # rescale
            rescaling_factor[:, 0] = gamma[k, :]
            rescaling_factor[np.abs(np.log10(gamma[k])) < threshold] = 1
            D_est = D_est / rescaling_factor.T
            A_est = A_est * rescaling_factor
            print(k, rescaling_factor)
        ###############################################################
        
        # compute reconstruction error

        if ret_err:
            C_est = D_est @ A_est

            D_rescaled, A_rescaled = rescale_D_A(D_est, A_est)

            # evolution of the criterion

            err[k, 0] = (
                np.sum((Cvec - C_est) ** 2) / 2
                + np.sum(
                    (lambda_l2_D)
                    * np.sum((D_est) ** 2, axis=0)
                ) /2
                + np.sum(
                    (lambda_l1_A)
                    * np.sum(np.abs(A_est), axis=1)
                )
                + np.sum(
                    (lambda_TV_A)
                    * np.sum(np.abs(np.diff(A_est, axis=1)), axis=1)
                )
            )


            if C_VT is not None:
                err[k, 1] = np.linalg.norm(C_est - C_VT, ord="fro")
            else:
                err[k, 1] = np.linalg.norm(C_est - Cvec, ord="fro")

            if D_VT is not None:
                err[k, 2] = np.linalg.norm(D_rescaled - D_VT, ord="fro")
            else:
                err[k, 2] = np.linalg.norm(D_est - D_prev, ord="fro")

            if A_VT is not None:
                err[k, 3] = np.linalg.norm(A_rescaled - A_VT, ord="fro")
            else:
                err[k, 3] = np.linalg.norm(A_est - A_prev, ord="fro")

        # check convergence
        #if k % 100 == 0:
        #    print(k)

        if converged:
            err = err[:k, :]
            print("converged")
            break

    if ret_err:
        return D_est, A_est, err, gamma

    return D_est, A_est
