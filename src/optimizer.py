from pathlib import Path
from typing import Callable, Protocol, List
from dataclasses import dataclass
from math import log2, ceil
import json

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.ticker import LinearLocator
import jax
import jax.numpy as jnp
from jaxtyping import PyTree, Int, Float, Bool, Array
from jax.scipy.stats import poisson
from icecream import ic
from tqdm import tqdm
import flax.linen as nn
import optax

from src.random_dimension import KDistribution
from src.prebases import (
    Prebasis,
    ConcreteBasis,
    Representation,
)


def optimize(
    *,
    loss_functional: Callable[
        [Callable[[Float[Array, "d"]], Float[Array, ""]]], Float[Array, ""]
    ],
    inner_product: Callable[
        [
            Callable[[Float[Array, "d"]], Float[Array, ""]],
            Callable[[Float[Array, "d"]], Float[Array, ""]],
        ],
        Float[Array, ""],
    ],
    prebasis: Prebasis,
    n_fsgd_steps: int,
    learning_rate_schedule: Callable[[int], float],
    k_distribution: KDistribution,
    preconditioner: Callable[[Float[Array, "K"], int], float],
    sample_size_divisor: float,
    loss_functional_eval: Callable[
        [Callable[[Float[Array, "d"]], Float[Array, ""]]], Float[Array, ""]
    ] = None,
    inner_product_eval: Callable[
        [
            Callable[[Float[Array, "d"]], Float[Array, ""]],
            Callable[[Float[Array, "d"]], Float[Array, ""]],
        ],
        Float[Array, ""],
    ] = None,
    true_solution = None,
    rng,
    results_dir: Path,
    callbacks: List[Callable],
    start_estimate: Representation | None,
    start_epoch: int | None,
    **kwargs,
):
    def directional_derivatives(u, v_coeffs):
        adjoint = jax.grad(
            lambda deltas: loss_functional(
                lambda x: u(x)
                + jnp.sum(
                    jax.vmap(
                        lambda delta, this_v_coeffs: delta
                        * Representation(coefficients=this_v_coeffs).eval(
                            x, basis=basis_K, prebasis=prebasis
                        ),
                    )(deltas, v_coeffs)
                )
            ),
        )
        return adjoint(jnp.zeros(v_coeffs.shape[0]))

    # initialize the basis
    this_rng, rng = jax.random.split(rng)
    if start_estimate is None:
        basis = ConcreteBasis(centers=prebasis[0][None, :])
    else:
        basis = ConcreteBasis(centers=prebasis[:len(start_estimate)])
    R = basis.compute_R(inner_product, prebasis)

    @jax.jit
    def compute_sigma_half(R_K: Float[Array, "K K"], t: Float[Array, "t"]):
        # print(
        #     "Jitting for Sigma_half"
        # )  # this is only printed if the function is being traced, i.e., if the function is being JITted

        # Sigma_half = jnp.linalg.solve(R_K, jnp.diag(1 / jnp.sqrt(t)))
        Sigma_half = jnp.linalg.pinv(R_K) @ jnp.diag(1 / jnp.sqrt(t))

        return Sigma_half

    @jax.jit(static_argnames=["M"])
    def compute_grad_coeffs(
        h: Representation,
        basis: ConcreteBasis,
        Sigma_half: Float[Array, "K K"],
        t: Float[Array, "K"],
        lambda_K: Float[Array, ""],
        M: Int,
        rng,
    ):
        # print(
        #     "Jitting"
        # )  # this is only printed if the function is being traced, i.e., if the function is being JITted

        # Sample the v_i
        zs = jax.random.normal(rng, (M, K))
        v_coeffs = jax.vmap(lambda z: Sigma_half @ z)(zs)
        # ic(jnp.flip(jnp.sort(jnp.log(jnp.abs(v_coeffs.ravel()))/jnp.log(10))))

        # Estimate the gradient
        direc_derivs = directional_derivatives(
            lambda x: h.eval(x, basis=basis, prebasis=prebasis),
            v_coeffs,
        )
        # ic(jnp.flip(jnp.sort(jnp.log(jnp.abs(direc_derivs.ravel()))/jnp.log(10))))
        lambda_K = preconditioner(t, K)
        g_hat_coeffs = lambda_K * jnp.mean(direc_derivs[:, None] * v_coeffs, axis=0)

        return g_hat_coeffs

    @jax.jit
    def loss(h: Representation, basis: ConcreteBasis):
        if loss_functional_eval is None:
            return loss_functional(lambda x: h.eval(x, basis=basis, prebasis=prebasis))
        else:
            return loss_functional_eval(lambda x: h.eval(x, basis=basis, prebasis=prebasis))

    Sigma_half_cache: dict[int, Float[Array, "K K"]] = {}  # K => Sigma_half

    if start_estimate is None:
        h = Representation(coefficients=jnp.zeros(len(basis)))
    else:
        h = start_estimate
    path = [h]
    if start_epoch is None:
        epoch_range = range(n_fsgd_steps)
    else:
        epoch_range = range(start_epoch, start_epoch + n_fsgd_steps)
    pbar = tqdm(epoch_range)
    cur_distance_to_sol = jnp.inf
    for epoch_num in pbar:
        if callbacks is not None:
            for callback in callbacks:
                callback(
                    results_dir=results_dir,
                    h=h,
                    prebasis=prebasis,
                    basis=basis,
                    epoch_num=epoch_num,
                    loss=float(loss(h, basis)),
                    distance_to_sol=float(cur_distance_to_sol),
                    **kwargs,
                )

        # Sample the K
        rng_K, rng = jax.random.split(rng)
        K = int(k_distribution.sample_K(rng=rng_K))
        t = jax.vmap(k_distribution.tail_prob)(jnp.arange(K))
        M = int(jnp.ceil(K / sample_size_divisor))

        # print(f"Epoch #{epoch_num}: {K = }")

        # Increment the basis if necessary
        if len(basis) < K:
            # print("Incrementing basis")
            h = h.expand(K - len(basis))
            basis = basis.expand(K - len(basis), prebasis=prebasis)
            R = basis.compute_R(inner_product, prebasis)

        # Truncate the basis at this K
        basis_K = basis.truncate(K)
        R_K = R[:K, :K]

        # Compute Sigma_half if necessary
        if K not in Sigma_half_cache:
            Sigma_half_cache[K] = compute_sigma_half(R_K, t)
        Sigma_half = Sigma_half_cache[K]

        # Estimate the gradient
        this_rng, rng = jax.random.split(rng)
        lambda_K = preconditioner(t, K)
        g_hat_coeffs = compute_grad_coeffs(
            h, basis, Sigma_half, t, lambda_K, M, this_rng
        )

        # Gradient descent update
        h.coefficients = h.coefficients.at[:K].subtract(
            learning_rate_schedule(epoch_num) * g_hat_coeffs
        )
        path.append(h)

        cur_loss = loss(h, basis)
        if true_solution is not None:
            cur_estimate = lambda x: h.eval(x, basis=basis, prebasis=prebasis)
            diff_to_sol = lambda x: cur_estimate(x) - true_solution(x)
            cur_distance_to_sol = (
                jnp.sqrt(inner_product(diff_to_sol, diff_to_sol))
                if (inner_product_eval is None) else
                jnp.sqrt(inner_product_eval(diff_to_sol, diff_to_sol))
            )
            pbar.set_description(f"Epoch #{epoch_num}: K = {K}, loss = {cur_loss:.8f}, distance to sol = {cur_distance_to_sol:.8f}")
        else:
            pbar.set_description(f"Epoch #{epoch_num}: K = {K}, loss = {cur_loss:.8f}")


    if callbacks is not None:
        for callback in callbacks:
            callback(
                results_dir=results_dir,
                h=h,
                prebasis=prebasis,
                basis=basis,
                epoch_num=n_fsgd_steps,
                loss=float(loss(h, basis)),
                distance_to_sol=float(cur_distance_to_sol),
                optimization_path=path,
                end=True,
                **kwargs,
            )
    return path, basis
