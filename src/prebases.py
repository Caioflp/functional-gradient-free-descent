from dataclasses import dataclass
from typing import Callable, Protocol, List

import jax
import jax.numpy as jnp
from jaxtyping import Float, Array


GRAM_MATRIX_BATCH_SIZE = 16

class Prebasis(Protocol):
    def __getitem__(self, i: int) -> Float[Array, "..."]:
        pass

    def eval(
        self, params: Float[Array, "..."], x: Float[Array, "dim"]
    ) -> Float[Array, ""]:
        pass


@jax.tree_util.register_dataclass
@dataclass
class ConcreteBasis:
    centers: Float[Array, "n_centers dim"]

    def __post_init__(self):
        # When calling constructor on serialized data, self.coefficients is a list
        self.centers = jnp.array(self.centers)

    def __len__(self) -> int:
        return self.centers.shape[0]

    def eval_functions(
        self, x: Float[Array, "dim"], *, prebasis: Prebasis
    ) -> Float[Array, "n_centers"]:
        return jax.vmap(lambda center: prebasis.eval(center, x))(self.centers)

    def truncate(self, K: int) -> "ConcreteBasis":
        return ConcreteBasis(centers=self.centers[:K])

    def expand(self, n: int, *, prebasis: Prebasis) -> "ConcreteBasis":
        new_centers = jax.vmap(lambda i: prebasis[i])(
            jnp.arange(len(self), len(self) + n)
        )
        return ConcreteBasis(
            centers=jnp.concatenate((self.centers, new_centers), axis=0),
        )

    def compute_R(
        self,
        inner_product: Callable[
            [
                Callable[[Float[Array, "d"]], Float[Array, ""]],
                Callable[[Float[Array, "d"]], Float[Array, ""]],
            ],
            Float[Array, ""],
        ],
        prebasis: Prebasis,
    ) -> Float[Array, "K_max K_max"]:
        @jax.jit
        def compute_gram_matrix(centers):
            return jax.lax.map(
                lambda u_params: jax.lax.map(
                    lambda v_params: inner_product(
                        lambda x: prebasis.eval(u_params, x),
                        lambda x: prebasis.eval(v_params, x),
                    ),
                    centers,
                    batch_size=GRAM_MATRIX_BATCH_SIZE,
                ),
                centers,
                batch_size=GRAM_MATRIX_BATCH_SIZE,
            )

        # print("compute gram matrix")
        gram_matrix = compute_gram_matrix(self.centers)
        assert gram_matrix.shape == (len(self), len(self))
        jax.block_until_ready(gram_matrix)

        _u, s, vt = jnp.linalg.svd(gram_matrix)
        _q, r = jnp.linalg.qr(jnp.diag(jnp.sqrt(s)) @ vt)
        return r


@jax.tree_util.register_dataclass
@dataclass
class Representation:
    coefficients: Float[Array, "n_centers"]

    def __post_init__(self):
        # When calling constructor on serialized data, self.coefficients is a list
        self.coefficients = jnp.array(self.coefficients)

    def __len__(self) -> int:
        return self.coefficients.shape[0]

    def eval(
        self, x: Float[Array, "dim"], *, basis: ConcreteBasis, prebasis: Prebasis
    ) -> Float[Array, ""]:
        assert len(self.coefficients) == len(
            basis
        ), f"mismatched representation and basis; {len(self.coefficients) = } but {len(basis) = }"
        return self.coefficients @ basis.eval_functions(x, prebasis=prebasis)

    def expand(self, n: int) -> "Representation":
        return Representation(
            coefficients=jnp.zeros(len(self.coefficients) + n)
            .at[: len(self.coefficients)]
            .set(self.coefficients)
        )


@jax.tree_util.register_dataclass
@dataclass
class MaternPrebasis(Prebasis):
    precision: float
    basis_centers: Float[Array, "N dim"] = None

    def __getitem__(self, i: int) -> Float[Array, "..."]:
        return self.basis_centers[i]

    def sample_centers(
        self,
        sampling_function: Callable,
        **kwargs,
    ):
        self.basis_centers = sampling_function(**kwargs)

    def eval(
        self, params: Float[Array, "..."], x: Float[Array, "dim"]
    ) -> Float[Array, ""]:
        return self._matern_kernel(params, x)

    def _matern_kernel(self, center, x):
        r = jnp.sqrt((x - center) @ (x - center))
        return (1 + jnp.sqrt(3) * r * self.precision) * jnp.exp(-jnp.sqrt(3) * r * self.precision)


def build_averaged_representation(optimization_path: List[Representation], max_K: int):
    """Builds estimator which is average of FGSD iterates."""
    assert len(optimization_path[-1]) <= max_K
    averaged_coefficients = jnp.array([h.expand(max_K - len(h)).coefficients for h in optimization_path]).mean(axis=0)
    return Representation(coefficients=averaged_coefficients)
