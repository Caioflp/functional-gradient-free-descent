from dataclasses import dataclass
from math import ceil, log2
from typing import Protocol

import jax
import jax.numpy as jnp
from icecream import ic
from jaxtyping import Float, Int, Array


class KDistribution(Protocol):
    def sample_K(self, *, rng) -> Int[Array, ""]:
        pass

    def tail_prob(self, k: Int[Array, ""], strict: bool) -> Float[Array, ""]:
        pass


@dataclass
class PoissonKDistribution(KDistribution):
    k_mean: float

    def sample_K(self, *, rng) -> Int[Array, ""]:
        return 1 + jax.random.poisson(rng, lam=self.k_mean)

    def tail_prob(self, k: Int[Array, ""], strict: bool = False) -> Float[Array, ""]:
        if strict:
            return 1 - jax.scipy.stats.poisson.cdf(jnp.maximum(k+1, 0), self.k_mean, loc=1)
        else:
            return 1 - jax.scipy.stats.poisson.cdf(jnp.maximum(k, 0), self.k_mean, loc=1)


@dataclass
class PowerOfTwo(KDistribution):
    k_dist: KDistribution

    def sample_K(self, *, rng) -> Int[Array, ""]:
        K = int(self.k_dist.sample_K(rng=rng))
        return int(2 ** ceil(log2(K)))

    def tail_prob(self, k: Int[Array, ""], strict: bool = False) -> Float[Array, ""]:
        # ceil(a) >= ceil(b) iff a > ceil(b) - 1
        if strict:
            return self.k_dist.tail_prob(2 ** (jnp.ceil(jnp.log2(k+1) - 1)), strict=True)
        else:
            return self.k_dist.tail_prob(2 ** (jnp.ceil(jnp.log2(k) - 1)), strict=True)

@dataclass
class MultipleOfN(KDistribution):
    k_dist: KDistribution
    N: int

    def sample_K(self, *, rng) -> Int[Array, ""]:
        K = int(self.k_dist.sample_K(rng=rng))
        return int(self.N * ceil(K / self.N))

    def tail_prob(self, k: Int[Array, ""], strict: bool = False) -> Float[Array, ""]:
        # ceil(a) >= ceil(b) iff a > ceil(b) - 1
        if strict:
            return self.k_dist.tail_prob(self.N*(jnp.ceil((k+1) / self.N) - 1), strict=True)
        else:
            return self.k_dist.tail_prob(self.N*(jnp.ceil(k / self.N) - 1), strict=True)

if __name__ == "__main__":
    dist = MultipleOfN(PoissonKDistribution(k_mean=300), N=32)
    breakpoint()
    ic(jax.vmap(dist.tail_prob)(jnp.arange(320)))
