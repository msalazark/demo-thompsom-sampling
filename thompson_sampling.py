"""
thompson_sampling.py

Implementacion de Thompson Sampling para bandits Bernoulli (conversion binaria).
Uso tipico: seleccion dinamica de creativos, landing pages, canales u ofertas
cuando la metrica de exito es binaria (convierte / no convierte).

Autor: adaptado para Miguel Salazar - Attach Analytics
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("thompson_sampling")


class BetaBernoulliTS:
    """
    Thompson Sampling para brazos con recompensa Bernoulli (0/1).

    Cada brazo i mantiene una posterior Beta(alpha_i, beta_i) sobre su tasa de
    conversion real theta_i. En cada decision se muestrea un valor de cada
    posterior y se elige el brazo con el valor mas alto (exploracion
    proporcional a la incertidumbre, sin necesidad de fijar un epsilon).
    """

    def __init__(
        self,
        n_arms: int,
        arm_names: Optional[List[str]] = None,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
    ) -> None:
        self.n_arms = n_arms
        self.arm_names = arm_names or [f"brazo_{i}" for i in range(n_arms)]
        self.alpha = np.full(n_arms, prior_alpha, dtype=float)
        self.beta = np.full(n_arms, prior_beta, dtype=float)
        self.impressions = np.zeros(n_arms, dtype=int)
        self.conversions = np.zeros(n_arms, dtype=int)

    def select_arm(self) -> int:
        """Muestrea de cada posterior y devuelve el indice del brazo ganador."""
        samples = np.random.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, arm: int, reward: int) -> None:
        """reward debe ser 0 (no convirtio) o 1 (convirtio)."""
        self.impressions[arm] += 1
        self.conversions[arm] += reward
        if reward:
            self.alpha[arm] += 1
        else:
            self.beta[arm] += 1

    def estimated_rates(self) -> np.ndarray:
        return self.alpha / (self.alpha + self.beta)

    def credible_interval(self, arm: int, ci: float = 0.90) -> Tuple[float, float]:
        lower_q = (1 - ci) / 2
        upper_q = 1 - lower_q
        lo = beta_dist.ppf(lower_q, self.alpha[arm], self.beta[arm])
        hi = beta_dist.ppf(upper_q, self.alpha[arm], self.beta[arm])
        return float(lo), float(hi)

    def probability_best(self, n_samples: int = 20_000) -> np.ndarray:
        """Probabilidad posterior de que cada brazo sea el mejor (Monte Carlo)."""
        samples = np.random.beta(
            self.alpha[:, None], self.beta[:, None], size=(self.n_arms, n_samples)
        )
        winners = samples.argmax(axis=0)
        return np.bincount(winners, minlength=self.n_arms) / n_samples

    def summary(self) -> pd.DataFrame:
        rates = self.estimated_rates()
        prob_best = self.probability_best()
        rows = []
        for i in range(self.n_arms):
            lo, hi = self.credible_interval(i)
            rows.append(
                {
                    "variante": self.arm_names[i],
                    "impresiones": int(self.impressions[i]),
                    "conversiones": int(self.conversions[i]),
                    "tasa_estimada": round(float(rates[i]), 4),
                    "ic_90_inf": round(lo, 4),
                    "ic_90_sup": round(hi, 4),
                    "prob_mejor": round(float(prob_best[i]), 4),
                }
            )
        return pd.DataFrame(rows).sort_values("prob_mejor", ascending=False).reset_index(drop=True)


class DiscountedBetaBernoulliTS(BetaBernoulliTS):
    """
    Variante para entornos NO estacionarios (ej. fatiga de creativo, cambios
    de estacionalidad). Antes de cada actualizacion, descuenta el peso de las
    observaciones pasadas multiplicando alpha y beta por gamma < 1, para que
    el algoritmo pueda "olvidar" y adaptarse si la tasa real cambia.

    gamma = 1.0 equivale al BetaBernoulliTS estandar (sin olvido).
    gamma mas bajo = memoria mas corta, se adapta mas rapido pero es mas ruidoso.
    """

    def __init__(self, *args, gamma: float = 0.995, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gamma = gamma

    def update(self, arm: int, reward: int) -> None:
        self.alpha[arm] = self.gamma * self.alpha[arm] + (1 - self.gamma)
        self.beta[arm] = self.gamma * self.beta[arm] + (1 - self.gamma)
        self.impressions[arm] += 1
        self.conversions[arm] += reward
        if reward:
            self.alpha[arm] += 1
        else:
            self.beta[arm] += 1
