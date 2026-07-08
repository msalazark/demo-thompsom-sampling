"""
demo_thompson_sampling.py

Dos partes:
1) Benchmark sintetico: Thompson Sampling vs A/B fijo 33/33/33, con tasas
   de conversion conocidas, para validar que el algoritmo converge y medir
   el regret acumulado.

2) Caso de aplicacion real: optimizacion diaria de asignacion de presupuesto
   entre 3 creativos de Meta Ads para generacion de leads SOAT, incluyendo
   un cambio de comportamiento a mitad de campana (fatiga de creativo) para
   mostrar por que conviene la version con descuento (no estacionaria).

Requiere: numpy, pandas, matplotlib, scipy
    pip install numpy pandas matplotlib scipy --break-system-packages
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from thompson_sampling import BetaBernoulliTS, DiscountedBetaBernoulliTS, logger

np.random.seed(42)


# ---------------------------------------------------------------------------
# PARTE 1: benchmark sintetico -- TS vs A/B fijo
# ---------------------------------------------------------------------------

def benchmark_ts_vs_ab(true_rates, n_rounds=5000):
    """
    Corre TS y A/B fijo (uniforme) en paralelo sobre los mismos true_rates,
    y devuelve el historial de regret acumulado de cada uno.
    """
    n_arms = len(true_rates)
    ts = BetaBernoulliTS(n_arms, arm_names=[f"creativo_{i}" for i in range(n_arms)])
    best_rate = max(true_rates)

    cum_ts_reward = 0
    cum_ab_reward = 0
    ts_regret_hist = []
    ab_regret_hist = []

    for t in range(1, n_rounds + 1):
        # Thompson Sampling
        arm = ts.select_arm()
        reward = int(np.random.rand() < true_rates[arm])
        ts.update(arm, reward)
        cum_ts_reward += reward

        # A/B fijo (asignacion aleatoria uniforme, sin aprendizaje)
        ab_arm = np.random.randint(n_arms)
        ab_reward = int(np.random.rand() < true_rates[ab_arm])
        cum_ab_reward += ab_reward

        ts_regret_hist.append(t * best_rate - cum_ts_reward)
        ab_regret_hist.append(t * best_rate - cum_ab_reward)

    return ts, ts_regret_hist, ab_regret_hist


def run_benchmark():
    true_rates = [0.05, 0.08, 0.12]  # tasas de conversion reales (desconocidas para el algoritmo)
    logger.info("Corriendo benchmark sintetico con tasas reales: %s", true_rates)

    ts, ts_regret, ab_regret = benchmark_ts_vs_ab(true_rates, n_rounds=5000)

    print("\n=== Resumen final del bandit (benchmark sintetico) ===")
    print(ts.summary().to_string(index=False))
    print(f"\nRegret final TS:    {ts_regret[-1]:.1f}")
    print(f"Regret final A/B:   {ab_regret[-1]:.1f}")
    print(f"Reduccion de regret: {(1 - ts_regret[-1] / ab_regret[-1]) * 100:.1f}%")

    plt.figure(figsize=(8, 4.5))
    plt.plot(ts_regret, label="Thompson Sampling", linewidth=2)
    plt.plot(ab_regret, label="A/B fijo 33/33/33", linewidth=2)
    plt.xlabel("Impresiones")
    plt.ylabel("Regret acumulado (conversiones perdidas)")
    plt.title("Regret acumulado: Thompson Sampling vs A/B fijo")
    plt.legend()
    plt.tight_layout()
    plt.savefig("benchmark_regret.png", dpi=150)
    plt.close()
    logger.info("Grafico guardado en benchmark_regret.png")


# ---------------------------------------------------------------------------
# PARTE 2: caso real -- optimizacion de creativos Meta Ads para leads SOAT
# ---------------------------------------------------------------------------

def simulate_soat_campaign(n_days=60, impressions_per_day=250, cpl_referencia=35.0):
    """
    Simula una campana de generacion de leads SOAT con 3 creativos de Meta:

      - creativo_racional:   mensaje "compara precios y ahorra"
      - creativo_urgencia:   mensaje "tu SOAT vence pronto"
      - creativo_testimonio: mensaje con testimonio de cliente

    Las tasas reales de conversion a lead son desconocidas para el algoritmo.
    A partir del dia 30 simulamos fatiga de creativo: el creativo_urgencia
    (que arranco ganando) empieza a caer, y el creativo_testimonio mejora
    (arquetipo real de lo que pasa cuando el publico se satura de un mensaje).

    Comparamos:
      a) BetaBernoulliTS estandar (memoria infinita)
      b) DiscountedBetaBernoulliTS (gamma=0.98, se adapta a cambios)
      c) A/B fijo 33/33/33 (baseline de control)
    """
    arm_names = ["creativo_racional", "creativo_urgencia", "creativo_testimonio"]
    n_arms = len(arm_names)

    def true_rates_for_day(day):
        if day < 30:
            return np.array([0.04, 0.07, 0.05])  # urgencia gana al inicio
        else:
            return np.array([0.04, 0.03, 0.09])  # fatiga: testimonio pasa a liderar

    ts_standard = BetaBernoulliTS(n_arms, arm_names=arm_names)
    ts_discounted = DiscountedBetaBernoulliTS(n_arms, arm_names=arm_names, gamma=0.98)

    records = []
    cum_leads_ts_std = 0
    cum_leads_ts_disc = 0
    cum_leads_ab = 0

    for day in range(n_days):
        rates = true_rates_for_day(day)

        day_leads_std = day_leads_disc = day_leads_ab = 0
        alloc_std = np.zeros(n_arms, dtype=int)
        alloc_disc = np.zeros(n_arms, dtype=int)

        for _ in range(impressions_per_day):
            # TS estandar
            a = ts_standard.select_arm()
            r = int(np.random.rand() < rates[a])
            ts_standard.update(a, r)
            day_leads_std += r
            alloc_std[a] += 1

            # TS con descuento (no estacionario)
            a2 = ts_discounted.select_arm()
            r2 = int(np.random.rand() < rates[a2])
            ts_discounted.update(a2, r2)
            day_leads_disc += r2
            alloc_disc[a2] += 1

            # A/B fijo
            a3 = np.random.randint(n_arms)
            r3 = int(np.random.rand() < rates[a3])
            day_leads_ab += r3

        cum_leads_ts_std += day_leads_std
        cum_leads_ts_disc += day_leads_disc
        cum_leads_ab += day_leads_ab

        records.append(
            {
                "dia": day + 1,
                "fase": "pre_fatiga" if day < 30 else "post_fatiga",
                "leads_ts_estandar": day_leads_std,
                "leads_ts_descuento": day_leads_disc,
                "leads_ab_fijo": day_leads_ab,
                "share_urgencia_ts_estandar": alloc_std[1] / impressions_per_day,
                "share_testimonio_ts_estandar": alloc_std[2] / impressions_per_day,
                "share_urgencia_ts_descuento": alloc_disc[1] / impressions_per_day,
                "share_testimonio_ts_descuento": alloc_disc[2] / impressions_per_day,
                "cum_leads_ts_estandar": cum_leads_ts_std,
                "cum_leads_ts_descuento": cum_leads_ts_disc,
                "cum_leads_ab_fijo": cum_leads_ab,
            }
        )

    df = pd.DataFrame(records)
    return df, ts_standard, ts_discounted, cpl_referencia


def run_real_case():
    logger.info("Simulando campana SOAT: 60 dias, 250 impresiones/dia por brazo TS")
    df, ts_standard, ts_discounted, cpl_referencia = simulate_soat_campaign()

    print("\n=== Estado final del bandit ESTANDAR (memoria infinita) ===")
    print(ts_standard.summary().to_string(index=False))

    print("\n=== Estado final del bandit CON DESCUENTO (no estacionario) ===")
    print(ts_discounted.summary().to_string(index=False))

    total_std = df["cum_leads_ts_estandar"].iloc[-1]
    total_disc = df["cum_leads_ts_descuento"].iloc[-1]
    total_ab = df["cum_leads_ab_fijo"].iloc[-1]

    print("\n=== Comparacion de negocio (60 dias, 250 impresiones/dia) ===")
    print(f"Leads totales - A/B fijo:              {total_ab}")
    print(f"Leads totales - TS estandar:            {total_std}  ({(total_std/total_ab-1)*100:+.1f}% vs A/B)")
    print(f"Leads totales - TS con descuento:        {total_disc}  ({(total_disc/total_ab-1)*100:+.1f}% vs A/B)")

    leads_incrementales = total_disc - total_ab
    ahorro_estimado = leads_incrementales * cpl_referencia
    print(
        f"\nA un CPL de referencia de S/ {cpl_referencia:.0f}, los "
        f"{leads_incrementales} leads incrementales de TS con descuento equivalen "
        f"a ~S/ {ahorro_estimado:,.0f} de eficiencia de medios recuperada "
        f"frente al A/B fijo, sin haber gastado nada extra en pauta."
    )

    # -- grafico 1: leads acumulados por estrategia --
    plt.figure(figsize=(9, 5))
    plt.plot(df["dia"], df["cum_leads_ab_fijo"], label="A/B fijo 33/33/33", linewidth=2)
    plt.plot(df["dia"], df["cum_leads_ts_estandar"], label="Thompson Sampling (estandar)", linewidth=2)
    plt.plot(df["dia"], df["cum_leads_ts_descuento"], label="Thompson Sampling (con descuento)", linewidth=2)
    plt.axvline(30, color="gray", linestyle="--", alpha=0.6, label="Dia 30: fatiga de creativo")
    plt.xlabel("Dia de campana")
    plt.ylabel("Leads acumulados")
    plt.title("Leads acumulados por estrategia de asignacion")
    plt.legend()
    plt.tight_layout()
    plt.savefig("soat_leads_acumulados.png", dpi=150)
    plt.close()

    # -- grafico 2: como se reparte el trafico en el brazo con descuento --
    plt.figure(figsize=(9, 4.5))
    plt.plot(df["dia"], df["share_urgencia_ts_descuento"], label="% trafico -> creativo_urgencia", linewidth=2)
    plt.plot(df["dia"], df["share_testimonio_ts_descuento"], label="% trafico -> creativo_testimonio", linewidth=2)
    plt.axvline(30, color="gray", linestyle="--", alpha=0.6, label="Dia 30: fatiga de creativo")
    plt.xlabel("Dia de campana")
    plt.ylabel("Share de impresiones")
    plt.title("TS con descuento reaccionando al cambio de comportamiento (dia 30)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("soat_reasignacion_trafico.png", dpi=150)
    plt.close()

    logger.info("Graficos guardados: soat_leads_acumulados.png, soat_reasignacion_trafico.png")
    return df


if __name__ == "__main__":
    run_benchmark()
    print("\n" + "=" * 70 + "\n")
    df_caso_real = run_real_case()
    df_caso_real.to_csv("soat_campaign_log.csv", index=False)
    logger.info("Log diario guardado en soat_campaign_log.csv")
