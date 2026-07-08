# Demo: Thompson Sampling para optimización de creativos

## Resumen ejecutivo

Este demo compara un enfoque de **A/B testing fijo (33/33/33)** contra **Thompson
Sampling (bandit bayesiano)** para decidir en tiempo real cuánto presupuesto
asignar a cada creativo de una campaña de generación de leads (caso de uso:
cotizadores SOAT).

En la simulación de 60 días / 250 impresiones diarias, Thompson Sampling
genera más leads que un A/B fijo sin gastar presupuesto adicional, porque
reasigna tráfico hacia el creativo ganador apenas detecta evidencia
estadística suficiente, en lugar de esperar a que termine el test. También se
incluye una variante **con descuento (no estacionaria)** que sigue
adaptándose cuando el desempeño de los creativos cambia a mitad de campaña
(fatiga de creativo), algo que el bandit estándar y el A/B fijo no capturan
bien.

## Qué incluye

- [thompson_sampling.py](thompson_sampling.py) — implementación de
  `BetaBernoulliTS` (bandit Beta-Bernoulli estándar) y
  `DiscountedBetaBernoulliTS` (variante con olvido, para entornos no
  estacionarios).
- [demo_thompson_sampling.py](demo_thompson_sampling.py) — dos experimentos:
  1. **Benchmark sintético**: TS vs A/B fijo sobre tasas de conversión
     conocidas, midiendo regret acumulado.
  2. **Caso de aplicación real**: simulación de una campaña de 60 días con 3
     creativos de Meta Ads para leads SOAT, incluyendo un cambio de
     comportamiento en el día 30 (fatiga de creativo).

## Requisitos

- Python 3.10+

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

```bash
python demo_thompson_sampling.py
```

Esto imprime en consola el resumen de cada bandit (tasa estimada, intervalo
de credibilidad al 90%, probabilidad de ser el mejor brazo) y genera:

- `benchmark_regret.png` — regret acumulado, TS vs A/B fijo.
- `soat_leads_acumulados.png` — leads acumulados por estrategia.
- `soat_reasignacion_trafico.png` — cómo redistribuye tráfico el bandit con
  descuento tras la fatiga de creativo (día 30).
- `soat_campaign_log.csv` — log diario de la simulación (leads, share de
  tráfico por creativo, acumulados).

Estos archivos son outputs regenerables de la demo (ver `.gitignore`) y no se
versionan.

## Notas técnicas

- `BetaBernoulliTS` mantiene una posterior `Beta(alpha_i, beta_i)` por brazo
  y en cada ronda elige el brazo con el muestreo más alto — exploración
  proporcional a la incertidumbre, sin necesidad de fijar un epsilon manual.
- `DiscountedBetaBernoulliTS` descuenta `alpha`/`beta` por un factor
  `gamma < 1` antes de cada actualización, para poder "olvidar" datos viejos
  cuando la tasa real cambia (no estacionariedad).
- Las tasas de conversión usadas en ambos experimentos son sintéticas, no
  datos reales de cliente.
