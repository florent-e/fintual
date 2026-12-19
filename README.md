## Explicaciones humana

# Qué método de optimización usaste?

Usé Markowitz mean-variance con shrinkage (mu_shrunk = (1 - delta) * mu_muestra + delta * media_cross_sectional, con delta = 0.5).
El riesgo es la covarianza de Ledoit-Wolf anualizada (x252 dias)
Necesita minimo 60 observaciones diarias validas despues de limpieza, por ticker. La suma de los pesos de optimisacion es 1.


# Por qué lo elegiste?

Lo elegi porque mis investigaciones con AI me encaminaron a este modelo. No conocia esos modelos exactamente, asi que la AI esta mas al tanto de la literatura casi actual. Analiso la problematica y el archivo muestra. Le pedi explicarme los modelos de optimizacion mas adecuados y darme las ventajas y desventajas. Le pedi explicaciones sobre los parametros tambien para asegurarme que los tenia bien entendidos. Las respuestas de la AI se me hicieron realistas, y en el caso de trabajar con el equipo de Fintual, seguramente preguntaria a uno de los financieros del equipo que me conviene implementar dado las entradas y las expectativas del resultado.



## Lo que sigue fue generado por la AI:

# Portfolio Optimization API

API REST en Python (FastAPI) que estima un portafolio óptimo a partir de retornos diarios históricos. Fue construida como solución a la prueba técnica (optimizador de portafolios).

## Qué hace

- Recibe un archivo CSV con retornos diarios por activo, un nivel de aversión al riesgo (`risk_level`) y un peso máximo por activo (`max_weight`).
- Valida y limpia los datos, estima riesgo/retorno y resuelve una asignación óptima.
- Devuelve los pesos por activo (suman 1, sin ventas en corto, respetando el tope por activo).

## Endpoint

- `POST /optimize-portfolio` (`multipart/form-data`)
  - `file`: CSV de retornos diarios.
  - `risk_level`: número (float), aversión al riesgo (rango permitido: `0.1` a `100`).
  - `max_weight`: número (float), peso máximo por activo (rango: `(0, 1]`).
- `GET /health` → estado del servicio.

Ejemplo:

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -F "file=@returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

Respuesta (ejemplo de forma):

```json
{
  "optimal_portfolio": {
    "SPY US Equity": 0.15,
    "BIL US Equity": 0.15,
    "FTEC US Equity": 0.0
  },
  "warnings": ["Se eliminó 1 fila sin datos (2023-05-15)."]
}
```

Notas sobre la respuesta:
- Las claves son los nombres de ticker **exactamente** como vienen en el CSV.
- Se incluyen todos los activos válidos tras la limpieza, incluso con peso `0.0` (para distinguir “peso cero” de “activo descartado”).
- Los pesos están redondeados a 6 decimales y la suma se ajusta a 1.

## Método de optimización y justificación

### Qué hace el modelo
Elige el porcentaje a invertir en cada activo para obtener el mejor balance entre retorno esperado y riesgo, sin superar `max_weight` por activo y sin ventas en corto (pesos entre 0 y 1, suma = 1).

### Por qué media-varianza (Markowitz)
Es el marco estándar y bien entendido: el objetivo tiene un significado claro (retorno ajustado por riesgo) y el problema es convexo, por lo que la solución es única, rápida (milisegundos) y reproducible; adecuado para una API sin estado.

Formulación (una sola, sin modos alternativos):

```text
maximizar    mu' w  -  (lambda / 2) * w' Sigma w
sujeto a     sum(w) = 1
             0 <= w_i <= max_weight
```

- `mu`: vector de retornos esperados anualizados.
- `Sigma`: matriz de covarianza anualizada.
- `lambda` = `risk_level` (coeficiente de aversión al riesgo).

### Cómo se interpreta `risk_level`
`risk_level` es exactamente `lambda`. La relación es monótona y está documentada:
- Valor más alto => más aversión al riesgo => portafolio más conservador (menor volatilidad).
- Valor más bajo => busca más retorno => portafolio más concentrado en activos de mayor retorno esperado (hasta el tope).
- Rango validado: `0.1 <= risk_level <= 100`.

### Por qué varianza/volatilidad como métrica de riesgo
Es simple, interpretable, estimable con ~500 observaciones diarias y compatible con una formulación cuadrática convexa.

### Estimación robusta de insumos
- **Covarianza:** estimador de Ledoit-Wolf (`sklearn`) sobre retornos diarios, anualizado × 252.
- **Retornos esperados:** media histórica diaria por activo, anualizada × 252, y luego encogida hacia la media transversal:
  `mu_shrunk = (1 - delta) * mu_sample + delta * mean(mu_sample)`, con `delta = 0.5` (constante nombrada). Esto reduce la sensibilidad a medias muestrales ruidosas.
- **Retornos:** simples, diarios, en formato decimal (`0.01 = 1%`), anualización aritmética (sin capitalización).

### Por qué no otras alternativas (resumen)
- Mínima varianza pura: ignora el retorno y deja a `risk_level` sin significado real.
- CVaR (Rockafellar-Uryasev): la cola es ~25 días de ~500, estimación ruidosa y más difícil de explicar; fuera de alcance a propósito.
- Paridad de riesgo: no tiene un parámetro de riesgo natural y choca con `max_weight`.
- Black-Litterman: requiere “views” subjetivas que esta API no recibe.

### Limitaciones conocidas (honestas)
- Los retornos pasados no predicen retornos futuros; el resultado depende de la ventana muestral.
- Las medias muestrales siguen siendo ruidosas aun con encogimiento.
- Se asume riesgo simétrico y covarianzas estables en el tiempo.
- No considera costos de transacción ni impuestos.
- Activos defensivos (por ejemplo BIL o IAUM en la muestra) pueden dominar portafolios conservadores: es comportamiento esperado, no un error.

## Formato del CSV

- Formato ancho (principal): primera columna = fecha (encabezado vacío o tipo `date/fecha/index`), resto = un ticker por columna. También se acepta formato largo (`date,ticker,return`).
- Delimitador `,`, decimal `.`, codificación UTF-8 (se tolera BOM) y saltos de línea LF/CRLF.
- Fechas ISO `YYYY-MM-DD`, ascendentes, sin duplicados.
- Retornos diarios en **decimal** (`0.01 = 1%`).
- Se elimina una fila completamente vacía. Cualquier otro dato faltante => error 422 (no se imputan valores).
- Nombres de ticker se preservan exactamente; se rechazan nombres vacíos/duplicados o con prefijos de fórmula (`= + - @`).
- Mínimo: 60 observaciones válidas y 2 activos tras la limpieza. Límites por defecto: 5 MB, 5000 filas, 200 activos.

## Errores (mensajes en español)

La API devuelve JSON consistente con `detail` en español y nunca expone trazas internas. Casos contemplados:
- 400/415: solicitud o tipo de contenido inválido.
- 404/405: recurso no existe / método no permitido.
- 413: archivo supera el tamaño máximo.
- 422: campos faltantes o inválidos (`file`, `risk_level`, `max_weight`), rango de `risk_level`/`max_weight`, CSV malformado (codificación, formato no reconocido, fecha inválida/duplicada, valor no numérico, NaN en filas no vacías, retorno fuera de escala/absurdo, columnas constantes tratadas con aviso, pocos datos), o restricción inviable (`N * max_weight < 1`, indica el mínimo factible).
- 429: límite de solicitudes (incluye `Retry-After`).
- 500: error interno/solver (mensaje genérico, sin detalles internos).

## Ejecución local

Requiere Python 3.12 y `uv`.

```bash
uv venv --python 3.12 .venv
uv pip install -e '.[dev]'
uv run uvicorn portfolio_opt.main:app --reload
```

Prueba rápida:

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -F "file=@returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

## Pruebas

```bash
uv run pytest
```

## Docker (local)

```bash
docker compose up --build
```

La composición local es genérica (sin configuración de infraestructura/host). Variables de entorno de ejemplo en `.env.example`.

## Estructura

- `src/portfolio_opt/domain/`: lógica pura (estimadores, optimizador, errores).
- `src/portfolio_opt/application/`: caso de uso (parsear -> estimar -> optimizar -> formatear).
- `src/portfolio_opt/adapters/`: parser CSV y capa HTTP (FastAPI).
- `tests/`: pruebas unitarias e integración (incluye fixture basado en la muestra real).
