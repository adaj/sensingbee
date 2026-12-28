# SensingBee — Guia Ilustrado: Como Transformar Poucos Sensores em Mapas Confiáveis da Cidade

Cidades inteiras raramente têm sensores em todas as esquinas. Em redes reais de monitoramento urbano — como o [*Newcastle Urban Observatory*](https://newcastle.urbanobservatory.ac.uk/), no Reino Unido — dezenas de sensores ficam concentrados no centro, enquanto grandes áreas residenciais e bairros periféricos ficam sem nenhuma medição direta.

O **SensingBee** resolve esse desafio transformando leituras esparsas de sensores (qualidade do ar e microclima) em **mapas contínuos para toda a cidade**, respondendo a três perguntas essenciais para gestores públicos, pesquisadores e moradores:

1. **Qual é o nível estimado de poluição ou temperatura em cada bairro** — mesmo onde não há sensor?
2. **Em quais regiões podemos confiar na estimativa** (e qual é a margem de erro em cada ponto)?
3. **Se pudermos instalar 5 novos sensores, quais locais trazem o maior ganho de informação?**

> **Teste agora no navegador (sem instalar nada):** explore o mapa interativo de Newcastle em **[https://adaj.github.io/sensingbee/](https://adaj.github.io/sensingbee/)**.

---

## 1. Em 5 Segundos: Como o SensingBee Funciona (4 Passos)

Antes de entrar em detalhes, a figura abaixo resume toda a jornada do SensingBee usando dados reais de **38 sensores de $\text{NO}_2$ em Newcastle upon Tyne**:

![Como o SensingBee transforma poucos sensores em um mapa completo da cidade](images/how_it_works_overview.png)

**Como ler esta figura (da esquerda para a direita):**

1. **Sensores esparsos na cidade (`1. Sparse City Sensors`):** os 38 pontos vermelhos mostram os sensores reais de monitoramento. Eles se concentram na região central e deixam grandes lacunas sem medição nos bairros ao redor.
2. **Contexto do mapa urbano (`2. City Map Context`):** usando dados abertos do OpenStreetMap, calculamos uma superfície contínua da densidade de avenidas e pontos urbanos relevantes — revelando a estrutura da cidade mesmo onde não existe sensor.
3. **Poluição estimada para toda a cidade (`3. Predicted Air Pollution (NO₂)`):** combinamos as leituras dos sensores com o contexto do mapa urbano para gerar uma superfície suave de $\text{NO}_2$ em toda a área da cidade.
4. **Confiança e novos sensores (`4. Confidence & New Sensors`):** medimos a margem de erro de 90% em cada bairro, destacamos as áreas externas onde o modelo tem baixa confiabilidade e indicamos com estrelas douradas (**`#1` a `#5`**) os **5 melhores locais para instalar novos sensores**.

---

## 2. Como Todos os Dados Se Alinham no Mesmo Mapa (Visão 3D em 4 Camadas)

Para que o mapa urbano, as previsões e a análise de confiança conversem sem distorções, o SensingBee projeta a cidade em **coordenadas métricas (em metros e quilômetros)** e divide todo o território em um **único grid alinhado**.

![Visão 3D das 4 camadas alinhadas no grid do SensingBee](images/pipeline_3d_layers.png)

**Como ler a visão 3D acima:** imagine atravessar a cidade verticalmente em qualquer ponto. Cada **linha vertical pontilhada** conecta a **mesma localização (célula do grid)** através de 4 camadas empilhadas, de baixo para cima:

- **Camada 1 — Sensores e dados do mapa (`1. City Sensors & Map Data`):** os sensores ativos (`▲`), o contorno da cidade e os pontos/vias coletados do OpenStreetMap (incluindo uma margem externa ao redor da fronteira).
- **Camada 2 — Densidade urbana do mapa (`2. Urban Map Density`):** a densidade suave de vias principais (em pontos por km²) calculada no mesmo grid da cidade.
- **Camada 3 — Poluição prevista (`3. Predicted Air Pollution (NO₂)`):** a estimativa contínua de $\text{NO}_2$ produzida pelo modelo vencedor após testes rigorosos em sensores escondidos.
- **Camada 4 — Incerteza e expansão da rede (`4. Uncertainty & 5 Suggested New Sensors`):** a largura da faixa de confiança de 90%, as zonas externas de baixa confiabilidade (`✕`) e os **5 locais recomendados para novos sensores** (`★ #1`–`#5`).

### Fluxo Completo de Ponta a Ponta

```mermaid
flowchart LR
    subgraph S1["1. Dados e Checagem de Qualidade"]
        A1["Leituras dos sensores urbanos"]
        A2["Localização dos sensores e limite da cidade"]
        A3["Vias e locais do OpenStreetMap (com margem externa)"]
        QA["Auditoria automática: coordenadas métricas e filtro de anomalias"]
        A1 --> QA
        A2 --> QA
    end

    subgraph S2["2. Contexto Urbano e Vizinhança"]
        VIZ["Relação entre sensores vizinhos"]
        DEN["Densidade suave do mapa urbano (pontos/km²)"]
        PLA["Mapa deslocado para teste de controle (placebo)"]
        A3 --> DEN
        A3 --> PLA
    end

    subgraph S3["3. Treino e Teste em Bairros Escondidos"]
        DIV["Separação por sensores e bairros inteiros"]
        AJU["Escolha do raio de suavização apenas nos dados de treino"]
        MOD["Comparação de 5 modelos espaciais"]
        DIV --> AJU --> MOD
    end

    subgraph S4["4. Mapa Final, Confiança e Expansão"]
        INC["Faixa de confiança de 90% e zona confiável"]
        NOV["Sugestão passo a passo dos 5 melhores novos locais"]
        TAB["Grid unificado da cidade para o dashboard e QGIS"]
        INC --> TAB
        INC --> NOV --> TAB
    end

    QA --> VIZ --> DIV
    DEN --> DIV
    PLA --> DIV
    MOD --> INC
```

---

## 3. Por que Usar o Mapa da Cidade — e Como Provar que Ele Ajuda de Verdade

Quando há poucos sensores, olhar apenas para a distância até o sensor mais próximo ignora completamente como a cidade funciona. Uma rua residencial tranquila e uma avenida movimentada a 300 metros de distância não têm o mesmo perfil de tráfego e emissões de $\text{NO}_2$.

Por isso, o SensingBee transforma dados abertos do OpenStreetMap (como vias principais, semáforos, pontos de ônibus, áreas comerciais, parques e corpos d'água) em **camadas contínuas de densidade urbana (pontos por km²)**.

Dois cuidados fazem grande diferença prática nessa etapa:

- **Densidade suave em vez de contagem rígida por quadrado:** contar quantos cruzamentos caem "dentro" de cada quadrado do grid corta artificialmente o efeito de uma avenida que passa a 10 metros da borda. A densidade suave espalha essa influência gradualmente em torno de um raio espacial (por exemplo, `300 m`) escolhido automaticamente nos dados de treino.
- **Margem externa ao redor da cidade:** antes de calcular a densidade, coletamos vias e locais numa faixa externa além do limite oficial da cidade. Sem esse cuidado, bairros próximos à fronteira pareceriam artificialmente "vazios".

### O Teste do Mapa Deslocado (Controle / Placebo Espacial)

Há uma armadilha clássica em aprendizado de máquina geográfico: com apenas algumas dezenas de sensores, adicionar muitos mapas de contexto pode fazer o modelo **decorar a posição dos sensores** em vez de aprender uma relação real com a cidade.

Para separar **valor geográfico real** de **memorização**, o SensingBee executa automaticamente o **Teste do Mapa Deslocado**: pegamos exatamente o mesmo desenho das vias da cidade (mesma quantidade de pontos e mesmas distâncias internas entre eles), mas **giramos e deslocamos esse mapa para o lugar errado** — quebrando o alinhamento com os sensores reais.

- Se um modelo só decorou padrões de coordenadas, ele funciona tão bem com o mapa deslocado quanto com o mapa real.
- O contexto urbano só é considerado **validado** quando o **mapa real** reduz o erro em sensores escondidos tanto em relação a **não usar mapa** quanto em relação ao **mapa deslocado (placebo)**.

![Comparação 3D entre mapa urbano real, mapa deslocado (placebo) e erro em sensores escondidos](images/kde_vs_fake_map_3d.png)

**Como ler esta figura:**

- **Painel 1 (`1. Real City Road Map`):** a superfície azul mostra a densidade real de vias principais de Newcastle, com os 38 sensores (`▲`) posicionados exatamente sobre os picos e vales reais da cidade.
- **Painel 2 (`2. Shifted Map (Control Test)`):** o mesmo padrão de vias em laranja, porém deslocado para fora de alinhamento com os mesmos 38 sensores.
- **Painel 3 (`3. Prediction Error on Hidden Sensors`):** erro de previsão (RMSE em $\mu\text{g/m}^3$, quanto menor melhor) ao prever sensores escondidos. Em Newcastle, usar a **densidade suave real do mapa** derruba o erro em cerca de **43% frente ao mapa deslocado** (`12,44 → 7,03 µg/m³`), comprovando ganho geográfico genuíno.

```mermaid
flowchart TD
    OSM["Vias e locais reais do OpenStreetMap (com margem externa)"]
    OSM --> M1["1. Densidade suave real (mapa alinhado)"]
    OSM --> M2["2. Contagem simples por quadrado do grid"]
    OSM --> M3["3. Mapa deslocado (teste de controle / placebo)"]
    M4["4. Sem dados do mapa (somente sensores vizinhos)"]

    M1 --> EV["Teste em bairros e sensores escondidos"]
    M2 --> EV
    M3 --> EV
    M4 --> EV

    EV --> DEC{"Erro da densidade real é menor que o placebo E menor que sem mapa?"}
    DEC -->|"Sim"| OK["Sinal geográfico real confirmado"]
    DEC -->|"Não"| AL["Alerta: sem ganho acima do placebo (risco de memorização)"]
```

---

## 4. Como Evitamos "Cola" nos Testes (Por que Validação Aleatória Engana)

Imagine avaliar um aluno dando a ele metade das perguntas de uma prova junto com o gabarito das perguntas quase idênticas. É exatamente isso que acontece quando se usa **divisão aleatória simples** em dados de sensores urbanos: leituras de horários vizinhos do **mesmo sensor** — ou de sensores a poucos metros de distância — acabam indo parte para o treino e parte para o teste. O erro parece minúsculo, mas o modelo falha feio quando precisa prever um bairro realmente novo.

No SensingBee, a regra é estrita: **testamos o modelo apenas em sensores inteiros e bairros inteiros que ele nunca viu durante o treino**. Mesmo a escolha do raio de suavização do mapa urbano acontece exclusivamente dentro dos sensores de treino de cada rodada:

```mermaid
sequenceDiagram
    participant Dados as Sensores da Cidade (Coordenadas Métricas)
    participant Div as Separação Espacial (Bairros ou Sensores Inteiros)
    participant Ajuste as Ajuste Interno (Apenas Sensores de Treino)
    participant Modelo as Modelo Espacial (Vizinhança + Mapa Urbano)
    participant Teste as Sensores Escondidos (Nunca Vistos no Treino)

    Dados->>Div: Agrupa por sensores inteiros ou blocos de bairros
    loop Para cada bloco escondido de teste
        Div->>Ajuste: Envia SOMENTE os sensores de treino
        Ajuste->>Ajuste: Escolhe o melhor raio do mapa (100 m, 300 m ou 1000 m) sem olhar o teste
        Ajuste-->>Modelo: Entrega o raio escolhido e a densidade do mapa de treino
        Modelo->>Modelo: Aprende o padrão espacial excluindo cada sensor da própria previsão
        Modelo->>Teste: Faz previsões nos sensores escondidos usando só o que aprendeu no treino
        Teste-->>Div: Registra o erro honesto fora da amostra
    end
```

> **Garantia verificada automaticamente nos testes de software:** alterar a leitura de um sensor escondido em **`+100.000`** produz variação exatamente **zero (`0,0`)** na escolha do raio de suavização, nos dados de treino e na previsão feita para aquele sensor — em todos os 5 modelos do SensingBee.

---

## 5. Saber Onde Confiar — e Onde Instalar os Próximos Sensores

Um mapa colorido sem medida de confiança responde apenas *"qual valor o modelo chutou?"*, mas esconde o que mais importa para decisões públicas: **onde esse palpite é seguro e onde é arriscado**.

O SensingBee transforma a incerteza do modelo em três respostas visuais diretas:

1. **Qual é a margem de erro em cada bairro?** Calculamos uma **faixa de confiança calibrada de 90%** baseada nos erros reais observados em sensores escondidos. Perto dos sensores existentes, a faixa é estreita; nos bairros descobertos, ela se alarga automaticamente.
2. **Onde o modelo está extrapolando demais?** Medimos o quão diferente cada ponto da cidade é em relação aos locais onde já existem sensores (distância geográfica + características urbanas). Locais muito distantes do que o modelo conhece são marcados como **zonas de baixa confiabilidade** (*Area of Applicability — AoA*).
3. **Onde instalar os próximos 5 sensores?** Com orçamento limitado, o SensingBee escolhe passo a passo os locais que combinam **maior largura de incerteza**, **maior distância dos sensores atuais** e **áreas fora da zona confiável**, garantindo um espaçamento mínimo entre os novos pontos sugeridos para que eles não fiquem amontoados no mesmo quarteirão.

![Predição com faixa de confiança de 90% e os 5 melhores locais para novos sensores](images/uncertainty_placement_3d.png)

**Como ler esta figura:**

- **Painel A (`A) Predicted Pollution + 90% Confidence Band`):** a superfície colorida central é o $\text{NO}_2$ previsto, envolvida pelos limites superior e inferior da faixa de confiança de 90% (limitada inferiormente a `0 µg/m³` na visualização, pois concentrações físicas não são negativas). Note como a faixa fica **estreita perto dos sensores centrais** e **larga nas bordas onde faltam sensores**.
- **Painel B (`B) Where Uncertainty Is Highest → 5 Best Places for New Sensors`):** mostra a largura da faixa de confiança de 90% como relevo 3D. Quanto mais alta e clara a montanha, maior a incerteza. As cruzes (`✕`) indicam as zonas externas de baixa confiabilidade, e as 5 estrelas douradas (**`#1` a `#5`**) apontam os locais de maior impacto para expandir a rede.

---

## 6. Detalhes Técnicos (Para Pesquisadores & Engenheiros)

Esta seção reúne a formulação matemática, os nomes exatos dos algoritmos, a estrutura do `GeoDataFrame` exportado e os comandos para reproduzir os experimentos.

<details open>
<summary><strong>6.1 Densidade Contínua (KDE em pontos/km²), Margem de Borda e Controle de Placebo</strong></summary>

No módulo `sensingbee.kde`, a densidade geográfica de cada categoria do OpenStreetMap é calculada em coordenadas métricas (metros, projeção UTM automática) como **intensidade KDE em pontos/km²**:

$$\hat{\lambda}_h(x) = \frac{10^6}{2\pi h^2} \sum_{j:\,\|x - p_j\| \le r_{\max}} \exp\!\left(-\frac{\|x - p_j\|^2}{2h^2}\right)$$

Decisões metodológicas essenciais:

1. **Intensidade real (`pontos/km²`), não PDF normalizada:** diferentemente de `scipy.stats.gaussian_kde` (que normaliza a integral para `1` e apaga a magnitude absoluta), aqui dobrar a quantidade de pontos no mesmo padrão dobra exatamente o valor em `pontos/km²`. O cálculo é vetorizado com `scipy.spatial.cKDTree` (com opção de kernel `gaussian` ou `quartic`).
2. **Margem de borda (*Edge-Effect Buffer*):** os POIs do OpenStreetMap são coletados em um buffer externo de pelo menos `margin_m >= 3.5 × h_max` ao redor do polígono da cidade, eliminando o subdimensionamento nas células periféricas.
3. **Avaliação exata nos sensores vs. grid:** no treino, $\hat{\lambda}_h$ é avaliado nas **coordenadas métricas exatas de cada sensor** (sem erro de discretização pelo grid). Na predição, a mesma função e a mesma largura de banda $h^*$ são avaliadas nos centróides das células do grid.
4. **Seleção aninhada de $h^*$ (*Nested Spatial CV*):** a largura de banda $h^* \in \{100, 300, 1000\}\text{ m}$ é escolhida estritamente dentro de cada fold de treino externo, sem qualquer contato com os sensores de teste.
5. **Parcimônia guiada por mecanismo físico:** com $N$ sensores (ex.: 38 em Newcastle), cada camada estática assume no máximo $N$ valores únicos. Por isso, o sistema utiliza conjuntos enxutos (`primary_roads`, `traffic_signals`, `bus_stops`, `commercial` para $\text{NO}_2$/$\text{PM}_{2.5}$; `parks_green`, `water_bodies`, `commercial` para Temperatura/Umidade) e emite alerta automático quando `n_categories / n_sensors > 0.20`.
6. **Controle de Mapa Falso (*Spatial Placebo*):** os modos `rotate_shift` e `toroidal_shift` geram $B$ réplicas deslocando/rotacionando os POIs — preservando a contagem total e a estrutura de agrupamento interno, mas quebrando o alinhamento com os sensores. O benchmark compara automaticamente:
   - `kde` (densidade real em pontos/km²),
   - `cell_count` (contagem simples por polígono via `geopandas.sjoin`),
   - `fake_map_control` (média ± desvio-padrão das $B$ réplicas de placebo),
   - `none` (somente sensores vizinhos, sem camadas geográficas).

</details>

<details>
<summary><strong>6.2 Modelos Espaciais, Validação Anti-Leakage e Testes em CI</strong></summary>

- **5 modelos comparados em `sensingbee.models`:**
  1. **`IDW`** (*Inverse Distance Weighting*) — linha de base puramente geométrica.
  2. **`Ordinary Kriging`** — variograma empírico com ajuste automático de modelo esférico/exponencial.
  3. **`RFSI`** (*Random Forest Spatial Interpolation*) — combina valores e distâncias dos $k$ vizinhos mais próximos via `cKDTree` com auto-exclusão estrita.
  4. **`HistGradientBoosting` (`HistGB`)** — *gradient boosting* sobre contexto urbano, vizinhança espacial e covariáveis auxiliares entre sensores.
  5. **`Regression-Kriging`** — modelo híbrido que ajusta uma tendência de aprendizado de máquina e aplica Krigagem sobre os resíduos espaciais.
- **Estratégias de validação (`sensingbee.evaluation`):**
  - `Spatial Block CV` (blocos espaciais agrupados por localização) e `LOSO` (*Leave-One-Sensor-Out*).
  - Ablação automática contra `Random K-Fold` para quantificar o viés otimista causado por vazamento espacial.
  - Diagnóstico de **Moran's I** nos resíduos *out-of-fold* (OOF) para detectar autocorrelação espacial remanescente.
  - **Teste de estresse por escassez (*Sparsity Stress-Test*):** avalia a degradação do erro ao reter `100% → 75% → 50% → 25%` dos sensores.
- **Garantia em CI (`tests/test_anti_leakage.py` e `tests/test_kde_and_placebo.py`):** testes automatizados de perturbação (`+100.000` no alvo de um sensor de teste) confirmam variação exatamente `0.0` em $h^*$, nas features de treino e na previsão OOF de todos os 5 modelos.

</details>

<details>
<summary><strong>6.3 Incerteza Calibrada (Split Conformal), AoA e Posicionamento de Novos Sensores</strong></summary>

- **Intervalos conformais (`sensingbee.uncertainty`):** *Split Conformal Prediction* calibrado sobre os resíduos OOF da validação espacial e escalado pela distância ao sensor mais próximo, garantindo `lower <= pred <= upper`. A calibração é auditada por **PICP** (*Prediction Interval Coverage Probability*, meta configurável como `90%`) e **MPIW** (*Mean Prediction Interval Width*).
- **Area of Applicability (`AoA`):** calcula o *Dissimilarity Index (DI)* no espaço padronizado das variáveis preditoras combinado à proximidade métrica, sinalizando células além do limiar do conjunto de treino (`within_aoa = False`).
- **Expansão da rede (`sensingbee.placement`):** aquisição gulosa (*Greedy Uncertainty + Distance Acquisition*) que prioriza iterativamente células de maior largura conformal, maior distância aos sensores já existentes e fora do `AoA`, respeitando um espaçamento mínimo (`min_spacing_m`) entre novos pontos e sensores ativos.

</details>

### 6.4 Estrutura do `GeoDataFrame` Unificado no Grid

Ao final do pipeline (veja o notebook [`notebooks/01_newcastle_uo_osm_ingestion.ipynb`](../notebooks/01_newcastle_uo_osm_ingestion.ipynb)), todas as camadas convergem para uma única tabela geoespacial (`grid_unified_gdf`, em projeção UTM métrica automática — ex.: `EPSG:32630` para Newcastle — exportável em `.gpkg` e `.geojson` para abrir diretamente no **QGIS**):

| Grupo de Colunas | Exemplos de Colunas | Unidade / Significado |
| :--- | :--- | :--- |
| **Geometria da Célula** | `cell_id`, `x_m`, `y_m`, `lon`, `lat`, `geometry` | Polígono quadrado ($r \times r$ m) em UTM + centróide WGS84 |
| **Densidade Urbana (OSM KDE)** | `kde_primary_roads_km2`, `kde_traffic_signals_km2`, `kde_bus_stops_km2`, `kde_commercial_km2`, `kde_parks_green_km2`, `kde_water_bodies_km2` | Intensidade em **pontos/km²** na largura $h^*$ com margem de borda |
| **Variáveis de Sensores Interpoladas** | `pred_NO2`, `pred_Temperature`, ... | Superfície contínua prevista pelo melhor modelo |
| **Incerteza & Confiabilidade** | `lower_NO2`, `upper_NO2`, `uncertainty_NO2`, `within_aoa_NO2` | Faixa de confiança conformal (ex.: 90%) + máscara booleana `AoA` |

### 6.5 Na Prática: Tour Visual pelo Dashboard Interativo

Tudo o que foi apresentado acima pode ser explorado diretamente no navegador em **[https://adaj.github.io/sensingbee/](https://adaj.github.io/sensingbee/)** (ou rodando localmente via FastAPI):

- **1. Mapa principal de contorno (`Interpolation`):** abre com foco total no mapa da cidade, faixa de resumo em 1 linha e veredito do teste de mapa deslocado logo abaixo.

![Dashboard SensingBee — Visão principal com mapa de contorno de NO₂](images/ui_overview_contour.png)

- **2. Densidade urbana (`Urban KDE`) + Verificação do Mapa Real vs. Placebo (`Geography Check`):** permite inspecionar a densidade contínua de vias/POIs no mesmo grid e comparar diretamente o erro real frente ao placebo e às variáveis mais importantes (*Top Drivers*).

![Dashboard SensingBee — Camada de densidade urbana e tabela de ablação com Top Drivers](images/ui_urban_kde_report.png)

- **3. Mapa de incerteza (`Uncertainty`) + Gaveta de configuração sob demanda (`Configure`):** mostra onde a margem de erro de 90% é mais alta (guiando os pinos `#1–#5`) e concentra todos os parâmetros avançados na gaveta lateral recolhível, sem poluir a tela inicial.

![Dashboard SensingBee — Camada de incerteza 90% com pinos sugeridos e gaveta Configure aberta](images/ui_configure_drawer.png)

### 6.6 Como Reproduzir as Figuras e os Experimentos

```bash
# Regenerar as 4 figuras deste guia em docs/images/
MPLCONFIGDIR=/tmp/mpl_sensingbee PYTHONPATH=src python3 scripts/generate_guide_figures.py

# Rodar o estudo completo de Newcastle (RQ1 Ablação Geográfica, RQ2 Escassez e RQ3 Vazamento)
PYTHONPATH=src python3 scripts/run_newcastle_study.py --out outputs/newcastle_study

# Executar toda a suíte de testes automatizados (102 testes)
PYTHONPATH=src pytest -v
```

---

## 7. Origem Científica e Referências

- **Inspiração para as camadas contínuas de densidade urbana (*Geohunter*):** a ideia de representar pontos de interesse e estrutura urbana do OpenStreetMap como superfícies contínuas de densidade para enriquecer modelos espaciais foi inspirada em:
  > Araujo, A., Valle, J. M., & Cacho, N. (2020). *Geographic Feature Engineering with Points-of-Interest from OpenStreetMap*. Proceedings of the 12th International Joint Conference on Knowledge Discovery, Knowledge Engineering and Knowledge Management (KDIR 2020), pp. 116–123.
- **Domínio de aplicabilidade espacial (*Area of Applicability — AoA*):**
  > Meyer, H., & Pebesma, E. (2021). *Predicting into unknown space? Estimating the area of applicability of spatial prediction models*. Methods in Ecology and Evolution, 12(9), 1620–1633.
