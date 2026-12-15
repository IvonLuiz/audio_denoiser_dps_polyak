# DPS para áudio: remoção de ruído de piano com um prior de difusão no domínio da forma de onda

Esta pasta leva para o áudio o DPS (*Diffusion Posterior Sampling*, Chung et al., 2023) implementado em [`../image_denoiser`](../image_denoiser), com o passo fixo e com o passo de Polyak. O modelo de observação é o mesmo, $y = As + n$, com ruído gaussiano branco de desvio $\sigma$ conhecido. Aqui $s$ é um trecho estéreo de piano de 4,096 s a 16 kHz, com amostras em $[-1, 1]$.

- **Prior**: [Dance Diffusion `harmonai/maestro-150k`](https://huggingface.co/harmonai/maestro-150k), uma U-Net 1-D incondicional (221 M de parâmetros) treinada pela Harmonai sobre formas de onda do MAESTRO. Faz no áudio o papel que o modelo ImageNet 256×256 da OpenAI faz nas imagens: um prior no domínio do sinal (amostras em vez de pixels), sem condicionamento e sem treino aqui.
- **Dados**: [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro), gravações de piano com divisões treino/validação/teste disjuntas por composição.
- **Tarefa principal**: remoção de ruído ($A = I$) com SNR de entrada de 10 dB. Há também duas tarefas menores, em que o DPS é de fato necessário: preenchimento de lacunas (4 lacunas de 100 ms) e extensão de banda (passa-baixas em 2 kHz), ambas com SNR de 30 dB.
- **Resultado central**: com o passo de Polyak, o DPS passa a funcionar no áudio. Ele vence o DPS de passo fixo em todos os trechos de teste da remoção de ruído (+7 dB de SNR, −15 dB de LSD) e também nas outras duas tarefas, e empata com a amostragem exata da posteriori.
- **Comparação** (mesmo prior, mesmos trechos): o passo de Polyak fica a até 0,7 dB de SI-SDR do passo do CQT-Diff e o supera em LSD na remoção de ruído e nas lacunas. O DDRM tem a maior SI-SDR nas três tarefas, mas exige a SVD do operador, e aqui todos os operadores são projeções.
- **Protocolo perceptual** (ViSQOL, DPS com os 1.000 passos do artigo, DDRM com 20): o DPS + Polyak tem o maior ViSQOL entre os amostradores guiados nas três tarefas. Nas lacunas e na extensão de banda, vence também o DDRM em todos os trechos e tem o menor LSD. Na remoção de ruído, empata com o DDRM e o Tweedie, que ganham em SI-SDR. 1.000 passos não mudam o Polyak em relação a 200.

## Do zero a um resultado

Rode tudo **dentro de `audio_denoiser/`**, com `.venv/bin/python`.

```bash
# 1. Ambiente (Python 3.10; PyTorch 2.6 com CUDA 12.6, como no image_denoiser)
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# 2. Dados: 40 gravações do MAESTRO, lidas do ZIP remoto (cerca de 1,5 GB de download, 58 MB ficam)
.venv/bin/python -m data_preparation.prepare_maestro

# 3. Testes em CPU (cerca de 5 s; não usam o modelo pré-treinado)
.venv/bin/python -m unittest discover -s tests -t .

# 4. Estudo: calibração (validação), avaliação (teste) e resumo
.venv/bin/python scripts/run_study.py calibrate --variant fixed  --limit 4 --steps 200 --scales 0.25 0.35 0.5 0.7 1.0 1.4
.venv/bin/python scripts/run_study.py calibrate --variant radius --limit 4 --steps 200 --scales 0.1 0.14 0.2 0.28
.venv/bin/python scripts/run_study.py evaluate  --limit 16 \
    --methods wiener_stft wiener_spectral tweedie matching_sample dps dps_radius dps_polyak dps_polyak_cap16
.venv/bin/python scripts/run_study.py summarize --task denoising_snr10

# Lacunas e extensão de banda (3 trechos de calibração, 8 de avaliação)
for TASK in gap_inpainting bandwidth_extension; do
  .venv/bin/python scripts/run_study.py calibrate --task $TASK --variant fixed --limit 3 --steps 200 --scales 0.25 0.5 1 2 4
  .venv/bin/python scripts/run_study.py evaluate  --task $TASK --limit 8 --methods wiener_spectral dps dps_polyak
  .venv/bin/python scripts/run_study.py summarize --task $TASK --wav-examples 1
done

# 5. Comparação com o passo do CQT-Diff e o DDRM (cerca de 3,3 h de GPU, retomável)
.venv/bin/python scripts/run_comparisons.py

# 6. Protocolo perceptual: ViSQOL, DPS com 1.000 passos e DDRM com 20 (cerca de 15 h de GPU, retomável)
.venv/bin/python scripts/run_perceptual_study.py
```

Com 200 passos, cada execução do DPS leva cerca de 49 s. O estudo inteiro (calibrações, avaliações e a checagem com 1.000 passos) levou cerca de 3 h de GPU. As execuções são **reprodutíveis bit a bit**: o mesmo trecho com a mesma semente dá o mesmo resultado em outro processo, com cuDNN determinístico e TF32 desligado.

A tarefa padrão é `denoising_snr10`; use `--task` para as outras. O modelo (845 MB) é baixado do Hugging Face no primeiro uso, numa revisão fixa, para `checkpoints/maestro-150k/`. Para usá-lo direto em Python:

```python
import audio_study as study
from audio_model import load_pretrained_model

model = load_pretrained_model("cuda")                                     # FP32, GPU determinística
problem = study.load_problem("denoising_snr10", "evaluation_00_0")        # limpo, y, A, sigma
result = study.dps(problem, model, scale=2.0, steps=200, use_polyak=True)  # DPS com Polyak, teto 2
print(study.metrics(problem, result["estimate"]))                          # SNR, SI-SDR, LSD, discrepância
study.write_wav("dps_polyak.wav", result["estimate"])
```

## Os dados

`data_preparation/prepare_maestro.py` não baixa o ZIP de 108 GB inteiro. Ele lê o diretório central do arquivo com requisições HTTP com intervalo de bytes e baixa só as gravações escolhidas, cada uma numa única requisição. Depois descomprime em memória e confere o CRC-32 ([`data_preparation/remote_zip.py`](data_preparation/remote_zip.py)). Os três conjuntos seguem a divisão do benchmark de imagens:

| conjunto | divisão do MAESTRO | gravações × trechos | uso |
| --- | --- | --- | --- |
| avaliação | teste | 16 × 2 = 32 | resultados |
| calibração | validação | 8 × 2 = 16 | janela do Wiener, $\zeta$ do DPS |
| prior | treino | 16 × 4 = 64 | espectro de potência do Wiener espectral |

As gravações têm entre 60 e 300 s e são sorteadas com semente fixa. Cada uma é convertida de 44,1 kHz para 16 kHz (`resample_poly`). Os trechos de 65.536 amostras (o tamanho de treino do modelo) são cortados em posições sorteadas, sem sobreposição, e trechos quase silenciosos (RMS abaixo de −40 dBFS) são rejeitados. Não há normalização de ganho nem clipping. `data/maestro/manifest.json` registra a origem de cada trecho e o SHA-256 de cada arquivo.

**Ruído.** `audio_study.load_problem` gera $y$ de forma determinística a partir da tarefa e do trecho. O desvio é dado pela SNR de entrada: $\sigma = \mathrm{rms}(s)\,10^{-\mathrm{SNR}/20}$, com o RMS calculado sobre os dois canais. Na tarefa principal, a SNR é 10 dB. Como no estudo de imagens, $\sigma$ é conhecido pelos métodos.

**Cuidado: contaminação.** O `maestro-150k` foi treinado no MAESTRO, muito provavelmente em todas as divisões. Os trechos de avaliação podem, portanto, não ser inéditos para o modelo. É improvável que um modelo de 221 M parâmetros memorize janelas específicas de 4 s em 200 h de áudio, mas os resultados não são equivalentes a dados nunca vistos.

## O que mudou do DPS de imagens para o de áudio

O algoritmo é o mesmo de `image_denoiser/dps_baseline.py`. A cada passo:

$$x_{s} = \mu(x_t, \hat s_0) + \tilde\sigma\, z - \zeta_t\, \nabla_{x_t} \lVert y - A\,\hat s_0(x_t)\rVert_2 .$$

O que muda vem do prior:

| | imagens (OpenAI ImageNet) | áudio (Dance Diffusion) |
| --- | --- | --- |
| tempo | discreto, 1.000 passos, $\beta_t$ linear | contínuo, $t\in[0,1]$, $\alpha_t=\cos(\pi t/2)$, $\sigma_t=\sin(\pi t/2)$ |
| saída da rede | $\epsilon$ e variância aprendida | $v=\alpha_t\epsilon-\sigma_t s$ |
| Tweedie | $\hat s_0 = (x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon)/\sqrt{\bar\alpha_t}$ | $\hat s_0 = \alpha_t x_t - \sigma_t \hat v$ |
| variância da proposta | aprendida (interpolação $\beta$, $\tilde\beta$) | posterior DDPM $\tilde\sigma^2=\sigma^2_{t\mid s}\sigma_s^2/\sigma_t^2$ |
| grade de tempo | reespaçamento do DDPM | espaçamento *crash* do próprio Dance Diffusion (mais passos com pouco ruído) |
| unidades | $[0,1]\to[-1,1]$, $\sigma$ dobra | a forma de onda já está em $[-1,1]$: nenhuma conversão |
| custo por passo | ≈ 0,27 s, 7,4 GB | ≈ 0,25 s, 4,7 GB (RTX 4070 SUPER) |

Entre dois tempos $t > s$, $\alpha_{t\mid s}=\alpha_t/\alpha_s$ e $\sigma^2_{t\mid s} = 1-\alpha^2_{t\mid s}$, e a média da proposta é $\mu = \frac{\alpha_{t\mid s}\sigma_s^2}{\sigma_t^2}x_t + \frac{\alpha_s\sigma^2_{t\mid s}}{\sigma_t^2}\hat s_0$. Os testes conferem que essa proposta preserva as marginais $q(x_s\mid s)$.

**O passo de Polyak** é o mesmo do estudo de imagens. Linearizando o resíduo $d_t(x_t) = \lVert y - A\hat s_0(x_t)\rVert$ na direção do gradiente $g$, o passo
$$\zeta_t = \mathrm{clip}\!\left(\frac{d_t - \sigma\sqrt m}{\lVert g\rVert^2},\ 0,\ \zeta_{\max}\right)$$
leva o resíduo ao raio de discrepância $\sigma\sqrt m$, que é a norma esperada do ruído. Quando o resíduo já está abaixo do raio, a guia desliga, o que é o princípio da discrepância. O passo não custa nenhuma avaliação extra da rede.

**Detalhe do modelo.** A configuração de 2022 do `maestro-150k` é anterior à opção `time_embedding_dim` do diffusers. As versões atuais criariam uma projeção de Fourier do tempo com 256 canais, contra 16 no checkpoint. `audio_model.py` corrige isso e recusa qualquer peso faltando ou sobrando. Além disso, o diffusers converte um `t` do tipo `float` do Python para `long`, o que transformaria todo $t<1$ em 0; o *wrapper* sempre passa um tensor.

## Métodos e métricas

| método | ideia | custo por trecho |
| --- | --- | --- |
| `wiener_stft` | Wiener local na STFT (janela de Hann de 64 ms, salto de 16 ms): ganho $S/(S+N)$ por célula tempo-frequência, com $S$ estimado pela média local de $\lvert Y\rvert^2$ menos o ruído; janela calibrada | CPU, ≈ 30 ms |
| `wiener_spectral` | LMMSE sob um prior gaussiano estacionário, com espectro de potência ajustado nos 64 trechos de treino; diagonal na DFT do trecho (lacunas: gradiente conjugado) | CPU, ≈ 10 ms |
| `tweedie` | o modelo como denoiser: $y$ é o estado de difusão no tempo $t^*=\tfrac{2}{\pi}\arctan\sigma$, e uma chamada dá $\mathbb E[s\mid y]$ sob o modelo | 1 chamada |
| `matching_sample` | amostragem ancestral sem guia a partir de $t^*$ (200 passos em $[0, t^*]$): uma amostra da posteriori | 200 chamadas, sem retropropagação |
| `dps` | DPS com um $\zeta$ fixo para todos os trechos, calibrado (o protocolo do estudo de imagens) | 200 chamadas + 200 retropropagações |
| `dps_radius` | DPS com $\zeta = \kappa\,\sigma\sqrt m$ por trecho, $\kappa$ calibrado (ver abaixo) | igual ao DPS |
| `dps_polyak` | DPS com passo de Polyak, teto $2\zeta^*$ (regra do estudo de imagens) | igual ao DPS |
| `dps_polyak_cap16` | DPS com passo de Polyak, teto 16 (sensibilidade ao teto) | igual ao DPS |
| `dps_cqtdiff` | DPS com a regra de passo da orientação por reconstrução do CQT-Diff (Moliner et al., 2023), como no código oficial: um deslocamento de comprimento fixo $\xi'\sqrt N\,\Delta\tau$ na direção $-g/\lVert g\rVert$, só abaixo de $\tau=1$; $\xi'$ calibrado | igual ao DPS |
| `dps_cqtdiff_dc` | o anterior mais o passo de consistência de dados (DC) do CQT-Diff: a média da proposta usa $Ay+(I-A)\hat s_0$ (só lacunas e extensão de banda) | igual ao DPS |
| `ddrm` | DDRM (Kawar et al., 2022) com o mesmo prior e a mesma grade de 200 passos, $\eta_b=1$, $\eta$ calibrado | 200 chamadas, sem retropropagação |
| `ddrm_paper` | DDRM com os padrões do artigo: 20 passos, $\eta=0{,}85$, $\eta_b=1$, sem calibração | 20 chamadas, sem retropropagação |

Métricas ([`metrics.py`](metrics.py)), sempre sobre as estimativas sem clipping:

- **SNR** (dB): $10\log_{10}\lVert s\rVert^2/\lVert s-\hat s\rVert^2$, o análogo do PSNR.
- **SI-SDR** (dB): SDR invariante à escala, a métrica usual de realce de áudio.
- **LSD** (dB): distância log-espectral, a média por quadro do RMS da diferença entre os espectros em dB. Pesa igualmente todas as frequências em dB, então ruído residual em bandas altas e silenciosas aparece, mesmo quando a SNR quase não muda. É o substituto barato de uma métrica perceptual.
- **ViSQOL** (MOS-LQO, de 1 a 5): o modelo de similaridade auditiva do Google, em modo áudio, usado como métrica principal no protocolo perceptual. Os dois sinais vão a um nível de escuta comum (RMS da referência a −20 dBFS); veja os limites na seção do protocolo perceptual.
- **discrepância**: $\lVert y-A\hat s\rVert/(\sigma\sqrt m)$, que vale 1 sobre a esfera de discrepância.

**Por que `dps_radius`.** O gradiente da norma não elevada ao quadrado, $\nabla_{x_t}\lVert y-A\hat s_0\rVert$, não depende do volume: um $\zeta$ fixo move $x_t$ o mesmo tanto num trecho a −14 dBFS e num a −31 dBFS, mas a correção necessária cresce com a amplitude. No ImageNet as imagens ocupam todas a mesma faixa $[-1,1]$, e um único $\zeta$ serve. No piano, o nível varia mais de 15 dB entre trechos. Escalar $\zeta$ pelo raio $\sigma\sqrt m$, proporcional ao nível do trecho para uma SNR fixa, torna o passo equivariante à amplitude, como o de Polyak. É a comparação justa para o DPS de passo fixo.

Os hiperparâmetros (janela do Wiener, $\zeta^*$, $\kappa^*$, $\xi'^*$, $\eta^*$) são escolhidos pela maior SI-SDR média nos trechos de calibração, nunca nos de avaliação. Isso vale também no protocolo perceptual, porque o ViSQOL quase não confere o conteúdo. As curvas de SNR ao longo da trajetória do DPS usam o sinal limpo e são **oráculos**: servem só para as figuras.

## Resultados

### Remoção de ruído, SNR de entrada de 10 dB (`outputs/study/denoising_snr10/`)

O protocolo usa 200 passos de DPS e o espaçamento *crash*, com a mesma semente de amostragem em todos os trechos. A calibração usou 4 trechos de validação; a avaliação, 16 trechos de teste de 8 gravações. Os intervalos são de 95 %, por *bootstrap* sobre os trechos.

| método | SNR (dB) | SI-SDR (dB) | LSD (dB) ↓ | discrepância | tempo por trecho |
| --- | --- | --- | --- | --- | --- |
| observação | 10,00 | 10,00 | 26,5 | 0 | — |
| Wiener STFT (janela 5×15) | 17,56 [17,17; 17,98] | 17,48 | 11,1 [10,0; 12,0] | 0,84 | 0,03 s |
| Wiener espectral | 15,43 [14,98; 15,84] | 15,37 | 10,7 [9,5; 12,0] | 0,77 | 0,01 s |
| Tweedie (1 chamada) | **19,77** [19,12; 20,46] | **19,72** | 5,3 [4,6; 5,9] | 0,94 | 0,2 s |
| amostra a partir de $t^*$ | 16,94 [16,27; 17,66] | 16,86 | **4,8** [4,3; 5,4] | 1,00 | 31 s |
| DPS, $\zeta^*=1{,}0$ fixo | 10,03 [8,56; 11,38] | 11,59 | 20,5 [18,4; 22,4] | 0,85 | 49 s |
| DPS, $\zeta=\kappa^*\sigma\sqrt m$, $\kappa^*=0{,}14$ | 8,70 [6,51; 10,72] | 10,57 | 20,1 [15,8; 24,0] | 0,98 | 49 s |
| **DPS + Polyak** (teto $2\zeta^*=2$) | 17,11 [16,44; 17,86] | 17,06 | 5,2 [4,4; 5,9] | **1,00** | 49 s |
| **DPS + Polyak** (teto 16) | 17,04 [16,35; 17,79] | 16,99 | **4,9** [4,3; 5,5] | **1,00** | 49 s |

Diferenças pareadas (média e intervalo de 95 %; "melhor em" conta os trechos):

| comparação | ΔSNR (dB) | ΔLSD (dB) |
| --- | --- | --- |
| Polyak − DPS fixo | **+7,08** [+5,71; +8,49], melhor em 16/16 | **−15,3** [−17,7; −12,8], melhor em 16/16 |
| Polyak − amostra a partir de $t^*$ | +0,18 [−0,16; +0,44] (empate) | +0,33 [−0,01; +0,86] (empate) |
| Polyak − Tweedie | −2,65 [−2,99; −2,38], melhor em 0/16 | −0,09 [−0,44; +0,41] (empate) |
| Polyak − Wiener STFT | −0,45 [−0,88; −0,01], melhor em 5/16 | **−5,9** [−6,6; −5,2], melhor em 16/16 |
| Polyak teto 2 − teto 16 | +0,07 [−0,25; +0,33] | +0,32 [+0,04; +0,80] |

**Leitura.**

1. **O passo de Polyak salva o DPS no áudio.** Com $\zeta$ fixo, o DPS quase não melhora a SNR da entrada, e o LSD mostra que o chiado continua lá. Com Polyak, ele ganha 7 dB de SNR e 15 dB de LSD em **todos** os 16 trechos, sem custo extra de rede, e termina exatamente sobre a esfera de discrepância (1,00 em todos os trechos).
2. **Por que o $\zeta$ fixo falha.** Há dois motivos, e a figura `trajetorias_dps_evaluation_00_0.png` mostra os dois.
   - *Nível*: o $\zeta$ certo muda com o volume do trecho. Na calibração, $\zeta = 0{,}5$ deixa o resíduo perto do raio nos dois trechos a −31 dBFS (0,9 e 1,3 vezes o raio), mas 2,5 a 2,8 vezes acima dele nos trechos a −14,5 e −21,6 dBFS. Normalizar o passo pelo raio ($\zeta=\kappa\sigma\sqrt m$) passa do ponto nos trechos altos: o $\zeta$ necessário cresce de forma sublinear com a amplitude, porque o prior não é equivariante ao ganho.
   - *Fim da cadeia*: com pouco ruído, $\hat s_0(x_t)\approx x_t$, e o gradiente aponta para $y$. Um $\zeta$ fixo nos muitos passos finais (o espaçamento *crash* concentra passos ali) puxa o estado de volta para $y$, **com o ruído**. A SNR de $\hat s_0$ (oráculo) chega a 21,5 dB no passo 190 do trecho 00_0 e cai para 14 dB no fim. Na média dos 16 trechos, o DPS fixo perde 2,2 dB entre o pico do oráculo e o fim; o Polyak perde 0,16 dB. Mesmo parando no pico (um oráculo), o DPS fixo ficaria em 12,7 dB.
   - *Escolher $\zeta$ por trecho também não basta.* Nos 4 trechos de calibração, tomar o melhor $\zeta$ da grade para cada trecho (outro oráculo) dá 14,4 dB de SI-SDR média. O Polyak, sem escolher nada por trecho, dá 17,7 dB nos mesmos trechos e vence em cada um deles (`calibration/dps_polyak_cap2_steps200/`).

   O passo de Polyak resolve os dois de uma vez. Ele é proporcional a $d_t-\sigma\sqrt m$, então acompanha a amplitude e encolhe para quase zero quando o resíduo chega ao raio, que é o princípio da discrepância aplicado a cada passo.
3. **O teto quase não importa.** Teto $2\zeta^*$ e teto 16 empatam em SNR; o teto 16 fica 0,3 dB melhor em LSD e ajuda nos trechos mais altos (no trecho 01_1, a −20,8 dBFS: 17,2 contra 15,6 dB). O passo de Polyak dispensa a calibração de $\zeta$ que o DPS fixo exige.
4. **Polyak ≈ a amostragem exata.** Para $A=I$, a observação *é* um estado de difusão, e amostrar a partir de $t^*$ dá uma amostra da posteriori do modelo, sem aproximação de verossimilhança. O DPS com Polyak empata com ela, o que indica que a aproximação do DPS, guiada pelo princípio da discrepância, não custa nada aqui.
5. **Amostra × média.** O Tweedie (uma única chamada da rede) é a estimativa MMSE do modelo e vence em SNR. Ele fica 2,65 dB acima das amostras da posteriori, perto dos 3 dB esperados entre média e amostra (o MSE de uma amostra é o dobro). Em LSD, as amostras empatam com o Tweedie ou o superam levemente: elas preservam a textura espectral, enquanto a média suaviza.
6. **Wiener.** O Wiener STFT chega perto em SNR (−0,45 dB em relação ao Polyak), mas deixa "ruído musical" e fica 5,9 dB pior em LSD. O Wiener espectral estacionário deixa um piso de ruído com a forma do espectro médio do piano.

**Ressalvas.** São 16 trechos de 8 gravações, então os trechos da mesma gravação não são independentes. Há a possível contaminação do MAESTRO e um único nível de ruído. Foram 200 passos, não os 1.000 do DPS original (ver a checagem abaixo). O LSD é um substituto, não uma medida perceptual validada; vale ouvir os WAVs em `outputs/study/denoising_snr10/wav/`.

### 1.000 passos em vez de 200 (`outputs/study_steps1000/`)

Esta checagem usa os 4 primeiros trechos de avaliação. O $\zeta$ fixo e o teto do Polyak foram escalados por 200/1000, o que mantém a mesma guia total, sem recalibração.

| método | SNR com 200 passos | SNR com 1.000 passos | LSD com 1.000 passos | discrepância |
| --- | --- | --- | --- | --- |
| DPS, $\zeta$ fixo | 10,51 | 10,62 | 24,9 | 0,54 |
| DPS + Polyak (teto 16) | 18,69 | 18,34 | 4,4 | 1,00 |

Cinco vezes mais passos não mudam nenhum dos dois. O DPS fixo continua ajustando o ruído (discrepância de 0,04 a 0,58 em três dos quatro trechos). O problema dele é o passo, não a discretização.

### Preenchimento de lacunas: 4 × 100 ms, SNR de 30 dB (`outputs/study/gap_inpainting/`)

Aqui não há atalho exato como a amostragem a partir de $t^*$: o DPS é a ferramenta. A calibração usou 3 trechos e a grade $\zeta\in\{0{,}25; 0{,}5; 1; 2; 4\}$. O vencedor foi $\zeta^*=2$; com $\zeta = 4$, o DPS diverge nos trechos baixos (discrepância 8). A avaliação usou 8 trechos. A coluna **SNR nas lacunas** mede só as amostras que faltavam, ou seja, a parte que precisa ser inventada.

| método | SNR | LSD | SNR nas lacunas | discrepância | tempo |
| --- | --- | --- | --- | --- | --- |
| observação (lacunas em zero) | 11,74 | 12,5 | 0,00 | 0 | — |
| Wiener gaussiano (gradiente conjugado, ≤ 1.000 iterações) | 11,99 | 8,0 | 0,23 | 0,49 | 2,7 s |
| DPS, $\zeta^*=2$ fixo | 14,44 | 14,8 | 3,34 | 1,32 | 49 s |
| **DPS + Polyak** (teto 4) | **15,68** | **3,8** | **3,97** | **1,00** | 49 s |

Polyak − DPS fixo: ΔSNR **+1,24** [+0,61; +1,90], melhor em 7/8; ΔLSD **−11,1** [−12,1; −10,1], melhor em 8/8; ΔSNR nas lacunas **+0,62** [+0,23; +1,03], melhor em 7/8.

O prior gaussiano estacionário praticamente não preenche as lacunas: 0,2 dB, quase o mesmo que deixar zeros. Os dois DPS inventam conteúdo coerente, 3 a 4 dB acima. O DPS fixo, porém, piora o LSD em relação à própria observação (14,8 contra 12,5 dB), porque deixa ruído e artefatos nas partes observadas. O Polyak não tem esse problema.

### Extensão de banda: passa-baixas em 2 kHz, SNR de 30 dB (`outputs/study/bandwidth_extension/`)

A calibração usou 3 trechos e a grade $\zeta\in\{0{,}25; 0{,}5; 1; 2\}$, com $\zeta^*=1$ no interior da grade. A avaliação usou 8 trechos. A coluna **LSD > 2 kHz** mede só a banda que precisa ser inventada.

| método | SNR | LSD | LSD > 2 kHz | discrepância |
| --- | --- | --- | --- | --- |
| observação | 25,33 | 12,6 | 14,4 | 0,87 |
| Wiener espectral | **27,15** | 8,3 | 9,1 | 0,87 |
| DPS, $\zeta^*=1$ fixo | 18,00 [11,86; 23,84] | 6,2 | 6,2 | 5,85 |
| **DPS + Polyak** (teto 2) | 25,44 | **4,2** | **4,4** | **1,00** |

Polyak − DPS fixo: ΔSNR **+7,4** [+2,5; +12,9], melhor em 5/8; ΔLSD **−2,0** [−2,8; −1,3], melhor em 8/8; ΔLSD acima de 2 kHz **−1,8** [−2,5; −1,2], melhor em 8/8.

A SNR quase não informa nesta tarefa: o piano tem pouca energia acima de 2 kHz, e a observação já tem 25 dB. O Wiener vence em SNR porque é ótimo na banda baixa e devolve zero acima do corte. Ele não estende a banda (ver `espectrogramas_evaluation_00_0.png`). O DPS + Polyak inventa harmônicos acima de 2 kHz, alinhados com os ataques das notas, e tem o melhor LSD. O DPS fixo erra o ajuste aos dados por um fator de quase 6 em média e distorce a banda observada; a SNR dele cai abaixo da SNR da própria observação.

### Comparação com CQT-Diff e DDRM (mesmo prior, mesmos trechos)

Todos os métodos usam o mesmo prior, os mesmos trechos de calibração (4, 3 e 3) e de avaliação (16, 8 e 8), a mesma métrica de calibração (SI-SDR média) e a mesma grade de 200 passos. Muda só a regra que impõe a observação. Reproduza com `.venv/bin/python scripts/run_comparisons.py` (cerca de 3,3 h de GPU, retomável). Valores calibrados:

| tarefa | $\xi'^*$ (passo CQT-Diff) | $\xi'^*$ (passo + DC) | $\eta^*$ (DDRM) |
| --- | --- | --- | --- |
| remoção de ruído | 0,52 | — | 0,85 |
| lacunas | 1,0 | 1,0 | 1,0 |
| extensão de banda | 0,58 | 0,52 | 0,95 |

As grades: $\xi'$ começa em $\{0{,}03; 0{,}1; 0{,}3; 1; 3\}$, cresce enquanto o melhor valor está na borda e é refinada por $\sqrt3$ em volta dele; $\eta\in\{0; 0{,}5; 0{,}85; 0{,}95; 1\}$. O `ddrm_paper` não é calibrado.

**Remoção de ruído** (16 trechos). Custo em chamadas da rede / retropropagações, segundos por trecho e pico de memória da GPU.

| método | SI-SDR (dB) | LSD (dB) ↓ | discrepância | custo |
| --- | --- | --- | --- | --- |
| Tweedie (referência MMSE) | **19,72** [19,06; 20,42] | 5,3 | 0,94 | 1 / 0, 0,2 s |
| DDRM, $\eta^*=0{,}85$ | 18,86 [18,20; 19,58] | **4,7** [4,1; 5,3] | 0,93 | 200 / 0, 32 s, 1,2 GB |
| DPS + passo CQT-Diff, $\xi'^*=0{,}52$ | 17,78 [17,30; 18,27] | 7,5 [6,2; 9,0] | 0,89 | 200 / 200, 51 s, 4,7 GB |
| DDRM do artigo (20 passos) | 17,57 [16,79; 18,48] | 5,6 | 1,01 | 20 / 0, 3,3 s, 1,2 GB |
| **DPS + Polyak** | 17,06 [16,39; 17,82] | 5,2 [4,4; 5,9] | 1,00 | 200 / 200, 49 s, 4,7 GB |
| amostra a partir de $t^*$ | 16,86 | 4,8 | 1,00 | 200 / 0, 31 s |

**Lacunas** (8 trechos).

| método | SI-SDR (dB) | LSD (dB) ↓ | SNR nas lacunas | discrepância | tempo |
| --- | --- | --- | --- | --- | --- |
| DDRM, $\eta^*=1$ | **16,46** [13,78; 19,56] | 4,1 | **4,93** | 1,12 | 29 s |
| DPS + passo CQT-Diff, $\xi'^*=1$ | 15,68 [13,10; 18,63] | 5,5 | 4,08 | 0,66 | 50 s |
| **DPS + Polyak** | 15,55 [13,07; 18,41] | **3,8** | 3,97 | 1,00 | 49 s |
| CQT-Diff (passo + DC), $\xi'^*=1$ | 14,91 | 12,0 | 3,46 | 0,03 | 49 s |
| DDRM do artigo | 14,47 | 4,4 | 3,18 | 1,51 | 3,1 s |
| DPS, $\zeta^*$ fixo | 14,26 | 14,8 | 3,34 | 1,32 | 49 s |

**Extensão de banda** (8 trechos).

| método | SI-SDR (dB) | LSD (dB) ↓ | LSD > 2 kHz ↓ | discrepância | tempo |
| --- | --- | --- | --- | --- | --- |
| Wiener espectral (não estende a banda) | **27,14** | 8,3 | 9,1 | 0,87 | 0,01 s |
| DDRM, $\eta^*=0{,}95$ | 26,18 [23,40; 29,28] | 4,7 | 5,1 | 0,97 | 29 s |
| DPS + passo CQT-Diff, $\xi'^*=0{,}58$ | 25,69 [22,70; 29,09] | **4,2** | 4,4 | 0,99 | 51 s |
| **DPS + Polyak** | 25,43 [22,59; 28,61] | **4,2** | **4,4** | 1,00 | 49 s |
| CQT-Diff (passo + DC), $\xi'^*=0{,}52$ | 25,41 | 4,5 | 4,7 | 0,87 | 51 s |
| DDRM do artigo | 23,85 | 5,0 | 5,1 | 1,44 | 3,3 s |
| DPS, $\zeta^*$ fixo | 20,24 | 6,2 | 6,2 | 5,85 | 49 s |

Diferenças pareadas em relação ao DPS + Polyak (média, intervalo de 95 %, trechos em que o método é melhor). Na extensão de banda, a coluna de LSD é a de acima de 2 kHz.

| método − Polyak | ΔSI-SDR ruído | ΔLSD ruído | ΔSI-SDR lacunas | ΔLSD lacunas | ΔSI-SDR banda | ΔLSD > 2 kHz banda |
| --- | --- | --- | --- | --- | --- | --- |
| DDRM | **+1,79** [+1,55; +2,11], 16/16 | **−0,45** [−0,93; −0,16], 16/16 | **+0,91** [+0,27; +1,52], 6/8 | +0,38 [+0,22; +0,55], 0/8 | **+0,75** [+0,57; +0,91], 8/8 | +0,66 [+0,31; +1,00], 0/8 |
| passo CQT-Diff | +0,72 [+0,30; +1,14], 13/16 | +2,34 [+1,34; +3,52], 1/16 | +0,13 [−0,06; +0,34], 5/8 | +1,71 [+1,11; +2,39], 0/8 | +0,26 [+0,06; +0,49], 5/8 | +0,02 [−0,00; +0,04], 2/8 |
| passo + DC | — | — | −0,64 [−1,01; −0,29], 1/8 | +8,28 [+7,21; +9,27], 0/8 | −0,01 [−0,13; +0,14], 3/8 | +0,23 [−0,02; +0,54], 3/8 |
| DDRM do artigo | +0,50 [+0,07; +0,98], 12/16 | +0,48 [−0,07; +0,86], 1/16 | −1,08 [−1,69; −0,44], 1/8 | +0,61 [+0,49; +0,75], 0/8 | −1,58 [−3,95; +0,09], 3/8 | +0,64 [+0,37; +0,91], 0/8 |

**Leitura.**

1. **Passo do CQT-Diff × passo de Polyak** é a comparação mais direta: as duas são regras de passo para o mesmo DPS, com o mesmo custo. Em SI-SDR, o CQT-Diff empata nas lacunas e fica de 0,3 a 0,7 dB acima nas outras duas tarefas. Em LSD, o Polyak é melhor na remoção de ruído (2,3 dB, 15/16) e nas lacunas (1,7 dB, 8/8), e eles empatam na extensão de banda. O motivo aparece na discrepância: o passo do CQT-Diff termina abaixo do raio do ruído (0,89 e 0,66), ou seja, ajusta parte do ruído, que continua audível nas bandas silenciosas. O Polyak para em 1,00. O $\xi'$ do CQT-Diff também é mais sensível: na calibração da remoção de ruído, a SI-SDR média vai de 16,1 a 18,1 e a 14,4 dB com $\xi'$ = 0,3, 0,52 e 1, e o $\xi'^*$ muda de uma tarefa para outra. Já o teto do Polyak vai de 2 a 16 sem mudar a SI-SDR (17,06 contra 16,99).
2. **O DDRM tem a maior SI-SDR nas três tarefas**, sem retropropagação, com 60 a 65 % do tempo e um quarto da memória. Na remoção de ruído, ele também vence em LSD. Nas lacunas e na extensão de banda, o $\eta$ que maximiza a SI-SDR perde em LSD para o Polyak (acima de 2 kHz, 0/8 trechos). Há três ressalvas:
   - O DDRM precisa da SVD de $A$. Aqui os três operadores são projeções ortogonais, o melhor caso dele. O DPS só precisa de um $A$ diferenciável, mesmo não linear (saturação, codecs), algo que este estudo **não** testou.
   - Com 200 passos e $\eta<1$, o DDRM se contrai em direção à média da posteriori. No teste gaussiano, o MSE fica em 1,16 vez o MMSE com $\eta=0{,}85$; uma amostra exata teria 2 vezes. A SI-SDR premia a média: o Tweedie, com uma chamada, vence o DDRM na remoção de ruído. O DPS + Polyak empata com a amostra exata da posteriori, que é o que ele se propõe a ser.
   - No regime do próprio artigo (20 passos, $\eta=0{,}85$), o DDRM vence o Polyak só na remoção de ruído (+0,5 dB) e perde nas lacunas (−1,1 dB) e na extensão de banda (−1,6 dB).
3. **O passo de consistência de dados do CQT-Diff atrapalha com $y$ ruidoso.** Ele copia $y$, com o ruído, para a parte observada. Nas lacunas, a discrepância vai a 0,03 e o LSD a 12,0 dB, quase o da própria observação (12,5). O CQT-Diff usa esse passo com observações sem ruído.

**Ressalvas.** Não rodamos o modelo do CQT-Diff (22,05 kHz, treinado por eles), seu amostrador de Heun nem o *churn*: comparamos só a regra de guia, no nosso prior. A regra segue o código oficial (norma não elevada ao quadrado, gradiente normalizado), que difere da fórmula do artigo. As amostras continuam pequenas (8 trechos nas lacunas e na extensão de banda), e valem as ressalvas acima sobre o MAESTRO.

### Protocolo perceptual: ViSQOL, 1.000 passos no DPS e 20 no DDRM (`outputs/study_visqol/`)

Este protocolo refaz as três tarefas nos mesmos trechos, com a contagem de passos dos artigos e com uma métrica perceptual à frente das tabelas:

- **Passos.** O DPS e suas regras de passo (ζ fixo, Polyak e o passo do CQT-Diff) rodam 1.000 passos, como no artigo do DPS. O DDRM roda os 20 passos do seu artigo, com $\eta$ recalibrado.
- **Métrica principal: ViSQOL.** É o ViSQOL v3 em modo áudio (MOS-LQO de 1 a 5, maior é melhor). Entre as métricas abertas com referência, é a que melhor acompanha notas humanas em música (Torcoli et al., 2021). Usamos o porte em Python `visqol-python`, com os dois sinais em mono e reamostrados para 48 kHz.
- **Nível de escuta.** O ViSQOL depende do volume: ele corta o espectrograma num piso absoluto de −45 dB, e os trechos daqui variam de −31 a −18 dBFS. Por isso, referência e estimativa recebem o mesmo ganho, que leva o RMS da referência a −20 dBFS. A cópia perfeita marca 4,73, o teto conhecido do modo áudio.
- **Calibração.** Os hiperparâmetros continuam escolhidos pela **SI-SDR** média nos trechos de calibração, não pelo ViSQOL. O ViSQOL quase não confere o conteúdo:
  - um trecho de piano sem relação com a referência marca cerca de 3,3 (de 2,9 a 3,7), mais do que o trecho certo com ruído a 10 dB (2,3);
  - com 1.000 passos, o ViSQOL do DPS de ζ fixo sobe sempre que ζ desce: 2,92 / 2,79 / 2,47 / 2,30 com ζ = 0,05 / 0,1 / 0,2 / 0,4.

  Calibrar por ele levaria ζ* a zero, a amostras limpas que ignoram $y$, e com ele o teto do Polyak ($2\zeta^*$). O LPIPS das imagens não tem esse problema, porque uma imagem diferente recebe um LPIPS ruim.
- **Extensão de banda.** O ViSQOL quase não enxerga a banda acima de 2 kHz: um passa-baixas em 2 kHz só o leva de 4,73 a 4,66. Nessa tarefa ele mede sobretudo o ruído na banda baixa, e o LSD acima de 2 kHz continua sendo a medida da extensão.

**Valores calibrados.** Os valores 0 e 1 de $\eta^*$ são os extremos do domínio do DDRM.

| | remoção de ruído | lacunas | extensão de banda |
| --- | --- | --- | --- |
| $\zeta^*$ (1.000 passos) | 0,2 | 0,57 | 0,28 |
| teto do Polyak, $2\zeta^*$ | 0,4 | 1,14 | 0,56 |
| $\xi'^*$ do CQT-Diff | 0,52 | 1,0 | 1,0 |
| $\eta^*$ do DDRM (20 passos) | 0 | 1 | 1 |

**Remoção de ruído** (16 trechos, intervalos bootstrap de 95 %):

| método | ViSQOL | SI-SDR (dB) | LSD (dB) | discrepância | s por trecho |
| --- | --- | --- | --- | --- | --- |
| amostra a partir de $t^*$ | **4,40** [4,32; 4,48] | 16,86 | **4,83** | 1,00 | 31 |
| DPS + Polyak | 4,30 [4,19; 4,41] | 16,96 | 5,28 | 1,00 | 230 |
| DDRM ($\eta^*=0$) | 4,29 [4,19; 4,39] | 19,31 | 5,13 | 0,94 | 2,9 |
| Tweedie (1 chamada) | 4,28 [4,19; 4,38] | **19,72** | 5,26 | 0,94 | 0,2 |
| DDRM do artigo ($\eta=0{,}85$) | 4,28 [4,18; 4,37] | 17,57 | 5,65 | 1,01 | 3,3 |
| Wiener espectral | 4,13 [4,01; 4,25] | 15,37 | 10,74 | 0,77 | < 0,01 |
| passo do CQT-Diff | 3,50 [3,45; 3,56] | 17,13 | 11,90 | 0,89 | 230 |
| Wiener STFT | 3,27 [3,25; 3,30] | 17,48 | 11,05 | 0,84 | 0,01 |
| DPS, $\zeta$ fixo | 2,46 [2,37; 2,55] | 11,44 | 23,87 | 0,37 | 230 |
| observação $y$ | 2,30 [2,27; 2,32] | 10,00 | 26,46 | | |

**Preenchimento de lacunas** (8 trechos):

| método | ViSQOL | SI-SDR (dB) | SNR nas lacunas (dB) | LSD (dB) | discrepância |
| --- | --- | --- | --- | --- | --- |
| DPS + Polyak | **4,49** [4,36; 4,58] | 15,97 | 4,39 | **3,80** | 1,00 |
| DDRM ($\eta^*=1$) | 4,36 [4,24; 4,49] | 15,60 | 4,41 | 4,39 | 1,51 |
| DDRM do artigo | 4,36 [4,23; 4,48] | 14,47 | 3,18 | 4,36 | 1,51 |
| passo do CQT-Diff | 4,01 [3,95; 4,08] | **16,15** | **4,58** | 6,24 | 0,66 |
| Wiener espectral | 3,81 [3,70; 3,92] | 11,69 | 0,23 | 8,03 | 0,49 |
| DPS, $\zeta$ fixo | 3,32 [3,29; 3,36] | 15,50 | 4,19 | 12,68 | 0,45 |
| observação $y$ | 3,27 [3,22; 3,30] | 11,43 | 0 | 12,47 | |

**Extensão de banda** (8 trechos). A discrepância de 0,87 é um piso: quem reproduz a banda baixa de $y$ inteira, com o ruído, fica nele.

| método | ViSQOL | SI-SDR (dB) | LSD (dB) | LSD > 2 kHz (dB) | discrepância |
| --- | --- | --- | --- | --- | --- |
| DPS + Polyak | **4,48** [4,34; 4,60] | 24,96 | **4,15** | **4,35** | 1,00 |
| DDRM do artigo | 4,42 [4,28; 4,55] | 23,85 | 4,97 | 5,06 | 1,44 |
| DDRM ($\eta^*=1$) | 4,42 [4,28; 4,54] | 24,10 | 5,23 | 5,36 | 1,44 |
| Wiener espectral | 4,38 [4,25; 4,50] | **27,14** | 8,28 | 9,10 | 0,87 |
| passo do CQT-Diff | 4,16 [3,98; 4,37] | 25,04 | 6,20 | 6,84 | 0,87 |
| DPS, $\zeta$ fixo | 4,13 [3,96; 4,33] | 24,96 | 6,90 | 7,67 | 0,87 |
| observação $y$ | 3,39 [3,38; 3,41] | 25,31 | 12,58 | 14,37 | 0,87 |

Nas lacunas e na extensão de banda, cada trecho com DPS leva cerca de 230 s e com DDRM cerca de 3 s, como na remoção de ruído.

**Diferenças pareadas contra o DPS + Polyak.** Cada célula traz a diferença média, o intervalo de 95 % e o número de trechos em que o método vence o Polyak. Sinal positivo é melhor para ViSQOL e SI-SDR e pior para LSD. A coluna de LSD usa o LSD acima de 2 kHz na extensão de banda.

| tarefa | método | ViSQOL | SI-SDR (dB) | LSD (dB) |
| --- | --- | --- | --- | --- |
| ruído | amostra a partir de $t^*$ | +0,10 [+0,03; +0,22], 12/16 | −0,09 [−0,30; +0,19] | −0,45 [−1,28; +0,03] |
| ruído | Tweedie | −0,02 [−0,12; +0,12], 3/16 | +2,76 [+2,55; +3,05] | −0,03 [−0,87; +0,48] |
| ruído | DDRM | −0,01 [−0,10; +0,13], 2/16 | +2,36 [+2,09; +2,70] | −0,15 [−1,00; +0,33] |
| ruído | passo do CQT-Diff | −0,80 [−0,94; −0,67], 0/16 | +0,17 [−0,41; +0,67] | +6,62 [+5,18; +8,29] |
| ruído | DPS, $\zeta$ fixo | −1,84 [−1,97; −1,69], 0/16 | −5,51 [−6,74; −4,35] | +18,6 [+16,7; +20,3] |
| lacunas | DDRM | −0,12 [−0,18; −0,07], 0/8 | −0,36 [−1,14; +0,41] | +0,58 [+0,42; +0,77] |
| lacunas | passo do CQT-Diff | −0,47 [−0,59; −0,34], 0/8 | +0,19 [−0,05; +0,52] | +2,43 [+1,71; +3,22] |
| lacunas | DPS, $\zeta$ fixo | −1,16 [−1,28; −1,03], 0/8 | −0,47 [−1,07; +0,13] | +8,88 [+7,73; +10,07] |
| banda | DDRM | −0,07 [−0,10; −0,04], 0/8 | −0,87 [−3,30; +0,84] | +1,01 [+0,59; +1,43] |
| banda | Wiener espectral | −0,11 [−0,14; −0,07], 0/8 | +2,17 [+1,73; +2,55] | +4,75 [+2,92; +6,41] |
| banda | passo do CQT-Diff | −0,32 [−0,55; −0,11], 2/8 | +0,08 [−0,20; +0,33] | +2,49 [+1,05; +3,85] |
| banda | DPS, $\zeta$ fixo | −0,36 [−0,58; −0,14], 2/8 | −0,01 [−0,35; +0,25] | +3,32 [+1,77; +4,80] |

**200 passos contra 1.000.** Comparação nos mesmos trechos de avaliação, com o ViSQOL calculado no mesmo nível nos dois casos. A coluna de 200 passos vem do estudo por SI-SDR. A linha do DDRM compara 200 passos com os 20 do artigo.

| método | tarefa | ViSQOL, 200 → 1.000 | SI-SDR, 200 → 1.000 (dB) | LSD, 200 → 1.000 (dB) |
| --- | --- | --- | --- | --- |
| DPS + Polyak | ruído / lacunas / banda | 4,26 → 4,30 / 4,42 → 4,49 / 4,45 → 4,48 | 17,06 → 16,96 / 15,55 → 15,97 / 25,43 → 24,96 | 5,2 → 5,3 / 3,8 → 3,8 / 4,2 → 4,2 |
| DPS, $\zeta$ fixo | ruído / lacunas / banda | 2,62 → 2,46 / 3,18 → 3,32 / 4,02 → 4,13 | 11,59 → 11,44 / 14,26 → 15,50 / 20,24 → 24,96 | 20,5 → 23,9 / 14,8 → 12,7 / 6,2 → 6,9 |
| passo do CQT-Diff | ruído / lacunas / banda | 4,14 → 3,50 / 4,05 → 4,01 / 4,44 → 4,16 | 17,78 → 17,13 / 15,68 → 16,15 / 25,69 → 25,04 | 7,5 → 11,9 / 5,5 → 6,2 / 4,2 → 6,2 |
| DDRM (200 → 20 passos) | ruído / lacunas / banda | 4,30 → 4,29 / 4,40 → 4,36 / 4,42 → 4,42 | 18,86 → 19,31 / 16,46 → 15,60 / 26,18 → 24,10 | 4,7 → 5,1 / 4,1 → 4,4 / 4,7 → 5,2 |

**Leitura.**

1. **Pelo ViSQOL, o DPS + Polyak é o melhor amostrador guiado nas três tarefas.**
   - Nas lacunas e na extensão de banda, ele tem o maior ViSQOL de todos os métodos e o menor LSD, e vence o DDRM em todos os 8 trechos. As diferenças são pequenas (0,07 a 0,12 de MOS), mas consistentes.
   - Na remoção de ruído, empata com o Tweedie e o DDRM, cujos intervalos contêm o zero. Perde só para a amostra a partir de $t^*$, que é a amostragem exata da posteriori nessa tarefa (+0,10, 12/16).
2. **A SI-SDR conta outra história. É o compromisso entre percepção e distorção.** Na remoção de ruído, o Tweedie e o DDRM com $\eta^*=0$ (determinístico) passam o Polyak em 2,4 a 2,8 dB de SI-SDR, sem ganhar em ViSQOL. Esses métodos se aproximam da média da posteriori, que minimiza o erro quadrático. O Polyak e a amostra de $t^*$ são amostras, que pagam em SI-SDR e não perdem em percepção. Na extensão de banda, o Wiener espectral tem a maior SI-SDR (+2,2 dB) com ViSQOL e LSD piores.
3. **O passo fixo e o passo do CQT-Diff ajustam o ruído, e o ViSQOL vê isso, mesmo quando a SI-SDR não vê.**
   - A discrepância deles fica abaixo de 1: 0,37 e 0,89 na remoção de ruído, 0,45 e 0,66 nas lacunas, e o piso de 0,87 na extensão de banda.
   - Nas lacunas, o DPS fixo empata com o Polyak em SI-SDR (−0,47 dB, com intervalo que contém o zero). Ao mesmo tempo, perde 1,16 de ViSQOL e tem 8,9 dB a mais de LSD: preenche as lacunas, mas deixa o ruído em volta, e o LSD dele (12,7) é o da observação.
   - O alvo de discrepância do Polyak é o que impede esse ajuste.
4. **1.000 passos não mudam o Polyak.**
   - O ViSQOL dele melhora de 0,04 a 0,07 e a SI-SDR varia ±0,5 dB, com 5 vezes o custo (cerca de 230 s por trecho em vez de 49 s).
   - O DPS fixo ganha SI-SDR nas lacunas e na extensão de banda, mas continua ajustando o ruído.
   - O passo do CQT-Diff piora em percepção: com $\xi'$ escolhido pela SI-SDR, ele ajusta mais ruído (na remoção de ruído, LSD de 7,5 para 11,9 dB e ViSQOL de 4,14 para 3,50).
5. **Custo.** O DDRM de 20 passos leva cerca de 3 s por trecho e fica a 0,01 a 0,12 de ViSQOL do Polyak de 1.000 passos, que leva 230 s. Como na comparação por SI-SDR, ele precisa da SVD do operador, e aqui todos os operadores são projeções.

**Ressalvas.**

- Diferenças de 0,1 de MOS no ViSQOL não foram validadas com ouvintes.
- O ViSQOL é cego ao conteúdo e quase cego à banda alta, como dito acima.
- O porte em Python tem um único mantenedor, e a validação contra a versão em C++ é declarada por ele.
- As amostras são pequenas: 8 trechos nas lacunas e na extensão de banda.
- Valem as ressalvas sobre o MAESTRO.
- Um critério perceptual de calibração favoreceria guias mais fracas do que as escolhidas aqui pela SI-SDR.
- A FAD (*Fréchet Audio Distance*) foi considerada e não usada, por três motivos:
  - mede um conjunto, e cada método tem só 33 a 65 s de áudio de avaliação aqui;
  - ignora a fidelidade a cada trecho;
  - exigiria outro modelo de *embeddings*.

### Em resumo

Em todas as tarefas, o DPS de passo fixo herdado do protocolo de imagens é frágil no áudio. O $\zeta$ certo depende do nível do trecho, e o passo fixo puxa a estimativa para o ruído no fim da cadeia. O passo de Polyak, de custo zero, aplica o princípio da discrepância a cada passo e corrige os dois problemas. Com ele, o DPS termina sobre a esfera de discrepância (1,000) em todos os 40 trechos das três tarefas, enquanto o passo fixo vai de 0,02 a 13,7. Ele também é insensível ao teto e não precisa de um $\zeta$ calibrado. Na remoção de ruído, empata com a amostragem exata da posteriori. Nas tarefas em que o DPS é necessário, vence o passo fixo em LSD em todos os trechos e em SNR na maioria deles (7/8 nas lacunas, 5/8 na extensão de banda).

Contra outras regras com o mesmo prior, o quadro é mais modesto. O passo de Polyak fica a até 0,7 dB do passo do CQT-Diff em SI-SDR e o supera em LSD, porque não ajusta o ruído. O DDRM, porém, tem a maior SI-SDR nas três tarefas, a menor custo, nestes operadores que são projeções. A vantagem esperada do DPS + Polyak sobre o DDRM está em operadores sem SVD conhecida, e isso ainda falta testar.

Com o ViSQOL à frente, o quadro muda a favor do Polyak. Ele é o melhor amostrador guiado em percepção nas três tarefas e, nas lacunas e na extensão de banda, vence também o DDRM em todos os trechos. A diferença é pequena em MOS, mas vem com LSD menor. A vantagem do DDRM e do Tweedie em SI-SDR é a de estimadores próximos da média da posteriori, e não aparece no ViSQOL. Os 1.000 passos do artigo do DPS não mudam o Polyak.

## Organização

| arquivo | conteúdo |
| --- | --- |
| [`dps_audio.py`](dps_audio.py) | DPS para formas de onda: grade de tempo, coeficientes da posteriori contínua, Tweedie com predição $v$, gradiente da medida, passo de Polyak, passo e consistência de dados do CQT-Diff, DDRM, amostragem ancestral |
| [`diffusion_denoiser.py`](diffusion_denoiser.py) | o modelo como denoiser para $A=I$: Tweedie e amostragem a partir de $t^*$ |
| [`audio_model.py`](audio_model.py) | download e carregamento do `maestro-150k` (FP32, GPU determinística) |
| [`operators.py`](operators.py) | operadores $A$: identidade, passa-baixas periódico, máscara de amostras e gerador de lacunas |
| [`classical.py`](classical.py) | Wiener STFT, Wiener espectral (identidade e passa-baixas) e Wiener com máscara (gradiente conjugado) |
| [`metrics.py`](metrics.py) | SNR, SI-SDR, LSD, discrepância e ViSQOL |
| [`audio_study.py`](audio_study.py) | tarefas, `load_problem`, um método por função, `run_cached` (um `.npz` por execução) |
| [`scripts/run_study.py`](scripts/run_study.py) | linha de comando: `calibrate`, `evaluate` e `summarize` |
| [`scripts/run_comparisons.py`](scripts/run_comparisons.py) | calibração, avaliação e resumo do passo do CQT-Diff e do DDRM, nos mesmos trechos |
| [`scripts/run_perceptual_study.py`](scripts/run_perceptual_study.py) | o protocolo perceptual: DPS com 1.000 passos, DDRM com 20 e tabelas lideradas pelo ViSQOL, em `outputs/study_visqol/` |
| [`scripts/export_listening.py`](scripts/export_listening.py) | página de escuta A/B (WAVs com o mesmo ganho por trecho, espectrogramas) em `outputs/listening/` |
| [`data_preparation/`](data_preparation/) | leitura do ZIP remoto e corte dos trechos do MAESTRO |
| [`tests/`](tests/) | testes em CPU com modelos de brinquedo, incluindo um prior gaussiano exato |

`data/`, `outputs/`, `checkpoints/` e `.venv/` não vão para o git.
