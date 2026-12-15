# Escuta: DPS-Polyak em áudio

Página de escuta A/B do estudo de restauração de áudio com o DPS (passo fixo, passo de Polyak e regra de passo do CQT-Diff) e o DDRM, todos com a prior Dance Diffusion `harmonai/maestro-150k`. Cobre três tarefas: remoção de ruído (10 dB), preenchimento de lacunas (4 × 100 ms) e extensão de banda (passa-baixas em 2 kHz).

A página é estática (`index.html`, `audio/`, `spec/`) e é servida pelo GitHub Pages a partir da pasta `docs/` do branch principal.

Para gerá-la de novo, rode no projeto `audio_denoiser`:

```bash
.venv/bin/python scripts/export_listening.py --protocol visqol \
    --methods dps dps_cqtdiff ddrm dps_polyak --output docs
```

O comando substitui `index.html`, `audio/` e `spec/` e não apaga os outros arquivos da pasta, como este README e o `.nojekyll`.

Os trechos são do MAESTRO v3 (Hawthorne et al., 2019), sob licença CC BY-NC-SA 4.0.
