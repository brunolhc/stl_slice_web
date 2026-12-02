#!/usr/bin/env python3
"""
stl_slicer.py - Fatiamento (slicing) 3D de 1 ou 2 arquivos STL em volumes .nii ou .nrrd

Os arquivos são fatiados JUNTOS: todos compartilham a mesma grade 3D (mesma caixa
delimitadora combinada, mesmo espaçamento, mesmo número de fatias). Assim, os volumes
de saída ficam perfeitamente alinhados entre si. Gera 1 volume (máscara binária 0/1)
por STL de entrada.

Informe o espaçamento entre fatias OU o número de fatias:
  - espaçamento -> número de fatias = ceil(comprimento_no_eixo / espaçamento)
  - nº de fatias -> espaçamento      = comprimento_no_eixo / nº_de_fatias

Dependências:
    pip install numpy scipy trimesh pillow nibabel pynrrd networkx

Exemplos:
    python stl_slicer.py femur.stl tibia.stl --espacamento 0.5 --formato nii
    python stl_slicer.py peca.stl --n-fatias 200 --formato nrrd --eixo z --saida resultados/
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
import nibabel as nib
import nrrd

EIXOS = {"x": 0, "y": 1, "z": 2}


# --------------------------------------------------------------------------- #
# Cálculo de espaçamento / número de fatias
# --------------------------------------------------------------------------- #
def calcular_fatiamento(comprimento, espacamento=None, n_fatias=None):
    """Recebe espaçamento OU n_fatias e devolve (n_fatias, espacamento)."""
    if (espacamento is None) == (n_fatias is None):
        raise ValueError("Informe o espaçamento OU o número de fatias (apenas um dos dois).")
    if espacamento is not None:
        if espacamento <= 0:
            raise ValueError("O espaçamento deve ser > 0.")
        n = max(1, math.ceil(comprimento / espacamento - 1e-9))
        return n, float(espacamento)
    if int(n_fatias) < 1:
        raise ValueError("O número de fatias deve ser >= 1.")
    n = int(n_fatias)
    return n, comprimento / n


# --------------------------------------------------------------------------- #
# Leitura e grade comum
# --------------------------------------------------------------------------- #
def carregar_malha(caminho):
    malha = trimesh.load(str(caminho), file_type="stl", force="mesh")
    if malha.is_empty:
        raise ValueError(f"Malha vazia ou inválida: {caminho}")
    if not malha.is_watertight:
        print(f"[aviso] {Path(caminho).name} não é estanque (watertight); "
              "o preenchimento pode ter falhas.", file=sys.stderr)
    return malha


def definir_grade(malhas, eixo, espacamento=None, n_fatias=None, pixel=None):
    """Grade 3D compartilhada, ordenada como (x, y, z). Retorna shape, spacing, origem."""
    mn = np.min([m.bounds[0] for m in malhas], axis=0)
    mx = np.max([m.bounds[1] for m in malhas], axis=0)
    extensao = mx - mn

    n_eixo, esp_eixo = calcular_fatiamento(extensao[eixo], espacamento, n_fatias)
    pixel = float(pixel) if pixel else esp_eixo  # tamanho do pixel no plano da fatia

    shape, spacing, origem = np.zeros(3, int), np.zeros(3), np.zeros(3)
    for d in range(3):
        if d == eixo:
            n, s = n_eixo, esp_eixo
        else:
            s = pixel
            n = max(1, math.ceil(extensao[d] / s - 1e-9))
        shape[d], spacing[d] = n, s
        # centraliza a grade na caixa; origem = centro do primeiro voxel
        origem[d] = mn[d] - (n * s - extensao[d]) / 2 + s / 2
    return shape, spacing, origem


# --------------------------------------------------------------------------- #
# Slicing / rasterização
# --------------------------------------------------------------------------- #
def fatiar_malha(malha, shape, spacing, origem, eixo, progresso=None):
    """Corta a malha em planos paralelos e preenche os contornos (regra par-ímpar)."""
    u, v = [d for d in range(3) if d != eixo]
    volume = np.zeros(shape, dtype=np.uint8)
    normal = np.zeros(3)
    normal[eixo] = 1.0

    n = int(shape[eixo])
    for k in range(n):
        if progresso:
            progresso(k / n)  # fração (0-1) deste arquivo já fatiada
        ponto = np.zeros(3)
        ponto[eixo] = origem[eixo] + k * spacing[eixo]
        secao = malha.section(plane_origin=ponto, plane_normal=normal)
        if secao is None:  # plano não intersecta a malha
            continue

        mascara = np.zeros((shape[v], shape[u]), dtype=bool)  # linhas=v, colunas=u
        for laco in secao.discrete:
            pts = (laco[:, [u, v]] - origem[[u, v]]) / spacing[[u, v]]
            if len(pts) < 3:
                continue
            img = Image.new("1", (int(shape[u]), int(shape[v])), 0)
            ImageDraw.Draw(img).polygon([tuple(p) for p in pts.tolist()], fill=1)
            mascara ^= np.asarray(img, dtype=bool)  # XOR => buracos internos corretos

        idx = [slice(None)] * 3
        idx[eixo] = k
        volume[tuple(idx)] = mascara.T  # (u, v)
    if progresso:
        progresso(1.0)
    return volume


# --------------------------------------------------------------------------- #
# Saída
# --------------------------------------------------------------------------- #
def salvar_volume(volume, caminho, formato, spacing, origem):
    if formato == "nii":
        affine = np.diag([*spacing, 1.0])
        affine[:3, 3] = origem
        img = nib.Nifti1Image(volume, affine)
        img.header.set_data_dtype(np.uint8)
        img.header.set_xyzt_units("mm")
        nib.save(img, str(caminho))
    else:  # nrrd
        cabecalho = {
            "space": "right-anterior-superior",
            "space directions": np.diag(spacing),
            "space origin": np.asarray(origem),
            "kinds": ["domain", "domain", "domain"],
            "encoding": "gzip",
        }
        nrrd.write(str(caminho), volume, cabecalho)


# --------------------------------------------------------------------------- #
# Função principal
# --------------------------------------------------------------------------- #
def fatiar_stl_detalhado(arquivos, formato="nii", espacamento=None, n_fatias=None,
                         eixo="z", pixel=None, saida=".", max_voxels=None,
                         progresso=None, dir_previa=None):
    """
    Igual a `fatiar_stl`, mas devolve (caminhos, resumo) e aceita `max_voxels`
    (levanta ValueError se a grade 3D ultrapassar esse total; protege a memória).

    Fatia 1 ou 2 STLs juntos e salva um volume por STL.

    Parâmetros
    ----------
    arquivos    : lista com 1 ou 2 caminhos .stl
    formato     : "nii" ou "nrrd"
    espacamento : espaçamento entre fatias (mm)  -- OU --
    n_fatias    : número de fatias
    eixo        : "x", "y" ou "z" (direção do empilhamento das fatias)
    pixel       : tamanho do pixel no plano (mm). Padrão = espaçamento entre fatias.
    saida       : pasta de saída
    max_voxels  : limite opcional de voxels somando todos os volumes de saída
    progresso   : callback opcional progresso(fracao_0_a_1, mensagem)
    dir_previa  : se informado, salva cada volume como vol_<i>.npy nessa pasta
                  (usado pela interface web para a pré-visualização das fatias)

    Retorna: (lista de caminhos gerados [mesmo tamanho de `arquivos`], resumo: dict)
    """
    def _p(frac, msg):
        if progresso:
            progresso(min(1.0, frac), msg)

    arquivos = [Path(a) for a in arquivos]
    if not 1 <= len(arquivos) <= 2:
        raise ValueError("Informe 1 ou 2 arquivos .stl.")
    if formato not in ("nii", "nrrd"):
        raise ValueError("Formato deve ser 'nii' ou 'nrrd'.")
    for a in arquivos:
        if not a.is_file() or a.suffix.lower() != ".stl":
            raise ValueError(f"Arquivo STL inválido: {a}")

    eixo_i = EIXOS[eixo.lower()]
    _p(0.0, "Lendo as malhas…")
    malhas = [carregar_malha(a) for a in arquivos]
    shape, spacing, origem = definir_grade(malhas, eixo_i, espacamento, n_fatias, pixel)

    total_voxels = int(np.prod(shape, dtype=np.int64))
    if max_voxels and total_voxels * len(arquivos) > max_voxels:
        raise ValueError(
            f"A grade resultante ({tuple(int(x) for x in shape)} = {total_voxels:,} voxels por "
            f"volume) excede o limite de {max_voxels:,} voxels no total. "
            "Use um espaçamento maior, menos fatias ou um pixel maior.")

    print(f"Eixo de fatiamento : {eixo.lower()}")
    print(f"Nº de fatias       : {shape[eixo_i]}")
    print(f"Espaçamento (mm)   : {spacing[eixo_i]:.6g}")
    print(f"Grade (x,y,z)      : {tuple(int(s) for s in shape)}  "
          f"voxel = {tuple(round(float(s), 6) for s in spacing)} mm")

    pasta = Path(saida)
    pasta.mkdir(parents=True, exist_ok=True)

    N = len(arquivos)
    gerados, preenchidos = [], []
    for i, (arq, malha) in enumerate(zip(arquivos, malhas), start=1):
        base, faixa = 0.05 + 0.95 * (i - 1) / N, 0.95 / N
        msg = f"Fatiando {arq.name} ({i}/{N})"
        _p(base, msg)
        volume = fatiar_malha(malha, shape, spacing, origem, eixo_i,
                              progresso=lambda f: _p(base + faixa * 0.85 * f, msg))
        _p(base + faixa * 0.85, f"Salvando o volume de {arq.name}…")
        destino = pasta / f"{arq.stem}.{formato}"
        if destino in gerados:  # dois STL com o mesmo nome
            destino = pasta / f"{arq.stem}_{i}.{formato}"
        salvar_volume(volume, destino, formato, spacing, origem)
        gerados.append(destino)
        preenchidos.append(int(volume.sum()))
        _p(base + faixa, f"{arq.name} concluído")
        print(f"[ok] {arq.name} -> {destino}  (voxels preenchidos: {preenchidos[-1]})")
        if dir_previa is not None:
            Path(dir_previa).mkdir(parents=True, exist_ok=True)
            np.save(Path(dir_previa) / f"vol_{i - 1}.npy", volume)
        del volume

    resumo = {
        "eixo": eixo.lower(),
        "n_fatias": int(shape[eixo_i]),
        "espacamento": float(spacing[eixo_i]),
        "grade": [int(x) for x in shape],
        "voxel_mm": [float(x) for x in spacing],
        "origem": [float(x) for x in origem],
        "voxels_preenchidos": preenchidos,
    }
    return gerados, resumo


def fatiar_stl(arquivos, formato="nii", espacamento=None, n_fatias=None,
               eixo="z", pixel=None, saida="."):
    """Versão simples: devolve apenas a lista de caminhos gerados."""
    return fatiar_stl_detalhado(arquivos, formato, espacamento, n_fatias,
                                eixo, pixel, saida)[0]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Slicing 3D de 1 ou 2 STLs para .nii ou .nrrd")
    p.add_argument("arquivos", nargs="+", help="1 ou 2 arquivos .stl")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--espacamento", type=float, help="espaçamento entre fatias (mm)")
    g.add_argument("--n-fatias", type=int, help="número de fatias")
    p.add_argument("--formato", choices=["nii", "nrrd"], default="nii",
                   help="formato de saída (padrão: nii)")
    p.add_argument("--eixo", choices=["x", "y", "z"], default="z",
                   help="eixo de empilhamento das fatias (padrão: z)")
    p.add_argument("--pixel", type=float, default=None,
                   help="tamanho do pixel no plano da fatia, mm (padrão: = espaçamento)")
    p.add_argument("--saida", default=".", help="pasta de saída (padrão: atual)")
    a = p.parse_args()
    try:
        fatiar_stl(a.arquivos, a.formato, a.espacamento, a.n_fatias,
                   a.eixo, a.pixel, a.saida)
    except Exception as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
